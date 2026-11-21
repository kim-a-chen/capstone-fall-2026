"""TORGO: the recordings the demo's audio part plays (data/README.md has the terms and the citation).

The corpus is distributed by the University of Toronto as one archive per group of speakers and unpacks to
``{speaker}/Session{n}/{prompts,wav_headMic,wav_arrayMic}/{number}``: one prompt file and one recording per
utterance, most sessions recorded on two microphones. An utterance's id here is ``{speaker}_{session}_{number}``.

Only speakers with dysarthria whose speech the project's scope covers are used: the two the corpus rates mild and
the two it rates moderate. Prompts are sentences only: single words, spoken instructions, picture descriptions and
recordings the corpus marks unusable are left out.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from .data import DATA_DIR
from .metrics import normalize

TORGO_DIR = DATA_DIR / "TORGO"
BASE_URL = "https://www.cs.toronto.edu/~complingweb/data/TORGO"
ARCHIVES = {"F": "F.tar.bz2", "M": "M.tar.bz2"}          # speakers with dysarthria: F01, F03, F04 and M01 to M05
SEVERITY = {"F04": "mild", "M03": "mild", "F03": "moderate", "M05": "moderate"}   # the speakers in scope
MICS = ("headMic", "arrayMic")                           # in order of preference
_BRACKET = re.compile(r"\[[^\]]*\]")


def archive_of(speaker: str) -> str:
    """The archive (a key of :data:`ARCHIVES`) that holds a speaker."""
    return speaker[0]


def prompt_kind(prompt: str) -> tuple[str, str]:
    """Classify one prompt file as (kind, reference text): ``picture`` (an image the speaker described),
    ``unreadable`` (empty or marked ``xxx``), ``instruction`` (nothing left once bracketed notes are removed),
    ``single_word`` or ``sentence``. The reference is the prompt without bracketed notes."""
    raw = " ".join(prompt.split())
    if re.search(r"\.(jpg|jpeg|png)\b", raw, re.I):
        return "picture", ""
    if not raw or "xxx" in raw.lower():
        return "unreadable", ""
    ref = " ".join(_BRACKET.sub(" ", raw).split())
    n = len(re.sub(r"[^\w' ]", " ", ref).split())
    return ("instruction", "") if n == 0 else ("single_word" if n == 1 else "sentence", ref)


def recording(data_dir: Path, speaker: str, session: str, number: str) -> Path | None:
    """The recording of one utterance: the head microphone where it exists, otherwise the array microphone."""
    return next((w for m in MICS if (w := data_dir / speaker / session / f"wav_{m}" / f"{number}.wav").exists()), None)


def utterance(utt_id: str, data_dir: Path | str = TORGO_DIR) -> dict:
    """One utterance by id: ``id``, ``speaker_id``, ``severity``, ``ref`` and the path of its recording (``audio``)."""
    speaker, session, number = utt_id.split("_")
    data_dir = Path(data_dir)
    wav = recording(data_dir, speaker, session, number)
    prompt = data_dir / speaker / session / "prompts" / f"{number}.txt"
    if wav is None or not prompt.exists():
        raise FileNotFoundError(f"TORGO utterance {utt_id} not found under {data_dir}")
    return {"id": utt_id, "speaker_id": speaker, "severity": SEVERITY.get(speaker),
            "ref": prompt_kind(prompt.read_text(errors="replace"))[1], "audio": str(wav)}


def utterances(data_dir: Path | str = TORGO_DIR, speakers: Iterable[str] = tuple(SEVERITY), min_words: int = 3) -> pd.DataFrame:
    """Every sentence of at least ``min_words`` words spoken by ``speakers`` that has a recording, sorted by id."""
    data_dir, rows = Path(data_dir), []
    for spk in speakers:
        for prompt in sorted((data_dir / spk).glob("Session*/prompts/*.txt")):
            kind, ref = prompt_kind(prompt.read_text(errors="replace"))
            wav = recording(data_dir, spk, prompt.parents[1].name, prompt.stem)
            if kind == "sentence" and wav is not None and len(normalize(ref).split()) >= min_words:
                rows.append({"id": f"{spk}_{prompt.parents[1].name}_{prompt.stem}", "speaker_id": spk,
                             "severity": SEVERITY.get(spk), "ref": ref, "audio": str(wav)})
    return pd.DataFrame(rows, columns=["id", "speaker_id", "severity", "ref", "audio"]).sort_values("id").reset_index(drop=True)
