"""Loaders for the two text-only N-best datasets, as tidy DataFrames.

Common columns:
    hyps    list[str]           hypotheses in rank order; index 0 is the recogniser's top-1
    scores  list[float] | None  per-hypothesis scores (mean log-probability), None if absent
    ref     str                 reference transcript
    split   str                 "train" | "dev" | "test"

Every row has an ``id``, the key that model outputs are joined back on when scored (docs/scoring.md):
``fname`` for SAP-Hypo5, ``{corpus}-{split}-{row}`` for HyPoradise. SAP rows add ``fname``, ``speaker_id`` and
``prompt_id``; HyPoradise rows add ``corpus``.

SAP filenames are ``{guid}_{n1}_{n2}.wav``. The dataset does not document this format, so
``speaker_id`` (the guid) and ``prompt_id`` (n1) are derived columns, n2 is not used.

Split protocols (``assign_split``). The published dev and test share 93 speakers, so anything tuned on
dev has seen most test speakers. ``"published"`` keeps the dataset's splits, for comparability with the
paper. ``"speaker-disjoint"`` keeps train and re-divides the dev and test speakers so that none is on
both sides. Both are options; the protocol used is stated with every result.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/capstone/data.py -> repo root
DATA_DIR = REPO_ROOT / "data"
SAP_DIR = DATA_DIR / "SAP-Hypo5"
HP_DIR = DATA_DIR / "HyPoradise-v0"

SAP_SPLITS = ("train", "dev", "test")

# HyPoradise sub-corpora. Only wsj_score and atis ship confidence scores.
HP_CORPORA = (
    "atis",
    "chime4",
    "coraal",
    "cv",
    "lrs2",
    "ls_clean",  # test only
    "ls_other",  # test only
    "other_500",  # train only (LibriSpeech train-other-500)
    "swbd",
    "td3",
    "wsj_score",
)

_FNAME_RE = re.compile(r"^(?P<speaker>[0-9a-f-]{36})_(?P<prompt>\d+)_(?P<utt>\d+)\.wav$")


# --------------------------------------------------------------------------- #
# SAP-Hypo5
# --------------------------------------------------------------------------- #
def parse_sap_fname(fname: str) -> tuple[str, str, str]:
    """Split ``{guid}_{n1}_{n2}.wav`` into (guid, n1, n2)."""
    m = _FNAME_RE.match(fname)
    if m is None:
        raise ValueError(f"Unexpected SAP fname format: {fname!r}")
    return m["speaker"], m["prompt"], m["utt"]


def load_sap(split: str, data_dir: Path | str = SAP_DIR) -> pd.DataFrame:
    """Load one SAP-Hypo5 split as a DataFrame."""
    if split not in SAP_SPLITS:
        raise ValueError(f"split must be one of {SAP_SPLITS}, got {split!r}")
    with open(Path(data_dir) / f"{split}.json") as f:
        records = json.load(f)
    rows = []
    for r in records:
        speaker, prompt, _ = parse_sap_fname(r["fname"])
        rows.append(
            {
                "id": r["fname"],
                "fname": r["fname"],
                "speaker_id": speaker,
                "prompt_id": prompt,
                "hyps": list(r["input"]),
                "scores": [float(s) for s in r["scores"]],
                "ref": r["output"],
                "split": split,
            }
        )
    return pd.DataFrame(rows)


def load_sap_all(splits: Iterable[str] = SAP_SPLITS, data_dir: Path | str = SAP_DIR) -> pd.DataFrame:
    """Concatenate several SAP-Hypo5 splits."""
    return pd.concat([load_sap(s, data_dir) for s in splits], ignore_index=True)


SPLIT_PROTOCOLS = ("published", "speaker-disjoint")


def speaker_disjoint_split(df: pd.DataFrame, n_test_speakers: int = 50, seed: int = 0) -> pd.Series:
    """Re-divide SAP-Hypo5 so that no speaker is in two splits.

    Train is unchanged. From the speakers of the published dev and test together (101 speakers,
    93 of them in both), ``n_test_speakers`` drawn at random become the test speakers and the rest
    the dev speakers. Needs all three published splits in ``df``. Returns a ``split`` Series.
    """
    if set(df["split"]) != set(SAP_SPLITS):
        raise ValueError("speaker_disjoint_split needs the three published splits together")
    pool = sorted(set(df.loc[df["split"] != "train", "speaker_id"]))
    test = set(np.random.default_rng(seed).permutation(pool)[:n_test_speakers])
    out = np.where(df["split"] == "train", "train", np.where(df["speaker_id"].isin(test), "test", "dev"))
    return pd.Series(out, index=df.index, name="split")


def assign_split(df: pd.DataFrame, protocol: str = "published", **kwargs) -> pd.Series:
    """The ``split`` of every row under a protocol: the dataset's own splits (``published``) or
    :func:`speaker_disjoint_split` (``speaker-disjoint``; ``kwargs`` go to it)."""
    if protocol not in SPLIT_PROTOCOLS:
        raise ValueError(f"protocol must be one of {SPLIT_PROTOCOLS}, got {protocol!r}")
    return df["split"].rename("split") if protocol == "published" else speaker_disjoint_split(df, **kwargs)


# --------------------------------------------------------------------------- #
# HyPoradise-v0
# --------------------------------------------------------------------------- #
def _hp_path(corpus: str, split: str, data_dir: Path) -> Path:
    if split not in ("train", "test"):
        raise ValueError("HyPoradise splits are 'train' or 'test'")
    return data_dir / split / f"{split}_{corpus}.json"


def hp_available(data_dir: Path | str = HP_DIR) -> list[tuple[str, str]]:
    """(corpus, split) pairs"""
    data_dir = Path(data_dir)
    return [(c, s) for s in ("train", "test") for c in HP_CORPORA if _hp_path(c, s, data_dir).exists()]


def load_hyporadise(corpus: str, split: str, data_dir: Path | str = HP_DIR) -> pd.DataFrame:
    """Load one HyPoradise sub-corpus and split.

    The files use four JSON layouts; only ``input`` (hyps) and ``output`` (ref) are common.
    Scores come from ``score`` (wsj_score) or ``am_score`` (atis) and are None elsewhere.
    """
    with open(_hp_path(corpus, split, Path(data_dir))) as f:
        records = json.load(f)
    rows = []
    for i, r in enumerate(records):
        scores = r.get("score", r.get("am_score"))
        rows.append(
            {
                "id": f"{corpus}-{split}-{i}",
                "hyps": list(r["input"]),
                "scores": [float(s) for s in scores] if scores is not None else None,
                "ref": r["output"],
                "corpus": corpus,
                "split": split,
                "source_id": r.get("id"),  # the file's own id where it has one (atis)
            }
        )
    return pd.DataFrame(rows)


def load_hyporadise_all(
    split: str | None = None,
    corpora: Iterable[str] | None = None,
    data_dir: Path | str = HP_DIR,
) -> pd.DataFrame:
    """Concatenate every available HyPoradise sub-corpus, optionally one split or a subset."""
    pairs = hp_available(data_dir)
    if split is not None:
        pairs = [p for p in pairs if p[1] == split]
    if corpora is not None:
        wanted = set(corpora)
        pairs = [p for p in pairs if p[0] in wanted]
    return pd.concat([load_hyporadise(c, s, data_dir) for c, s in pairs], ignore_index=True)
