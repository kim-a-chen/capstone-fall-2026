"""Scoring against the reference: normalization, WER, the N-best oracle, per-utterance labels.

Everything here needs the reference transcript, so it applies to labelled data only.
Reference-free descriptors of a list live in :mod:`capstone.features`.

Normalization (``normalize``), applied identically to hypotheses and references:
lowercase; drop apostrophes (``her's`` == ``hers``); replace every other non-alphanumeric
character with a space; collapse whitespace. Numbers are left as written, because SAP
references spell them out.

A second policy, ``normalize_zheng``, keeps apostrophes. It is the one Zheng et al. (the SAP-Hypo5
paper) score under, so comparisons with their numbers use it. For any text,
``normalize(normalize_zheng(t)) == normalize(t)``.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Sequence

import jiwer
import numpy as np
import pandas as pd

_APOS = re.compile(r"[‘’'`]")
_NONWORD = re.compile(r"[^a-z0-9 ]+")
_WS = re.compile(r"\s+")
_KEEP_APOS = re.compile(r"[^a-z0-9' ]+")


def normalize(text: str) -> str:
    """Normalize a transcript for scoring (see module docstring)."""
    t = _APOS.sub("", text.lower())
    t = _NONWORD.sub(" ", t)
    return _WS.sub(" ", t).strip()


def normalize_zheng(text: str) -> str:
    """Zheng et al.'s policy: lowercase, punctuation stripped, apostrophes kept."""
    t = text.lower().replace("’", "'").replace("‘", "'").replace("`", "'")
    return _WS.sub(" ", _KEEP_APOS.sub(" ", t)).strip()


# --------------------------------------------------------------------------- #
# Word error rate
# --------------------------------------------------------------------------- #
def word_errors(hyp: str, ref: str) -> tuple[int, int, int, int]:
    """(substitutions, deletions, insertions, reference words) for one normalized pair.

    An empty reference has zero words, so any hypothesis words count as insertions.
    """
    if not ref:
        return 0, 0, len(hyp.split()), 0
    if not hyp:
        return 0, len(ref.split()), 0, len(ref.split())
    out = jiwer.process_words(ref, hyp)
    return out.substitutions, out.deletions, out.insertions, len(ref.split())


def wer(hyp: str, ref: str) -> float:
    """Per-utterance WER; can exceed 1. An empty reference scores 1 if anything was written."""
    s, d, i, n = word_errors(hyp, ref)
    if n == 0:
        return float(s + d + i > 0)
    return (s + d + i) / n


def cer(hyp: str, ref: str) -> float:
    """Character error rate of one normalized pair (same argument order as :func:`wer`). An empty
    reference scores 1 if anything was written, else 0; an empty hypothesis scores 1."""
    if not ref:
        return float(bool(hyp))
    if not hyp:
        return 1.0
    return float(jiwer.cer(ref, hyp))


def corpus_wer(hyps: Sequence[str], refs: Sequence[str]) -> float:
    """Corpus WER: total errors over total reference words."""
    err = tot = 0
    for h, r in zip(hyps, refs):
        s, d, i, n = word_errors(h, r)
        err += s + d + i
        tot += n
    return err / tot if tot else float("nan")


def corpus_sdi(hyps: Sequence[str], refs: Sequence[str]) -> dict[str, float]:
    """Corpus substitution, deletion and insertion rates per reference word, plus WER."""
    S = D = I = N = 0
    for h, r in zip(hyps, refs):
        s, d, i, n = word_errors(h, r)
        S, D, I, N = S + s, D + d, I + i, N + n
    return {"sub": S / N, "del": D / N, "ins": I / N, "wer": (S + D + I) / N, "n_words": N}


# --------------------------------------------------------------------------- #
# N-best oracle
# --------------------------------------------------------------------------- #
def unique_hyps(hyps: Sequence[str]) -> list[str]:
    """Distinct hypotheses in first-seen (rank) order."""
    seen: set[str] = set()
    out = []
    for h in hyps:
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


def oracle(hyps: Sequence[str], ref: str) -> tuple[float, int]:
    """Lowest WER over the list and the 0-based rank that reaches it; ties go to the lowest rank."""
    best_w, best_r = math.inf, -1
    for r, h in enumerate(hyps):
        w = wer(h, ref)
        if w < best_w:
            best_w, best_r = w, r
    return best_w, best_r


# --------------------------------------------------------------------------- #
# DataFrame helpers
# --------------------------------------------------------------------------- #
def add_normalized(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``hyps_n``, ``ref_n`` (normalized) and ``top1_n``."""
    df = df.copy()
    df["hyps_n"] = df["hyps"].apply(lambda hs: [normalize(h) for h in hs])
    df["ref_n"] = df["ref"].apply(normalize)
    df["top1_n"] = df["hyps_n"].str[0]
    return df


def add_wer_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-utterance S/D/I counts, ``top1_wer``, ``top1_correct``, ``oracle_wer``,
    ``oracle_rank`` and ``oracle_correct``. Needs :func:`add_normalized` first."""
    df = df.copy()
    sdi = df.apply(lambda r: word_errors(r["top1_n"], r["ref_n"]), axis=1, result_type="expand")
    sdi.columns = ["sub", "del", "ins", "n_ref"]
    df[["sub", "del", "ins", "n_ref"]] = sdi
    df["top1_wer"] = (df["sub"] + df["del"] + df["ins"]) / df["n_ref"].clip(lower=1)
    df["top1_correct"] = df["top1_n"] == df["ref_n"]
    orc = df.apply(lambda r: oracle(r["hyps_n"], r["ref_n"]), axis=1, result_type="expand")
    df["oracle_wer"] = orc[0]
    df["oracle_rank"] = orc[1].astype(int)
    df["oracle_correct"] = df.apply(lambda r: r["ref_n"] in r["hyps_n"], axis=1)
    return df


# --------------------------------------------------------------------------- #
# SAP prompt kinds
# --------------------------------------------------------------------------- #
PROMPT_KINDS = ("spontaneous", "read, shared", "read, one speaker")


def _word_jaccard(a: str, b: str) -> float:
    A, B = set(a.split()), set(b.split())
    return len(A & B) / max(len(A | B), 1)


def prompt_kind(df: pd.DataFrame, jaccard_threshold: float = 0.35, max_refs: int = 30) -> pd.Series:
    """Label each SAP-Hypo5 row by the kind of prompt it answers.

    ``read, one speaker``: the prompt id is used by one speaker. ``read, shared``: used by two or
    more speakers whose transcripts are near-copies (median pairwise word Jaccard over the first
    ``max_refs`` transcripts at or above the threshold). ``spontaneous``: shared, but answered in
    different words. Exact matching does not work because SAP transcribes verbatim.
    Needs ``speaker_id``, ``prompt_id`` and ``ref``.
    """
    refs = df["ref"].map(normalize)
    speakers = df.groupby("prompt_id")["speaker_id"].nunique()

    def median_sim(r: pd.Series) -> float:
        pairs = itertools.combinations(r.iloc[:max_refs], 2)
        return float(np.median([_word_jaccard(a, b) for a, b in pairs]))

    shared = df["prompt_id"].map(speakers) >= 2
    sim = refs[shared].groupby(df.loc[shared, "prompt_id"]).agg(median_sim)
    kind = np.where(
        ~shared,
        PROMPT_KINDS[2],
        np.where(df["prompt_id"].map(sim) >= jaccard_threshold, PROMPT_KINDS[1], PROMPT_KINDS[0]),
    )
    return pd.Series(pd.Categorical(kind, PROMPT_KINDS), index=df.index, name="prompt_kind")
