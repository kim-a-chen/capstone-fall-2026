"""Descriptors of an N-best list that need no reference transcript.

Everything here is computed from the recogniser's output alone (``hyps`` and ``scores``):
how many distinct hypotheses the list holds, how the scores spread over them, how much they
disagree, how long the top-1 is. Anything compared against ``ref`` belongs in
:mod:`capstone.metrics`.

``featurize`` returns the descriptors for a DataFrame of ``hyps`` and ``scores``; ``prepare``
adds them to the metrics labels for EDA on labelled data.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd

from .metrics import add_normalized, add_wer_columns, normalize, unique_hyps, wer

NBEST_FEATURES = [
    "n_unique",
    "top1_score",
    "score_std",
    "softmax_entropy",
    "mean_pairwise_wer",
    "top1_len",
]


def nbest_features(hyps: Sequence[str], scores: Sequence[float] | None) -> dict[str, float]:
    """The ``NBEST_FEATURES`` of one list; ``hyps`` should already be normalized.

    n_unique           distinct hypotheses
    top1_score         the recogniser's score for top-1
    score_std          standard deviation of the distinct hypotheses' scores (0 if one)
    softmax_entropy    entropy of softmax over the distinct hypotheses' scores, divided by
                       log(n_unique) so it lies in [0, 1] (0 if one)
    mean_pairwise_wer  mean WER between all pairs of distinct hypotheses (0 if one)
    top1_len           words in top-1

    Score-based values are NaN when ``scores`` is None.
    """
    uniq = unique_hyps(hyps)
    n_unique = len(uniq)
    feats: dict[str, float] = {"n_unique": n_unique, "top1_len": len(hyps[0].split())}
    feats["mean_pairwise_wer"] = float(np.mean([wer(a, b) for a, b in combinations(uniq, 2)])) if n_unique > 1 else 0.0

    if scores is None:
        feats.update(top1_score=float("nan"), score_std=float("nan"), softmax_entropy=float("nan"))
        return feats

    sc = np.asarray(scores, dtype=float)
    feats["top1_score"] = float(sc[0])
    first_score: dict[str, float] = {}
    for h, s in zip(hyps, sc):
        first_score.setdefault(h, float(s))
    us = np.array([first_score[h] for h in uniq])
    if n_unique > 1:
        p = np.exp(us - us.max())
        p /= p.sum()
        feats["score_std"] = float(us.std())
        feats["softmax_entropy"] = float(-(p * np.log(p + 1e-12)).sum()) / math.log(n_unique)
    else:
        feats["score_std"] = 0.0
        feats["softmax_entropy"] = 0.0
    return feats


def featurize(df: pd.DataFrame, columns: Sequence[str] = NBEST_FEATURES) -> pd.DataFrame:
    """The requested descriptors for each row of ``df`` (reads ``hyps`` and ``scores`` only)."""
    hyps_n = [[normalize(h) for h in hs] for hs in df["hyps"]]
    feats = pd.DataFrame([nbest_features(hn, s) for hn, s in zip(hyps_n, df["scores"])], index=df.index)
    return feats[list(columns)]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize, add the WER columns and labels, then the descriptors. Needs ``ref``."""
    out = add_wer_columns(add_normalized(df))
    return pd.concat([out, featurize(out)], axis=1)


def top1_is_max_rate(df: pd.DataFrame) -> float:
    """Share of rows with scores whose top-1 has the highest score (1.0 on SAP-Hypo5)."""
    s = df["scores"].dropna()
    return float(np.mean([sc[0] >= max(sc) - 1e-12 for sc in s])) if len(s) else float("nan")
