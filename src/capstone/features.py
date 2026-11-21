"""Descriptors of an N-best list that need no reference transcript.

Everything here is computed from the recogniser's output alone (``hyps`` and ``scores``):
how many distinct hypotheses the list holds, how the scores spread over them, how much they
disagree, how long the top-1 is. Anything compared against ``ref`` belongs in
:mod:`capstone.metrics`.

``NBEST_FEATURES`` are the six descriptors the EDA examined. ``LIST_SHAPE_FEATURES`` describe
where the distinct hypotheses disagree and how much (length spread, character-level distance, the
share of top-1 words some other hypothesis disputes, and how many of those are content words,
which needs spaCy's tagger, loaded on first use). ``featurize`` returns the requested descriptors
for a DataFrame of ``hyps`` and ``scores``; ``prepare`` adds the defaults to the metrics labels
for EDA on labelled data.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Sequence

import jiwer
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

LIST_SHAPE_FEATURES = [
    "len_range",
    "mean_pair_cer",
    "share_dis_words",
    "n_dis_content",
    "max_dis_content",
]

_CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
_NLP = None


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


def disputed_counts(text: str, others: Sequence[str]) -> np.ndarray:
    """For each word of ``text``, how many of ``others`` disagree with it at the aligned position (a substitution
    or a deletion there; an insertion between two words disputes neither). All texts normalized. This is the
    count behind ``share_dis_words``, and what a display marks as the words in doubt."""
    words = text.split()
    disputed = np.zeros(len(words))
    for other in others:
        if not other or not words:
            continue
        for ch in jiwer.process_words(text, other).alignments[0]:
            if ch.type != "equal":
                disputed[ch.ref_start_idx : ch.ref_end_idx] += 1
    return disputed


def list_shape_features(hyps: Sequence[str], top1_pos: Sequence[str]) -> dict[str, float]:
    """The ``LIST_SHAPE_FEATURES`` of one list: where and how much the distinct hypotheses disagree.

    ``hyps`` normalized; ``top1_pos`` is the part-of-speech tag of each top-1 word.

    len_range        longest minus shortest distinct hypothesis, in words
    mean_pair_cer    mean character error rate between all pairs of distinct hypotheses
    share_dis_words  share of top-1 words that some other distinct hypothesis disputes at the aligned position
    n_dis_content    how many of those disputed words are content words
    max_dis_content  for the most disputed content word, the share of the other hypotheses that disagree on it

    All are 0 when the list has one distinct hypothesis.
    """
    uniq = unique_hyps(hyps)
    top1 = hyps[0].split()
    lens = [len(h.split()) for h in uniq]
    feats: dict[str, float] = {"len_range": max(lens) - min(lens)}
    pairs = [jiwer.cer(a, b) for a, b in combinations(uniq, 2) if a]
    feats["mean_pair_cer"] = float(np.mean(pairs)) if pairs else 0.0
    disputed = disputed_counts(hyps[0], uniq[1:])
    content = np.array([p in _CONTENT_POS for p in top1_pos[: len(top1)]], dtype=bool)
    feats["share_dis_words"] = float((disputed > 0).mean()) if len(top1) else 0.0
    feats["n_dis_content"] = int(((disputed > 0) & content).sum()) if len(top1) else 0
    feats["max_dis_content"] = float(disputed[content].max() / max(len(uniq) - 1, 1)) if content.any() else 0.0
    return feats


def _tag(texts: Sequence[str]) -> list[list[str]]:
    """Part-of-speech tag per whitespace word (spaCy ``en_core_web_sm``, loaded on first use)."""
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    from spacy.tokens import Doc

    docs = _NLP.pipe((Doc(_NLP.vocab, words=t.split() or ["_"]) for t in texts), batch_size=512)
    return [[t.pos_ for t in d] for d in docs]


def featurize(df: pd.DataFrame, columns: Sequence[str] = NBEST_FEATURES) -> pd.DataFrame:
    """The requested descriptors for each row of ``df`` (reads ``hyps`` and ``scores`` only)."""
    hyps_n = [[normalize(h) for h in hs] for hs in df["hyps"]]
    feats = pd.DataFrame([nbest_features(hn, s) for hn, s in zip(hyps_n, df["scores"])], index=df.index)
    if set(columns) & set(LIST_SHAPE_FEATURES):
        pos = _tag([hn[0] for hn in hyps_n])
        shape = [list_shape_features(hn, p) for hn, p in zip(hyps_n, pos)]
        feats = pd.concat([feats, pd.DataFrame(shape, index=df.index)], axis=1)
    return feats[list(columns)]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize, add the WER columns and labels, then the descriptors. Needs ``ref``."""
    out = add_wer_columns(add_normalized(df))
    return pd.concat([out, featurize(out)], axis=1)


def top1_is_max_rate(df: pd.DataFrame) -> float:
    """Share of rows with scores whose top-1 has the highest score (1.0 on SAP-Hypo5)."""
    s = df["scores"].dropna()
    return float(np.mean([sc[0] >= max(sc) - 1e-12 for sc in s])) if len(s) else float("nan")
