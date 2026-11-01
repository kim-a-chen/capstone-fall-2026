"""
Abstention classifier: decides whether to pass, correct, or abstain.

Decision logic (v1 — rule-based):
  - PASS    : top-1 avg log-prob >= PASS_LOG_PROB_THRESHOLD        ← PLACEHOLDER threshold
  - ABSTAIN : top-1 avg log-prob <  ABSTAIN_LOG_PROB_THRESHOLD
              OR score gap between top-1 and top-2 < GAP threshold  ← PLACEHOLDER threshold
  - CORRECT : everything else → send to rewrite engine

All thresholds are in config.py and marked PLACEHOLDER.
Replace them with empirically calibrated values from EDA once available.
"""
from __future__ import annotations
from typing import Literal

import config

Decision = Literal["pass", "correct", "abstain"]


def classify(candidates: list[dict]) -> Decision:
    """
    Classify an utterance into one of three pipeline decisions.

    Parameters
    ----------
    candidates : list[dict]
        N-best list from asr.transcribe(), sorted best-first.
        Each dict has at least 'text' and 'score' (avg log-prob).

    Returns
    -------
    Decision
        'pass'    – top-1 is reliable; emit it directly as confident
        'correct' – top-1 is suspect; run the rewriter
        'abstain' – confidence too low to emit any transcript safely
    """
    if not candidates:
        return "abstain"

    top1_score = candidates[0]["score"]

    # ⚠️  PLACEHOLDER — replace with EDA-calibrated cutoffs
    # High confidence → pass straight through (no rewriter overhead)
    if top1_score >= config.PASS_LOG_PROB_THRESHOLD:
        return "pass"

    # Score gap between top-1 and top-2 (discriminability proxy)
    score_gap = (
        candidates[0]["score"] - candidates[1]["score"]
        if len(candidates) > 1
        else 1.0  # if only one candidate, assume some gap
    )

    # Too uncertain → refuse to emit
    # ⚠️  PLACEHOLDER — replace with EDA-calibrated cutoffs
    if (
        top1_score < config.ABSTAIN_LOG_PROB_THRESHOLD
        or score_gap < config.ABSTAIN_SCORE_GAP_THRESHOLD
    ):
        return "abstain"

    # Middle ground → try to correct
    return "correct"
