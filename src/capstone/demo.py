"""What the presentation demo shows for one utterance and over a test set (docs/demo.md).

Two views of the same candidate list. ``baseline`` is the recogniser alone: its top transcript and nothing else.
``system`` is the correction layer, step by step (the candidate list, the gate's score and decision, what the
corrector did or why it was not asked) and then its answer: the listener's state (``pipeline.listener_state``), the transcript delivered
(the corrector's answer where the gate routed the utterance to it), the words in doubt, the words the corrector
changed, and what the decision was made from. Both the replay of stored SAP-Hypo5 rows and the service that decodes audio build their answer here, so
the two parts of the demo cannot drift apart.

Text is shown in Zheng's normalisation (lowercase, no punctuation, apostrophes kept), the form the corrector
writes and the scoring reads.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .corrector import merged_candidates
from .evaluate import rate_at
from .features import disputed_counts
from .metrics import normalize, normalize_zheng
from .pipeline import listener_state

OUTCOMES = {
    "delivered_fine": "delivered, no meaning error",
    "fixed": "the corrector removed a meaning error",
    "flagged_error": "delivered as uncertain, with a meaning error",
    "held_back_error": "held back, and the top transcript had a meaning error",
    "missed": "delivered as confident, with a meaning error",
    "introduced": "the corrector introduced a meaning error",
    "held_back_fine": "held back, though the top transcript had no meaning error",
    "changed_other": "the corrector changed the transcript; the meaning-error status did not change",
}


def layer_view(hyps: Sequence[str], scores: Sequence[float] | None, p: float, output: str | None, *,
               abstain: float, flag: float, route: float, min_words: int = 4) -> dict:
    """Both views of one utterance. ``p`` is the gate's score; ``output`` is the corrector's answer, or None when
    it was not run (it is only read where :func:`needs_corrector` is true)."""
    cands = merged_candidates(hyps, scores)
    texts = [t for t, _ in cands]
    top1 = texts[0]
    n_words = len(normalize(top1).split())
    state, routed = listener_state(p, n_words, abstain=abstain, flag=flag, route=route, min_words=min_words)
    # The steps, in order: what the gate decided, then what the corrector did (or why it was not asked).
    decision = "hold_back" if state == "not_sure" else ("correct" if routed else "deliver")
    corrector = {"used": False, "why_not": None if routed else ("held_back" if state == "not_sure" else "too_short" if p >= route else "below_route"),
                 "answer": None, "picked": None, "declined": False}
    delivered, corrected = top1, False
    if routed:
        if output is None:
            raise ValueError("this utterance is routed to the corrector: its answer is needed")
        answer = normalize_zheng(output)
        keys = [normalize(t) for t in texts]
        corrector.update(used=True, answer=answer, declined=not answer,
                         picked=keys.index(normalize(answer)) if normalize(answer) in keys else None)
        if not answer:            # the corrector declined: an abstention (docs/interfaces.md)
            state, routed = "not_sure", False
        else:
            delivered, corrected = answer, normalize(answer) != normalize(top1)
    changed = [int(i) for i in np.flatnonzero(disputed_counts(delivered, [top1]) > 0)] if corrected else []
    doubtful: list[int] = []
    if state == "uncertain":
        others = [t for t in texts if normalize(t) != normalize(delivered)]
        doubtful = [int(i) for i in np.flatnonzero(disputed_counts(delivered, others) > 0)]
    return {
        "baseline": {"transcript": top1},
        "system": {
            "state": state,
            "transcript": None if state == "not_sure" else delivered,
            "doubtful_words": doubtful,
            "changed_words": changed,
            "sent_to_corrector": routed,
            "corrected": corrected,
            "original": top1 if corrected else None,
            "gate_score": float(p),
            "gate_decision": decision,
            "thresholds": {"abstain": abstain, "flag": flag, "route": route, "min_words": min_words},
            "corrector": corrector,
            "candidates": [{"text": t, "score": s} for t, s in cands],
        },
    }


def needs_corrector(hyps: Sequence[str], p: float, *, abstain: float, flag: float, route: float, min_words: int = 4) -> bool:
    """Whether the gate routes this utterance to the corrector, so a service runs the corrector only then."""
    top1 = merged_candidates(hyps, None)[0][0]
    return listener_state(p, len(normalize(top1).split()), abstain=abstain, flag=flag, route=route, min_words=min_words)[1]


def outcome(state: str, corrected: bool, error_top1: bool, error_delivered: bool) -> str:
    """One of :data:`OUTCOMES` for an utterance, from the listener's state and the meaning-error flags of the top
    transcript and of what was delivered."""
    if state == "not_sure":
        return "held_back_error" if error_top1 else "held_back_fine"
    if corrected:
        if error_top1 and not error_delivered:
            return "fixed"
        if error_delivered and not error_top1:
            return "introduced"
        return "changed_other"
    if error_delivered:
        return "flagged_error" if state == "uncertain" else "missed"
    return "delivered_fine"


def tally(f: pd.DataFrame | Mapping[str, np.ndarray], coverage: float) -> dict:
    """What reaches the listener when the ``coverage`` most trusted utterances are delivered and the rest held
    back, ranked by the gate's score (``capstone.evaluate.rate_at``, the reading every result uses).

    ``f`` has one row per utterance: ``p`` (gate score), ``top1_score`` (the recogniser's own score),
    ``error_top1`` and ``error_layer`` (a meaning error in the top transcript, and in what gate plus corrector
    deliver), ``changed`` and ``empty`` (the corrector changed the transcript; it returned nothing).

    Rates of meaning errors among the delivered: ``recogniser_alone`` (everything delivered), ``own_score`` (the
    same share held back by the recogniser's own score), ``gate`` (held back by the gate, top transcript
    delivered), ``layer`` (gate plus corrector). Counts describe the layer's delivered and held-back sets."""
    p = np.asarray(f["p"], float)
    e_top1, e_layer = np.asarray(f["error_top1"], bool), np.asarray(f["error_layer"], bool)
    changed, empty = np.asarray(f["changed"], bool), np.asarray(f["empty"], bool)
    n = len(p)
    conf = np.where(empty, -np.inf, -p)
    k = max(1, int(round(coverage * n)))
    keep = np.zeros(n, bool)
    keep[np.argsort(-conf)[:k]] = True
    return {
        "coverage": coverage, "n": n, "delivered": int(k), "held_back": int(n - k),
        "rate": {
            "recogniser_alone": float(e_top1.mean()),
            "own_score": rate_at(np.asarray(f["top1_score"], float), e_top1, coverage),
            "gate": rate_at(-p, e_top1, coverage),
            "layer": rate_at(-p, e_layer, coverage, empty),
        },
        "count": {
            "errors_recogniser_alone": int(e_top1.sum()),
            "errors_delivered": int(e_layer[keep].sum()),
            "errors_held_back": int(e_top1[~keep].sum()),
            "changed": int(changed[keep].sum()),
            "fixed": int((e_top1 & ~e_layer & changed)[keep].sum()),
            "introduced": int((~e_top1 & e_layer & changed)[keep].sum()),
        },
    }
