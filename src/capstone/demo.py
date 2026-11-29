"""What the presentation demo shows for one utterance and over a test set (docs/demo.md).

Two views of the same candidate list. ``baseline`` is the recogniser alone: its top transcript and nothing else.
``system`` is the correction layer, step by step (the candidate list, the SemScore the gate predicts and its decision, what the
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
from .evaluate import mean_at
from .features import disputed_counts
from .metrics import normalize, normalize_zheng
from .pipeline import listener_state

OUTCOMES = {   # against what was said; "exactly" is equality under Zheng's normalization
    "delivered_fine": "shown, exactly what was said",
    "fixed": "the corrector made it exactly what was said",
    "flagged_error": "shown as uncertain, not exactly what was said",
    "held_back_error": "withheld, and the first guess was not exactly what was said",
    "missed": "shown as confident, not exactly what was said",
    "introduced": "the corrector changed a first guess that was exactly what was said",
    "held_back_fine": "withheld, though the first guess was exactly what was said",
    "changed_other": "the corrector changed the transcript; it is still not exactly what was said",
}


def about_as_long(n_hyp: int, n_ref: int) -> bool:
    """A transcript that reads as a whole sentence: its length within 0.8 to 1.25 times the reference, or within
    one word of it. Used to choose clips where a wrong transcript looks complete."""
    return 0.8 <= n_hyp / max(n_ref, 1) <= 1.25 or abs(n_hyp - n_ref) <= 1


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
            "gate_score": float(p),                      # higher = more suspect
            "predicted_semscore": float(1 - p),          # what the final gate predicts for the top transcript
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
    """One of :data:`OUTCOMES` for an utterance, from the listener's state and whether the top transcript and what
    was delivered are exactly what was said (``error_*`` is True when they are not)."""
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
    back, ranked by the gate's score (``capstone.evaluate.mean_at``, the reading every result uses).

    ``f`` has one row per utterance: ``p`` (gate score, higher = more suspect), ``top1_score`` (the recogniser's own
    score), ``semscore_top1`` and ``semscore_layer`` (SemScore of the top transcript, and of what gate plus corrector
    deliver), ``error_top1`` and ``error_layer`` (not exactly what was said), ``changed`` and ``empty`` (the
    corrector changed the transcript; it returned nothing).

    ``semscore`` and ``not_exact`` each give four numbers over the delivered: ``recogniser_alone`` (everything
    delivered), ``own_score`` (the same share held back by the recogniser's own score), ``gate`` (held back by the
    gate, top transcript delivered), ``layer`` (gate plus corrector). Counts describe the layer's delivered and
    held-back sets."""
    p = np.asarray(f["p"], float)
    s_top1, s_layer = np.asarray(f["semscore_top1"], float), np.asarray(f["semscore_layer"], float)
    e_top1, e_layer = np.asarray(f["error_top1"], bool), np.asarray(f["error_layer"], bool)
    changed, empty = np.asarray(f["changed"], bool), np.asarray(f["empty"], bool)
    own = np.asarray(f["top1_score"], float)
    n = len(p)
    conf = np.where(empty, -np.inf, -p)
    k = max(1, int(round(coverage * n)))
    keep = np.zeros(n, bool)
    keep[np.argsort(-conf)[:k]] = True

    def lines(top1, layer):
        return {"recogniser_alone": float(top1.mean()), "own_score": mean_at(own, top1, coverage),
                "gate": mean_at(-p, top1, coverage), "layer": mean_at(-p, layer, coverage, empty)}

    return {
        "coverage": coverage, "n": n, "delivered": int(k), "held_back": int(n - k),
        "semscore": lines(s_top1, s_layer), "not_exact": lines(e_top1, e_layer),
        "count": {
            "not_exact_recogniser_alone": int(e_top1.sum()),
            "not_exact_delivered": int(e_layer[keep].sum()),
            "not_exact_held_back": int(e_top1[~keep].sum()),
            "changed": int(changed[keep].sum()),
            "made_exact": int((e_top1 & ~e_layer & changed)[keep].sum()),
            "broke_exact": int((~e_top1 & e_layer & changed)[keep].sum()),
        },
    }
