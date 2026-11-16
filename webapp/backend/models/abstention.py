"""
Abstention / Gating classifier: decides whether to pass, correct, or abstain.

Uses the trained Gate model (GBDT over 11 acoustic and candidate-shape features,
trained on meaning-error prediction):
  - PASS    : Gate predicts meaning error is unlikely -> pass top-1 transcript directly
  - CORRECT : Gate score reaches 'route' threshold and length >= 'min_words' -> send to rewrite engine
  - ABSTAIN : Gate score reaches 'abstain' threshold -> do not emit transcript, prompt user to repeat

Falls back to baseline heuristic thresholds if the Gate model artifact is not loaded.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import pandas as pd

import config
from capstone.gate import Gate

Decision = Literal["pass", "correct", "abstain"]

_gate: Optional[Gate] = None


def load_model(path: Path | str | None = None) -> None:
    """Load the trained Gate model into memory once at startup."""
    global _gate
    model_path = Path(path or config.GATE_MODEL_PATH)
    if not model_path.exists():
        print(f"[Gate] Warning: Model artifact not found at {model_path}. Fallback heuristic will be used.")
        _gate = None
        return

    print(f"[Gate] Loading trained gate from '{model_path}' ...")
    _gate = Gate.load(model_path)
    meta = _gate.meta
    print(
        f"[Gate] Ready ({meta.get('label', 'meaning_error')}, {meta.get('protocol', 'published')}). "
        f"Thresholds: abstain={meta.get('abstain', 0.82):.3f}, "
        f"route={meta.get('route', 0.5):.3f}, "
        f"min_words={meta.get('min_words', 4)}"
    )


def get_decision_and_score(candidates: list[dict]) -> tuple[Decision, float]:
    """
    Classify an utterance using the Gate and return both the decision and error probability.

    Parameters
    ----------
    candidates : list[dict]
        N-best list from asr.transcribe(), sorted best-first.
        Each dict has at least 'text' and 'score' (avg log-prob).

    Returns
    -------
    tuple[Decision, float]
        (decision, p_meaning_error)
    """
    global _gate

    if not candidates:
        return "abstain", 1.0

    # Lazy-load if not already initialized
    if _gate is None and config.GATE_MODEL_PATH.exists():
        try:
            load_model()
        except Exception as exc:
            print(f"[Gate] Failed to lazy load gate: {exc}")

    if _gate is not None:
        try:
            df = pd.DataFrame([{
                "hyps": [c["text"] for c in candidates],
                "scores": [c["score"] for c in candidates],
            }])
            p_error = float(_gate.score(df)[0])
            decision = str(_gate.decide(df)[0])
            return decision, p_error  # type: ignore[return-value]
        except Exception as exc:
            print(f"[Gate] Evaluation failed: {exc} — using fallback heuristic.")

    # Fallback heuristic if gate model unavailable or error occurs
    top1_score = candidates[0]["score"]
    if top1_score >= config.PASS_LOG_PROB_THRESHOLD:
        return "pass", 0.0

    score_gap = (
        candidates[0]["score"] - candidates[1]["score"]
        if len(candidates) > 1
        else 1.0
    )
    if (
        top1_score < config.ABSTAIN_LOG_PROB_THRESHOLD
        or score_gap < config.ABSTAIN_SCORE_GAP_THRESHOLD
    ):
        return "abstain", 1.0

    return "correct", 0.6


def classify(candidates: list[dict]) -> Decision:
    """
    Classify an utterance into one of three pipeline decisions: 'pass', 'correct', or 'abstain'.
    """
    decision, _ = get_decision_and_score(candidates)
    return decision
