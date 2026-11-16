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
from typing import Any, Literal, Optional

import pandas as pd

import config
from capstone.gate import Gate

Decision = Literal["pass", "correct", "abstain"]

_gate: Optional[Gate] = None


def load_model(path: Path | str | None = None) -> None:
    """Load the trained Gate model and pre-warm spaCy into memory once at startup."""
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

    # Pre-warm spaCy POS tagger & featurizer so first audio request has 0 cold-start delay
    try:
        warmup_df = pd.DataFrame([{"hyps": ["turn on lights", "turn off lights"], "scores": [-0.2, -0.6]}])
        _gate.score(warmup_df)
        print("[Gate] spaCy & featurizer pre-warmed successfully.")
    except Exception as exc:
        print(f"[Gate] Warmup note: {exc}")


def get_decision_and_features(
    candidates: list[dict],
) -> tuple[Decision, float, dict[str, Any]]:
    """
    Classify an utterance using the Gate and return decision, error probability, and feature dictionary.

    Returns
    -------
    tuple[Decision, float, dict[str, Any]]
        (decision, p_meaning_error, features_dict)
    """
    global _gate

    if not candidates:
        return "abstain", 1.0, {}

    # Lazy-load if not initialized
    if _gate is None and config.GATE_MODEL_PATH.exists():
        try:
            load_model()
        except Exception as exc:
            print(f"[Gate] Failed to lazy load gate: {exc}")

    if _gate is not None:
        try:
            from capstone.features import featurize
            df = pd.DataFrame([{
                "hyps": [c["text"] for c in candidates],
                "scores": [c["score"] for c in candidates],
            }])
            feats_df = featurize(df, _gate.columns)
            p_error = float(_gate.model.predict_proba(feats_df)[:, 1][0])
            decision = str(_gate.decide(df)[0])
            feat_dict = {col: round(float(feats_df[col].iloc[0]), 3) for col in feats_df.columns}
            return decision, p_error, feat_dict  # type: ignore[return-value]
        except Exception as exc:
            print(f"[Gate] Evaluation error: {exc} — using fallback heuristic.")

    # Fallback heuristic if gate model unavailable
    top1_score = candidates[0]["score"]
    if top1_score >= config.PASS_LOG_PROB_THRESHOLD:
        return "pass", 0.0, {"top1_score": round(top1_score, 3)}

    score_gap = (
        candidates[0]["score"] - candidates[1]["score"]
        if len(candidates) > 1
        else 1.0
    )
    if (
        top1_score < config.ABSTAIN_LOG_PROB_THRESHOLD
        or score_gap < config.ABSTAIN_SCORE_GAP_THRESHOLD
    ):
        return "abstain", 1.0, {"top1_score": round(top1_score, 3), "score_gap": round(score_gap, 3)}

    return "correct", 0.6, {"top1_score": round(top1_score, 3), "score_gap": round(score_gap, 3)}


def get_decision_and_score(candidates: list[dict]) -> tuple[Decision, float]:
    """Classify an utterance and return (decision, p_meaning_error)."""
    dec, p, _ = get_decision_and_features(candidates)
    return dec, p


def classify(candidates: list[dict]) -> Decision:
    """Classify an utterance into 'pass', 'correct', or 'abstain'."""
    dec, _, _ = get_decision_and_features(candidates)
    return dec
