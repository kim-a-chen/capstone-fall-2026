"""The gate: should the recogniser's top transcript be delivered, sent to the corrector, or held back?

A :class:`Gate` holds one fitted classifier that scores each utterance from the hypothesis list
alone (``features.featurize``, which never reads the reference), the feature columns it reads,
and the thresholds that turn the score into a decision. The label it was trained on is recorded
in ``meta["label"]``: "wrong" (the top transcript differs from what was said) or, once the
meaning-error measure exists, "meaning_error".

    gate = Gate.fit(train_rows, labels, model=simple_model)
    gate.score(rows)          # P(label) per row
    gate.decide(rows)         # "pass" | "correct" | "abstain", once thresholds are in gate.meta
    gate.save(path); Gate.load(path)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import NBEST_FEATURES, featurize

SCORE_FREE_FEATURES = ["n_unique", "mean_pairwise_wer", "top1_len"]  # usable when a recogniser exposes no scores


def simple_model():
    """Logistic regression on standardized features: the simplest gate, and the one to beat."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def boosted_model(speakers: Sequence[str], k: int = 5):
    """Gradient boosting, calibrated by isotonic regression on speaker-grouped out-of-fold
    predictions: an average of ``k`` fold models, each calibrated on speakers it did not train
    on. ``speakers`` are the speaker ids of the training rows, in order."""
    speakers = np.asarray(speakers)
    folds = list(GroupKFold(k).split(speakers, groups=speakers))
    return CalibratedClassifierCV(HistGradientBoostingClassifier(random_state=0), method="isotonic", cv=folds)


@dataclass
class Gate:
    model: object
    columns: list[str] = field(default_factory=lambda: list(NBEST_FEATURES))
    meta: dict = field(default_factory=dict)  # label, protocol, thresholds: abstain, route, min_words

    def _inputs(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Rows that already carry the feature columns are used as they are; otherwise featurize."""
        return rows[self.columns] if set(self.columns) <= set(rows.columns) else featurize(rows, self.columns)

    @classmethod
    def fit(cls, rows: pd.DataFrame, labels: Sequence[bool], model: Callable[[], object] = simple_model,
            columns: Sequence[str] = NBEST_FEATURES, **meta) -> "Gate":
        gate = cls(None, list(columns), dict(meta))
        gate.model = model().fit(gate._inputs(rows), np.asarray(labels, bool))
        return gate

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        """P(label) per row; higher means the top transcript is more likely to be bad."""
        return self.model.predict_proba(self._inputs(rows))[:, 1]

    def decide(self, rows: pd.DataFrame) -> np.ndarray:
        """``abstain`` when the score reaches ``meta["abstain"]``; otherwise ``correct`` when it
        reaches ``meta["route"]`` and the top transcript has at least ``meta["min_words"]`` words;
        otherwise ``pass``."""
        t = self.meta
        p = self.score(rows)
        n_words = featurize(rows, ["top1_len"])["top1_len"].to_numpy()
        correct = (p >= t["route"]) & (n_words >= t["min_words"])
        return np.where(p >= t["abstain"], "abstain", np.where(correct, "correct", "pass"))

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path | str) -> "Gate":
        return joblib.load(path)


def threshold_at_coverage(scores: np.ndarray, coverage: float) -> float:
    """The score above which the ``1 - coverage`` most suspect utterances are held back."""
    return float(np.quantile(np.asarray(scores, float), coverage))


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Mean absolute gap between predicted probability and observed rate over equal-width bins,
    weighted by bin size."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)
