"""The gate: should the recogniser's top transcript be delivered, sent to the corrector, or held back?

A :class:`Gate` holds one fitted model that scores each utterance from the hypothesis list alone
(``features.featurize``, which never reads the reference), the feature columns it reads, and the
thresholds that turn the score into a decision. What it was trained to predict is recorded in
``meta["label"]``: "semscore" (the SemScore of the top transcript against what was said, a
regression; the final gate) or "wrong" (the top transcript differs from what was said, a classifier).
Either way ``score`` is higher when the top transcript is more suspect: one minus the predicted
SemScore, or the probability of a wrong transcript.

    gate = Gate.fit(train_rows, targets, model=semscore_model)
    gate.score(rows)          # 1 - predicted SemScore per row (or P(wrong))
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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import NBEST_FEATURES, featurize

SCORE_FREE_FEATURES = ["n_unique", "mean_pairwise_wer", "top1_len"]  # usable when a recogniser exposes no scores


def simple_model():
    """Logistic regression on standardized features: the simplest classifier gate."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def semscore_model():
    """Linear regression on standardized features, fitted to the SemScore of the top transcript: the simplest
    gate that predicts the measure itself, and the one to beat."""
    return make_pipeline(StandardScaler(), LinearRegression())


def boosted_semscore_model():
    """Gradient-boosted regression on the SemScore of the top transcript."""
    return HistGradientBoostingRegressor(random_state=0)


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
        m = model()
        y = np.asarray(labels, bool) if hasattr(m, "predict_proba") else np.asarray(labels, float)   # a classifier's label, or a SemScore
        gate.model = m.fit(gate._inputs(rows), y)
        return gate

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        """Higher means the top transcript is more suspect: P(label) for a classifier, and one minus the predicted
        SemScore (kept within 0..1) for a regression."""
        X = self._inputs(rows)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        return np.clip(1.0 - self.model.predict(X), 0.0, 1.0)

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
