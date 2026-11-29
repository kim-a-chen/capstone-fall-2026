"""SemScore, the meaning measure this project reports (docs/scoring.md).

SemScore (Phukon, Zheng and Hasegawa-Johnson, Interspeech 2025) scores a transcript against what was said from 0 to 1.
It was built on Speech Accessibility Project speech, fitted to six annotators' ratings of 100 transcript pairs
(correlation 0.89), and is the second metric of the Interspeech 2025 Speech Accessibility Project Challenge beside
word error rate (Zheng et al. 2025). It is a weighted sum of three terms, each scaled to 0..1 with fixed bounds:

    SemScore = 0.4012 * NLI + 0.2785 * BERT + 0.3201 * PHON

* NLI   entailment probability from ``ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli``, averaged over the two
        directions
* BERT  BERTScore F1 (roberta-large, baseline-rescaled)
* PHON  Jaro-Winkler similarity of the Soundex codes of the two whole strings

The released code (github.com/BornaliP/SemScore) has no packaging metadata, so it is not a dependency of this
package: clone it to ``third_party/SemScore`` (README, Setup) and this module puts it on ``sys.path``. Nothing here
is imported at package import time. The two models are downloaded from Hugging Face on first use (about 2.8 GB);
the entailment model is kept under ``data/semscore/.cache``.

Scoring takes about three minutes per 3,400 pairs on a laptop, so every pair scored is kept in a cache under
``data/semscore/`` (git-ignored) and a pair is never scored twice.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .data import DATA_DIR, REPO_ROOT

SEMSCORE_DIR = REPO_ROOT / "third_party" / "SemScore"
PINNED_COMMIT = "dd9a90df3f75da413a75f016ffcdfc6e6aa669c5"
CACHE_PATH = DATA_DIR / "semscore" / "scores.pkl"

# Constants of the released implementation (semscore/metrics.py): per-term bounds and the regression weights.
NLI_BOUNDS = (0.0028752246871590614, 0.9661698341369629)
BERT_BOUNDS = (-0.1180, 1.0)
PHON_BOUNDS = (0.5, 1.0)
WEIGHTS = {"nli": 0.4012, "bert": 0.2785, "phon": 0.3201}
PARTS = ("semscore", "nli", "bert", "phon")   # what the cache keeps per pair


def available() -> bool:
    """True when the SemScore checkout is in place."""
    return (SEMSCORE_DIR / "semscore" / "metrics.py").exists()


def commit() -> str | None:
    """The commit of the checkout, recorded with results."""
    try:
        return subprocess.run(["git", "-C", str(SEMSCORE_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _import():
    if not available():
        raise FileNotFoundError(f"SemScore checkout missing: git clone https://github.com/BornaliP/SemScore {SEMSCORE_DIR.relative_to(REPO_ROOT)} "
                                f"(README, Setup); results were produced at commit {PINNED_COMMIT[:7]}")
    if str(SEMSCORE_DIR) not in sys.path:
        sys.path.insert(0, str(SEMSCORE_DIR))
    import semscore.metrics as m

    return m


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _minmax(x: Sequence[float], lo: float, hi: float) -> np.ndarray:
    return np.clip((np.asarray(x, float) - lo) / (hi - lo), 0.0, 1.0)


def components(metric, refs: Sequence[str], hyps: Sequence[str]) -> pd.DataFrame:
    """Per-pair terms and the combined score, in the order of the inputs: ``nli``, ``bert``, ``phon`` (each 0..1) and
    ``semscore``, equal to the released ``SemScore.score_all(refs, hyps)``. Argument order follows the released API."""
    m = _import()
    refs, hyps = [str(r) for r in refs], [str(h) for h in hyps]
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    # bert_score cannot encode an empty sentence under current transformers. The released code gives an empty
    # transcript a raw BERTScore of 0, which the fixed bounds send to 0; empty pairs are given that result directly.
    bert_raw = np.full(len(refs), np.nan)
    keep = [i for i, (r, h) in enumerate(zip(refs, hyps)) if r.strip() and h.strip()]
    if keep:
        bert_raw[keep] = m.calculate_bert_score([refs[i] for i in keep], [hyps[i] for i in keep], metric.device).tolist()
    phon_raw = np.array([m.calculate_phonetic_similarity(r, h) for r, h in zip(refs, hyps)], float)
    nli_raw = np.asarray(metric.score_nli(refs, hyps, formula="e"), float)
    out = pd.DataFrame({"nli": _minmax(nli_raw, *NLI_BOUNDS), "bert": np.nan_to_num(_minmax(bert_raw, *BERT_BOUNDS), nan=0.0),
                        "phon": _minmax(phon_raw, *PHON_BOUNDS)})
    out["semscore"] = WEIGHTS["nli"] * out["nli"] + WEIGHTS["bert"] * out["bert"] + WEIGHTS["phon"] * out["phon"]
    return out


class SemScore:
    """SemScore for normalized (transcript, reference) pairs, with the disk cache. The models load on first need.

        sem = SemScore()
        sem.score(outputs_n, refs_n)      # array of 0..1, higher is closer to what was said

    ``score`` has the signature :func:`capstone.evaluate.per_utterance` expects of a measure. An identical pair is
    scored like any other: the released score gives it slightly under 1."""

    def __init__(self, cache_path: Path | str = CACHE_PATH, batch: int = 2000, log=print):
        self.cache_path, self.batch, self.log = Path(cache_path), batch, log
        self._cache: dict[tuple[str, str], tuple[float, float, float, float]] | None = None
        self._metric = None

    def _load_cache(self) -> dict:
        if self._cache is None:
            self._cache = pickle.loads(self.cache_path.read_bytes()) if self.cache_path.exists() else {}
        return self._cache

    def _load_metric(self):
        if self._metric is None:
            # the released loader keeps its entailment model in ``.cache`` under the current directory; load it
            # from data/semscore/ so the model is downloaded once, wherever the script was started
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.chdir(self.cache_path.parent):
                self._metric = _import().SemScore(device=_device())
            tok = self._metric._tokenizer
            if not hasattr(tok, "encode_plus"):
                # transformers 5 removed ``encode_plus``, which the released ``score_nli`` calls; calling the
                # tokenizer is the same operation, so forward to it and leave the checkout untouched.
                tok.encode_plus = lambda text, text_pair=None, **k: tok(text, text_pair, **k)
        return self._metric

    def parts(self, hyps: Sequence[str], refs: Sequence[str]) -> pd.DataFrame:
        """SemScore and its three terms per pair, in the order of the inputs: columns ``semscore``, ``nli`` (the
        entailment term), ``bert`` and ``phon``, each 0..1."""
        cache = self._load_cache()
        pairs = [(str(r), str(h)) for r, h in zip(refs, hyps)]
        todo = sorted({q for q in pairs if not isinstance(cache.get(q), tuple)})   # unseen, or cached as a total only
        if todo:
            metric = self._load_metric()
            for s in range(0, len(todo), self.batch):
                part = todo[s:s + self.batch]
                c = components(metric, [r for r, _ in part], [h for _, h in part])
                cache.update(zip(part, (tuple(map(float, row)) for row in c[list(PARTS)].to_numpy())))
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_bytes(pickle.dumps(cache))
                if self.log and len(todo) > self.batch:
                    self.log(f"  SemScore: {min(s + self.batch, len(todo))}/{len(todo)} new pairs")
        return pd.DataFrame([cache[q] for q in pairs], columns=list(PARTS))

    def score(self, hyps: Sequence[str], refs: Sequence[str]) -> np.ndarray:
        """SemScore per pair, in the order of the inputs."""
        return self.parts(hyps, refs)["semscore"].to_numpy(float)
