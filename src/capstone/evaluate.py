"""Scoring output transcripts against the reference, with intervals that resample speakers.

We score one output transcript per row: the recogniser's top-1 by default, or
any other text (a corrector's output, the oracle pick) handed over as ``id, output`` rows.
Everything is scored under a named normalizer and against the top-1 the output started from,
so "fixed" and "broken" are always reported next to WER.

- metrics: ``per_utterance`` returns one row per utterance (error counts, correctness);
  ``aggregate`` turns any such frame into the summary numbers. A new per-utterance measure is a
  function ``(outputs_n, refs_n) -> array``. A score in 0..1 where higher is better (SemScore,
  :mod:`capstone.semscore`) is passed as ``scores`` and reported as its mean for top-1 and output,
  plus how often the output moved closer to the reference or further from it. A yes/no is passed as
  ``flags`` (or a function returning a DataFrame of several boolean columns) and reported as a rate
  for top-1 and output, plus how often the output removed or introduced it.
- slices: ``by_group(frame, column)`` aggregates per value of any column, so a new
  stratification is a new column on the rows.
- intervals: ``speaker_bootstrap(speakers, stat)`` gives 95% intervals for any statistic by
  resampling whole speakers; put a paired difference inside ``stat`` to compare two outputs on
  the same resamples.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .metrics import normalize, normalize_zheng, oracle, word_errors

NORMALIZERS: dict[str, Callable[[str], str]] = {"ours": normalize, "zheng": normalize_zheng}

Flag = Callable[[Sequence[str], Sequence[str]], "np.ndarray | pd.DataFrame"]
Score = Callable[[Sequence[str], Sequence[str]], np.ndarray]
SCORE_TOLERANCE = 1e-6   # a score has to move by more than this to count as closer or further


# --------------------------------------------------------------------------- #
# Per-utterance scoring and aggregation
# --------------------------------------------------------------------------- #
def per_utterance(
    rows: pd.DataFrame,
    outputs: Sequence[str] | None = None,
    normalizer: str = "ours",
    flags: Mapping[str, Flag] | None = None,
    scores: Mapping[str, Score] | None = None,
) -> pd.DataFrame:
    """One row per utterance: normalized texts, word errors of top-1, output and oracle,
    correctness, and any ``scores`` and ``flags``. ``rows`` needs ``hyps`` and ``ref`` (raw text);
    ``outputs`` are raw transcripts in row order, top-1 when None. The index of ``rows`` is kept."""
    norm = NORMALIZERS[normalizer]
    H = [[norm(h) for h in hs] for hs in rows["hyps"]]
    R = [norm(r) for r in rows["ref"]]
    top1 = [h[0] for h in H]
    O = top1 if outputs is None else [norm(o) for o in outputs]
    orc = [h[oracle(h, r)[1]] for h, r in zip(H, R)]

    def errs(X):
        return np.array([sum(word_errors(x, r)[:3]) for x, r in zip(X, R)])

    n_ref = np.array([len(r.split()) for r in R])
    f = pd.DataFrame(
        {
            "top1_n": top1, "output_n": O, "ref_n": R, "n_ref": n_ref,
            "err_top1": errs(top1), "err_output": errs(O), "err_oracle": errs(orc),
            "top1_correct": [t == r for t, r in zip(top1, R)],
            "output_correct": [o == r for o, r in zip(O, R)],
            "changed": [o != t for o, t in zip(O, top1)],
            "empty": [not o for o in O],
        },
        index=rows.index,
    )
    for name, fn in (flags or {}).items():
        t = fn(top1, R)
        o = t if outputs is None else fn(O, R)
        cols = list(t.columns) if isinstance(t, pd.DataFrame) else [name]
        for c in cols:
            f[f"{c}_top1"] = np.asarray(t[c] if isinstance(t, pd.DataFrame) else t)
            f[f"{c}_output"] = np.asarray(o[c] if isinstance(o, pd.DataFrame) else o)
    for name, fn in (scores or {}).items():
        f[f"{name}_top1"] = np.asarray(fn(top1, R), float)
        f[f"{name}_output"] = f[f"{name}_top1"] if outputs is None else np.asarray(fn(O, R), float)
    return f


def aggregate(f: pd.DataFrame) -> dict[str, float]:
    """Summary numbers for a ``per_utterance`` frame (or any subset of its rows).

    WER of top-1, output and oracle; the share of the top-1 to oracle gap the output captured;
    exact-match rates; the NoErr / Err split of Zheng et al. (utterances the top-1 got right,
    and the rest) with the output's WER on each; change accounting (changed, fixed, broken,
    improved, worsened, empty); for every score, its mean for top-1 and output and how often the
    output moved ``closer`` to the reference or ``further`` from it; and, for every flag, its rate for
    top-1 and output and how often the output removed (``fixed``) or introduced it.
    """
    n_ref = f["n_ref"].to_numpy()
    tot = max(n_ref.sum(), 1)
    e_top, e_out, e_orc = (f[c].to_numpy() for c in ("err_top1", "err_output", "err_oracle"))
    tc, oc = f["top1_correct"].to_numpy(bool), f["output_correct"].to_numpy(bool)
    w_top, w_out, w_orc = e_top.sum() / tot, e_out.sum() / tot, e_orc.sum() / tot
    out = {
        "n": int(len(f)),
        "wer_top1": w_top, "wer_output": w_out, "wer_oracle": w_orc,
        "oracle_gap_captured": (w_top - w_out) / (w_top - w_orc) if w_top > w_orc else float("nan"),
        "exact_top1": tc.mean(), "exact_output": oc.mean(),
        "noerr_n": int(tc.sum()), "err_n": int((~tc).sum()),
        "noerr_wer_output": e_out[tc].sum() / max(n_ref[tc].sum(), 1),
        "err_wer_top1": e_top[~tc].sum() / max(n_ref[~tc].sum(), 1),
        "err_wer_output": e_out[~tc].sum() / max(n_ref[~tc].sum(), 1),
        "changed": f["changed"].mean(),
        "fixed": (oc & ~tc).mean(), "broken": (~oc & tc).mean(),
        "improved": (e_out < e_top).mean(), "worsened": (e_out > e_top).mean(),
        "empty_output": f["empty"].mean(),
    }
    for col in f.columns:
        if col.endswith("_top1") and col not in ("err_top1", "top1_correct") and f"{col[:-5]}_output" in f.columns:
            name = col[:-5]
            if f[col].dtype.kind == "f":   # a score: means, and the share of utterances it moved
                t, o = f[col].to_numpy(float), f[f"{name}_output"].to_numpy(float)
                out[f"{name}_top1"], out[f"{name}_output"] = t.mean(), o.mean()
                out[f"{name}_closer"], out[f"{name}_further"] = (o > t + SCORE_TOLERANCE).mean(), (o < t - SCORE_TOLERANCE).mean()
                continue
            t, o = f[col].to_numpy(bool), f[f"{name}_output"].to_numpy(bool)
            out[f"{name}_top1"], out[f"{name}_output"] = t.mean(), o.mean()
            out[f"{name}_fixed"], out[f"{name}_introduced"] = (t & ~o).mean(), (~t & o).mean()
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


def evaluate(rows: pd.DataFrame, outputs: Sequence[str] | None = None, normalizer: str = "ours",
             flags: Mapping[str, Flag] | None = None, scores: Mapping[str, Score] | None = None) -> dict[str, float]:
    """``aggregate(per_utterance(...))`` in one call, with the normalizer recorded."""
    return {"normalizer": normalizer, **aggregate(per_utterance(rows, outputs, normalizer, flags, scores))}


def by_group(f: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """``aggregate`` per value of ``groups`` (a Series aligned to ``f``), one row per value."""
    return pd.DataFrame({g: aggregate(f.loc[idx]) for g, idx in f.groupby(groups, observed=True).groups.items()}).T


# --------------------------------------------------------------------------- #
# Intervals
# --------------------------------------------------------------------------- #
def speaker_bootstrap(speakers: Sequence[str], stat: Callable[[np.ndarray], Mapping[str, float]],
                      n: int = 1000, seed: int = 0) -> dict[str, dict[str, float]]:
    """95% percentile intervals from resampling whole speakers with replacement.

    ``stat(idx)`` maps positional row indices to ``{name: value}``. Returns
    ``{name: {"estimate", "lo", "hi"}}`` with the estimate on all rows. Put a paired comparison
    (output A minus output B) inside ``stat`` so both are scored on the same resample.
    """
    speakers = np.asarray(speakers)
    groups = [np.flatnonzero(speakers == g) for g in pd.unique(speakers)]
    rng = np.random.default_rng(seed)
    point = stat(np.arange(len(speakers)))
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        for k, v in stat(idx).items():
            draws[k].append(v)
    return {k: {"estimate": float(point[k]), "lo": float(np.quantile(v, 0.025)), "hi": float(np.quantile(v, 0.975))}
            for k, v in draws.items()}


def wer_stat(f: pd.DataFrame, cols: Sequence[str] = ("err_top1", "err_output", "err_oracle")):
    """A ``stat`` for :func:`speaker_bootstrap`: corpus WER per column of ``f``, plus the paired
    difference ``output - top1``."""
    E = {c: f[c].to_numpy() for c in cols}
    n_ref = f["n_ref"].to_numpy()

    def stat(idx):
        tot = max(n_ref[idx].sum(), 1)
        out = {c.replace("err_", "wer_"): E[c][idx].sum() / tot for c in cols}
        if "err_top1" in E and "err_output" in E:
            out["wer_output_minus_top1"] = out["wer_output"] - out["wer_top1"]
        return out

    return stat


def score_stat(f: pd.DataFrame, score: str):
    """A ``stat`` for :func:`speaker_bootstrap`: the mean of ``score`` for top-1 and output, the share of
    utterances the output moved closer or further, and the paired difference ``output - top1``."""
    t, o = f[f"{score}_top1"].to_numpy(float), f[f"{score}_output"].to_numpy(float)

    def stat(idx):
        return {f"{score}_top1": t[idx].mean(), f"{score}_output": o[idx].mean(),
                f"{score}_closer": (o[idx] > t[idx] + SCORE_TOLERANCE).mean(), f"{score}_further": (o[idx] < t[idx] - SCORE_TOLERANCE).mean(),
                f"{score}_output_minus_top1": o[idx].mean() - t[idx].mean()}

    return stat


def flag_stat(f: pd.DataFrame, flag: str):
    """A ``stat`` for :func:`speaker_bootstrap`: the rate of ``flag`` for top-1 and output, how often
    the output removed or introduced it, and the paired difference ``output - top1``."""
    t, o = f[f"{flag}_top1"].to_numpy(bool), f[f"{flag}_output"].to_numpy(bool)

    def stat(idx):
        return {f"{flag}_top1": t[idx].mean(), f"{flag}_output": o[idx].mean(),
                f"{flag}_fixed": (t[idx] & ~o[idx]).mean(), f"{flag}_introduced": (~t[idx] & o[idx]).mean(),
                f"{flag}_output_minus_top1": o[idx].mean() - t[idx].mean()}

    return stat


# --------------------------------------------------------------------------- #
# Holding back the least confident utterances
# --------------------------------------------------------------------------- #
def rate_at(conf: np.ndarray, flag: np.ndarray, coverage: float = 0.8, empty: np.ndarray | None = None) -> float:
    """Share of the ``coverage`` most confident utterances that carry ``flag`` (a boolean per
    utterance). Empty outputs are held back first, as in :func:`wer_at`."""
    conf = np.asarray(conf, float)
    if empty is not None:
        conf = np.where(empty, -np.inf, conf)
    k = max(1, int(round(coverage * len(conf))))
    return float(np.asarray(flag, bool)[np.argsort(-conf)[:k]].mean())


def mean_at(conf: np.ndarray, values: np.ndarray, coverage: float = 0.8, empty: np.ndarray | None = None) -> float:
    """Mean of ``values`` (a score per utterance) over the ``coverage`` most confident utterances. Empty
    outputs are held back first, as in :func:`wer_at`."""
    conf = np.asarray(conf, float)
    if empty is not None:
        conf = np.where(empty, -np.inf, conf)
    k = max(1, int(round(coverage * len(conf))))
    return float(np.asarray(values, float)[np.argsort(-conf)[:k]].mean())


def wer_at(conf: np.ndarray, err: np.ndarray, n_ref: np.ndarray, coverage: float = 0.8,
           empty: np.ndarray | None = None) -> float:
    """Corpus WER of the ``coverage`` most confident utterances. An empty output counts as
    abstaining and is held back before anything else."""
    conf = np.asarray(conf, float)
    if empty is not None:
        conf = np.where(empty, -np.inf, conf)
    k = max(1, int(round(coverage * len(conf))))
    idx = np.argsort(-conf)[:k]
    return float(err[idx].sum() / max(n_ref[idx].sum(), 1))


# --------------------------------------------------------------------------- #
# The oracle, and output files
# --------------------------------------------------------------------------- #
def oracle_outputs(rows: pd.DataFrame) -> list[str]:
    """Per row, the raw hypothesis with the lowest WER against the reference: the ceiling for
    anything that only selects from the list. Chosen on normalized text, returned raw so every
    normalizer scores it fairly."""
    out = []
    for hs, r in zip(rows["hyps"], rows["ref"]):
        hn = [normalize(h) for h in hs]
        out.append(hs[oracle(hn, normalize(r))[1]])
    return out


def read_outputs(path: str | Path, rows: pd.DataFrame, id_col: str = "id") -> list[str]:
    """Read ``{"id", "output"}`` rows (JSON lines or a JSON list) and return the outputs in the
    order of ``rows``. Every row must have an output; extra ids are ignored."""
    text = Path(path).read_text()
    records = json.loads(text) if text.lstrip().startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
    by_id = {r["id"]: r["output"] for r in records}
    missing = [i for i in rows[id_col] if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} rows have no output in {path}; first missing id: {missing[0]!r}")
    return [by_id[i] for i in rows[id_col]]
