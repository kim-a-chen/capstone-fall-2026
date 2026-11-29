"""Scoring the whole layer: the gate deciding, the corrector on the "correct" path, judged on what is delivered
(docs/interfaces.md, section 4; docs/corrector.md).

A corrector run is one output per evaluation row (``id, output`` rows, docs/scoring.md). It is scored in four
*settings* that separate what the corrector does from where it is applied:

``top1``         the recogniser's top transcript; the corrector is not used (the row to beat)
``everything``   the corrector's output for every utterance
``length_rule``  the corrector's output for utterances of at least ``min_words`` words, else the top transcript
``routed``       as ``length_rule``, and only where the gate's score reaches ``route``: gate plus corrector

Two reference lines sit beside them: ``recogniser_alone`` (every top transcript delivered, nothing held back) and
``recogniser_score`` (the top transcript, with the same share held back by the recogniser's own score).

Every setting is ranked by the same gate score for the coverage numbers: the ``coverage`` (80%) most trusted
utterances are delivered, the rest held back, and an empty output counts as an abstention held back first. On
the delivered set: mean SemScore (the headline, docs/scoring.md), WER and the share not exactly right.
Comparisons are paired speaker-bootstrap differences between settings on the same resamples. :func:`exit_check`
reads the rules the layer is judged by: gate plus corrector delivers a higher mean SemScore than the gated top
transcript (the whole interval above zero), is not worse than correcting everything (the interval not entirely
below zero: a guard, since a corrector worth routing to is worth applying widely, and routing is a safeguard and
a compute saving), and does not raise the empty rate.

The gate's own thresholds (``Gate.meta``: abstain, route, min_words) give a second reading, ``at_threshold``:
the three decisions applied as the service would apply them, with the coverage they reach.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .data import REPO_ROOT
from .evaluate import aggregate, mean_at, oracle_outputs, per_utterance, speaker_bootstrap, wer_at
from .gate import Gate
from .metrics import normalize

SETTINGS = ("top1", "everything", "length_rule", "routed")
SCORES = ("semscore",)   # measures where higher is better; passed to score_layer as ``scores``
MODELS_DIR = REPO_ROOT / "models"
FINAL_GATE = "simple_semscore"   # results/gate/final.json; trained by scripts/train_gate.py, not committed


def load_gate(protocol: str, tag: str = FINAL_GATE, model_dir: Path | str = MODELS_DIR) -> Gate:
    """The gate trained under ``protocol`` (the README's setup step trains both). The two share one training set,
    so their scores agree; they differ in the abstain threshold chosen on each protocol's dev rows."""
    path = Path(model_dir) / f"{tag}_{protocol}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: train it with scripts/train_gate.py (README, Setup, step 5)")
    return Gate.load(path)


def delivered(rows: pd.DataFrame, outputs: Sequence[str], p: np.ndarray, route: float = 0.5, min_words: int = 4) -> pd.DataFrame:
    """The transcript each setting delivers, one column ``out_<setting>`` per setting, next to the gate score ``p``."""
    out = pd.Series(list(outputs), index=rows.index, dtype=object).fillna("").astype(str)
    top1 = rows["hyps"].str[0]
    long_enough = top1.map(lambda t: len(normalize(t).split())) >= min_words
    d = rows.copy()
    d["p"] = np.asarray(p, float)
    d["out_top1"] = top1
    d["out_everything"] = out
    d["out_length_rule"] = out.where(long_enough, top1)
    d["out_routed"] = out.where(long_enough & (d["p"] >= route), top1)
    return d


STATES = ("confident", "uncertain", "not_sure")


def listener_state(p: float, n_words: int, *, abstain: float, flag: float, route: float, min_words: int = 4) -> tuple[str, bool]:
    """What the listener is told about one transcript, and whether the corrector's answer is the one delivered.

    ``not_sure``   the gate's score reaches ``abstain``: nothing is delivered
    ``uncertain``  it reaches ``flag`` (the gate's own 0.5: more likely wrong than right): delivered with the words
                   in doubt marked
    ``confident``  otherwise

    The corrector's answer is delivered where the transcript is not held back, the score reaches ``route`` and the
    top transcript has at least ``min_words`` words (the routed setting of :func:`delivered`). ``route`` is a
    pipeline parameter and can sit below ``flag``: on SAP-Hypo5 lists it is 0.1, so most confident transcripts
    have also been through the corrector. An empty answer from the corrector is an abstention; the caller turns
    that into ``not_sure``."""
    if p >= abstain:
        return "not_sure", False
    return ("uncertain" if p >= flag else "confident"), bool(p >= route and n_words >= min_words)


def standin_outputs(rows: pd.DataFrame, kind: str) -> list[str]:
    """Outputs that stand in for a corrector, to check the scoring: ``top1`` (no change), ``oracle`` (a perfect
    selector), ``reference`` (a perfect corrector), ``empty`` (abstains on everything)."""
    if kind == "top1":
        return rows["hyps"].str[0].tolist()
    if kind == "oracle":
        return oracle_outputs(rows)
    if kind == "reference":
        return rows["ref"].tolist()
    if kind == "empty":
        return [""] * len(rows)
    raise ValueError(f"unknown stand-in {kind!r}")


def score_layer(rows: pd.DataFrame, outputs: Sequence[str], p: np.ndarray, *, route: float = 0.5, min_words: int = 4,
                normalizer: str = "zheng", scores: Mapping | None = None, coverage: float = 0.8, n_boot: int = 1000,
                thresholds: Mapping[str, float] | None = None) -> dict:
    """Score one run on ``rows`` (which carry ``hyps``, ``ref``, ``speaker_id``) with gate scores ``p`` (higher is
    more suspect). Returns ``{setting: numbers, "paired": intervals, "at_threshold": ..., "_n": ..., "_config": ...}``.
    ``scores`` is the meaning measure (``{"semscore": SemScore().score}``); without it only WER, the exact-match
    rate and the empty rate are scored. ``n_boot`` of 0 skips the intervals (checkpoint selection reads point estimates)."""
    d = delivered(rows, outputs, p, route, min_words)
    conf = -d["p"].to_numpy()
    frames, res = {}, {}
    for s in SETTINGS:
        f = per_utterance(d, d[f"out_{s}"].tolist(), normalizer, scores=scores)
        frames[s] = f
        res[s] = aggregate(f)
        res[s]["corrected_share"] = float(f["changed"].mean())
        res[s].update(_at(f, conf, coverage, np.arange(len(f))))
    # two reference lines for the recogniser alone: every top transcript delivered, and the same share held back by
    # the recogniser's own score instead of the gate's (needs the candidate scores)
    c = f"{coverage:.0%}"
    everything_delivered = lambda ix: {k.replace("@100%", f"@{c}"): v for k, v in _at(frames["top1"], conf, 1.0, ix).items()}   # keyed like the 80% lines, for the paired differences
    conf_raw = d["scores"].str[0].to_numpy(float) if "scores" in d else None
    res["recogniser_alone"] = {k.split("@")[0]: v for k, v in everything_delivered(np.arange(len(d))).items()}
    if conf_raw is not None:
        res["recogniser_score"] = _at(frames["top1"], conf_raw, coverage, np.arange(len(d)))

    def paired(ix):
        base = {s: _at(frames[s], conf, coverage, ix) for s in SETTINGS}
        out = {}
        for k in base["top1"]:
            for s in SETTINGS[1:]:
                out[f"{k}:{s}_minus_top1"] = base[s][k] - base["top1"][k]
            out[f"{k}:routed_minus_everything"] = base["routed"][k] - base["everything"][k]
        alone = everything_delivered(ix)
        raw = _at(frames["top1"], conf_raw, coverage, ix) if conf_raw is not None else {}
        for k in base["top1"]:
            out[f"{k}:routed_minus_recogniser_alone"] = base["routed"][k] - alone[k]
            if raw:
                out[f"{k}:routed_minus_recogniser_score"] = base["routed"][k] - raw[k]
                out[f"{k}:top1_minus_recogniser_score"] = base["top1"][k] - raw[k]
        for s in SETTINGS[1:]:
            out[f"empty:{s}_minus_top1"] = frames[s]["empty"].to_numpy()[ix].mean() - frames["top1"]["empty"].to_numpy()[ix].mean()
        out["empty:routed_minus_everything"] = frames["routed"]["empty"].to_numpy()[ix].mean() - frames["everything"]["empty"].to_numpy()[ix].mean()
        return out

    res["paired"] = speaker_bootstrap(d["speaker_id"], paired, n=n_boot) if n_boot > 0 else {}
    if thresholds is not None:
        res["at_threshold"] = _at_threshold(d, frames, thresholds)
    res["_n"] = {"utterances": int(len(d)), "speakers": int(d["speaker_id"].nunique())}
    res["_config"] = {"route": route, "min_words": min_words, "normalizer": normalizer, "coverage": coverage,
                      "semscore": scores is not None, "bootstrap_resamples": n_boot}
    return res


def _at(f: pd.DataFrame, conf: np.ndarray, coverage: float, ix: np.ndarray) -> dict[str, float]:
    """WER, the share not exactly right and the mean scores of the ``coverage`` most trusted utterances among
    ``ix``, empty outputs held back first."""
    empty = f["empty"].to_numpy(bool)[ix]
    c = f"{coverage:.0%}"
    out = {f"wer@{c}": wer_at(conf[ix], f["err_output"].to_numpy()[ix], f["n_ref"].to_numpy()[ix], coverage, empty),
           f"not_exact@{c}": mean_at(conf[ix], ~f["output_correct"].to_numpy(bool)[ix], coverage, empty)}
    for sc in SCORES:
        if f"{sc}_output" in f:
            out[f"{sc}@{c}"] = mean_at(conf[ix], f[f"{sc}_output"].to_numpy(float)[ix], coverage, empty)
    return out


def _at_threshold(d: pd.DataFrame, frames: dict[str, pd.DataFrame], t: Mapping[str, float]) -> dict[str, float]:
    """The gate's three decisions applied as the service would: abstain where the score reaches ``abstain``, the
    corrector's output where it reaches ``route`` and the top transcript is long enough, else the top transcript.
    An empty corrector output is an abstention too. Numbers are over what is delivered."""
    p = d["p"].to_numpy()
    f = frames["routed"]
    abstain = (p >= t["abstain"]) | f["empty"].to_numpy(bool)
    keep = ~abstain
    n_words = d["hyps"].str[0].map(lambda s: len(normalize(s).split())).to_numpy()
    corrected = keep & (p >= t["route"]) & (n_words >= t["min_words"])
    out = {"coverage_reached": float(keep.mean()), "corrected_share": float(corrected.mean()),
           "wer_delivered": float(f["err_output"].to_numpy()[keep].sum() / max(f["n_ref"].to_numpy()[keep].sum(), 1))}
    out["not_exact_delivered"] = float(1 - f["output_correct"].to_numpy(bool)[keep].mean())
    for sc in SCORES:
        if f"{sc}_output" in f:
            out[f"{sc}_delivered"] = float(f[f"{sc}_output"].to_numpy(float)[keep].mean())
    return out


# The rules the layer is judged by, as paired differences of gate plus corrector ("routed") against a comparator:
# (key in results["paired"], kind, label). SemScore is better when higher: a headline holds when the whole interval
# is above 0, and its guard fails only when the whole interval is below 0. The empty rate is better when lower: its
# guard fails only when the whole interval is above 0.
EXIT_ROWS = (
    ("semscore@80%:routed_minus_top1", "headline", "SemScore at 80%: gate+corrector minus gated top-1"),
    ("semscore@80%:routed_minus_everything", "guard_higher", "SemScore at 80%: gate+corrector minus corrector on everything"),
    ("empty:routed_minus_top1", "guard", "empty rate: gate+corrector minus top-1"),
    ("not_exact@80%:routed_minus_top1", "reported", "not exactly right at 80%: gate+corrector minus gated top-1"),
    ("wer@80%:routed_minus_top1", "reported", "WER at 80%: gate+corrector minus gated top-1"),
)


def verdict(interval: Mapping[str, float], kind: str) -> str:
    if kind == "headline":           # higher is better
        return "holds" if interval["lo"] > 0 else "does not hold"
    if kind == "guard_higher":       # higher is better
        return "fails" if interval["hi"] < 0 else "passes"
    if kind == "guard":              # lower is better
        return "fails" if interval["lo"] > 0 else "passes"
    return "reported"


def exit_check(results: dict) -> pd.DataFrame:
    """Each rule's paired difference, its interval and its verdict, for one scored run."""
    paired = results["paired"]
    rows = [{"comparison": label, "kind": kind, **{k2: paired[k][k2] for k2 in ("estimate", "lo", "hi")}, "verdict": verdict(paired[k], kind)}
            for k, kind, label in EXIT_ROWS if k in paired]
    return pd.DataFrame(rows).set_index("comparison")


TABLE_COLUMNS = {"wer_top1": "top-1 WER", "wer_oracle": "oracle WER", "wer_output": "WER", "noerr_wer_output": "no-err degr.", "corrected_share": "changed",
                 "semscore_output": "SemScore", "semscore_closer": "closer", "semscore_further": "further", "exact_output": "exact", "empty_output": "empty",
                 "wer@80%": "WER@80", "not_exact@80%": "not exact@80", "semscore@80%": "SemScore@80"}


def table(results: dict) -> pd.DataFrame:
    """The table for one scored run: one row per setting, with the paired difference against the gated top-1."""
    t = pd.DataFrame({s: {name: results[s][k] for k, name in TABLE_COLUMNS.items() if k in results[s]} for s in SETTINGS}).T
    if results.get("paired"):
        for s in SETTINGS[1:]:
            p = results["paired"].get(f"semscore@80%:{s}_minus_top1")
            if p:
                t.loc[s, "SemScore@80 vs top-1"] = f"{p['estimate']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}]"
    return t.fillna("")
