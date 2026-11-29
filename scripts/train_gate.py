"""Train the gate on SAP-Hypo5 and report how well it decides what to hold back.

Fits a gate on the train split and sets its thresholds on the protocol's dev rows: ``abstain`` is the score above
which the least trusted 20% are held back, ``flag`` the score above which the next 20% are delivered as uncertain
(so three in five are delivered as confident). ``route``, the score from which an utterance goes to the corrector,
is fixed at 0 (``ROUTE``). It reports on test: how well the score ranks wrong transcripts
(AUROC) against the recogniser's own score; the mean SemScore, the WER and the share not exactly right of what is
delivered at 80% and 50% coverage against holding back by the raw score; the coverage the transferred threshold
actually reaches; and speaker-resampled intervals with the paired difference gate-minus-raw. ``--label`` picks
what the gate learns to predict: ``semscore`` (the SemScore of the top transcript against the reference, Zheng's
normalization, a regression; docs/scoring.md) or ``wrong`` (the top transcript differs from the reference, a
classifier). ``--compare-to`` adds paired differences against an earlier gate's scores file for the same protocol.

    uv run python scripts/train_gate.py --protocol published|speaker-disjoint
        [--model simple|boosted] [--features nbest|score-free|nbest+shape|score-free+shape] [--label semscore|wrong]
        [--compare-to simple_wrong] [--tag name]

Writes results/gate/<tag>_<protocol>.json, results/gate/scores/scores_<tag>_<protocol>.jsonl (id,
score, decision for every test row) and models/<tag>_<protocol>.joblib (not committed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from capstone.data import REPO_ROOT, SPLIT_PROTOCOLS, assign_split, load_sap_all
from capstone.evaluate import mean_at, per_utterance, speaker_bootstrap, wer_at
from capstone.features import LIST_SHAPE_FEATURES, NBEST_FEATURES, featurize
from capstone.gate import (SCORE_FREE_FEATURES, Gate, boosted_model, boosted_semscore_model, expected_calibration_error, semscore_model,
                           simple_model, threshold_at_coverage)
from capstone.semscore import SemScore

FEATURE_SETS = {"nbest": list(NBEST_FEATURES), "score-free": list(SCORE_FREE_FEATURES),
                "nbest+shape": list(NBEST_FEATURES) + list(LIST_SHAPE_FEATURES), "score-free+shape": list(SCORE_FREE_FEATURES) + list(LIST_SHAPE_FEATURES)}
COVERAGES = (0.8, 0.5)
FLAG_COVERAGE = 0.6     # three in five delivered as confident; the next fifth as uncertain; the last fifth held back
ROUTE = 0.0             # every delivered utterance of at least four words goes to the corrector: on the selection rows mean
                        # SemScore at 80% falls steadily as this threshold rises (report/corrector.md, the route threshold)


def targets(rows: pd.DataFrame) -> pd.DataFrame:
    """Per-row targets from the top transcript against the reference: ``wrong`` (not exactly the reference, our
    normalization, with its word errors) and ``semscore`` (Zheng's normalization, the one results are reported in)."""
    f = per_utterance(rows)
    z = per_utterance(rows, None, "zheng", scores={"semscore": SemScore().score})
    return pd.DataFrame({"wrong": ~f["top1_correct"], "semscore": z["semscore_top1"], "err": f["err_top1"], "n_ref": f["n_ref"]}, index=rows.index)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", choices=SPLIT_PROTOCOLS, default="published")
    ap.add_argument("--model", choices=("simple", "boosted"), default="simple")
    ap.add_argument("--features", choices=tuple(FEATURE_SETS), default="nbest")
    ap.add_argument("--columns", help="explicit comma-separated feature columns, overriding --features (e.g. the reviewed set)")
    ap.add_argument("--label", choices=("semscore", "wrong"), default="semscore", help="what the gate learns to predict")
    ap.add_argument("--compare-to", help="tag of an earlier gate whose scores file (same protocol) to compare against")
    ap.add_argument("--coverage", type=float, default=0.8, help="share of utterances to deliver when choosing the abstain threshold")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--tag", help="name for the output files (default <model>_<label>)")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "gate")
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models")
    a = ap.parse_args()
    tag = a.tag or f"{a.model}_{a.label}"
    columns = a.columns.split(",") if a.columns else FEATURE_SETS[a.features]

    rows = load_sap_all()
    rows["split"] = assign_split(rows, a.protocol)
    rows = pd.concat([rows, featurize(rows, columns), targets(rows)], axis=1)
    rows["y"] = rows[a.label]
    tr, dev, te = (rows[rows.split == s].reset_index(drop=True) for s in ("train", "dev", "test"))

    if a.label == "semscore":
        model = semscore_model if a.model == "simple" else boosted_semscore_model
    else:
        model = simple_model if a.model == "simple" else (lambda: boosted_model(tr.speaker_id))
    gate = Gate.fit(tr, tr.y, model=model, columns=columns, label=a.label, protocol=a.protocol, features=a.columns or a.features)
    p_dev = gate.score(dev)
    flag = threshold_at_coverage(p_dev, FLAG_COVERAGE)
    gate.meta.update(abstain=threshold_at_coverage(p_dev, a.coverage), flag=flag, route=ROUTE, min_words=4, coverage_target=a.coverage,
                     flag_coverage=FLAG_COVERAGE)

    # test: the gate's score against the recogniser's own (negated: higher = more suspect), and
    # optionally against an earlier gate's scores for the same rows
    p, raw = gate.score(te), -te["scores"].map(lambda s: s[0]).to_numpy()
    err, n_ref, sem, wrong = te.err.to_numpy(), te.n_ref.to_numpy(), te.semscore.to_numpy(float), te.wrong.to_numpy(bool)
    rankers = {"gate": p, "raw": raw}
    if a.compare_to:
        prev = pd.read_json(a.out_dir / "scores" / f"scores_{a.compare_to}_{a.protocol}.jsonl", lines=True).set_index("id")
        rankers[a.compare_to] = prev.loc[te.id, "score"].to_numpy()
    measures = ("semscore", "wer", "not_exact")

    def stat(idx):
        out = {}
        for name, r in rankers.items():
            out[f"auroc_wrong_{name}"] = roc_auc_score(wrong[idx], r[idx])
            out[f"spearman_semscore_{name}"] = float(spearmanr(r[idx], 1 - sem[idx]).statistic)
            for c in COVERAGES:
                out[f"semscore@{c:.0%}_{name}"] = mean_at(-r[idx], sem[idx], c)
                out[f"wer@{c:.0%}_{name}"] = wer_at(-r[idx], err[idx], n_ref[idx], c)
                out[f"not_exact@{c:.0%}_{name}"] = mean_at(-r[idx], wrong[idx], c)
        for other in [k for k in rankers if k != "gate"]:
            for c in COVERAGES:
                for m in measures:
                    out[f"{m}@{c:.0%}_gate_minus_{other}"] = out[f"{m}@{c:.0%}_gate"] - out[f"{m}@{c:.0%}_{other}"]
        return out

    decisions = gate.decide(te)
    reached = float((p < gate.meta["abstain"]).mean())
    states = np.where(p >= gate.meta["abstain"], "not_sure", np.where(p >= gate.meta["flag"], "uncertain", "confident"))
    results = {
        "_config": {"protocol": a.protocol, "model": a.model, "features": columns, "label": a.label, "coverage_target": a.coverage,
                    "train": {"utterances": int(len(tr)), "speakers": int(tr.speaker_id.nunique())},
                    "dev": {"utterances": int(len(dev)), "speakers": int(dev.speaker_id.nunique())},
                    "test": {"utterances": int(len(te)), "speakers": int(te.speaker_id.nunique())},
                    "thresholds": {k: gate.meta[k] for k in ("abstain", "flag", "route", "min_words")}},
        "dev": {"spearman_semscore_gate": float(spearmanr(p_dev, 1 - dev.semscore).statistic),
                "spearman_semscore_raw": float(spearmanr(-dev["scores"].map(lambda s: s[0]), 1 - dev.semscore).statistic),
                "auroc_wrong_gate": float(roc_auc_score(dev.wrong, p_dev)), "auroc_wrong_raw": float(roc_auc_score(dev.wrong, -dev["scores"].map(lambda s: s[0])))},
        "test": speaker_bootstrap(te.speaker_id, stat, n=a.bootstrap),
        "test_threshold": {"coverage_reached": reached, "wer_delivered": wer_at(-p, err, n_ref, reached),
                           "semscore_delivered": mean_at(-p, sem, reached), "not_exact_delivered": mean_at(-p, wrong, reached),
                           "decisions": {str(k): int(v) for k, v in zip(*np.unique(decisions, return_counts=True))},
                           "states": {s: {"share": float((states == s).mean()), "semscore_top1": float(sem[states == s].mean()),
                                          "not_exact_top1": float(wrong[states == s].mean())} for s in ("confident", "uncertain", "not_sure")}},
        "test_fit": ({"mean_absolute_error": float(np.abs((1 - p) - sem).mean()), "mean_semscore": float(sem.mean()), "mean_predicted": float((1 - p).mean())}
                     if a.label == "semscore" else {"ece_gate": expected_calibration_error(p, wrong), "label_rate": float(wrong.mean()), "mean_score": float(p.mean())}),
    }

    (a.out_dir / "scores").mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"{tag}_{a.protocol}.json").write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    pd.DataFrame({"id": te.id, "score": np.round(p, 4), "decision": decisions}).to_json(a.out_dir / "scores" / f"scores_{tag}_{a.protocol}.jsonl", orient="records", lines=True)
    gate.save(a.model_dir / f"{tag}_{a.protocol}.joblib")

    t = results["test"]
    print(f"{tag} / {a.protocol}: label {a.label}; train {len(tr)} utt, dev {len(dev)}, test {len(te)} ({te.speaker_id.nunique()} speakers)")
    keys = [f"{m}_{n}" for m in ("auroc_wrong", "spearman_semscore") for n in rankers]
    keys += [f"{m}@80%_{n}" for m in measures for n in rankers]
    keys += [k for k in t if "_gate_minus_" in k and "@80%" in k]
    for k in keys:
        v = t[k]; print(f"  test {k:40s} {v['estimate']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]")
    th = results["test_threshold"]
    print(f"  thresholds abstain {gate.meta['abstain']:.3f}, flag {gate.meta['flag']:.3f}; coverage reached {th['coverage_reached']:.3f}; "
          f"delivered SemScore {th['semscore_delivered']:.4f}, WER {th['wer_delivered']:.4f}; decisions {th['decisions']}")
    print("  states:", {s: {k: round(x, 3) for k, x in v.items()} for s, v in th["states"].items()})
    print("  fit:", {k: round(v, 4) for k, v in results["test_fit"].items()})
    print("  saved", a.out_dir / f"{tag}_{a.protocol}.json")


if __name__ == "__main__":
    main()
