"""Train the gate on SAP-Hypo5 and report how well it decides what to hold back.

Fits a gate on the train split, chooses the abstain threshold on the protocol's dev rows (the
score above which the least trusted 20% are held back), and reports on test: how well the score
ranks bad transcripts (AUROC) against the recogniser's own score, the WER and the meaning-error
rates of what is delivered at 80% and 50% coverage against holding back by the raw score, the
coverage the transferred threshold actually reaches, calibration error, and speaker-resampled
intervals with the paired difference gate-minus-raw. ``--label`` picks what the gate learns to
predict: ``wrong`` (the top transcript differs from the reference) or ``meaning_error``
(docs/meaning_errors.md). ``--compare-to`` adds paired differences against an earlier gate's
scores file for the same protocol.

    uv run python scripts/train_gate.py --protocol published|speaker-disjoint
        [--model simple|boosted] [--features nbest|score-free|nbest+shape|score-free+shape] [--label wrong|meaning_error]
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
from sklearn.metrics import roc_auc_score

from capstone.data import REPO_ROOT, SPLIT_PROTOCOLS, assign_split, load_sap_all
from capstone.evaluate import per_utterance, rate_at, speaker_bootstrap, wer_at
from capstone.features import LIST_SHAPE_FEATURES, NBEST_FEATURES, featurize
from capstone.gate import SCORE_FREE_FEATURES, Gate, boosted_model, expected_calibration_error, simple_model, threshold_at_coverage

FEATURE_SETS = {"nbest": list(NBEST_FEATURES), "score-free": list(SCORE_FREE_FEATURES),
                "nbest+shape": list(NBEST_FEATURES) + list(LIST_SHAPE_FEATURES), "score-free+shape": list(SCORE_FREE_FEATURES) + list(LIST_SHAPE_FEATURES)}
COVERAGES = (0.8, 0.5)


MEANING_FLAGS = ("meaning_error", "silent_meaning_error")


def targets(rows: pd.DataFrame) -> pd.DataFrame:
    """Per-row targets from the top transcript against the reference, our normalization: ``wrong``
    (not exactly the reference) and the meaning-error flags."""
    from capstone.meaning import MeaningErrors

    f = per_utterance(rows, flags={"meaning": MeaningErrors().flags})
    out = pd.DataFrame({"wrong": ~f["top1_correct"]}, index=rows.index)
    for fl in MEANING_FLAGS:
        out[fl] = f[f"{fl}_top1"].astype(bool)
    out["err"], out["n_ref"] = f["err_top1"], f["n_ref"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", choices=SPLIT_PROTOCOLS, default="published")
    ap.add_argument("--model", choices=("simple", "boosted"), default="simple")
    ap.add_argument("--features", choices=tuple(FEATURE_SETS), default="nbest")
    ap.add_argument("--columns", help="explicit comma-separated feature columns, overriding --features (e.g. the reviewed set)")
    ap.add_argument("--label", choices=("wrong", "meaning_error"), default="wrong", help="what the gate learns to predict")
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

    model = simple_model if a.model == "simple" else (lambda: boosted_model(tr.speaker_id))
    gate = Gate.fit(tr, tr.y, model=model, columns=columns, label=a.label, protocol=a.protocol, features=a.columns or a.features)
    gate.meta.update(abstain=threshold_at_coverage(gate.score(dev), a.coverage), route=0.5, min_words=4, coverage_target=a.coverage)

    # test: the gate's score against the recogniser's own (negated: higher = more suspect), and
    # optionally against an earlier gate's scores for the same rows
    p, raw = gate.score(te), -te["scores"].map(lambda s: s[0]).to_numpy()
    y, err, n_ref = te.y.to_numpy(), te.err.to_numpy(), te.n_ref.to_numpy()
    flags = {fl: te[fl].to_numpy(bool) for fl in MEANING_FLAGS}
    rankers = {"gate": p, "raw": raw}
    if a.compare_to:
        prev = pd.read_json(a.out_dir / "scores" / f"scores_{a.compare_to}_{a.protocol}.jsonl", lines=True).set_index("id")
        rankers[a.compare_to] = prev.loc[te.id, "score"].to_numpy()

    def stat(idx):
        out = {}
        for name, r in rankers.items():
            out[f"auroc_wrong_{name}"] = roc_auc_score(te.wrong.to_numpy()[idx], r[idx])
            for fl, v in flags.items():
                out[f"auroc_{fl}_{name}"] = roc_auc_score(v[idx], r[idx])
            for c in COVERAGES:
                out[f"wer@{c:.0%}_{name}"] = wer_at(-r[idx], err[idx], n_ref[idx], c)
                for fl, v in flags.items():
                    out[f"{fl}@{c:.0%}_{name}"] = rate_at(-r[idx], v[idx], c)
        for other in [k for k in rankers if k != "gate"]:
            for c in COVERAGES:
                for m in ["wer", *flags]:
                    out[f"{m}@{c:.0%}_gate_minus_{other}"] = out[f"{m}@{c:.0%}_gate"] - out[f"{m}@{c:.0%}_{other}"]
        return out

    decisions = gate.decide(te)
    results = {
        "_config": {"protocol": a.protocol, "model": a.model, "features": columns, "label": a.label, "coverage_target": a.coverage,
                    "train": {"utterances": int(len(tr)), "speakers": int(tr.speaker_id.nunique())},
                    "dev": {"utterances": int(len(dev)), "speakers": int(dev.speaker_id.nunique())},
                    "test": {"utterances": int(len(te)), "speakers": int(te.speaker_id.nunique())},
                    "thresholds": {k: gate.meta[k] for k in ("abstain", "route", "min_words")}},
        "dev": {"auroc_gate": float(roc_auc_score(dev.y, gate.score(dev))), "auroc_raw": float(roc_auc_score(dev.y, -dev["scores"].map(lambda s: s[0])))},
        "test": speaker_bootstrap(te.speaker_id, stat, n=a.bootstrap),
        "test_threshold": {"coverage_reached": float((p < gate.meta["abstain"]).mean()),
                           "wer_delivered": wer_at(-p, err, n_ref, float((p < gate.meta["abstain"]).mean())),
                           "meaning_error_delivered": rate_at(-p, flags["meaning_error"], float((p < gate.meta["abstain"]).mean())),
                           "decisions": {str(k): int(v) for k, v in zip(*np.unique(decisions, return_counts=True))}},
        "test_calibration": {"ece_gate": expected_calibration_error(p, y), "label_rate": float(y.mean()), "mean_score": float(p.mean())},
    }

    (a.out_dir / "scores").mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"{tag}_{a.protocol}.json").write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    pd.DataFrame({"id": te.id, "score": np.round(p, 4), "decision": decisions}).to_json(a.out_dir / "scores" / f"scores_{tag}_{a.protocol}.jsonl", orient="records", lines=True)
    gate.save(a.model_dir / f"{tag}_{a.protocol}.joblib")

    t = results["test"]
    print(f"{tag} / {a.protocol}: label {a.label}; train {len(tr)} utt, dev {len(dev)}, test {len(te)} ({te.speaker_id.nunique()} speakers)")
    print(f"  dev AUROC ({a.label})  gate {results['dev']['auroc_gate']:.3f}  raw {results['dev']['auroc_raw']:.3f}")
    keys = [f"auroc_wrong_{n}" for n in rankers] + [f"auroc_meaning_error_{n}" for n in rankers] + [f"auroc_silent_meaning_error_{n}" for n in rankers]
    keys += [f"{m}@80%_{n}" for m in ("wer", "meaning_error", "silent_meaning_error") for n in rankers]
    keys += [k for k in t if "_gate_minus_" in k and "@80%" in k]
    for k in keys:
        v = t[k]; print(f"  test {k:40s} {v['estimate']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]")
    th = results["test_threshold"]
    print(f"  threshold {gate.meta['abstain']:.3f} reaches coverage {th['coverage_reached']:.3f}; delivered WER {th['wer_delivered']:.4f}, meaning errors {th['meaning_error_delivered']:.4f}; decisions {th['decisions']}; ECE {results['test_calibration']['ece_gate']:.3f}")
    print("  saved", a.out_dir / f"{tag}_{a.protocol}.json")


if __name__ == "__main__":
    main()
