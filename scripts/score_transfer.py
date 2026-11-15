"""The transfer test: the saved gate, and optionally the corrector, applied unchanged to TORGO (docs/design.md, C3).

    uv run python scripts/score_transfer.py --rows unmodified=<rows.jsonl> --rows fine_tuned=<rows.jsonl>
    uv run python scripts/score_transfer.py --rows ... --outputs unmodified=<outputs.jsonl> --outputs fine_tuned=<outputs.jsonl>

TORGO is decoded twice under one recipe: by Whisper large-v2 as released (``unmodified``) and by the public large-v2
fine-tuned on SAP speech that produced SAP-Hypo5 (``fine_tuned``). Each ``--rows`` file holds one JSON line per
utterance with ``fname``, ``speaker_id``, ``severity``, ``ref``, ``hyps`` and ``scores``. Nothing is trained or tuned
here: the gate is the one in models/, with the thresholds it was given on SAP-Hypo5.

Reported for each recogniser, for the in-scope speakers (mild and moderate) and for each severity group on its own:
top-1 and oracle WER, the meaning-error rate, how well the gate and the recogniser's own score rank bad transcripts
(AUROC), and what is delivered at 80% coverage. Then the same utterances compared across the two recognisers, as
paired differences. Intervals resample whole speakers; with four in-scope speakers they are wide and say which way a
result points, not more. ``--outputs`` adds the corrector (``{"id", "output"}`` lines from scripts/run_corrector.py
``--rows-file``), scored by capstone.pipeline as on SAP-Hypo5.

Writes results/transfer/torgo.json: aggregates and per-speaker numbers only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from capstone.data import REPO_ROOT
from capstone.evaluate import aggregate, per_utterance, rate_at, read_outputs, speaker_bootstrap, wer_at
from capstone.features import featurize
from capstone.meaning import MeaningErrors
from capstone.pipeline import FINAL_GATE, exit_check, load_gate, score_layer, table

IN_SCOPE = ("mild", "moderate")
GROUPS = {"in_scope": IN_SCOPE, "mild": ("mild",), "moderate": ("moderate",), "severe": ("severe",)}
LABELS = ("wrong", "meaning_error")
KEEP = ("n", "wer_top1", "wer_oracle", "exact_top1", "meaning_error_top1", "meaning_error_fluent_top1", "silent_meaning_error_top1")


def load_rows(path: Path, min_words: int) -> pd.DataFrame:
    d = pd.read_json(path, lines=True)
    d = d[d["ref"].str.split().str.len() >= min_words].sort_values("fname").reset_index(drop=True)
    d["id"] = d["fname"]
    return d[["id", "speaker_id", "severity", "ref", "hyps", "scores"]]


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def frame(rows: pd.DataFrame, gates: dict, flags: dict, normalizer: str) -> pd.DataFrame:
    """Per-utterance scoring of the top transcript, with each ranking score beside it (higher = more suspect)."""
    f = per_utterance(rows, None, normalizer, flags)
    f["wrong"] = ~f["top1_correct"]
    f["meaning_error"] = f["meaning_error_top1"]
    for name, g in gates.items():
        f[f"s_{name}"] = g.score(rows)
    f["s_raw_score"] = -rows["scores"].str[0].to_numpy()
    return f


def summarise(f: pd.DataFrame, speakers: pd.Series, n_boot: int) -> dict:
    scores = [c[2:] for c in f.columns if c.startswith("s_")]
    n_ref = f["n_ref"].to_numpy()

    def stat(ix):
        out = {"wer_top1": f["err_top1"].to_numpy()[ix].sum() / max(n_ref[ix].sum(), 1),
               "meaning_error_top1": f["meaning_error"].to_numpy()[ix].mean()}
        for s in scores:
            r = f[f"s_{s}"].to_numpy()[ix]
            for lab in LABELS:
                out[f"auroc_{lab}:{s}"] = auroc(f[lab].to_numpy()[ix], r)
            out[f"meaning_error@80%:{s}"] = rate_at(-r, f["meaning_error"].to_numpy()[ix], 0.8)
            out[f"wer@80%:{s}"] = wer_at(-r, f["err_top1"].to_numpy()[ix], n_ref[ix], 0.8)
        return out

    agg = aggregate(f)
    return {**{k: agg[k] for k in KEEP if k in agg}, "speakers": int(speakers.nunique()),
            "intervals": speaker_bootstrap(speakers.to_numpy(), stat, n=n_boot)}


def list_shape(rows: pd.DataFrame) -> dict:
    """The recipe checks: how many distinct candidates the lists hold, and the scale of the top score."""
    n = featurize(rows, ["n_unique"])["n_unique"]
    return {"share_by_candidates": {str(k): float((n == k).mean()) for k in range(1, 6)},
            "mean_top1_score": float(rows["scores"].str[0].mean())}


def paired(fa: pd.DataFrame, fb: pd.DataFrame, speakers: pd.Series, gate: str, n_boot: int) -> dict:
    """``fb`` minus ``fa`` on the same utterances: only the recogniser differs."""
    def one(f, ix):
        r = f[f"s_{gate}"].to_numpy()[ix]
        return {"wer_top1": f["err_top1"].to_numpy()[ix].sum() / max(f["n_ref"].to_numpy()[ix].sum(), 1),
                "meaning_error_top1": f["meaning_error"].to_numpy()[ix].mean(),
                "auroc_wrong": auroc(f["wrong"].to_numpy()[ix], r), "auroc_meaning_error": auroc(f["meaning_error"].to_numpy()[ix], r),
                "meaning_error@80%": rate_at(-r, f["meaning_error"].to_numpy()[ix], 0.8)}

    def stat(ix):
        a, b = one(fa, ix), one(fb, ix)
        return {k: b[k] - a[k] for k in a}

    return speaker_bootstrap(speakers.to_numpy(), stat, n=n_boot)


def named(values: list[str]) -> dict[str, Path]:
    return {k: Path(v) for k, v in (x.split("=", 1) for x in values)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", action="append", required=True, help="<recogniser name>=<rows.jsonl>; repeatable")
    ap.add_argument("--outputs", action="append", default=[], help="<recogniser name>=<corrector outputs.jsonl>; repeatable")
    ap.add_argument("--min-words", type=int, default=3, help="shortest reference kept (default 3, as in the published TORGO study)")
    ap.add_argument("--normalizer", default="zheng")
    ap.add_argument("--gate-protocol", default="published", help="which protocol's saved gate (the two score alike)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "transfer" / "torgo.json")
    a = ap.parse_args()

    rows = {k: load_rows(p, a.min_words) for k, p in named(a.rows).items()}
    outputs = named(a.outputs)
    gates = {"gate": load_gate(a.gate_protocol), "gate_score_free": load_gate(a.gate_protocol, f"{FINAL_GATE}_scorefree")}
    flags = {"meaning": MeaningErrors().flags}
    pd.set_option("display.width", 250)
    res: dict = {"_config": {"min_words": a.min_words, "normalizer": a.normalizer, "gate": FINAL_GATE, "gate_protocol": a.gate_protocol,
                             "bootstrap_resamples": a.bootstrap, "in_scope": list(IN_SCOPE)}}
    frames = {}
    for name, d in rows.items():
        f = frames[name] = frame(d, gates, flags, a.normalizer)
        r = res[name] = {"list_shape": list_shape(d)}
        groups = {g: m for g, sev in GROUPS.items() if (m := d["severity"].isin(sev).to_numpy()).any()}
        for g, m in groups.items():
            r[g] = summarise(f[m], d["speaker_id"][m], a.bootstrap)
        r["by_speaker"] = {s: {k: v for k, v in aggregate(f[(d["speaker_id"] == s).to_numpy()]).items() if k in KEEP}
                           for s in sorted(d["speaker_id"].unique())}
        print(f"\n{name}: {len(d)} utterances, {d['speaker_id'].nunique()} speakers | {a.normalizer} normalization")
        t = pd.DataFrame({g: {"n": r[g]["n"], "speakers": r[g]["speakers"], "top-1 WER": r[g]["wer_top1"], "oracle WER": r[g]["wer_oracle"],
                              "meaning errors": r[g]["meaning_error_top1"],
                              **{f"AUROC wrong, {s}": r[g]["intervals"][f"auroc_wrong:{s}"]["estimate"] for s in ("gate", "gate_score_free", "raw_score")},
                              **{f"meaning errors at 80%, {s}": r[g]["intervals"][f"meaning_error@80%:{s}"]["estimate"] for s in ("gate", "raw_score")}}
                          for g in groups}).T
        print(t.to_string(float_format=lambda v: f"{v:.3f}"))
        if "in_scope" in groups:
            i = r["in_scope"]["intervals"]["auroc_wrong:gate"]
            print(f"in scope, gate AUROC for a wrong top transcript: {i['estimate']:.3f} [{i['lo']:.3f}, {i['hi']:.3f}]")
        if name in outputs and "in_scope" in groups:
            m = d["severity"].isin(IN_SCOPE).to_numpy()
            sub = d[m].reset_index(drop=True)
            g = gates["gate"]
            th = {k: g.meta[k] for k in ("abstain", "route", "min_words")}
            layer = r["corrector_in_scope"] = score_layer(sub, read_outputs(outputs[name], sub), g.score(sub), route=th["route"], min_words=th["min_words"],
                                                         normalizer=a.normalizer, flags=flags, n_boot=a.bootstrap, thresholds=th)
            print("corrector, in-scope speakers:")
            print(table(layer).to_string(float_format=lambda v: f"{v:.3f}"))
            print(exit_check(layer).to_string(float_format=lambda v: f"{v:+.3f}"))

    names = list(rows)
    if len(names) == 2:
        x, y = names
        ids = sorted(set(rows[x]["id"]) & set(rows[y]["id"]))
        dx, dy = (rows[n].set_index("id").loc[ids].reset_index() for n in names)
        fx, fy = (frames[n].set_axis(rows[n]["id"]).loc[ids] for n in names)
        res[f"{y}_minus_{x}"] = {"n_shared": len(ids)}
        print(f"\n{y} minus {x}, same {len(ids)} utterances:")
        for g, sev in GROUPS.items():
            m = dx["severity"].isin(sev).to_numpy()
            if not m.any():
                continue
            p = res[f"{y}_minus_{x}"][g] = paired(fx[m], fy[m], dx["speaker_id"][m], "gate", a.bootstrap)
            print(f"  {g}: " + "; ".join(f"{k} {v['estimate']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in p.items()))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, default=float))
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
