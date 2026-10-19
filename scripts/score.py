"""Score SAP-Hypo5 test rows: the recogniser's own output, the oracle, and any model outputs supplied, 
under the same metrics.

Scored under both normalizers: the recogniser's own top-1 (what users get with no model), the oracle
(the ceiling for anything that only selects from the list), and any outputs supplied as ``--outputs``
(``id, output`` rows, one file per model). ``--protocol`` picks the split protocol: the dataset's
``published`` splits (default; comparable with the paper) or ``speaker-disjoint`` (no speaker in
both dev and test; see ``capstone.data.assign_split``). Supplied outputs must cover the test rows
of the chosen protocol.

Also reported: speaker-bootstrap intervals for WER and for each supplied output's paired
difference against top-1; top-1 and each supplied output by utterance-length band and by prompt
kind; per-speaker WER quantiles; and the WER of the top-1 when the least confident utterances by
the recogniser's own score are held back (80% and 50% coverage), the reference point for any
confidence model. With the meaning-error measure (default on; ``--no-meaning-errors`` to skip),
every table also carries the rates of meaning errors, fluent meaning errors and silent meaning
errors, and how many the output fixed or introduced (docs/meaning_errors.md).

    uv run python scripts/score.py [--protocol published|speaker-disjoint] [--outputs path --name corrector] [--out path]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from capstone.data import REPO_ROOT, SPLIT_PROTOCOLS, assign_split, load_sap_all
from capstone.evaluate import NORMALIZERS, aggregate, by_group, flag_stat, oracle_outputs, per_utterance, rate_at, read_outputs, speaker_bootstrap, wer_at, wer_stat
from capstone.metrics import prompt_kind

LENGTH_BINS = [0, 4, 6, 9, 13, 18, 24, 1000]
LENGTH_LABELS = ["<=4", "5-6", "7-9", "10-13", "14-18", "19-24", "25+"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", choices=SPLIT_PROTOCOLS, default="published", help="split protocol (default published)")
    ap.add_argument("--split", default="test", help="split to score under the protocol (default test)")
    ap.add_argument("--outputs", type=Path, action="append", default=[], help="a model's id/output rows (JSON lines); repeatable")
    ap.add_argument("--name", action="append", default=[], help="name for each --outputs, in order")
    ap.add_argument("--bootstrap", type=int, default=1000, help="speaker resamples for intervals")
    ap.add_argument("--no-meaning-errors", action="store_true", help="skip the meaning-error flags (no spaCy needed)")
    ap.add_argument("--out", type=Path, help="default results/evaluation/reference_numbers.json, or reference_numbers_speaker_disjoint.json")
    a = ap.parse_args()
    if len(a.name) != len(a.outputs):
        ap.error("give one --name per --outputs")
    a.out = a.out or REPO_ROOT / "results" / "evaluation" / ("reference_numbers.json" if a.protocol == "published" else "reference_numbers_speaker_disjoint.json")

    rows = load_sap_all()
    rows["prompt_kind"] = prompt_kind(rows)  # needs every row, so computed before selecting a split
    rows["split"] = assign_split(rows, a.protocol)
    te = rows[rows["split"] == a.split].reset_index(drop=True)
    te["n_ref"] = te["ref"].map(lambda r: len(NORMALIZERS["ours"](r).split()))
    te["length_band"] = pd.cut(te["n_ref"], LENGTH_BINS, labels=LENGTH_LABELS)

    flags = None
    if not a.no_meaning_errors:
        from capstone.meaning import MeaningErrors
        flags = {"meaning": MeaningErrors().flags}
    outputs: dict[str, list[str] | None] = {"top1": None, "oracle": oracle_outputs(te)}
    for name, path in zip(a.name, a.outputs):
        outputs[name] = read_outputs(path, te)

    results: dict = {"_config": {"protocol": a.protocol, "split": a.split, "utterances": int(len(te)), "speakers": int(te.speaker_id.nunique()),
                                 "outputs": list(outputs), "bootstrap_resamples": a.bootstrap, "meaning_errors": flags is not None}}

    # 1. every output under both normalizers
    frames = {}
    for norm in NORMALIZERS:
        for name, out in outputs.items():
            f = per_utterance(te, out, norm, flags)
            frames[(name, norm)] = f
            results[f"{name}/{norm}"] = {"normalizer": norm, **aggregate(f)}

    # 2. speaker-bootstrap intervals (ours): WER of each output and its paired difference against top-1
    for name in outputs:
        results[f"intervals/{name}"] = speaker_bootstrap(te.speaker_id, wer_stat(frames[(name, "ours")]), n=a.bootstrap)
        if flags is not None:
            results[f"intervals/{name}"].update(speaker_bootstrap(te.speaker_id, flag_stat(frames[(name, "ours")], "meaning_error"), n=a.bootstrap))

    # 3. slices (ours) for top-1 and any supplied output: by length band and prompt kind
    for name in ["top1", *a.name]:
        f = frames[(name, "ours")]
        results[f"by_length/{name}"] = by_group(f, te["length_band"]).to_dict("index")
        results[f"by_prompt_kind/{name}"] = by_group(f, te["prompt_kind"]).to_dict("index")

    # 4. per-speaker WER quantiles (ours) and the top-1 with the least confident utterances held back
    f = frames[("top1", "ours")]
    spk = f.groupby(te.speaker_id).apply(lambda d: d.err_top1.sum() / max(d.n_ref.sum(), 1), include_groups=False)
    results["per_speaker_wer_top1"] = {str(q): float(spk.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    score = te["scores"].map(lambda s: s[0]).to_numpy()
    results["top1_by_raw_score"] = {f"wer@{c:.0%}": wer_at(score, f.err_top1.to_numpy(), f.n_ref.to_numpy(), c) for c in (0.8, 0.5)}
    if flags is not None:
        for fl in ("meaning_error", "meaning_error_fluent", "silent_meaning_error"):
            results["top1_by_raw_score"].update({f"{fl}@{c:.0%}": rate_at(score, f[f"{fl}_top1"].to_numpy(), c) for c in (0.8, 0.5)})

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    pd.set_option("display.width", 220)
    core = pd.DataFrame({k: v for k, v in results.items() if "/" in k and k.split("/")[0] in outputs}).T
    cols = ["n", "wer_top1", "wer_output", "wer_oracle", "oracle_gap_captured", "exact_output", "noerr_wer_output", "err_wer_output", "changed", "fixed", "broken"]
    print(core[cols].astype(float).round(4).to_string())
    if flags is not None:
        mcols = [c for c in core.columns if c.startswith(("meaning_error", "silent_meaning_error"))]
        print(); print(core[mcols].astype(float).round(4).to_string())
    print()
    print(pd.DataFrame({k: {m: f"{v['estimate']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]" for m, v in results[f'intervals/{k}'].items()} for k in outputs}).T.to_string())
    print()
    print("top-1 with the least confident held back (raw score):"); print({k: round(v, 4) for k, v in results["top1_by_raw_score"].items()})
    print("saved", a.out)


if __name__ == "__main__":
    main()
