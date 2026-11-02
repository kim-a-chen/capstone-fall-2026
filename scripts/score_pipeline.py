"""Score the whole layer, gate plus corrector, on what it delivers (docs/corrector.md; capstone.pipeline).

    uv run python scripts/score_pipeline.py data/corrector/outputs/<run>_<ckpt>_rerank_all_eval.jsonl --name judge_editor_3b
    uv run python scripts/score_pipeline.py <file> --name x --rows select            # while tuning: reads no test set
    uv run python scripts/score_pipeline.py --standin oracle --rows select           # check the scoring without a corrector

A run is one ``{"id", "output"}`` line per evaluation row (every dev and test row, 3,492; scripts/run_corrector.py
``--rows eval``). It is scored under each protocol (``--protocol both`` by default: the published test set and the
speaker-disjoint one, each with that protocol's gate from models/), under Zheng's normalization with ours beside it,
in four settings: the gated top transcript, the corrector on everything, the corrector with the length rule, and
gate plus corrector (the gate routes). Below each table the exit check prints the paired differences the layer is
judged by, with intervals and verdicts. Test results go to results/corrector/<name>_<protocol>.json (aggregates
only); ``--rows select`` scores the 479 selection rows and writes nothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from capstone.corrector import RESULTS_DIR, row_set, sap_rows
from capstone.data import SPLIT_PROTOCOLS
from capstone.evaluate import read_outputs
from capstone.meaning import MeaningErrors
from capstone.pipeline import exit_check, load_gate, score_layer, standin_outputs, table

TEST_ROWS = {"published": "test_published", "speaker-disjoint": "test_speaker_disjoint"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outputs", nargs="?", type=Path, help="the run's id/output rows (JSON lines)")
    ap.add_argument("--name", help="name for the result files (default: the outputs file's stem)")
    ap.add_argument("--standin", choices=("top1", "oracle", "reference", "empty"), help="score a stand-in in place of a run")
    ap.add_argument("--protocol", choices=(*SPLIT_PROTOCOLS, "both"), default="both")
    ap.add_argument("--rows", choices=("test", "select"), default="test", help="the test sets (results) or the selection rows (tuning)")
    ap.add_argument("--normalizers", default="zheng,ours", help="comma-separated; the first is printed, Zheng's is the reported standard")
    ap.add_argument("--route", type=float, help="route to the corrector where the gate's score reaches this (default: the gate's own)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--no-meaning-errors", action="store_true", help="WER and the empty rate only (no spaCy)")
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    a = ap.parse_args()
    if (a.outputs is None) == (a.standin is None):
        ap.error("give an outputs file or --standin")
    name = a.name or (f"standin_{a.standin}" if a.standin else a.outputs.stem)

    rows = sap_rows()
    flags = None if a.no_meaning_errors else {"meaning": MeaningErrors().flags}
    norms = [n.strip() for n in a.normalizers.split(",") if n.strip()]
    protocols = list(SPLIT_PROTOCOLS) if a.protocol == "both" else [a.protocol]
    pd.set_option("display.width", 250)
    for protocol in protocols:
        d = row_set(rows, TEST_ROWS[protocol] if a.rows == "test" else "select")
        outputs = standin_outputs(d, a.standin) if a.standin else read_outputs(a.outputs, d)
        gate = load_gate(protocol)
        p = gate.score(d)
        t = {k: gate.meta[k] for k in ("abstain", "route", "min_words")}
        route = a.route if a.route is not None else t["route"]
        results = {norm: score_layer(d, outputs, p, route=route, min_words=t["min_words"], normalizer=norm, flags=flags,
                                     n_boot=a.bootstrap, thresholds=t) for norm in norms}
        std = results[norms[0]]
        print(f"\n{name} | {protocol} | {a.rows} rows: {std['_n']['utterances']} utterances, {std['_n']['speakers']} speakers | "
              f"{norms[0]} normalization | gate {gate.meta.get('label')} (route {route}, min words {t['min_words']})")
        print(table(std).to_string(float_format=lambda v: f"{v:.3f}"))
        print("exit check (paired speaker-bootstrap differences; a headline holds with its interval below 0, a guard fails with its interval above 0):")
        print(exit_check(std).to_string(float_format=lambda v: f"{v:+.3f}"))
        th = std["at_threshold"]
        print("at the gate's own thresholds: " + ", ".join(f"{k} {v:.3f}" for k, v in th.items()))
        for norm in norms[1:]:
            q = results[norm]["paired"].get("meaning_error@80%:routed_minus_top1")
            if q:
                print(f"{norm} normalization: meaning errors at 80%, gate+corrector minus gated top-1 {q['estimate']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}]")
        if a.rows == "test":
            a.out_dir.mkdir(parents=True, exist_ok=True)
            out = a.out_dir / f"{name}_{protocol.replace('-', '_')}.json"
            out.write_text(json.dumps({"_config": {"name": name, "protocol": protocol, "outputs": str(a.outputs) if a.outputs else a.standin,
                                                   "gate": {"label": gate.meta.get("label"), "thresholds": t, "route_used": route}},
                                       **{norm: results[norm] for norm in norms}}, indent=2, default=float))
            print(f"saved {out}")


if __name__ == "__main__":
    main()
