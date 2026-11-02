"""Choose a corrector checkpoint on the selection rows, never on a test set (docs/corrector.md).

    uv run python scripts/select_checkpoint.py data/corrector/judge_editor_3b --mode rerank_all

Every checkpoint of the run produces an output for the 479 selection rows (dev under both protocols, so in neither
test set) in ``--mode``, the outputs are written under data/corrector/outputs/, and each is scored behind the gate
(capstone.pipeline.score_layer, the final gate from models/): the rule is the lowest meaning-error rate at 80%
coverage of gate plus corrector (``--criterion routed``, the default), with the routed WER at 80% as the tie-break.
The gate-free criteria score the corrector applied to everything: ``meaning_error`` (WER as tie-break) or ``wer``.
Under any of them, when the best checkpoint is within ``--tolerance`` of the last one, the last one is kept:
differences inside the noise are not selected on. Writes <run>/selection.json and a copy to
results/corrector/<run>_selection.json, the record that is committed. Prints aggregates only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from capstone.corrector import MODES, OUTPUTS_DIR, RESULTS_DIR, checkpoints, generate_for_rows, row_set, sap_rows, write_outputs
from capstone.meaning import MeaningErrors
from capstone.pipeline import load_gate, score_layer

COLUMNS = ["meaning_error_at_80_routed", "wer_at_80_routed", "meaning_error_at_80_everything", "meaning_error_output", "meaning_error_fixed",
           "meaning_error_introduced", "wer_output", "empty_output", "changed"]
CRITERIA = {"routed": ["meaning_error_at_80_routed", "wer_at_80_routed"],
            "meaning_error": ["meaning_error_output", "wer_output"],
            "wer": ["wer_output", "meaning_error_output"]}


def choose(table: pd.DataFrame, tolerance: float = 0.005, criterion: str = "routed") -> str:
    """The rule, on a table indexed by checkpoint name in training order: lowest ``criterion`` (the other as
    tie-break); the last checkpoint when the best is within ``tolerance`` of it."""
    primary = CRITERIA[criterion][0]
    best = table.sort_values(CRITERIA[criterion]).index[0]
    last = table.index[-1]
    return last if table.loc[best, primary] >= table.loc[last, primary] - tolerance else best


def numbers(sel: pd.DataFrame, outputs: list[str], p, flags) -> dict[str, float]:
    r = score_layer(sel, outputs, p, normalizer="zheng", flags=flags, n_boot=0)
    e = r["everything"]
    return {"meaning_error_at_80_routed": r["routed"]["meaning_error@80%"], "wer_at_80_routed": r["routed"]["wer@80%"],
            "meaning_error_at_80_everything": e["meaning_error@80%"], "meaning_error_output": e["meaning_error_output"],
            "meaning_error_fixed": e["meaning_error_fixed"], "meaning_error_introduced": e["meaning_error_introduced"],
            "wer_output": e["wer_output"], "empty_output": e["empty_output"], "changed": e["changed"], "meaning_error_top1": e["meaning_error_top1"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--criterion", choices=sorted(CRITERIA), default="routed")
    ap.add_argument("--mode", choices=MODES, default="generate", help="how the model is used at inference")
    ap.add_argument("--tolerance", type=float, default=0.005)
    ap.add_argument("--gate-protocol", default="published", help="which protocol's gate file to read (the two score alike)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int)
    a = ap.parse_args()

    sel = row_set(sap_rows(), "select")
    gate = load_gate(a.gate_protocol)
    p = gate.score(sel)
    flags = {"meaning": MeaningErrors().flags}
    results = {}
    for ckpt in checkpoints(a.run_dir):
        outputs, logprobs = generate_for_rows(ckpt, sel, a.max_new_tokens, a.batch_size, mode=a.mode)
        write_outputs(OUTPUTS_DIR / f"{a.run_dir.name}_{ckpt.name}_{a.mode}_select.jsonl", sel["id"], outputs, logprobs, a.mode)
        results[ckpt.name] = numbers(sel, outputs, p, flags)
    if not results:
        raise SystemExit(f"no checkpoint-* or final folder under {a.run_dir}")
    table = pd.DataFrame(results).T[COLUMNS]
    chosen = choose(table, a.tolerance, a.criterion)
    primary, tiebreak = CRITERIA[a.criterion]
    selection = json.dumps({
        "run": a.run_dir.name, "rows": "select (479, dev under both protocols, in neither test set)", "normalizer": "zheng",
        "criterion": a.criterion, "mode": a.mode,
        "gate": f"{gate.meta.get('label')} / {a.gate_protocol}", "route": gate.meta.get("route", 0.5), "min_words": gate.meta.get("min_words", 4),
        "rule": f"lowest {primary}, {tiebreak} as tie-break, last checkpoint within tolerance", "tolerance": a.tolerance,
        "chosen": chosen, "table": results}, indent=2)
    (a.run_dir / "selection.json").write_text(selection)
    record = RESULTS_DIR / f"{a.run_dir.name}_selection.json"  # the committed copy; numbers only
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(selection)
    print(f"selection rows: {len(sel)}; mode {a.mode}; top-1 meaning-error rate {next(iter(results.values()))['meaning_error_top1']:.3f}")
    print(table.round(4).to_string())
    print(f"chosen: {chosen}  (written to {a.run_dir / 'selection.json'} and {record})")


if __name__ == "__main__":
    main()
