"""Run a corrector on a row set and write its outputs (docs/corrector.md).

    uv run python scripts/run_corrector.py data/corrector/judge_editor_3b/checkpoint-1800 --mode rerank_all --rows eval
    uv run python scripts/run_corrector.py Qwen/Qwen2.5-3B-Instruct --prompt judge-editor --chat-template --rows eval   # zero-shot

Writes data/corrector/outputs/<run>_<checkpoint>_<mode>_<rows>.jsonl, one ``{"id", "output", "token_logprobs", "mode"}``
line per row, ids being SAP filenames (the corrector contract, docs/interfaces.md). ``--rows eval`` covers every dev
and test row (3,492), which scripts/score_pipeline.py scores under both protocols; ``--rows select`` is the 479 rows
a checkpoint may be tuned on. ``--mode`` is how the model is used: ``generate`` (free text), ``rerank`` (the
candidate the model scores highest) or ``rerank_all`` (its own generation added to the candidates first). A
checkpoint's base model and prompt come from its run.json; a Hub model id in place of a checkpoint is the zero-shot
run and needs ``--prompt`` (and ``--chat-template`` for an instruct model). Prints counts only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from capstone.corrector import MODES, OUTPUTS_DIR, PROMPTS, ROW_SETS, generate_for_rows, is_hub_id, row_set, sap_rows, write_outputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="adapter folder (<run>/final or <run>/checkpoint-<step>), or a Hub model id for zero-shot")
    ap.add_argument("--rows", choices=[k for k in ROW_SETS if k != "train"], default="eval")
    ap.add_argument("--rows-file", type=Path, help="rows from another recogniser in place of --rows: JSON lines with fname, hyps, scores, ref "
                                                   "(the transfer test, scripts/score_transfer.py); --out is then required")
    ap.add_argument("--model", help="base model, for a checkpoint folder that has no run.json (then --prompt is needed too)")
    ap.add_argument("--mode", choices=MODES, default="generate")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), help="zero-shot only (a checkpoint's run.json has it)")
    ap.add_argument("--chat-template", action="store_true", help="zero-shot only: wrap prompts in the tokenizer's chat template")
    ap.add_argument("--max-new-tokens", type=int, help="default: the run's generation budget (run.json)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", type=Path, help="default data/corrector/outputs/<run>_<checkpoint>_<mode>_<rows>.jsonl")
    a = ap.parse_args()

    if a.rows_file:
        if a.out is None:
            ap.error("--rows-file needs --out")
        rows = pd.read_json(a.rows_file, lines=True)
        rows["id"] = rows["fname"]
    else:
        rows = row_set(sap_rows(), a.rows)
    zero_shot = is_hub_id(a.checkpoint)
    outputs, logprobs = generate_for_rows(a.checkpoint, rows, a.max_new_tokens, a.batch_size, model_id=a.model, prompt=a.prompt, mode=a.mode,
                                          chat_template=a.chat_template if zero_shot else None)
    if zero_shot:
        run_name, ckpt_name = f"zeroshot_{a.checkpoint.split('/')[-1]}", a.prompt
    else:
        run_name, ckpt_name = Path(a.checkpoint).resolve().parent.name, Path(a.checkpoint).name
    out = write_outputs(a.out or OUTPUTS_DIR / f"{run_name}_{ckpt_name}_{a.mode}_{a.rows}.jsonl", rows["id"], outputs, logprobs, a.mode)
    empty = sum(not o for o in outputs)
    changed = sum(o != h[0] for o, h in zip(outputs, rows["hyps"]))
    print(f"{len(outputs):,} rows written to {out} (mode {a.mode}; {changed} differ from the top-1 as written, {empty} empty)")


if __name__ == "__main__":
    main()
