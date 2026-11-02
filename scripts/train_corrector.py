"""Train the corrector's LoRA adapter on one data source (docs/corrector.md).

    uv run python scripts/train_corrector.py --data sap --out data/corrector/judge_editor_3b --prompt judge-editor \\
        --model Qwen/Qwen2.5-3B-Instruct --chat-template --lora-targets all-linear --gradient-checkpointing
    uv run python scripts/train_corrector.py --data hyporadise --out data/corrector/pool_3b --prompt judge-editor ... --pretrain-rows 60000
    uv run python scripts/train_corrector.py --data sap --init-adapter data/corrector/pool_3b/final --out data/corrector/pretrained_3b ...

Eval loss is on the selection rows for SAP (the 479 rows in neither test set) and on a held-out slice of the pool
for HyPoradise; it is for watching, the checkpoint choice is scripts/select_checkpoint.py. Time a short run first
(``--max-steps 50``) and size ``--pretrain-rows`` from it. For the prompts whose instruction allows an empty answer
(judge-editor, editor-only) a share of noise-to-empty rows is added (``--noise-rate``, default 1%). Writes adapter
checkpoints and run.json (arguments, row counts, the generation budget, git commit) under ``--out``. Prints losses
only, never text. A copy of the finished run.json goes to results/corrector/<run>_run.json, the record that is
committed; the checkpoints stay under data/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from capstone.corrector import DEFAULT_MODEL, EMPTY_AWARE_PROMPTS, PROMPTS, RESULTS_DIR, build_examples, git_commit, hyporadise_rows, noise_examples, row_set, sap_rows, train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=("hyporadise", "sap"), required=True)
    ap.add_argument("--out", type=Path, required=True, help="run folder, e.g. data/corrector/judge_editor_3b")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="judge-editor",
                    help="generative (the baseline), judge-editor (the main system), judge-only or editor-only (its halves)")
    ap.add_argument("--noise-rate", type=float, help=f"share of noise-to-empty rows added; default 0.01 for {', '.join(EMPTY_AWARE_PROMPTS)}, else 0")
    ap.add_argument("--init-adapter", type=Path, help="continue from this adapter (the second stage of a pretrained run)")
    ap.add_argument("--pretrain-rows", type=int, help="subsample the HyPoradise pool to this many rows (fixed seed)")
    ap.add_argument("--pretrain-holdout", type=int, default=2000, help="pool rows held out for eval loss")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after this many steps (pilot runs)")
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-targets", default="auto", help="'auto' (the model's attention projections), 'all-linear', or comma-separated module names")
    ap.add_argument("--chat-template", action="store_true", help="wrap prompts in the tokenizer's chat template (instruct models)")
    ap.add_argument("--load-in-4bit", action="store_true", help="quantize the base model with bitsandbytes (CUDA; a 7B model on 24 GB)")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.data == "sap":
        rows = sap_rows()
        train_rows, eval_rows = row_set(rows, "train"), row_set(rows, "select")
    else:
        pool = hyporadise_rows(seed=a.seed)
        eval_rows, train_rows = pool.head(a.pretrain_holdout), pool.iloc[a.pretrain_holdout:]
        if a.pretrain_rows is not None:
            train_rows = train_rows.head(a.pretrain_rows)
    examples, eval_examples = build_examples(train_rows, a.prompt), build_examples(eval_rows, a.prompt)
    noise_rate = a.noise_rate if a.noise_rate is not None else (0.01 if a.prompt in EMPTY_AWARE_PROMPTS else 0.0)
    noise = noise_examples(train_rows["ref"].tolist(), noise_rate, a.prompt, a.seed)
    if len(noise):
        examples = pd.concat([examples, noise], ignore_index=True).sample(frac=1, random_state=a.seed).reset_index(drop=True)

    a.out.mkdir(parents=True, exist_ok=True)
    info = {"data": a.data, "model": a.model, "prompt": a.prompt, "chat_template": a.chat_template, "load_in_4bit": a.load_in_4bit,
            "init_adapter": str(a.init_adapter) if a.init_adapter else None, "n_train": int(len(examples)), "n_eval": int(len(eval_examples)),
            "noise_rate": noise_rate, "n_noise": int(len(noise)),
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "git_commit": git_commit(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (a.out / "run.json").write_text(json.dumps(info, indent=2))
    print(f"{a.data}: {len(examples):,} training examples ({len(noise)} noise-to-empty), {len(eval_examples):,} for eval loss; "
          f"model {a.model}; prompt {a.prompt}")

    t0 = time.time()
    targets = a.lora_targets if a.lora_targets in ("auto", "all-linear") else a.lora_targets.split(",")
    result = train(examples, eval_examples, a.model, a.out, init_adapter=a.init_adapter, epochs=a.epochs, lr=a.lr, batch=a.batch,
                   grad_accum=a.grad_accum, max_steps=a.max_steps, save_steps=a.save_steps, max_length=a.max_length,
                   lora={"r": a.lora_r, "alpha": 2 * a.lora_r, "targets": targets}, gradient_checkpointing=a.gradient_checkpointing,
                   chat_template=a.chat_template, load_in_4bit=a.load_in_4bit, seed=a.seed)
    from transformers import AutoTokenizer

    from capstone.corrector import max_new_tokens_for

    info.update(history=result["history"], lora_targets=result["lora_targets"], seconds=round(time.time() - t0, 1),
                max_new_tokens=max_new_tokens_for(AutoTokenizer.from_pretrained(a.model), examples["completion"]))
    (a.out / "run.json").write_text(json.dumps(info, indent=2))
    record = RESULTS_DIR / f"{a.out.name}_run.json"  # the committed copy: settings, counts, losses; no text
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(info, indent=2))
    losses = [{k: round(v, 4) for k, v in h.items() if k in ("step", "epoch", "loss", "eval_loss")} for h in result["history"]]
    print("LoRA on:", result["lora_targets"] or "(continued adapter)")
    print("last log entries:", losses[-3:])
    print(f"done in {info['seconds']} s; adapter at {a.out / 'final'}; generation budget {info['max_new_tokens']} tokens; record {record}")


if __name__ == "__main__":
    main()
