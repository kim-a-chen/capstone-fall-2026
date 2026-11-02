# The corrector

The corrector is the second layer the project adds on top of the recogniser. When the gate sends an utterance to it
([gate.md](gate.md)), it reads the recogniser's candidate list and answers with one transcript, or with nothing when
the candidates are not intelligible speech. It is a language model with a small LoRA adapter trained on SAP-Hypo5.
It is judged on what it delivers behind the gate: fewer meaning errors than the gate alone, without getting there by
deleting words or going blank ([meaning_errors.md](meaning_errors.md), [scoring.md](scoring.md)).

Code: `src/capstone/corrector.py` (training and inference), `src/capstone/pipeline.py` (scoring gate plus corrector);
scripts: `train_corrector.py`, `select_checkpoint.py`, `run_corrector.py`, `score_pipeline.py`, `setup_training.sh`.

## What it is given and what it answers

The prompt lists the distinct candidates of the utterance, best first, under the paper's normalization (apostrophes
kept). Four prompts exist, one per kind of corrector (`--prompt`):

| Prompt | Instruction | Training target | What it is for |
|---|---|---|---|
| `generative` | the candidates with the recogniser's score, then "Corrected transcript:" | the reference | the free-rewrite baseline of the HyPoradise paper, and the one Zheng et al. measure the Judge-Editor against |
| `judge-editor` | keep the spans the candidates agree on; return a candidate unchanged if one is right; otherwise rewrite only the uncertain spans without adding content; return an empty line for unintelligible speech | the reference | the main system (Zheng et al. 2026) |
| `judge-only` | return, unchanged, the candidate closest to what was said | the candidate closest to the reference | the Judge half alone: selection without rewriting |
| `editor-only` | keep the agreed spans and rewrite the uncertain ones; empty line for unintelligible speech | the reference | the Editor half alone: rewriting without the option to select |

The loss is on the answer only, never on the prompt. For the two prompts whose instruction allows an empty answer, one
row in a hundred of the training data is *noise to empty*: word salad drawn from the references that must map to an
empty line, so the model learns that abstaining is an answer (La Quatra et al. 2025). An empty output is scored as an
abstention everywhere.

## Three ways to use a trained model

At inference the same adapter can be used in three modes (`--mode`):

- **generate**: greedy decoding, the first line kept, a repeated three-word phrase cut off (a model that loops).
- **rerank**: the model as a judge. Each candidate is scored by its mean token log-probability as an answer to the
  prompt (the end token included, so an empty answer is scored too), and the best one is returned. The model never
  writes new text in this mode.
- **rerank_all**: the model's own generation is added to the candidate set, then the same choice is made.

The reranker exists because the project's first fine-tuned Qwen run found it about two WER points better than free
generation on the published test, with far fewer regressions. Every mode writes the token log-probabilities of the
text it returned, which a later check of the corrector as a detector of meaning errors can read.

## Protocols and selection

Training takes no protocol: SAP-Hypo5 train is the same set under both protocols ([scoring.md](scoring.md), "Split
protocols"), so one trained model serves both. The protocol matters in two places. A checkpoint is chosen on the 479
rows that are dev under *both* protocols, which are in neither test set. Then the chosen checkpoint writes an output
for every dev and test row (3,492), and the scoring reports the published test set and the speaker-disjoint test set
separately, each with its own gate and intervals. Numbers are compared within a protocol, never across.

The selection rule (`select_checkpoint.py`): every checkpoint of a run produces outputs for the selection rows in the
chosen mode, each is scored behind the final gate, and the checkpoint with the lowest meaning-error rate at 80%
coverage of gate plus corrector is kept, the WER at 80% as the tie-break. When the best checkpoint is within a small
tolerance of the last one, the last one is kept: differences inside the noise are not selected on. The test sets are
read once, when the run is final.

## How it is judged

`score_pipeline.py` scores a run in four settings that separate what the corrector does from where it is applied:
the gated top transcript (the corrector not used), the corrector on everything, the corrector with the length rule
(utterances under four words keep the top transcript), and gate plus corrector (the gate routes, by its own
thresholds). Every setting is ranked by the same gate score and the 80% most trusted utterances are delivered, an
empty output being held back first. On the delivered set: WER, the meaning-error rate (the headline), the fluent and
silent meaning-error rates. Comparisons are paired speaker-bootstrap differences on the same resamples.

The rules, printed as the exit check under every table:

| Comparison | Kind | Rule |
|---|---|---|
| meaning errors at 80%: gate plus corrector minus gated top transcript | headline | holds when the whole interval is below zero |
| meaning errors at 80%: gate plus corrector minus corrector on everything | guard | fails only when the whole interval is above zero: routing must not be worse than correcting everything; it is a safeguard against a damaging corrector and a saving of compute, not a source of gain |
| fluent meaning errors at 80%, the same difference | headline | as above, for the errors a listener cannot see |
| empty rate: gate plus corrector minus top transcript | guard | fails only when the whole interval is above zero |
| WER at 80%, the same difference | reported | for comparison with the literature; never a pass bar |

If no run lowers the meaning-error rate behind the gate with the interval clear of zero under both protocols, that
is the finding, and the product is the gate alone. A second reading, "at the gate's own thresholds", applies the
three decisions as the service would (abstain above the dev-chosen threshold, correct above the route threshold for
utterances of four or more words) and reports the coverage that reaches.

## Training

Everything below runs from the repository root after Setup in the README. The machine needs a GPU for anything
above the pilot; `scripts/setup_training.sh` prepares a fresh one (below).

```bash
# 0. Pilot: time 50 steps, then inference on the selection rows, and size the runs from the printed seconds
uv run python scripts/train_corrector.py --data sap --out data/corrector/pilot_3b --max-steps 50 \
    --model Qwen/Qwen2.5-3B-Instruct --chat-template --lora-targets all-linear --gradient-checkpointing
uv run python scripts/run_corrector.py data/corrector/pilot_3b/final --rows select --mode rerank_all

# 1. Zero-shot: a Hub model id in place of a checkpoint, no training
uv run python scripts/run_corrector.py Qwen/Qwen2.5-3B-Instruct --prompt judge-editor --chat-template --mode rerank_all --rows eval

# 2. The generative baseline on SAP train, on the same base as the Judge-Editor so the comparison isolates the format
uv run python scripts/train_corrector.py --data sap --out data/corrector/generative_3b --prompt generative \
    --model Qwen/Qwen2.5-3B-Instruct --chat-template --lora-targets all-linear --gradient-checkpointing

# 3. The Judge-Editor on SAP train (noise-to-empty rows added; --noise-rate changes the share)
uv run python scripts/train_corrector.py --data sap --out data/corrector/judge_editor_3b --prompt judge-editor \
    --model Qwen/Qwen2.5-3B-Instruct --chat-template --lora-targets all-linear --gradient-checkpointing

# 4. The Judge-Editor pretrained on typical speech: the HyPoradise pool first, then SAP train from that adapter
uv run python scripts/train_corrector.py --data hyporadise --out data/corrector/pool_3b --prompt judge-editor --pretrain-rows 60000 \
    --model Qwen/Qwen2.5-3B-Instruct --chat-template --lora-targets all-linear --gradient-checkpointing
uv run python scripts/train_corrector.py --data sap --out data/corrector/judge_editor_3b_pretrained --prompt judge-editor \
    --init-adapter data/corrector/pool_3b/final --model Qwen/Qwen2.5-3B-Instruct --chat-template --gradient-checkpointing

# 5. The halves: --prompt judge-only (scored with --mode rerank) and --prompt editor-only (scored with --mode generate)

# Per run: choose the checkpoint on the selection rows, write outputs for every evaluation row, score under both protocols
uv run python scripts/select_checkpoint.py data/corrector/judge_editor_3b --mode rerank_all
uv run python scripts/run_corrector.py data/corrector/judge_editor_3b/<chosen> --mode rerank_all --rows eval
uv run python scripts/score_pipeline.py data/corrector/outputs/judge_editor_3b_<chosen>_rerank_all_eval.jsonl --name judge_editor_3b
```

Defaults: Qwen2.5-3B-Instruct, LoRA rank 16 (alpha 32, dropout 0.05) on the model's attention projections, one epoch
at a learning rate of 2e-4, effective batch 16 (8 times 2 accumulation steps), maximum length 512, a checkpoint every
200 steps. `--lora-targets all-linear` puts the adapter on the MLP projections too, as the first Qwen run did.
`--model` takes any causal language model on the Hub; `--chat-template` uses the tokenizer's chat format for an
instruct model; `--load-in-4bit` fits a 7B model on a 24 GB card (needs the `gpu` extra). `run.json` in the run
folder records every setting, and the inference scripts read it, so nothing is repeated on the command line later.

Sizes: 3B in bf16 with LoRA and gradient checkpointing fits a 24 GB card at batch 8; 7B needs 4-bit on 24 GB or
bf16 on 48 GB. The full HyPoradise pool is 233,886 rows; `--pretrain-rows` subsamples it with a fixed seed.

## On a GPU machine

```bash
git clone -b kchen git@github.com:kim-a-chen/capstone-fall-2026.git && cd capstone-fall-2026
bash scripts/setup_training.sh        # uv, the environment (gpu extra when a CUDA device is found), both datasets,
                                      # the speaker-disjoint export, the final gate under both protocols, the fast tests
```

Then the commands above. Gated Hub weights (Llama) need `export HF_TOKEN=...` first; Qwen weights do not. Checkpoints
go under `data/corrector/<run>/` and outputs under `data/corrector/outputs/`, both git-ignored; bring back `run.json`,
`selection.json`, the outputs files and `results/corrector/*.json`. The data on the machine is SAP-Hypo5 and
HyPoradise text only; no audio and nothing under a licence that restricts where it is processed.

## What is committed

Aggregates only: `results/corrector/<run>_<protocol>.json` from `score_pipeline.py`, and the run and selection
records. Outputs files contain model transcripts of test utterances and stay under `data/`. No script prints a
transcript.

## Limits

- The corrector sees text only. Word confidences from the recogniser are not in SAP-Hypo5, so the prompt carries none;
  per-word agreement between the candidates is the available substitute and is not used yet.
- The reranker chooses by the model's own likelihood, which is a judgement of plausibility, not of fidelity to the
  audio. It can prefer a fluent wrong candidate; the gate's score and the meaning-error table are what catch that.
- A model trained on these candidate lists has learned this recogniser's error shapes. Whether it transfers to a
  recogniser it never saw is the transfer test, not something these numbers show.
