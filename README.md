# Zero-Enrollment AI Communication Companion

Capstone project, Berkeley MIDS DATASCI 210 (Fall 2026). A decision layer on top of an unmodified open-weights speech recognizer that, per utterance, passes the transcript through, sends it to a corrector, or abstains, so that people with dysarthria can be understood without enrolling their voice first.

## Layout

```
data/                 the datasets, downloaded locally; data/README.md has the commands
src/capstone/         shared code, installed into the environment by uv sync
  data.py             loaders for SAP-Hypo5 and HyPoradise-v0 as tidy DataFrames; split protocols (published or
                      speaker-disjoint)
  metrics.py          scoring against the reference: normalization, WER and S/D/I, the N-best oracle, prompt kinds
  features.py         reference-free descriptors of an N-best list: the six EDA descriptors and five list-shape
                      descriptors of where the hypotheses disagree
  evaluate.py         scoring output transcripts against the reference: WER, oracle gap, NoErr/Err, fixed and broken,
                      speaker-bootstrap intervals, slices by any column; reads id/output rows
  gate.py             the gate: a classifier over the N-best descriptors that scores how likely the top transcript is
                      wrong, and turns the score into pass / correct / abstain
  meaning.py          the meaning-error measure: did a transcript change what was said (content word, negation,
                      pronoun, opposing preposition), at any length or in a fluent output
  meaning_checks.py   the measure checked against released human judgements (HATS-en reader preferences, PriMock57
                      clinician labels)
  corrector.py        the corrector: prompts (generative, Judge-Editor and its two halves), LoRA training on any Hub
                      model, inference by generation or by the model reranking the candidates, the outputs file
  pipeline.py         scoring gate plus corrector on what is delivered: four settings, the meaning-error rate at 80%
                      coverage, paired intervals, the exit check
notebooks/
  kchen_sap_hypo5_eda         integrity and splits, baseline WER, oracle headroom, error types, per-speaker difficulty,
                              prompt kinds
  kchen_sap_hypo5_errors_eda  normalization against the paper's, NoErr/Err split, length, disagreement spans, error position
  kchen_hyporadise_eda        inventory per sub-corpus, the CORAAL anomaly, domain gap vs SAP, scores, recommended pool
scripts/
  score.py                    scores model outputs on SAP-Hypo5 against the recogniser's top-1 and the oracle, with
                              intervals and slices; also produces the reference numbers (results/evaluation/)
  export_splits.py            writes the speaker-disjoint split as SAP-Hypo5-format files under data/, for training
  check_meaning_errors.py     runs the human-label checks of the meaning-error measure (results/meaning_errors/)
  train_gate.py               trains the gate under a protocol and reports it against the recogniser's own score
                              (results/gate/); saves the model under models/ (not committed)
  train_corrector.py          trains a corrector adapter on SAP-Hypo5 train or the HyPoradise pool (data/corrector/<run>/,
                              not committed)
  select_checkpoint.py        chooses a run's checkpoint on the 479 selection rows, behind the gate, never on a test set
  run_corrector.py            writes a checkpoint's (or a Hub model's, zero-shot) outputs for every evaluation row
  score_pipeline.py           scores gate plus corrector under both protocols with the exit check (results/corrector/)
  setup_training.sh           prepares a fresh machine (an AWS GPU instance) for training: uv, environment, data, gates
report/                       eda.md (findings and the decisions that follow),
                              kchen_eda_findings.md (detailed EDA findings with figures), evaluation.md (the reference
                              numbers every model is read against), gate.md (how well each gate decides, and which is final)
results/                      what the notebooks and scripts write, one folder per stage: eda/ (numbers and figures),
                              evaluation/ (reference numbers), gate/ (one JSON per gate and protocol, final.json, and the
                              final gate's scores for every test utterance under scores/), meaning_errors/ (the human-label
                              checks)
docs/                         design.md (what the project is building, why, and how it is judged); scoring.md (how a
                              model is scored, output format, what each number means, split protocols); gate.md
                              (what the gate is, how its threshold is chosen, how to use its output); meaning_errors.md
                              (the meaning-error measure: definition, how it is used, limits); meaning_errors_evidence.md
                              (the research behind it: related work, the checks against human labels and against SemScore, and
                              why we kept our definition); corrector.md (what the corrector is given and answers, the three
                              inference modes, how a checkpoint is chosen and a run is judged, the training commands, and
                              how to set up a GPU machine); interfaces.md
                              (the row schema and the gate and corrector contracts the pieces meet on)
tests/                checks on the scoring, feature and evaluation code (uv run pytest)
pyproject.toml        Python dependencies, managed with uv; uv.lock pins them
```

## Setup

Run these in order on a fresh clone. At the end the environment is installed, the data is in place under both split protocols, the final gate is trained locally, and the committed numbers have been reproduced. Requires [uv](https://docs.astral.sh/uv/) and Python 3.13; uv installs a matching Python if none is present.

SAP-Hypo5 is always read under a protocol: `published` (the dataset's own splits, comparable with the paper) or `speaker-disjoint` (no speaker in both dev and test; `docs/scoring.md`, "Split protocols"). Everything is run under both, and numbers are compared within a protocol, never across.

```bash
# 1. Install uv (once)
curl -LsSf https://astral.sh/uv/install.sh | sh        # macOS / Linux
# Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Create the environment from uv.lock (.venv/ in the repo, git-ignored) and install src/capstone
uv sync

# 3. Get the data (details and licences: data/README.md). TORGO is audio, 9.6 GB, and is not needed yet.
uv run hf download xiuwenz2/SAP-Hypo5 --repo-type dataset --local-dir data/SAP-Hypo5
uv run hf download PeacefulData/HyPoradise-v0 --repo-type dataset --local-dir data/HyPoradise-v0

# 4. Prepare the data: write the speaker-disjoint split as files in SAP-Hypo5's own format, so a model can be
#    trained on it with any loader.
#    writes: data/SAP-Hypo5-speaker-disjoint/{train,dev,test}.json (git-ignored)
uv run python scripts/export_splits.py

# 5. Train the final gate under both protocols. This is the model report/gate.md chose: gradient boosting on the
#    six N-best descriptors plus the five list-shape descriptors, predicting a meaning error (docs/gate.md).
#    A few minutes each. 
#    writes: models/boosted_meaning_error_<protocol>.joblib (git-ignored; what Gate.load reads),
#            results/gate/boosted_meaning_error_<protocol>.json and results/gate/scores/scores_boosted_meaning_error_<protocol>.jsonl
uv run python scripts/train_gate.py --protocol published        --model boosted --features nbest+shape --label meaning_error
uv run python scripts/train_gate.py --protocol speaker-disjoint --model boosted --features nbest+shape --label meaning_error

# 6. Check the setup: the tests, and the reference numbers every model is read against (about two minutes each;
#    they should reproduce the committed results/evaluation/reference_numbers*.json)
uv run pytest
uv run python scripts/score.py
uv run python scripts/score.py --protocol speaker-disjoint
```

Everyday use after that:

```bash
uv run jupyter lab                 # notebooks, with the project environment as the kernel
uv run pytest                      # tests
uv add <package>                   # add a dependency; updates pyproject.toml and uv.lock, commit both
```

`uv run` resolves the environment automatically, so there is no need to activate `.venv` by hand. The EDA's findings
are in `report/eda.md` and do not need re-running.

## Scoring a model

Write one `{"id": <fname>, "output": <text>}` line per test utterance of the protocol (2,647 published, 1,488
speaker-disjoint), then score it against the reference numbers and the oracle under the same metrics
(`docs/scoring.md`). Give `--out`; without it the script writes to the reference-numbers file.

```bash
uv run python scripts/score.py --outputs my_model.jsonl --name my_model --out results/evaluation/my_model.json
uv run python scripts/score.py --outputs my_model.jsonl --name my_model --protocol speaker-disjoint --out results/evaluation/my_model_speaker_disjoint.json
```

## Training the corrector

The corrector is a LoRA adapter on an instruct model that reads the candidate list and answers with a transcript, or
with nothing for unintelligible speech (`docs/corrector.md`: the prompts, the three inference modes, the selection
rule and the exit check). It needs a GPU. On a fresh machine, one script does the Setup above and trains the gates:

```bash
git clone -b kchen git@github.com:kim-a-chen/capstone-fall-2026.git && cd capstone-fall-2026
bash scripts/setup_training.sh                     # uv, environment (gpu extra on CUDA), datasets, splits, gates, fast tests
```

Then, per run: train, choose the checkpoint on the 479 selection rows (reads no test set), write outputs for every
evaluation row, and score gate plus corrector under both protocols. The pilot (`--max-steps 50`) comes first and sizes
the rest.

```bash
uv run python scripts/train_corrector.py --data sap --out data/corrector/judge_editor_3b --prompt judge-editor \
    --model Qwen/Qwen2.5-3B-Instruct --chat-template --lora-targets all-linear --gradient-checkpointing
uv run python scripts/select_checkpoint.py data/corrector/judge_editor_3b --mode rerank_all
uv run python scripts/run_corrector.py data/corrector/judge_editor_3b/<chosen> --mode rerank_all --rows eval
uv run python scripts/score_pipeline.py data/corrector/outputs/judge_editor_3b_<chosen>_rerank_all_eval.jsonl --name judge_editor_3b
```

Checkpoints and outputs stay under `data/corrector/` (git-ignored); `results/corrector/` holds the aggregates.
`scripts/score_pipeline.py --standin oracle --rows select` checks the scoring without a corrector.

## Other commands

```bash
# The meaning-error measure checked against released human labels                        docs/meaning_errors_evidence.md
#   needs:  data/HATS-en/ and data/wer-is-unaware/ (two CSV files; download lines in data/README.md)
#   writes: results/meaning_errors/human_labels.json
uv run python scripts/check_meaning_errors.py

# The other gates (the simple gate on either label, the score-free variant): docs/gate.md, "Training the gate",
# which lists the eight commands that built everything under results/gate/
uv run python scripts/train_gate.py --protocol published|speaker-disjoint [--model simple|boosted] [--features ...] [--label wrong|meaning_error] [--compare-to <tag>]
```

## Data

See [data/README.md](data/README.md): SAP-Hypo5 and HyPoradise-v0 from Hugging Face, TORGO from the University
of Toronto, each with its terms and citation.
