# Zero-Enrollment AI Communication Companion

Capstone project, Berkeley MIDS DATASCI 210 (Fall 2026). A decision layer on top of an unmodified open-weights
speech recognizer that, per utterance, passes the transcript through, sends it to a corrector, or abstains, so
that people with dysarthria can be understood without enrolling their voice first.

The repository is built in project order: data, then exploratory analysis, then how a model is scored, then the
models that follow from what the analysis shows. The design of the whole project is in [docs/design.md](docs/design.md).

## Layout

```
data/                 the datasets, downloaded locally and never committed; data/README.md has the commands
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
report/                       what each stage found, prose only: eda.md (findings and the decisions that follow),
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
                              why we kept our definition); interfaces.md
                              (the row schema and the gate and corrector contracts the pieces meet on)
tests/                checks on the scoring, feature and evaluation code (uv run pytest)
pyproject.toml        Python dependencies, managed with uv; uv.lock pins them
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. uv installs a matching Python if none is present.

```bash
# 1. install uv (once)
curl -LsSf https://astral.sh/uv/install.sh | sh        # macOS / Linux
# Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. create the environment from uv.lock (makes .venv/ in the repo, git-ignored) and install src/capstone
uv sync

# 3. fetch the datasets (see data/README.md for details and licences)
uv run hf download xiuwenz2/SAP-Hypo5 --repo-type dataset --local-dir data/SAP-Hypo5
uv run hf download PeacefulData/HyPoradise-v0 --repo-type dataset --local-dir data/HyPoradise-v0
```

TORGO is audio, about 9.6 GB compressed; its download commands are in [data/README.md](data/README.md).

Everyday use:

```bash
uv run jupyter lab                 # notebooks, with the project environment as the kernel
uv run pytest                      # tests
uv add <package>                   # add a dependency; updates pyproject.toml and uv.lock, commit both
```

`uv run` resolves the environment automatically, so there is no need to activate `.venv` by hand.

## Using the library

```python
from capstone.data import load_sap_all, load_hyporadise_all
from capstone.features import prepare, NBEST_FEATURES

df = prepare(load_sap_all())          # one row per utterance: hyps, scores, ref, normalized text,
                                      # top-1 WER and S/D/I, oracle WER and rank, N-best descriptors
df[NBEST_FEATURES].describe()
```

## Data

See [data/README.md](data/README.md): SAP-Hypo5 and HyPoradise-v0 from Hugging Face, TORGO from the University
of Toronto, each with its terms and citation.
