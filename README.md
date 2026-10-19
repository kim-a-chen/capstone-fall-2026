# Zero-Enrollment AI Communication Companion

Capstone project, Berkeley MIDS DATASCI 210 (Fall 2026). A decision layer on top of an unmodified open-weights
speech recognizer that, per utterance, passes the transcript through, sends it to a corrector, or abstains, so
that people with dysarthria can be understood without enrolling their voice first.

The repository is built in project order: data, then exploratory analysis, then how a model is scored, then the
models that follow from what the analysis shows.

## Layout

```
data/                 the datasets, downloaded locally and never committed; data/README.md has the commands
src/capstone/         shared code, installed into the environment by uv sync
  data.py             loaders for SAP-Hypo5 and HyPoradise-v0 as tidy DataFrames; split protocols (published or
                      speaker-disjoint)
  metrics.py          scoring against the reference: normalization, WER and S/D/I, the N-best oracle, prompt kinds
  features.py         reference-free descriptors of an N-best list (distinct hypotheses, score spread, disagreement)
  evaluate.py         scoring output transcripts against the reference: WER, oracle gap, NoErr/Err, fixed and broken,
                      speaker-bootstrap intervals, slices by any column; reads id/output rows
notebooks/
  kchen_sap_hypo5_eda         integrity and splits, baseline WER, oracle headroom, error types, per-speaker difficulty,
                              prompt kinds
  kchen_sap_hypo5_errors_eda  normalization against the paper's, NoErr/Err split, length, disagreement spans, error position
  kchen_hyporadise_eda        inventory per sub-corpus, the CORAAL anomaly, domain gap vs SAP, scores, recommended pool
scripts/
  score.py                    scores model outputs on SAP-Hypo5 against the recogniser's top-1 and the oracle, with
                              intervals and slices; also produces the reference numbers (report/evaluation/)
  export_splits.py            writes the speaker-disjoint split as SAP-Hypo5-format files under data/, for training
report/eda/                   README.md (high-level findings and the decisions that follow), kchen_eda_findings.md
                              (detailed findings with figures), the numbers the notebooks write, figures/
report/evaluation/            README.md (the reference numbers every model is read against), reference_numbers*.json
docs/                         the detailed how-to pages: scoring.md (how a model is scored, output format, what each
                              number means, split protocols)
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
