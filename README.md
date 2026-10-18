# Zero-Enrollment AI Communication Companion

Capstone project, Berkeley MIDS DATASCI 210 (Fall 2026). A decision layer on top of an unmodified open-weights
speech recognizer that, per utterance, passes the transcript through, sends it to a corrector, or abstains, so
that people with dysarthria can be understood without enrollment.

## Layout

```
data/           the three datasets, downloaded locally and never committed; data/README.md has the commands
pyproject.toml  Python dependencies, managed with uv
uv.lock         pinned versions of everything uv installs
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. uv installs a matching Python if none is present.

```bash
# 1. install uv (once)
curl -LsSf https://astral.sh/uv/install.sh | sh        # macOS / Linux
# Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. create the environment from uv.lock (makes .venv/ in the repo, git-ignored)
uv sync

# 3. fetch the datasets (see data/README.md for details and licences)
uv run hf download xiuwenz2/SAP-Hypo5 --repo-type dataset --local-dir data/SAP-Hypo5
uv run hf download PeacefulData/HyPoradise-v0 --repo-type dataset --local-dir data/HyPoradise-v0
```

TORGO is audio, about 9.6 GB compressed; its download commands are in [data/README.md](data/README.md).

Everyday use:

```bash
uv run jupyter lab                 # notebooks, with the project environment as the kernel
uv run python some_script.py       # any script, inside the environment
uv add <package>                   # add a dependency; updates pyproject.toml and uv.lock, commit both
```

`uv run` resolves the environment automatically, so there is no need to activate `.venv` by hand.

## Data

See [data/README.md](data/README.md): SAP-Hypo5 and HyPoradise-v0 from Hugging Face, TORGO from the University
of Toronto.
