# Zero-Enrollment AI Communication Companion

Capstone project, Berkeley MIDS DATASCI 210 (Fall 2026). A decision layer on top of an unmodified open-weights
speech recognizer that, per utterance, passes the transcript through, sends it to a corrector, or abstains, so
that people with dysarthria can be understood without enrollment.

## Layout

```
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

```

Everyday use:

```bash
uv run jupyter lab                 # notebooks, with the project environment as the kernel
uv run python some_script.py       # any script, inside the environment
uv add <package>                   # add a dependency; updates pyproject.toml and uv.lock, commit both
```

`uv run` resolves the environment automatically, so there is no need to activate `.venv` by hand.
