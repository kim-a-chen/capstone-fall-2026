# A correction layer for dysarthric speech recognition: the demo

*Kim Chen, Niha Malhotra, Kevin Pradjinata. Berkeley MIDS DATASCI 210, Fall 2026.*

People with dysarthria, a motor speech disorder, are often misrecognised by speech recognisers in a particular
way: the recogniser produces a fluent, confident sentence that is not what was said, and nothing tells the reader.
This project puts a layer on top of an unmodified recogniser that, for each utterance, decides to deliver the
transcript, send it to a corrector, or hold it back and say it is not sure. It needs nothing from the speaker in
advance.

This branch is the demo of that layer and nothing else: a web page that shows, for one utterance at a time, the
recogniser alone beside the recogniser with the layer. The project itself (the analysis, the training code, the
results and the documents that code comments here refer to under `docs/`, `report/` and `results/`) is on the
`kchen` branch.

The page has two parts:

- **Test set replay.** The system as it was evaluated, on utterances of the SAP-Hypo5 test set. The benchmark
  shares each utterance's candidate list from the recogniser, not its recording, and the layer reads only that
  list, so no recogniser runs here.
- **From audio.** The same layer, nothing retrained, on TORGO recordings decoded on the spot: speakers and a
  recogniser it never saw.

## What you need

- macOS or Linux, about 25 GB of free disk, and 16 GB of memory or more. It was built and
  checked on an Apple M1 Max with 32 GB; on that machine a clip takes 5 to 6 seconds to decode and the corrector
  about 2 seconds.
- [uv](https://docs.astral.sh/uv/) for Python and [Node.js](https://nodejs.org) 20 or later for the page.
- An internet connection for the setup. Nothing the demo shows is stored in this repository: no transcript, no
  recording, no trained model. The setup downloads or rebuilds each piece.

## Setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once, if uv is not installed
uv sync                                             # the Python environment, from uv.lock
uv run python scripts/setup_demo.py                 # everything else
```

`scripts/setup_demo.py` does the rest in eight steps and prints each one. It can be run again: a step whose result
is on disk is skipped, and long steps continue where they stopped.

| | What | From | Size or time |
|---|---|---|---|
| 1 | SAP-Hypo5, the benchmark's candidate lists | Hugging Face | 30 MB |
| 2 | The gate | trained on your machine from SAP-Hypo5 | a minute or two |
| 3 | The corrector's adapter (our trained Judge-Editor) | Hugging Face | 120 MB |
| 4 | TORGO recordings | University of Toronto | 1.1 GB, or 3.6 GB with `--torgo` |
| 5 | Candidate lists for the TORGO clips | decoded on your machine by both recognisers | about 6 s per clip and recogniser |
| 6 | The corrector's answers | generated on your machine | about 2 s per utterance |
| 7 | The files the page reads, under `data/demo/` | written from the above | seconds |
| 8 | The page's packages | npm | a minute |

Steps 5 and 6 download the models the first time: Whisper large-v2 as released and the one tuned on Speech
Accessibility Project speech (3 GB each), and Qwen2.5-3B-Instruct, the corrector's base model (6 GB).

**Four setups.** They differ in how much is prepared, not in what the system is.

| Command | Test set replay | From audio | Time after the downloads |
|---|---|---|---|
| `setup_demo.py` (quick) | the four chosen utterances | four chosen clips | a few minutes |
| `setup_demo.py --replay` | all 2,647 test utterances; "Another utterance from the test set" appears and draws any of them | as quick | about an hour |
| `setup_demo.py --torgo` | as quick | every sentence of the four speakers in scope (458 clips), with more clips drawn per outcome | about two hours |
| `setup_demo.py --full` | as `--replay` | as `--torgo` | about three hours |

The quick setup is what the presentation shows. In every setup the audio part also takes a recording you upload.
The setups add up: what an earlier run prepared stays, so the quick setup first and `--replay` or `--torgo` later
works, and an interrupted run continues where it stopped. Times are for an Apple M1 Max.

Other options: `--no-audio` leaves TORGO out (the replay, and recordings you upload yourself), `--torgo-archives
<folder>` uses TORGO archives you already have, `--adapter <repository or folder>` takes the adapter from
somewhere else.

## Start it

```bash
uv run python webapp/backend/main.py      # terminal 1: about 45 s to load the models
cd webapp/frontend && npm run dev         # terminal 2: then open http://localhost:5173
```

Once the models have been downloaded, `HF_HUB_OFFLINE=1 uv run python webapp/backend/main.py` starts without
contacting Hugging Face, so the demo does not depend on the network.

`uv run python webapp/backend/main.py --precomputed` loads no model and starts in seconds. The replay is the same
(it never needs a model), and the prepared clips answer from the candidate lists and answers stored by the setup,
which are what the models produce live. Uploading another recording is not available in this mode.

How to present it, and what each part of the page means, is in [docs/demo.md](docs/demo.md).

## What is in this branch

```
scripts/setup_demo.py   the setup: downloads, the gate, candidate lists, the corrector's answers, the page's files
scripts/train_gate.py   trains the gate (called by the setup)
src/capstone/           the system: asr.py (candidate lists from audio), features.py and gate.py (the gate),
                        corrector.py (the Judge-Editor), pipeline.py and demo.py (the decision and what is shown),
                        meaning.py (the meaning-error measure), torgo.py and data.py (loading the corpora),
                        metrics.py and evaluate.py (scoring)
webapp/backend/         FastAPI: the replay and the audio part over src/capstone
webapp/frontend/        the page (React)
tests/                  uv run pytest
docs/demo.md            presenting the demo
data/README.md          the corpora, their terms and citations
```

## Data and models, and their terms

See [data/README.md](data/README.md). In short: SAP-Hypo5 (MIT) and TORGO (free for academic, non-profit use) are
downloaded to your machine and are not redistributed here; transcripts and recordings are for showing on a screen
and should not be committed or reposted. Whisper large-v2 is MIT-licensed; Qwen2.5-3B-Instruct is under Qwen's
research licence, which makes this demo, and our adapter for it, research and non-commercial use.
