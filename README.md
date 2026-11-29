# A layer after the speech recogniser, for dysarthric speech: the demo

*Kim Chen, Niha Malhotra, Kevin Pradjinata. Berkeley MIDS DATASCI 210, Fall 2026.*

Speech recognisers make many errors on dysarthric speech, the speech of people with a motor speech disorder.
Improving the recogniser itself needs new recordings from such speakers. This project asks how far the recogniser's
own output can be used instead, with no change to the recogniser and no new recordings. It puts a layer after the
recogniser that reads the recogniser's list of guesses for a sentence and then does three things: it corrects some
transcripts, it marks the words in doubt, and it withholds the transcripts most likely to be wrong. Each transcript
is shown as Confident, Uncertain or Withheld.

This branch is the demo of that layer: a web page that shows, for one sentence at a time, the recogniser alone
beside what is shown with the layer. The project itself (the analysis, the training code and the results) is on
the `kchen` branch; code comments here that refer to `report/`, `results/` or other files under `docs/` mean files
on that branch.

The page has three tabs:

- **Demo.** The layer on three TORGO recordings, one per state: what was said, the recogniser alone (Whisper
  large-v2 as released), and what is shown with the layer.
- **Test set replay.** The layer on SAP-Hypo5, the benchmark the results were measured on. The benchmark shares
  each sentence's list of guesses from the recogniser, not its recording, and the layer reads only that list, so no
  recogniser runs here.
- **New speech tests.** TORGO recordings under two recognisers side by side, with nothing retrained: Whisper tuned
  on Speech Accessibility Project speech, and Whisper as released.

## What you need

- macOS or Linux, about 30 GB of free disk, and 16 GB of memory or more. It was built and checked on an Apple M1
  Max with 32 GB.
- [uv](https://docs.astral.sh/uv/) for Python, [Node.js](https://nodejs.org) 20 or later for the page, and git.
- An internet connection for the setup. No transcript and no recording is stored in this repository; the setup
  downloads or rebuilds each piece.

## Setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once, if uv is not installed
uv sync                                             # the Python environment, from uv.lock
uv run python scripts/setup_demo.py                 # everything else
```

`scripts/setup_demo.py` does the rest in nine steps and prints each one. It can be run again: a step whose result
is on disk is skipped, and long steps continue where they stopped.

| | What | From | Size or time |
|---|---|---|---|
| 1 | SAP-Hypo5, the benchmark's lists of guesses | Hugging Face | 30 MB |
| 2 | The gate | built from the 20 numbers in `gate/simple_semscore.json` | instant |
| 3 | The corrector's adapter (our trained Judge-Editor) | [Hugging Face](https://huggingface.co/kim-a-chen/judge-editor-qwen2.5-3b-sap) | 120 MB |
| 4 | SemScore, the measure shown under each replay example | its code from GitHub, its two models from Hugging Face | 2.8 GB |
| 5 | TORGO recordings | University of Toronto | 3.6 GB |
| 6 | Lists of guesses for the TORGO clips | decoded on your machine by both recognisers | about 6 s per clip and recogniser |
| 7 | The corrector's answers | generated on your machine | about 2 s per sentence |
| 8 | The files the page reads, under `data/demo/` | written from the above | seconds |
| 9 | The page's packages | npm | a minute |

Steps 6 and 7 download the models the first time: Whisper large-v2 as released and the one tuned on Speech
Accessibility Project speech (3 GB each), and Qwen2.5-3B-Instruct, the corrector's base model (6 GB). With
SemScore's models that is about 15 GB.

**Four setups.** They differ in how much is prepared, not in what the system is.

| Command | Test set replay | Audio tabs | Time after the downloads |
|---|---|---|---|
| `setup_demo.py` (quick) | the four example sentences | the three demo clips and the three side-by-side clips | a few minutes |
| `setup_demo.py --replay` | and all 2,647 test sentences: "Another sentence from the test set" appears and draws any of them | as quick | about an hour and a half |
| `setup_demo.py --torgo` | as quick | and every sentence of the four speakers in scope: "Try other TORGO audio clips" appears | about two hours |
| `setup_demo.py --full` | as `--replay` | as `--torgo` | about three and a half hours |

The quick setup is what the presentation shows. The setups add up: what an earlier run prepared stays, so the quick
setup first and `--replay` or `--torgo` later works. The times for the three larger setups are estimates from the
time per sentence and per clip on an Apple M1 Max.

Other options:

- `--no-semscore` leaves SemScore out; the SemScore line under each replay example is then absent.
- `--retrain-gate` fits the gate again from SAP-Hypo5 instead of using the file. It scores about 32,000 sentences
  with SemScore first, about half an hour.
- `--no-audio` leaves TORGO out: the replay, and recordings you upload yourself in the New speech tests tab.
- `--torgo-archives <folder>` uses TORGO archives you already have.
- `--adapter <repository or folder>` takes the adapter from somewhere else.

## Start it

```bash
uv run python webapp/backend/main.py      # terminal 1: no models, ready in a few seconds
cd webapp/frontend && npm run dev         # terminal 2: then open http://localhost:5173
```

Started this way the backend loads no recogniser and no corrector. The replay never needs one. In the audio tabs a
clip's results appear once it has been played to its end; they come from the lists of guesses and the corrector's
answers that the setup produced with the real models, and the page marks such a result "stored list".

**Live decoding, and uploading your own recording.**

```bash
uv run python webapp/backend/main.py --live     # about 45 s to load both recognisers and the corrector
```

With `--live` each clip is decoded when asked, and "Upload an audio clip" appears at the bottom of the New speech
tests tab; it works in every setup. A clip takes about 12 to 16 seconds, because both recognisers decode it one after the other. Once the
models have been downloaded, `HF_HUB_OFFLINE=1` in front of the command starts the backend without contacting
Hugging Face.

What each part of the page means, and how to present it, is in [docs/demo.md](docs/demo.md).

## What is in this branch

```
scripts/setup_demo.py     the setup: downloads, the gate, lists of guesses, the corrector's answers, the page's files
scripts/train_gate.py     fits the gate from SAP-Hypo5 (used by --retrain-gate)
gate/simple_semscore.json the gate: six weights, the scaling of its six descriptors, its two thresholds
src/capstone/             the system: asr.py (lists of guesses from audio), features.py and gate.py (the gate),
                          corrector.py (the Judge-Editor), pipeline.py and demo.py (the decision and what is shown),
                          semscore.py (the measure), torgo.py and data.py (loading the corpora),
                          metrics.py and evaluate.py (scoring)
webapp/backend/           FastAPI: the replay and the audio tabs over src/capstone
webapp/frontend/          the page (React)
tests/                    uv run pytest
docs/demo.md              the page explained, and how to present it
data/README.md            the corpora, the measure and the models, with their terms and citations
```

## Data, models and their terms

See [data/README.md](data/README.md). In short: SAP-Hypo5 (MIT) and TORGO (free for academic, non-profit use) are
downloaded to your machine and are not redistributed here; transcripts and recordings are for showing on a screen
and should not be committed or reposted. Whisper large-v2 is MIT-licensed. Qwen2.5-3B-Instruct is under Qwen's
research licence, which makes this demo, and our adapter for it, research and non-commercial use.
