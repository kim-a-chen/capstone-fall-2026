# Data

This project uses three datasets. We do not include the datasets as they are large, and each is released for academic
use with its own terms and a citation requirement. Run the commands below from the repository root to populate
this folder on your own machine. Everything under `data/` except this file is git-ignored.

## Expected layout

```
data/
  SAP-Hypo5/        dysarthric speech from the Speech Accessibility Project: 5-best ASR hypotheses,
                    scores and the reference transcript per utterance (train / dev / test)   -- primary set
  HyPoradise-v0/    typical speech: 5-best hypotheses and reference, one file per sub-corpus
                    (train / test)                                                           -- corrector pretraining
  TORGO/            multi-word audio from speakers with dysarthria and matched controls,
                    with prompts, one folder per speaker                                     -- held-out test
```

## SAP-Hypo5 and HyPoradise-v0 (Hugging Face)

Both are text-only and small (about 30 MB and 370 MB). They are fetched with the Hugging Face CLI,
which `uv sync` installs (see the Setup section of the root README):

```bash
uv run hf download xiuwenz2/SAP-Hypo5 --repo-type dataset --local-dir data/SAP-Hypo5
uv run hf download PeacefulData/HyPoradise-v0 --repo-type dataset --local-dir data/HyPoradise-v0
```

- **SAP-Hypo5**: https://huggingface.co/datasets/xiuwenz2/SAP-Hypo5. MIT licence. The
  hypotheses derive from the Speech Accessibility Project (University of Illinois); see the card for the
  challenge paper to cite and for the project's own terms.
- **HyPoradise-v0**: https://huggingface.co/datasets/PeacefulData/HyPoradise-v0. MIT licence. Cite Chen et al.,
  "HyPoradise: An Open Baseline for Generative Speech Recognition with Large Language Models", NeurIPS 2023.

## Speaker-disjoint split of SAP-Hypo5 (derived, optional)

SAP-Hypo5's dev and test splits share 93 speakers, so a model validated on dev has seen most of the test
speakers. As an alternative protocol, the loaders can keep train as is and re-divide the dev and test speakers
so that none is on both sides (`capstone.data.assign_split`, protocol `speaker-disjoint`: 50 held-out test
speakers, the rest dev). To train or validate on that split outside this code, write it out in SAP-Hypo5's own
file format:

```bash
uv run python scripts/export_splits.py        # writes data/SAP-Hypo5-speaker-disjoint/{train,dev,test}.json
```

The published split stays the default and is what comparisons with the paper use. Whichever protocol a result
was produced under is stated with it.

## TORGO (University of Toronto)

TORGO is audio and is distributed as four archives from the University of Toronto, about 9.6 GB compressed and
18 GB unpacked. Download and unpack them into `data/TORGO/`:

```bash
mkdir -p data/TORGO
BASE=https://www.cs.toronto.edu/~complingweb/data/TORGO
curl -L -o data/TORGO/F.tar.bz2  $BASE/F.tar.bz2     # females with dysarthria   (1.1 GB)
curl -L -o data/TORGO/FC.tar.bz2 $BASE/FC.tar.bz2    # female controls           (2.5 GB)
curl -L -o data/TORGO/M.tar.bz2  $BASE/M.tar.bz2     # males with dysarthria     (2.5 GB)
curl -L -o data/TORGO/MC.tar.bz2 $BASE/MC.tar.bz2    # male controls             (3.4 GB)
for f in F FC M MC; do tar -xjf data/TORGO/$f.tar.bz2 -C data/TORGO; done
```

Unpacked, the layout is one folder per speaker (`F01`, `FC01`, `M01`, `MC01`, ...), each with `Session*/`
folders containing `wav_arrayMic/`, `wav_headMic/` (16 kHz mono WAV) and `prompts/` (one transcript file per
utterance). The database page, with documentation and errata, is
https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html.

Terms: use is free for academic, non-profit purposes, the data are provided as-is, and any publication must cite
at least one of:

- Rudzicz, F., Namasivayam, A. K., Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from
  speakers with dysarthria. *Language Resources and Evaluation*, 46(4), 523–541. (The database description.)
- Rudzicz, F., Hirst, G., Van Lieshout, P. (2012). Vocal tract representation in the recognition of cerebral
  palsied speech. *JSLHR*, 55(4), 1190–1207.
- Rudzicz, F. (2012). Using articulatory likelihoods in the recognition of dysarthric speech. *Speech
  Communication*, 54(3), 430–444.

An unofficial Hugging Face mirror, `abnerh/TORGO-database` (Parquet, about 1.6 GB), holds only the short-word
and restricted-sentence subset; it is convenient for a first look but is not the full database.
