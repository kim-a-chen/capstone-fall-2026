# How a model is scored

We will be developing a few different models to add to our corrective layer. Every model's otuputs need to be scored similarly so the numbers are comparable with each other and with teh SAP-Hypo5 paper. 

## Scoring your outputs

Write one row per test utterance with the utterance's `fname` as `id` and your model's transcript as `output`,
as JSON lines:

```python
rows.append({"id": sample["fname"], "output": pred_text})
Path("my_model.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
```

Then, from the repository root:

```bash
uv run python scripts/score.py --outputs my_model.jsonl --name my_model --out results/evaluation/my_model.json
uv run python scripts/score.py --outputs my_model.jsonl --name my_model --protocol speaker-disjoint --out results/evaluation/my_model_speaker_disjoint.json
```

The file must cover every test utterance of the chosen protocol (2,647 under `published`, 1,488 under `speaker-disjoint`); the script refuses a partial file rather than scoring it silently. Results go to the JSON file named by `--out` and the main table prints to the terminal; give `--out`, because without it the script writes to the reference-numbers file below. Several `--outputs` files can be scored in one run, each with its own `--name`.

Without `--outputs` the same command scores only what the dataset already holds, the recogniser's top-1 and the oracle, and writes the reference numbers every model is read against ([report/evaluation.md](../report/evaluation.md)):

```bash
uv run python scripts/score.py                               # results/evaluation/reference_numbers.json
uv run python scripts/score.py --protocol speaker-disjoint   # results/evaluation/reference_numbers_speaker_disjoint.json
```

Both take about two minutes; `--no-meaning-errors` skips the meaning-error flags (and the need for spaCy's model).

## What is reported, and what each number means

For your outputs, and for the two references, under our normalization and the paper's (apostrophes kept):

- **WER**: word errors divided by reference words. The errors are the substitutions, deletions and insertions found by aligning a transcript to its reference; the denominator is the reference's word count, not the transcript's, so dropping words does not help, and a transcript that inserts many words can score above 1. The set-level number is pooled: all errors across the 2,647 utterances are summed, all reference words are summed, and the two are divided once, so 0.1358 means about 13.6 of every 100 reference words are wrong. This weights long utterances more than short ones, matching how many words a listener hears wrong. The other view, how many utterances have something wrong at all, is the exact-match rate (49% of test utterances are exactly right) and the per-utterance counts in fixed, broken, improved and worsened below.
- **vs top-1, paired**: the difference in WER from the recogniser's output, with a 95% interval from resampling whole speakers 1,000 times. Both are scored on the same resample each time, so the interval is about the model, not about which speakers were drawn. A gain is real when the interval excludes zero.
- **Fixed / broken**: utterances your model turned from wrong to exactly right, and from exactly right to wrong. WER alone does not capture this.
- **Improved / worsened**: utterances whose WER went down or up.
- **Oracle gap captured**: how much of the distance from top-1 to the oracle your model closed. Above 1 means it beat the best entry in the list, which only rewriting can do.
- **NoErr / Err**: the paper's split of the test set into utterances the recogniser got exactly right and the rest, with WER on each. Your WER on the NoErr rows is damage done to transcripts that were already right.
- **Slices**: the same numbers by utterance-length band, by prompt kind (spontaneous, read by one speaker, read by several) and per speaker, because the EDA found that these groups fail differently.

## Why whole speakers are resampled

The test set has 2,647 utterances but only 100 speakers, and utterances from one speaker share a voice and a difficulty, so the effective sample size is 100. Per-speaker WER runs from 3% to over 40%. Resampling speakers with replacement, so some count twice and some not at all, imitates drawing a different 100 speakers from the same population; the spread of WER across 1,000 such resamples is the interval. Resampling utterances instead would treat the 2,647 as independent and give an interval far too narrow.

## Normalization

Text is normalized identically on both sides before comparison: lowercase, apostrophes dropped, other punctuation replaced by a space (`capstone.metrics.normalize`). The paper keeps apostrophes; `normalize_zheng` reproduces its policy, and every result is reported under both. On the recogniser's output the two differ by under a tenth of a point. They differ more on model output that emits contractions, which is why both are kept.

## Split protocols

The published dev and test splits share 93 speakers, so a model validated on dev has seen most test speakers. Two protocols are available (`capstone.data.assign_split`):

- **published** (default): the dataset's own splits. Comparable with the paper.
- **speaker-disjoint**: train unchanged; the 101 dev-and-test speakers re-divided into 50 held-out test speakers and 51 dev speakers, none on both sides. `scripts/export_splits.py` writes it as files in the dataset's own format, so a model can be trained and validated on it with any loader (see `data/README.md`).

Validation does not change a model's weights, but decisions made from it do: which checkpoint to keep, when to stop, which hyperparameters to use. Under the speaker-disjoint protocol those decisions are made on speakers who are not in the test set. Numbers are compared within a protocol, never across: the two test sets contain different speakers.

## Code Example

```python
from capstone.data import load_sap_all, assign_split
from capstone.evaluate import evaluate, per_utterance, by_group, speaker_bootstrap, wer_stat, read_outputs

rows = load_sap_all()
rows["split"] = assign_split(rows, "speaker-disjoint")
test = rows[rows.split == "test"].reset_index(drop=True)
outputs = read_outputs("my_model.jsonl", test)         # aligned to test rows by id
evaluate(test, outputs)                                 # summary numbers, our normalization
f = per_utterance(test, outputs)                        # one row per utterance
by_group(f, test.speaker_id)                            # the summary per speaker
speaker_bootstrap(test.speaker_id, wer_stat(f))         # intervals, incl. the paired difference vs top-1
```

A new per-utterance measure is a function `(outputs_normalized, refs_normalized) -> array` passed as `flags=`; it is reported as a rate for top-1 and for your output, plus how often your output removed or introduced it.
