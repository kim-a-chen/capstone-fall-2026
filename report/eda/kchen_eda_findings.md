# EDA findings

Overview of the findings from the text-only datasets. Findings were produced by `notebooks/kchen_sap_hypo5_eda.ipynb` or `notebooks/kchen_hyporadise_eda.ipynb` and saved in
`eda_numbers.json` and `hp_eda_numbers.json` beside this page. The figures shown are the notebooks' own, from `figures/`.

## SAP-Hypo5 (primary: dysarthric speech, 5-best lists from a Whisper fine-tuned on SAP)

**Data integrity.** 31,123 / 845 / 2,647 utterances in train / dev / test from 801 speakers. The filename
fields are undocumented but pass two tests: the first field behaves as a speaker id (0 speakers shared between
train and dev or test, where chance would give about 700) and the second as a prompt id (transcripts under
one id have median word overlap 0.80 against 0.04 for random pairs). Dev and test share 93 speakers, so dev
is not an independent check for unseen speakers. Speakers contribute unequally (most 40 to 75 utterances,
some over 100), so the speaker is the unit to report and resample over.

![Utterances per speaker and reference length](figures/sap_01_counts.png)
*Left: utterances per train speaker. Right: reference length in words.*

**What a 5-best list contains.** 29% of train lists hold a single distinct string and 22% hold five; the
duplicates are padding. Top-1 always has the highest score, but only 62% of lists are fully score-sorted.
Normalization (case, punctuation, apostrophes) changes exact-match by only 0.3 points.

![Distinct hypotheses per list and top-1 score](figures/sap_01_nbest_shape.png)
*Left: distinct hypotheses per 5-best list, by split. Right: distribution of the top-1 score.*

**Baseline.** Top-1 corpus WER is 0.120 train, 0.134 dev, 0.136 test. Half of utterances are exactly right
(49%) and 6% have WER above 0.5. Errors are 56% substitutions, 29% deletions, 15% insertions. WER by length
is U-shaped: worst for utterances of 5 words or fewer (about 0.3), best at 14 to 20 words (about 0.10).

![Baseline WER](figures/sap_02_baseline.png)
*Left: per-utterance top-1 WER on train. Middle: error composition per split. Right: corpus WER by reference length.*

**Is the answer already in the list?** On test, 41% of utterances are right, 12% could be fixed by picking
another list item, and 47% are wrong in every candidate. A perfect selector would cut test WER from 0.136 to
0.102 (25% relative). Headroom exists only in diverse lists. So selection alone is bounded; most of the
remaining error can only be fixed by writing text that is not in the list.

![Oracle headroom](figures/sap_03_oracle.png)
*Left: already right / fixable by selection / wrong everywhere, per split. Middle: rank of the best hypothesis when top-1 is wrong. Right: top-1 and oracle WER by number of distinct hypotheses.*

**Error types.** The most frequent substitutions, deletions and insertions are function words, but content
words are wrong at a higher rate per token (0.126 against 0.082). 0.27% of train utterances are fluent,
confidently scored and have WER at or above 0.3: rare, but these are the cases a listener cannot detect.
Truncation and run-on are rare (under 1% each).

**Per-speaker difficulty.** Per-speaker WER is heavily skewed: median 7.5%, upper quartile 17%, tail above
100%. For the easiest third of speakers 72% of transcripts are already right; for the hardest third 70% are
wrong in every candidate. This is difficulty for this recogniser, not clinical severity, which the data does
not label.

![Per-speaker difficulty](figures/sap_05_speaker_difficulty.png)
*Left: per-speaker top-1 WER on train, median dashed. Right: top-1 and oracle WER by difficulty third.*

**Prompt kinds and leakage.** 43% of utterances are sentences read by one speaker, 37% spontaneous answers to
shared open prompts, 19% shared read sentences. Spontaneous answers are longer and harder (test WER 0.160
against 0.093 for one-speaker read sentences). Only 0.2% of test references appear verbatim in train.

## HyPoradise-v0 (typical speech, 5-best lists over ten corpora, 297k rows)

SAP sits in the middle of the range on top-1 WER (0.120): LibriSpeech-derived corpora are near-perfect
(below 0.04), read speech is at 0.07 to 0.08, and noisy or conversational speech is at 0.15 to 0.25. CORAAL's
near-zero exact-match rate is a transcription-convention mismatch (65% of its errors are deletions of fillers
and restarts), not recognition failure. No single corpus matches SAP's error mix, but the pool together covers
every error type SAP has. Only `wsj_score` and `atis` carry scores, and the LibriSpeech lists never collapse,
so HyPoradise cannot teach anything about N-best shape as a confidence signal. Recommended pool for text
correction examples: `wsj_score, td3, swbd, cv, lrs2, chime4` (about 230k rows) plus a slice of `other_500` as
already-correct examples; drop `atis` (narrow vocabulary, 56% SAP token coverage) and `coraal`.

![HyPoradise inventory](figures/hp_01_inventory.png)
*Top-1 and oracle WER per sub-corpus with SAP-Hypo5 train in bold, and mean distinct hypotheses per list.*

![Length and error mix](figures/hp_03_length_and_mix.png)
*Reference length and error composition per sub-corpus, SAP included.*

![WER CDF](figures/hp_03_wer_cdf.png)
*Cumulative distribution of per-utterance top-1 WER; SAP-Hypo5 in black.*

## What this suggests for the project design

- Leaving the transcript alone must be the default: half of all utterances are already right.
- Decisions have to be per utterance and reported per speaker, because the average mixes a large easy group
  with a small badly wrong one.
- Selecting from the list is bounded at a 25% relative gain; the larger share of error needs rewriting, which
  also carries the risk of inventing content.
- The recogniser's score is informative but cannot certify a transcript; list collapse is a second signal that
  depends on how the list was built.
- SAP's scores and list shapes have to be learned from SAP; HyPoradise serves only as a pool of correction
  examples.
