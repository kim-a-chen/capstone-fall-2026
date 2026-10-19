# Evaluation

## Baseline Metrics

Before we add the gating and correction layers, we need to establish baseline metrics. 

To do this, we start with the SAP-Hypo5 test set which will measure the performance of the speech recogniser on its own (Whisper-large-v2 fine-tuned on SAP), with no gate and no corrector. We score using the procedure in [docs/scoring.md](../../docs/scoring.md). Two numbers are given for it:

- **The recogniser's top-1**: the transcript it would deliver. This is what users get. The layers we add aim to improve this.
- **The oracle**: per utterance, the entry in its five-best list closest to the reference. This marks the ceiling of the response if we were to choose the best candidate.

Because this recogniser was fine-tuned on SAP speech, it is a strong starting point. An off-the-shelf recogniser on the same speakers would score worse, so gains measured against these numbers are conservative.

Produced by `scripts/score.py`; the full output is in `reference_numbers.json` and `reference_numbers_speaker_disjoint.json`.

## Published split (2,647 test utterances, 100 speakers)

Our normalization:

| Output | WER | 95% interval | vs top-1 (paired) | Fixed | Broken |
|---|---|---|---|---|---|
| recogniser's top-1 | 0.1358 | [0.106, 0.167] | | | |
| oracle | 0.1017 | [0.076, 0.130] | −0.034 [−0.038, −0.030] | 11.8% | 0 |

Under the paper's normalization: 0.1364 and 0.1023, and the NoErr / Err split reproduces the paper's table exactly (1,080 and 1,567 utterances, 21.98% WER on the Err rows).

A perfect selector removes a quarter of the WER and no more; the rest can only be recovered by rewriting. A corrector has to come in below 0.1358 with the paired interval below zero.

Slices of the recogniser's top-1:

| Length band | n | WER | Oracle WER |
|---|---|---|---|
| 4 words or fewer | 30 | 0.508 | 0.364 |
| 5 to 6 | 131 | 0.255 | 0.208 |
| 7 to 9 | 372 | 0.175 | 0.130 |
| 10 to 13 | 715 | 0.146 | 0.111 |
| 14 to 18 | 692 | 0.123 | 0.095 |
| 19 to 24 | 442 | 0.113 | 0.084 |
| 25 or more | 265 | 0.138 | 0.098 |

| Prompt kind | n | WER | Oracle WER |
|---|---|---|---|
| spontaneous | 1,018 | 0.160 | 0.121 |
| read, shared across speakers | 582 | 0.159 | 0.120 |
| read, one speaker | 1,047 | 0.093 | 0.068 |

Per-speaker WER: median 0.100, quartiles 0.053 and 0.222, 90th percentile 0.439.

Holding back the utterances the recogniser is least sure of by its own score, with no model: WER 0.084 on the delivered 80%, 0.062 on the delivered 50%. A model that decides when to abstain has to beat that at the same coverage.

## Speaker-disjoint protocol (1,488 test utterances, 50 speakers)

| Output | WER | 95% interval | vs top-1 (paired) |
|---|---|---|---|
| recogniser's top-1 | 0.1159 | [0.086, 0.158] | |
| oracle | 0.0860 | [0.059, 0.124] | −0.030 [−0.035, −0.025] |

Top-1 with the least confident held back by raw score: 0.071 at 80% coverage, 0.054 at 50%. The held-out speakers happen to be easier than the published test set as a whole; that is the speaker-mix effect the intervals measure. Numbers are compared within a protocol, never across.