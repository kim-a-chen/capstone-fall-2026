# Gate results

How well each gate decides what to hold back, on the SAP-Hypo5 test set under both split protocols. What the gate is
and how it is trained and judged is in [docs/gate.md](../docs/gate.md).

## Simple gate, trained to predict a wrong transcript

Logistic regression on the six N-best descriptors, label "top transcript is wrong", fit on train, abstain threshold
chosen on dev at 80% coverage. The comparison is the recogniser's own score used the same way.

| | Published split (2,647 utt, 100 spk) | Speaker-disjoint (1,488 utt, 50 spk) |
|---|---|---|
| AUROC, gate | 0.863 [0.841, 0.883] | 0.867 [0.838, 0.894] |
| AUROC, raw score | 0.691 [0.648, 0.727] | 0.667 [0.613, 0.724] |
| WER delivered at 80%, gate | 0.076 [0.060, 0.096] | 0.065 [0.046, 0.089] |
| WER delivered at 80%, raw score | 0.084 [0.069, 0.104] | 0.071 [0.056, 0.096] |
| gate minus raw at 80% (paired) | −0.008 [−0.012, −0.005] | −0.006 [−0.013, −0.003] |
| WER delivered at 50%, gate / raw | 0.041 / 0.062 | 0.032 / 0.054 |
| Coverage reached by the dev threshold | 0.798 | 0.854 |
| Decisions on test (pass / correct / abstain) | 1,148 / 965 / 534 | 690 / 581 / 217 |
| Calibration error | 0.032 | 0.023 |

For reference, delivering everything gives WER 0.136 on the published test set and 0.116 on the held-out speakers.

The gate ranks wrong transcripts far better than the recogniser's own confidence does: AUROC 0.86
against 0.69, and the gap's interval is nowhere near zero. Turned into a decision, that is worth about a point of WER
on the delivered 80% (0.076 against 0.084) and two points at 50%, with the paired interval clear of zero under both
protocols. The gain over the raw score is real but modest, because the raw score already removes a third of the WER
by holding back 20%; most of what the gate adds is knowing which fluent, confidently scored transcripts are wrong.

The dev-chosen threshold transfers well under the published protocol (0.798 coverage against a 0.80 target) and
loosely under the speaker-disjoint one (0.854), where the 50 held-out speakers happen to be easier than the dev
speakers. The 965 "correct" decisions are the utterances a corrector would see; nothing is sent anywhere yet.

**What this gate does not know.** It is trained to spot any difference from the reference, so a dropped "the" and
a swapped name count the same. The next section retrains it on the meaning-error measure.

## Simple gate, trained to predict a meaning error

Same model and features, label "the top transcript carries a meaning error" ([docs/meaning_errors.md](../docs/meaning_errors.md)),
threshold again at 80% coverage on dev. Compared with the raw score and with the gate above, on the same test rows
and the same speaker resamples.

| | Published split | Speaker-disjoint |
|---|---|---|
| AUROC for meaning error: this gate / wrong-label gate / raw score | 0.860 / 0.858 / 0.735 | 0.865 / 0.863 / 0.719 |
| AUROC for silent meaning error: this gate / wrong-label gate / raw score | 0.615 / 0.623 / 0.479 | 0.649 / 0.659 / 0.468 |
| Meaning errors delivered at 80%: this gate / wrong-label gate / raw score | 0.315 / 0.316 / 0.346 | 0.287 / 0.290 / 0.325 |
| this gate minus raw score, meaning errors at 80% (paired) | −0.031 [−0.045, −0.016] | −0.039 [−0.059, −0.013] |
| this gate minus wrong-label gate, meaning errors at 80% (paired) | −0.0005 [−0.005, +0.002] | −0.003 [−0.009, +0.002] |
| Silent meaning errors delivered at 80%: this gate / wrong-label gate / raw score | 0.212 / 0.207 / 0.232 | 0.204 / 0.198 / 0.234 |
| WER delivered at 80%: this gate / wrong-label gate / raw score | 0.075 / 0.076 / 0.084 | 0.064 / 0.065 / 0.071 |
| Coverage reached by the dev threshold | 0.802 | 0.851 |

For reference, delivering everything gives a meaning-error rate of 0.438 on the published test set and 0.413 on the
held-out speakers.

Either gate removes about 3 points of meaning errors from what is delivered at 80% coverage compared
with holding back by the recogniser's own score (0.315 against 0.346), with the paired interval clear of zero under
both protocols. That is the result that matters: a gate built from the list's shape delivers fewer meaning errors
than the recogniser's confidence can. Training on the meaning-error label itself changes nothing measurable: the two
gates are within half a point of each other on every row, and the intervals of their differences straddle zero.
With these six descriptors, "likely wrong" and "likely to change the meaning" are the same signal.

**What neither gate sees.** Silent meaning errors, the fluent nearly-right transcripts, are ranked at AUROC 0.61 to
0.66 by either gate, and holding back 20% leaves their rate at 0.21 against 0.21 with nothing held back. The list's
shape says little about them, and the raw score ranks them below chance. More features are the next thing to try
(the final gate, below); the signal the design counts on after that is the corrector's own disagreement with the
transcript, which needs corrector outputs.

## Final gate: boosted model on all reviewed descriptors

Gradient boosting with isotonic calibration on speaker-grouped folds, label "meaning error", on eleven descriptors of
the hypothesis list: the six the simple gate uses (distinct hypotheses, top-1 score, score spread, score entropy, mean
pairwise WER between distinct hypotheses, top-1 length) and five that describe where the distinct hypotheses disagree
(spread of their lengths, mean character distance between them, the share of top-1 words that another hypothesis
disputes, how many of those are content words, and how disputed the most disputed content word is). The inputs are
described in full in [docs/gate.md](../docs/gate.md). A score-free variant, the same model without the two
score-based descriptors, is the fallback for recognisers that expose no scores.

| | Published split | Speaker-disjoint |
|---|---|---|
| AUROC for meaning error: final / simple / score-free / raw | 0.882 / 0.860 / 0.857 / 0.735 | 0.879 / 0.865 / 0.854 / 0.719 |
| AUROC for silent meaning error: final / simple / score-free | 0.636 / 0.615 / 0.635 | 0.669 / 0.649 / 0.666 |
| Meaning errors delivered at 80%: final / simple / score-free / raw | 0.310 / 0.315 / 0.323 / 0.346 | 0.285 / 0.287 / 0.297 / 0.325 |
| final minus simple, meaning errors at 80% (paired, test) | −0.005 [−0.009, +0.001] | −0.002 [−0.010, +0.005] |
| final minus raw, meaning errors at 80% (paired, test) | −0.036 [−0.050, −0.020] | −0.040 [−0.066, −0.014] |
| WER delivered at 80%: final / simple / score-free / raw | 0.073 / 0.075 / 0.081 / 0.084 | 0.062 / 0.064 / 0.065 / 0.071 |
| Coverage reached by the dev threshold | 0.799 | 0.841 |
| Calibration error | 0.021 | 0.028 |

**How the final model was chosen.** The selection criteria were set before any results were looked at, and applied
on dev rows rather than test: the gate that delivers fewer meaning errors at 80% coverage on the speaker-disjoint dev
speakers wins, and if the paired interval of the difference includes zero the two are tied and the simpler model is
kept ([final.json](../results/gate/final.json)). On those 2,004 dev utterances from 51 speakers the boosted
gate delivers 0.316 against the simple gate's 0.323, a difference of −0.007 with interval [−0.016, −0.002]. Clear of
zero, so the boosted gate is final. The score-free variant against the simple gate is +0.009 [−0.006, +0.016], a tie.

The final gate ranks meaning errors better than the simple one by a margin the intervals support
(AUROC 0.88 against 0.86), and on dev that translates into fewer meaning errors delivered. On test the gain is half a
point and its interval touches zero, which is what the working repo also found with this model family. The gain
that matters is unchanged: either gate delivers 3.5 to 4 points fewer meaning errors at 80% coverage than the
recogniser's own confidence, under both protocols, with intervals well clear of zero.

**What it leaves open.** Silent meaning errors are still ranked at only 0.64 to 0.67, and the delivered silent rate
barely moves at 80% coverage. Eleven descriptors of the list's shape are near what that signal can give. The next
source of information is the corrector's own disagreement with the top transcript, which needs a corrector's outputs
to measure; with those in hand, the gate can be refit with that signal as a twelfth input and compared against this
one by the same rule. The route threshold (0.5) also waits for a corrector to tune against.

## Files (under `results/gate/`)

| File | What it is |
|---|---|
| `simple_wrong_<protocol>.json` | the simple gate trained to predict a wrong transcript |
| `simple_meaning_error_<protocol>.json` | the simple gate trained to predict a meaning error |
| `boosted_meaning_error_<protocol>.json` | the final gate |
| `boosted_meaning_error_scorefree_<protocol>.json` | the score-free fallback |
| `scores/scores_boosted_meaning_error_<protocol>.jsonl` | the final gate's score and decision for every test utterance, keyed by `id` |
| `final.json` | the model-selection rule, the dev numbers, and which gate is final |
