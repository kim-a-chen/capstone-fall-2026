# Meaning Errors Research

## Related work

There seems to be agreement that WER is not a robust way to measure whether a listener understood what was said. The challenge comes from what measurement is able to do this:

| Work | What it does | What it lacks for our question | What we took |
|---|---|---|---|
| Zheng et al. 2025, SAP-Hypo5 paper | Scores correctors on SAP by WER plus sentence-level similarity: BERTScore, an entailment score (MENLI), an embedding distance, and intent and slot accuracy from task models | Corpus averages. A corrector can improve every one of them while introducing new meaning errors in individual utterances; no per-utterance count of errors fixed and introduced | The comparability conventions (their normalization and NoErr / Err split) |
| Phukon, Zheng, Hasegawa-Johnson 2025, SemScore | A per-utterance composite of entailment, BERTScore and a phonetic similarity, with weights fitted to six annotators' ratings of 100 SAP pairs (correlation 0.89); adopted as the SAP Challenge's second metric | Continuous, no threshold, so it gives no error rate; validated older/weaker recognizers; the phonetic term scores a sound-alike wrong word as close, which is not what we need | The comparison target for our definition (below); this is a human-validated meaning measure for SAP, so we're not creating something entirely |
| Hernandez et al. 2025, confidence-guided correction | Counts "harmful corrections" by an LLM corrector on disordered speech | "Harmful" there means the correction lowered accuracy. Our scoring counts that too, as broken and worsened utterances; what it does not ask is whether the meaning changed, which can happen while accuracy improves | A metric should positively weight correct fixes, and negatively weight newly introduced mistakes |
| Parulekar and Jyothi 2025, LASER | An LLM rubric that penalises meaning-altering errors and forgives minor ones; 94% agreement with humans on Hindi | Typical speech; needs an LLM in the loop; not applied to correction | Prior art for meaning-weighted scoring |
| Huang et al. 2026, RAS | A recogniser that abstains on uncertain segments, scored by a reliability metric calibrated to human preference | Typical speech; the recogniser itself is changed; segment level; no corrector | Prior art for abstention; the reason our contribution is the combination for dysarthric speech |
| Kim et al. 2021, SemDist; Rugayan et al. 2023, Aligned Semantic Distance | Embedding distance between hypothesis and reference, in the second case attributed per aligned word | Continuous; no cut; validated on typical speech and task performance, not on what misleads a listener | The idea that severity sits in particular words |
| Roy 2021, Semantic-WER | WER with hand-set importance weights, entities and sentiment words highest | No human validation | Prior art for weighting content words |
| Tobin et al. 2022, BERTScore on disordered speech | Speech pathologists rated 3,473 errors from 15 impaired speakers as meaning preserved, mostly preserved, or changed; BERTScore separates the levels far better than word accuracy | No threshold, no released labels, personalised models | The closest label scheme to ours, on the same population; support for judging by meaning |
| Frieske and Shi 2024, hallucinations | Defines a hallucination as a fluent, coherent transcript unrelated to the audio; shows WER cannot see it | Model level, no per-utterance flag | The idea behind our fluent flag: the fluent wrong sentence is the dangerous one |
| WMT21 critical error detection | A yes/no label for a translation error in a critical category: named entity, number, negation, toxicity, health or safety | Translation, not speech | The binary, category-based shape of our definition |
| Sharma et al. 2026, HATS-en | 1,000 side-by-side human preferences between two hypotheses, three votes each, texts released; WER agrees least with people and character error rate nearly matches the best semantic metrics | Typical read speech; a preference, not an error flag | One of our two human checks, and the baseline every semantic measure should beat: character error rate |
| Ufonia 2026, "WER is Unaware" | 175 doctor-patient utterance pairs, each labelled by two clinicians for impact on clinical understanding; released | Clinical consultations, typical speech | Our other human check |
| Tomanek et al. 2024 | Large language models as a proxy for human judgement of comprehensibility on disordered speech | Google-internal data and models | The design for a rater check we have not yet run |

## What we built from it

The shape of the definition comes from WMT21's critical-error categories and Tobin et al.'s three levels: a yes/no flag per utterance, raised when a word that carries meaning changed. Which words carry meaning is decided by part-of-speech tags, after Roy and the aligned-distance work. The fluent-length flag comes from Frieske and Shi: a fluent wrong transcript is the one a listener believes. Three kinds of edit, negation, pronoun referent and opposing preposition, were added after the SemScore comparison below showed the content-word-only version blind to them. The full definition is in [meaning_errors.md](meaning_errors.md).

## The checks

### Against the SAP Challenge's meaning score (SemScore)

Run in the working repository on 479 SAP-Hypo5 selection rows from 48 speakers, with the pass-or-fail criteria agreed before the comparison was run. It needs the SemScore checkout and its models, so it is not reproduced here; the numbers are the working repository's.

The question was whether SemScore could replace our flag, or stand beside it as a second headline. Six criteria; it failed three:

- **One-word swaps.** Among wrong transcripts, SemScore ranked silent meaning errors (a content word changed in a fluent, nearly-right sentence) at AUROC 0.44, below a coin toss. Its phonetic term carried no information at all.
- **The deletion loophole.** A transcript cut to half the reference scored *better* on SemScore than a typical fluent meaning error. A corrector could raise its score by deleting words.
- **The gate result.** The gate's margin over the recogniser's raw score, clear under our flag, disappeared under SemScore.

It passed on cost (minutes), on agreeing with our flag as a yes/no at a tuned cut (kappa 0.75), and on the cases our first version missed: it caught dropped negations and swapped pronouns and prepositions that a content-word-only definition did not. That last finding changed our definition, which gained those three kinds of edit.

### Against clinicians (PriMock57)

175 pairs of doctor-patient utterances, each labelled by two clinicians for impact on clinical understanding and resolved to none, minimal or significant. The clinicians agree with each other at kappa 0.63. Reproduced here; intervals resample the 21 calls.

| | Estimate | 95% interval |
|---|---|---|
| Any-length flag against any impact: agreement (kappa) | 0.41 | [0.33, 0.51] |
| Any-length flag: precision against any impact | 0.55 | [0.47, 0.63] |
| Any-length flag: recall on significant impact | 0.98 (47 of 48) | [0.93, 1.00] |
| AUROC for ranking impactful pairs: meaning-edit count | 0.81 | [0.76, 0.87] |
| AUROC: character error rate | 0.60 | [0.50, 0.68] |
| AUROC: WER | 0.58 | [0.48, 0.67] |
| Meaning-edit count minus character error rate | +0.22 | [+0.13, +0.32] |

The one significant-impact pair the flag misses is an empty hypothesis for a two-word reference with no content words: a dropped utterance, which the measure treats as an omission rather than a changed meaning. The fluent-only flag finds half the impactful pairs (recall 0.51), because a third of these hypotheses are fragments outside the fluent length band.

### Against readers (HATS-en)

481 pairs of hypotheses for the same reference where three readers unanimously preferred one. Our flag is yes/no, so it is turned into a preference: the side without a fluent meaning error wins; if both or neither have one, fewer meaning edits win; otherwise character error rate decides. Reproduced here; intervals resample triplets.

| | Estimate | 95% interval |
|---|---|---|
| Fluent flag, on the 42% of pairs where exactly one side is flagged: agreement with readers | 0.57 | [0.50, 0.63] |
| Character error rate on those same pairs | 0.89 | [0.85, 0.93] |
| Full ladder on all pairs, ties counted half | 0.74 | [0.70, 0.77] |
| Character error rate on all pairs | 0.88 | [0.85, 0.91] |
| WER on all pairs | 0.83 | [0.80, 0.86] |

The whole gap sits in one place. In 85 of the 202 decided pairs, the side the fluent flag preferred still had a meaning edit; it was spared only because it was too short or too long to count as fluent. Readers preferred the fluent wrong transcript in 87% of those pairs, and the flag agreed with them in 13%. On the other 117 pairs the flag
and character error rate agree with readers equally, at 89%.

## What the checks told us, and what we decided

- **The meaning-edit count is real signal.** It ranks clinically impactful pairs far better than character error rate or WER, with the interval of the difference well clear of zero, and it catches the one-word swaps and the deletion loophole that the Challenge's own meaning score misses. That is the reason to have a per-utterance flag at all, and the reason to keep ours rather than adopt SemScore.
- **Focusing on fluent-length is incorrect.** Readers do not excuse a wrong transcript for being short or long, and a length condition hands a corrector a way to score well by deleting words. So the headline flag is the any-length meaning edit, and the fluent flag is a diagnostic for the case the product most fears.
- **The definition was incomplete and the comparison fixed it.** Negation, pronoun and preposition edits came from seeing what SemScore caught that we did not.
- **It is coarse.** Precision against clinicians is 0.55: it says a meaning changed, not how much that matters. Half the flagged pairs were judged to have no clinical impact. Results using the measure should be read with that in mind, and a corrector's fixed-and-introduced counts under it are counts of changed meanings, not of harm done.
- **It is unvalidated where it matters most.** Both human checks are on typical speech. A listener study on dysarthric utterances, or the rater check Tomanek et al. describe, is the open item.
- **It is not a new metric, and we say so.** Human-validated meaning measures exist; what is new here is counting, per utterance, the meaning errors a corrector for dysarthric speech fixes against the ones it introduces, and using that to decide when to abstain.

## Re-running the checks

The two human-label sets are small public CSV files; `data/README.md` has the download lines (pinned to a commit).
Then, from the repository root:

```bash
uv run python scripts/check_meaning_errors.py          # about a minute; writes results/meaning_errors/human_labels.json
```

Every number in the two tables above is in that file. The SemScore comparison is not reproduced here (see above).

## Files

| File | What it is |
|---|---|
| `results/meaning_errors/human_labels.json` | both human-label checks, with intervals, written by `scripts/check_meaning_errors.py` |
| `data/HATS-en/`, `data/wer-is-unaware/` | the two released label sets, fetched by the lines in `data/README.md` |
| `src/capstone/meaning_checks.py` | the loaders, the preference ladder and the two checks |
