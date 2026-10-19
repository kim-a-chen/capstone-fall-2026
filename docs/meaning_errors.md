# Meaning errors

A per-utterance measure of whether a transcript changed what the speaker said. More detailed research can be found in [meaning_errors_evidence.md](meaning_errors_evidence.md). Code: `src/capstone/meaning.py`.

## Why WER is not enough

WER counts every wrong word the same. For the person whose speech is being transcribed, the errors are not the same. A dropped "the" leaves the message intact. A swapped name, a lost "not" or "he" for "she" changes it, and if the rest of the sentence reads fluently the listener has no reason to doubt it. The speaker is then held to something they did not say.

Our EDA on SAP-Hypo5 shows this is the common case. Among errors in transcripts with WER under 0.1, 55% are content-word substitutions; 80% are between 0.1 and 0.2. Hundreds of train utterances are fluent, confidently scored by the recogniser and incorrect, and the recogniser's own score ranks those cases worse than chance, because high confidence goes with fluency. A WER-based evaluation cannot see any of this: a corrector that fixes ten "the"s and introduces one wrong name improves WER.

The project's claim is about meaning errors reaching the listener, so it needs a measure that counts them. We define an operational definition, built from word alignments and part-of-speech tags, checked against outside human labels where such labels exist, and not validated on dysarthric speech itself. The limitations and assumptions are outlined below.

## The definition

The transcript is aligned to the reference word by word. Each run of differing words is a *region*. Within a region, words that are only different forms of the same word are paired off and ignored, as are spacing and apostrophe artifacts (made-up examples throughout; no corpus text is quoted):

| Ignored as an artifact | Example |
|---|---|
| inflection (same lemma or stem) | *she walked home* / *she was walking home* |
| compound spacing | *woodworking* / *wood working* |
| apostrophes | *dont* / *don't* |
| contraction written out | *don't go* / *do not go* |

What remains unpaired is examined for four kinds of **meaning edit**:

| Kind | What counts | Example |
|---|---|---|
| content word | an unpaired word tagged noun, proper noun, verb, adjective, adverb or number by spaCy, that is not a negation word and not on a closed-class list of 78 words (prepositions, articles, conjunctions, auxiliaries, fillers) | *saw the dentist* / *saw the doctor* |
| negation | the two sides of a region differ in polarity: one has *not*, *never*, *no*, an *n't* form or *without* (31 words and contractions), the other has none | *I don't want to go* / *I do want to go* |
| pronoun referent | a personal or possessive pronoun on each side with a different referent, over seven groups of 31 words; a case change within a referent (*he* / *him*) is not an edit | *she took her car* / *he took his car* |
| opposing preposition | one of 17 opposing pairs across the region | *back to the shop* / *back from the shop* |

The closed-class list exists because the tagger is unreliable on function words in lowercased, pre-split text; word lists decide those cases, not tags. Other preposition swaps (*on* / *under*) are not counted, because most do not change meaning.

Three flags per utterance:

- **meaning error**: at least one meaning edit, at any length. An empty output loses every content word of the reference, so it counts. **This is our main metric.**
- **fluent meaning error**: a meaning edit in an output of fluent length, 0.8 to 1.25 times the reference or within one word of it. The case a listener cannot detect by eye.
- **silent meaning error**: fluent, and WER below 0.2, so it looks nearly right by WER too. The 0.2 is a round number, not tuned.

A fourth flag, **entity edit**, marks a content edit whose reference side is a proper noun or number. It is a rough proxy and is reported but not relied on.

## Why focus on "any length"

An earlier version of the metric focused on fluency-length, reasoning that a truncated or rambling output is visibly broken and will not be believed. The checks against human readers reversed that: where the fluent flag excused a wrong transcript only because it was too short or too long, readers disagreed with it almost every time, and a system that deletes words can never produce a fluent meaning error at all, so an empty output would score zero. The any-length flag has neither problem and found all but one of the pairs clinicians rated as high impact. The numbers are in [meaning_errors_evidence.md](meaning_errors_evidence.md). The fluent flag is kept as a diagnostic because the transcript a listener believes is still the case the product worries about most.

## Limits

- **It over-flags relative to clinical impact.** Against clinicians' labels on doctor-patient transcripts it caught nearly every high-impact pair but also flagged many pairs the clinicians rated as no impact (precision about 0.55). It says a meaning changed, but doesn't distinguish severity.
- **Not all meaning edits matter equally, and fluent is not harmless.** Readers prefer a fluent wrong transcript to a garbled one; the measure does not weigh edits by consequence.
- **Not validated on dysarthric speech.** Every human check is on typical speech (clinical consultations, read speech). A listener study on SAP-type utterances would be the right check and has not been done.
- **English word lists, no grammar.** Question-word swaps (*when* / *what*) are not caught. Tense and aspect changes are treated as inflection and ignored. The closed-class and pronoun lists are English-only.
- **The entity flag is noisy**, because named-entity recognition on lowercased text is unreliable; proper-noun tags are a proxy.
- **Not a new metric.** Human-validated meaning measures exist for this task and abstention exists in speech recognition; the evidence page says which and what they cover. What is new here is counting, per utterance, the meaning errors a corrector for dysarthric speech fixes against the ones it introduces, and using that to decide when to abstain.

## How it is used

- **In scoring.** `scripts/score.py` reports, for the recogniser's output and for any model's: the rate of meaning errors, fluent meaning errors and silent meaning errors; how many the model fixed (present in the recogniser's output, absent in the model's) and introduced; the same by length band, prompt kind and speaker, with speaker-resampled intervals; and the rate among the delivered set when the least confident utterances are held back. Reference numbers: [report/evaluation.md](../report/evaluation.md).
- **In the gate.** A gate trained to predict meaning errors ranks by the risk of a meaning change rather than any change (`docs/gate.md`).
- **Fixed before any test result is looked at.** The definition is settled as written here. Any change is a new version, stated and re-run on everything, never an adjustment made after seeing how a test result came out.
- **What would change it.** A listener study on dysarthric speech; or evidence that a kind of edit, or the closed-class list, is systematically wrong for this speech.

## In code

```python
from capstone.meaning import MeaningErrors
from capstone.metrics import normalize

me = MeaningErrors()                               # loads spaCy's small English model
me.flags([normalize(h) for h in outputs], [normalize(r) for r in refs])   # DataFrame of the four flags
me.table(...)                                      # the flags plus edit counts by kind, WER, fluency
```

Pass `flags={"meaning": me.flags}` to `capstone.evaluate.evaluate` or `per_utterance` to get the rates alongside
WER, which is what `scripts/score.py` does.
