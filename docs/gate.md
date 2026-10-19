# The Gating Model

The gate is the first layer the project adds on top of the recogniser. For each utterance it looks at the recogniser's hypothesis list and estimates how likely the top transcript is to be wrong. From that score and two thresholds it makes the decision to: 
- deliver the transcript as is (**pass**)
- send it to the corrector (**correct**)
- hold it back (**abstain**). 

Code: `src/capstone/gate.py`; training and reporting: `scripts/train_gate.py`; results: [report/gate.md](../report/gate.md).

## Model Input

Inputs for the gate comes from the recogniser's own output for the utterance: the five hypotheses in the list and their scores. From those, `capstone.features` computes eleven numbers that describe the list. The reasoning behind each is below; the simple gate uses the first six, the final gate uses all eleven.

**Six descriptors from the EDA.** The exploratory analysis asked what in a hypothesis list tells you the top transcript is wrong, and these six are what it found worth measuring:

- **number of distinct hypotheses**: how many different strings the five entries hold. A list that collapses to one string means the recogniser's search found no alternative, and the EDA found this is the strongest single sign that the top transcript is right; errors concentrate in diverse lists.
- **top-1 score**: the recogniser's own confidence in its top transcript. Informative on its own, but the EDA found it cannot certify a transcript: confident, fluent, wrong transcripts exist.
- **spread of scores** across the distinct hypotheses, and **entropy of the scores** (how evenly confidence is shared among them): whether one hypothesis stands out or several look equally plausible.
- **mean pairwise WER** between the distinct hypotheses: how much the alternatives disagree with each other, without using any score.
- **length of the top transcript** in words: the EDA found WER is U-shaped in length, worst for very short utterances and rising again for long ones.

**Five more descriptors of where the hypotheses disagree.** The six above say *whether* the list is uncertain. These say *where* and *about what*, which is what distinguishes a disagreement over a filler word from one over the word that carries the meaning:

- **spread of lengths** among the distinct hypotheses (longest minus shortest, in words), and **mean character distance** between them: finer-grained disagreement than word-level WER, sensitive to near-miss spellings.
- **share of disputed words**: the fraction of top-1 words at which some other distinct hypothesis has something different.
- **number of disputed content words**: how many of those disputed words are nouns, verbs, adjectives, adverbs, proper nouns or numbers rather than function words. This needs a part-of-speech tagger (spaCy's small English model) on the top transcript.
- **how disputed the most disputed content word is**: the share of the other hypotheses that disagree on it. One content word that every alternative renders differently is a stronger warning than several that one alternative changes.

**Why two groups.** The six were the descriptors examined in the EDA notebooks, so the simple gate was built on them first to see how far they go. The five were added for the final gate because the simple gate's weakness is the fluent, nearly-right transcript with one meaning-changing word, and the six descriptors cannot locate a single word. The five are the list's own evidence about which words are in doubt.

**Score-free variant.** A different recogniser may expose scores on a different scale, or none. A variant of the gate without the two score-based descriptors (top-1 score and score spread; entropy also depends on scores) is trained alongside, so the design does not rest on one recogniser's scores.

## What the Model Predicts

Two labels are available:
- **wrong**: the top transcript is not exactly the reference after normalization; the plainest target, needing no further definition.
- **meaning error**: the top transcript carries a meaning edit ([docs/meaning_errors.md](meaning_errors.md)), so the gate ranks by the risk of a meaning change rather than any change. 

With the six list descriptors the two labels give gates that behave the same (see the results page); the distinction matters for the final gate's threshold, which is chosen to deliver the fewest meaning errors.

## Two models

- **simple**: logistic regression on standardized descriptors. The one to beat.
- **boosted**: gradient boosting, calibrated by isotonic regression on speaker-grouped folds of train, so its probabilities mean what they say on speakers it has not seen. The final gate, on all eleven descriptors.

## How the threshold is chosen

The gate is fit on the train split. Its score on the dev split of the chosen protocol sets the **abstain** threshold: the score above which the least trusted 20% of dev utterances fall (the coverage target, 80%, is a setting). The threshold is then applied unchanged to test, and the report states the coverage it actually reaches there. Choosing the threshold on dev rather than test keeps the test numbers honest; under the speaker-disjoint protocol the dev speakers are also disjoint from test, so the threshold has seen none of the test speakers.

The **route** threshold, above which an utterance goes to the corrector, is 0.5 until a corrector exists to tune it against. Utterances under four words are never routed, following the EDA finding that very short utterances are the hardest and the literature's warning that language models turn single words into phrases; they can still be
abstained on.

## How it is judged

Against the recogniser's own score used the same way, which is the reference point recorded in `report/evaluation.md`: holding back the least confident 20% by raw score. For each protocol the report gives:

- **AUROC**: how well the score ranks wrong transcripts above right ones; the raw score beside it.
- **WER of the delivered set at 80% and 50% coverage**, gate against raw score, with the paired speaker-resampled difference. A gate is useful when that difference is below zero with its interval clear of zero.
- **Coverage reached** by the dev-chosen threshold on test, and the split of decisions.
- **Calibration error**: how far the predicted probabilities are from observed rates.

## Using the output

For every test utterance the script writes a row to `results/gate/scores/scores_<tag>_<protocol>.jsonl`:

```json
{"id": "<fname>", "score": 0.91, "decision": "abstain"}
```

`id` is the utterance's `fname`, the same key the scoring pipeline uses, so gate decisions can be joined to a
corrector's outputs to score the whole layer. The trained model is saved under `models/` and reloaded with
`Gate.load(path)`; `gate.score(rows)` and `gate.decide(rows)` work on any rows that have `hyps` and `scores`.

```python
from capstone.gate import Gate
gate = Gate.load("models/boosted_meaning_error_published.joblib")   # the final gate; rebuild with scripts/train_gate.py
gate.score(rows)      # P(top transcript wrong)
gate.decide(rows)     # "pass" | "correct" | "abstain"
```
