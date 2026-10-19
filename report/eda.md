# EDA: what we found and what follows from it

Exploratory analysis of the two text-only datasets before any model is built. The detailed findings, with figures and
the numbers behind every statement, are in [kchen_eda_findings.md](kchen_eda_findings.md). This page is the short version:
the findings that matter for design, and the decisions they lead to. The decisions are proposals from the analysis; the ones the
team has adopted are reflected in [docs/design.md](../docs/design.md).

## Findings

1. **Half of the recogniser's transcripts are already right.** 49% of SAP-Hypo5 utterances are exactly correct; WER is
   0.12 on train and 0.136 on test. Errors concentrate in a tail: 6% of utterances have more than half their words wrong.
2. **Choosing a better candidate from the list is bounded.** A perfect selector would cut test WER from 0.136 to 0.102.
   47% of test utterances are wrong in every candidate, so most remaining error can only be fixed by writing new text.
3. **The list collapses often, and that is the strongest signal.** 29% of lists hold a single distinct hypothesis; the
   duplicates are padding, as the paper describes. Lists that collapse have no headroom; diverse lists carry most of it.
4. **The recogniser's score cannot certify a transcript.** Confident, fluent and badly wrong utterances exist (0.3% of
   train at WER 0.3 or more). Most errors are function-word slips, but content words are wrong at a higher rate.
5. **Difficulty varies enormously by speaker.** Median per-speaker WER is 7.5%, the upper quartile 17%, and the tail passes
   100%. For the easiest third of speakers 72% of transcripts are right; for the hardest third 70% are wrong in every
   candidate. This is difficulty for this recogniser, not clinical severity, which the data does not label.
6. **Short and long utterances fail differently.** WER is 0.39 at four words or fewer, with the largest selection
   headroom; at 25 words or more, 61% of utterances are unfixable by selection.
7. **The data mixes two tasks.** 56% of utterances answer prompts shared across speakers; spontaneous answers are longer
   and harder (test WER 0.16) than read sentences (0.09). Only 0.2% of test references appear in train.
8. **Our numbers match the paper's.** Under the paper's normalization we reproduce its test table exactly (13.64% overall,
   21.98% on utterances with errors). Our own normalization differs by under a tenth of a point.
9. **Errors are local, and list disagreement points at them coarsely.** Errors can occur anywhere, with a mild
   end-of-utterance effect. Flagging words where the candidates disagree finds 60% of error words at 42% precision, but
   cannot show deleted words (29% of errors).
10. **HyPoradise is a pool of correction examples, not a source of confidence signals.** Six of its ten sub-corpora
    resemble SAP in error rate and mix; ATIS has a narrow vocabulary and CORAAL's errors are transcript conventions. Only
    two sub-corpora carry scores.

## Decisions that follow

- **Leave the transcript alone by default.** Anything that changes text pays for every correct transcript it breaks.
- **Decide per utterance; report per speaker.** Pooled numbers hide a large easy group and a small badly wrong one.
  Intervals come from resampling speakers, not utterances.
- **A corrector must be able to rewrite, not only select.** Selection alone caps the gain at a quarter of the WER.
- **Any confidence signal must use the list, not the score alone.** The number of distinct hypotheses and their
  disagreement carry the signal; this depends on how the list is built, so it has to be learned from SAP-Hypo5.
- **One normalizer, ours, in every evaluation**, with the paper's reported alongside for comparability, and WER on the
  utterances with errors reported as well as overall.
- **Report by length band and by prompt kind** as well as pooled.
- **Pretrain any text corrector on the HyPoradise pool** `wsj_score, td3, swbd, cv, lrs2, chime4` plus a slice of
  `other_500`; drop `atis` and `coraal`. Prompts must not show scores for corpora that have none.
- **Word highlighting from list disagreement is a viable first version**, with deletions as its known blind spot.

## Files

| File | What it is |
|---|---|
| `kchen_eda_findings.md` | the detailed findings with figures |
| `results/eda/eda_numbers.json` | numbers from `notebooks/kchen_sap_hypo5_eda.ipynb` |
| `results/eda/eda_numbers_03.json` | numbers from `notebooks/kchen_sap_hypo5_errors_eda.ipynb` |
| `results/eda/hp_eda_numbers.json` | numbers from `notebooks/kchen_hyporadise_eda.ipynb` |
| `results/eda/figures/` | the notebooks' figures (`sap_*`, `sap3_*`, `hp_*`) |

To regenerate everything, from `notebooks/`:

```bash
uv run jupyter nbconvert --execute --to notebook --inplace kchen_sap_hypo5_eda.ipynb kchen_sap_hypo5_errors_eda.ipynb kchen_hyporadise_eda.ipynb
```

About five minutes in total. Notebook outputs hold aggregates only: no transcripts or speaker ids are printed.
