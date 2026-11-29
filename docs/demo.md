# The demo page, and presenting it

A web page that shows, for one utterance at a time, **the recogniser alone** beside **the recogniser with our
correction layer**. The recogniser alone gives one sentence and nothing that says how close it is to what was said.
The layer says whether it is confident, uncertain or not sure, marks the words in doubt, shows the corrector's
answer, and holds the transcript back when it should.

The page has three tabs.

| Tab | When | What it shows |
|---|---|---|
| **Demo** | in the talk, after the question slide | The flow of the layer on three TORGO recordings, one per state (Confident, Uncertain, Withheld): what was said, the recogniser alone (Whisper as released), and what the layer shows. |
| **Test set replay** | for questions | The layer on the SAP-Hypo5 benchmark, one sentence at a time: four prepared development sentences, and any of the 2,647 test sentences drawn at random. This is where the benchmark results were measured. |
| **New speech tests** | for questions | The two tests on new speech: each TORGO clip under both recognisers, side by side, nothing retrained. It opens with three clips of its own, different from the Demo tab's, and any other clip can be drawn. |

The wording on the page follows the talk: "guesses" for the recogniser's candidate list, "first guess" for its top
transcript, "shown" for delivered, and the three states Confident, Uncertain and Withheld. The code and the stored
files keep their own names (`not_sure`, `hyps`, `delivered`).

The page shows what the system does and nothing else: no result tables. Setting it up and starting it is in the
[README](../README.md).

Code: `webapp/backend` (FastAPI) and `webapp/frontend` (React), both thin: what is shown for an utterance is built
in `src/capstone/demo.py`, and the list from audio in `src/capstone/asr.py`.

## What the page shows for an utterance

**Recogniser alone**: the first entry of the recogniser's candidate list.

**With the correction layer**, from the SemScore the gate predicts for the top transcript (how close it expects that
transcript to be to what was said, 0 to 1):

| State | When | What is shown |
|---|---|---|
| Confident | the prediction is 0.85 or more (0.849) | the transcript |
| Uncertain | it is below that | the transcript with the words in doubt marked: the words some other candidate disagrees with |
| Withheld (`not_sure` in the code) | it is below 0.71 (0.712) | no transcript |

The two lines are the gate's own thresholds, set on dev rows so that the fifth of utterances with the lowest predictions is withheld
and the next fifth is labelled uncertain; `data/demo/config.json` holds them as the gate stores them (one minus
the prediction: 0.151 and 0.288). Every utterance of four or more words that is not withheld goes to the
corrector, and the corrector's answer is what is delivered; when it differs from the recogniser's transcript the card
says "Corrected" and shows what the recogniser had. The same thresholds are used for the replay and for audio.

The page reads top to bottom, and all three rows are on screen at once: what was said, the recogniser's transcript
("Recogniser alone"), and what is shown with the layer ("With our layer": the state, and the transcript unless it is
withheld). The talk's first demo uses only these rows; how the layer works is explained on the slides that follow,
with the same sentences.

"Show the steps", a link under the rows, opens how the layer got there, for questions:

1. **The recogniser's candidates**: the distinct candidates, best first, with the recogniser's own scores. This
   list is all the layer reads.
2. **The gate**: the SemScore it predicts for the top transcript, on a 0 to 1 bar with the two lines it is compared
   against (withheld below, uncertain below), and its decision: send to the corrector, or withhold. An utterance
   under four words that is not withheld is delivered as the recogniser gave it.
3. **The corrector**: its answer and whether it kept the top transcript, chose another candidate or wrote its own;
   or "Not asked".

On the replay the steps also say whether the delivered text is exactly what was said, and give the SemScore of the
recogniser's transcript and of the delivered one. SemScore needs to know what was said, so it is not shown for audio.
From audio with `--live`, each step also shows how long it took.

## The examples

The setup (`scripts/setup_demo.py`) writes what the page reads under `data/demo/`, which is git-ignored.

| File | What it is | Written by |
|---|---|---|
| `sap_showcase.jsonl` | the four example sentences of the replay (development sentences): each with its list, the gate's score, the corrector's answer, SemScore and exact match for the recogniser's transcript and the delivered one | every setup |
| `torgo_clips.json`, `torgo_test_clips.json` | the three clips of the Demo tab and the three the New speech tests tab opens with, each with its list and the corrector's answer under both recognisers | every setup |
| `sap_replay.jsonl` | every test sentence that can be drawn, in the same form as the examples | `--replay`, `--full` |
| `sap_showcase_candidates.json` | up to twenty test sentences of each of four kinds, for choosing a different example | `--replay`, `--full` |
| `torgo_pool.json` | every other clip of the mild and moderate speakers, for "Try other TORGO audio clips" | `--torgo`, `--full` |
| `config.json` | the gate's thresholds and the examples | every setup |

With `--replay` the setup prints, as a check that the replay rows are the evaluated system, the mean SemScore of
the transcripts delivered when the least trusted fifth is withheld. The project's result is 0.824 for the recogniser
alone with nothing withheld, 0.892 withheld by the recogniser's own score, 0.902 with the gate, and 0.920 with gate
and corrector. The corrector's answers are generated on your machine, so the last figure can differ slightly.

Sentences delivered as uncertain with no word marked are left out of what can be drawn. They are uncertain because
the gate's prediction is low, but the other candidates only add words (or there is a single candidate), so no
delivered word is disputed and there is nothing on screen to point at. TORGO recordings shorter than half a second
are left out too: they hold no speech, and a recogniser given one writes a stock phrase.

**The four utterances the replay is presented with.** One per state, and one more where the corrector writes
wording of its own, fixed in `scripts/setup_demo.py`
(`SHOWCASE`) so every setup shows the same ones. They are the development sentences the talk's
slides use for the three states, the gate and the corrector, so the demo and the explanation that follows it show
the same sentences. Test sentences are not written on slides, which is why the presented examples are development
sentences; the sentences that can be drawn at random are the test set. The buttons are numbered and not labelled,
so the outcome is not given away.

| Button | What happens |
|---|---|
| Example 1 | A request to change the temperature. The recogniser has it right, with one distinct candidate. Predicted SemScore 0.87: Confident, and the corrector returns it unchanged. |
| Example 2 | A request to play a song, with the artist's name misheard. Predicted 0.79, between the two lines: Uncertain. The corrector returns the third candidate, which is exactly what was said (SemScore 0.77 for the recogniser alone, 1.00 with the layer), and the two words of the name are marked because the candidates disagree on them. |
| Example 3 | A sentence about a bedtime story. The recogniser gives two candidates, and both have an extra word. Predicted 0.97: Confident. The corrector returns wording of its own, in neither candidate, which is exactly what was said (SemScore 0.83 for the recogniser alone, 1.00 with the layer). |
| Example 4 | A seven-word sentence. Five candidates that differ in most words, predicted 0.50, below the 0.71 line: withheld, and no transcript is shown. |

To use another, change its id in `SHOWCASE` to that of a development or test sentence and run the setup again
(`sap_showcase_candidates.json` lists test sentences); the setup stops if the layer does not put the sentence in
that state.

**The three clips the Demo tab is presented with.** Fixed in `scripts/setup_demo.py` (`TORGO_SHOWCASE`), in the
order shown, so every setup shows the same ones. They were chosen by reading what the layer does with
each under both recognisers; listen to them before presenting.

One clip per state, each in the same state under both recognisers, so the two columns on the page tell the same
story.

| Clip | Speaker | Test 1: tuned on SAP speech | Test 2: off the shelf |
|---|---|---|---|
| 1 | mild | Right. Confident, and the corrector keeps it. | Right. Confident, and the corrector keeps it. |
| 2 | moderate | One word misheard. Uncertain; the corrector puts the word right, and it is among the marked words. | The same word misheard. Uncertain; the corrector puts the word right, and it is the one marked word. |
| 3 | moderate | A short sentence, wrong. Withheld. | A different wrong sentence of about the right length. Withheld. |

These three show what the layer does in each state. They were picked because the layer does the right thing on
each; on TORGO as a whole the corrector and the gate showed no measurable gain, so present them as what the steps
look like, not as how often they happen.

**The three clips the New speech tests tab opens with.** Fixed in `scripts/setup_demo.py` (`TORGO_TESTS_SHOWCASE`),
written to `torgo_test_clips.json`. They are different clips from the Demo tab's, so that tab does not repeat the
demo if it has to be shown.

| Clip | Test 1: tuned on SAP speech | Test 2: off the shelf |
|---|---|---|
| 1 | One word misheard. Confident, and the corrector puts it right. | The same word misheard. Confident, and the corrector puts it right. |
| 2 | Right. Confident. | Wrong. Withheld. |
| 3 | Wrong, and not close. Withheld. | Wrong, and not close. Withheld. |

## Start it

```bash
uv run python webapp/backend/main.py                     # terminal 1: no models, ready in a few seconds
cd webapp/frontend && npm run dev                        # terminal 2: then open http://localhost:5173
```

This is the way to present. The backend loads no recogniser and no corrector. The replay never needed a model. In
the audio part the clips play, and a clip's results appear once it has been played to its end, with no button to press: they come
from each clip's candidate lists and the corrector's answers as the setup produced them with the real models, with
the gate run on them; the page marks
such a result "stored list". "Try other TORGO audio clips" (after `--torgo` or `--full`) works the same way.
`--precomputed` is still accepted and means this default.

**Live decoding.** `HF_HUB_OFFLINE=1 uv run python webapp/backend/main.py --live` loads both recognisers and the
corrector (about 45 s) and decodes each clip when asked, with both recognisers one after the other. It is needed for
"Upload an audio clip". `HF_HUB_OFFLINE=1` stops the backend from contacting Hugging Face at start, so it does not
depend on the room's network; leave it out the first time, when the models have to be downloaded. The backend keeps
two recognisers and the corrector in memory; on a 32 GB laptop it ran well with other large applications closed.

## Presenting it

**The Test set replay tab.** No recogniser runs here, and none is needed: each SAP-Hypo5 row is the five-best output of
a Whisper large-v2 fine-tuned on Speech Accessibility Project speech, produced by the benchmark's authors, and the
layer reads only that list. The replay is therefore the layer's real input and its real output. The benchmark
shares the recogniser's output rather than the recordings, and published work on it is evaluated on the same lists.

1. Four buttons, "Example 1" to "Example 4", in the order to show them: Confident; Uncertain; Confident, with the
   corrector's own wording; Not sure. The page
   opens on the first. Each shows what was said, what the recogniser alone produced, and what is shown with
   the layer. Say only what is on the three rows.
2. "Show the steps" is for questions. The gate and the corrector are explained on the slides after the demo, with
   the same sentences.
3. For questions, "Another sentence from the test set" (after `--replay` or `--full`) draws one at random within an
   outcome. The unflattering outcomes are in the list too (a wrong transcript delivered as confident; a right one
   the corrector changed).

**The Demo tab and the New speech tests tab.** The question is whether the layer, trained only on SAP-Hypo5 lists, still helps on
speakers from another corpus, recorded in other conditions, and on a recogniser never tuned to dysarthric speech. The two
results shown side by side change one thing at a time, as the transfer test did: after the SAP test set of Part 1, TORGO speakers on
the same SAP-tuned recogniser, then TORGO speakers on Whisper large-v2 as released. (SAP speakers on the released recogniser
is not possible: the benchmark shares lists of guesses, not recordings.) On TORGO's mild and moderate speakers the tuned recogniser is no
better than the released one (WER 11.3 against 10.8), so the released one is not a weakened starting point.

1. Choose a clip and play it. Its results appear when the clip has played to its end, so the audience hears it
   before reading any transcript ("Show without playing" skips the wait if the sound fails in the room; with `--live`
   the results appear after pressing "Transcribe this clip", which decodes the audio on the spot). The Demo tab shows
   one recogniser, Whisper as released: what was said, the recogniser alone, and what is shown with the layer. "Show
   the steps" opens the steps, for questions. The New speech tests tab shows the two transfer tests side by side:
   test 1 (tuned on SAP speech: only the speech is new) on the left and test 2 (off the shelf: the recogniser is new
   too) on the right.
2. Clip 1, then 2, then 3. Clips are numbered and not labelled, so the outcome is not given away; the table above
   says which is which. Each clip is in the same state under both recognisers, so the side-by-side view, if opened
   for a question, tells the same story.
3. For questions, "Try other TORGO audio clips" (after `--torgo` or `--full`) draws another clip at random from the
   others, within an outcome if one is chosen (the outcome is the one under the off-the-shelf recogniser's stored list); it takes the place of
   the selected clip, ready to play and transcribe. "Upload an audio clip" decodes a file of your own; it is shown
   only when the backend was started with `--live`.

What the project measured on TORGO (mild and moderate speakers, 449 utterances, four speakers): holding back the least
trusted fifth raises the mean SemScore of what is delivered from 0.89 to 0.96 on both recognisers, and the gate does
that no better than the recogniser's own score (0.957 against 0.955 on the released recogniser's lists, 0.961 against
0.958 on the SAP-tuned one's; its AUROC for a wrong transcript is 0.79 and 0.75, against 0.81 and 0.86 for the
recogniser's own score). The corrector has no measurable effect behind the gate (+0.003 [−0.002, +0.007] and −0.006
[−0.019, +0.004]). With four speakers the intervals are wide.

With `--live`, a clip takes about 5 to 6 seconds to decode on an M1 Max with one recogniser (50 beams of large-v2 on
the CPU) and the corrector about 2 seconds, for every clip that is not held back and has four or more words. The
page runs both recognisers for each clip, one after the other, so expect about twice that, some 12 to 16 seconds a
clip (timings measured before the gate was retrained and before the two were run together; repeat them if you
present live). Live decoding runs the evaluation recipe unchanged so that what is shown is what was measured. The
default start avoids the wait.

## Before the talk

- Listen to the prepared clips.
- Once, with `--live`, run the prepared clips and compare what each recogniser and the corrector produce with the
  stored lists and answers the default start shows.
- If you present with `--live`: close other large applications (with memory short, decoding slows from seconds to
  half a minute), and keep the default start ready in a second terminal tab on another port (`--port`).

## What must stay on the machine

`data/demo/` and `data/semscore/` hold transcripts from SAP-Hypo5 and TORGO, and the audio tabs play TORGO
recordings. They are for showing on a screen. Do not commit them, and do not put screenshots or recordings that
contain them into shared slides or the repository. Terms and citations: [data/README.md](../data/README.md).
