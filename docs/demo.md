# Presenting the demo

A web page that shows, for one utterance at a time, **the recogniser alone** beside **the recogniser with our
correction layer**. The recogniser alone gives one sentence and nothing that says whether to trust it. The layer
says how far to trust it, marks the words in doubt, corrects where the gate sends the utterance to the corrector,
and holds the transcript back when it should.

The page has two parts, meant for two points in the talk.

| Part | When | What it shows |
|---|---|---|
| **Test set replay** | early | The system as evaluated, on the 2,647 utterances of the SAP-Hypo5 test set, one utterance at a time. This is where the results were measured. |
| **From audio** | near the end | The same gate and corrector, nothing retrained, on TORGO recordings decoded on the spot: speakers and a recogniser the layer never saw. This is the transfer test. |

The page shows what the system does and nothing else: no metrics or result tables. The numbers belong on the
slides. Setting it up and starting it is in the [README](../README.md).

Code: `webapp/backend` (FastAPI) and `webapp/frontend` (React), both thin: what is shown for an utterance is built
in `src/capstone/demo.py`, and the list from audio in `src/capstone/asr.py`.

## What the page shows for an utterance

**Recogniser alone**: the first entry of the recogniser's candidate list.

**With the correction layer**, from the gate's estimate that the top transcript carries a meaning error:

| State | When | What the listener gets |
|---|---|---|
| Confident | the estimate is under 0.5 | the transcript |
| Uncertain | 0.5 or more | the transcript with the words in doubt marked: the words some other candidate disagrees with |
| Not sure | it reaches the gate's abstain threshold (0.764) | no transcript; the listener is told the system is not sure |

Separately, an utterance of four or more words whose estimate reaches the route threshold goes to the corrector,
and the corrector's answer is what is delivered; when it differs from the recogniser's transcript the card says
"Corrected" and underlines the corrector's words. The route threshold is 0.1 for the replay (the value chosen for
SAP-Hypo5 lists) and 0.5 for audio (the gate's own, the setting the transfer result was read at).

"Show what the layer does" shows the layer's side, in four steps:

1. **The recogniser's candidates**: the distinct candidates, best first, with the recogniser's own scores. This
   list is all the layer reads.
2. **The gate**: its estimate that the top transcript carries a meaning error, on a bar with the thresholds it is
   compared against, and its decision: deliver the recogniser's transcript, send to the corrector, or hold back.
3. **The corrector**: its answer and whether it kept the top transcript, chose another candidate or wrote its own;
   or "Not asked".
4. **What the listener gets**: the state and the transcript, as in the table above.

The page reads top to bottom: what was said, the recogniser's transcript, then these steps. Under the last step is
the outcome of this utterance by the meaning-error measure. From audio, each step also shows how long it took.

## The examples

Fixed in `scripts/setup_demo.py` (`SHOWCASE`, `TORGO_CLIPS`), so every setup shows the same ones.

**Test set replay: four utterances**, one per decision of the gate and two for the corrector. They are spoken
commands, so they read as one setting.

| Button | What happens |
|---|---|
| The gate passes it | An oven instruction the recogniser has right. One distinct candidate, a low estimate: delivered as it is. |
| The gate sends it to the corrector | A request to read a well-known novel, with two words of the title misheard. The corrector picks the second candidate, which is what was said. |
| Sent to the corrector, still unsure | A short request for help, with the last words misheard. The corrector picks the second candidate, which is what was said; the gate's estimate is over 50%, so it is delivered as uncertain with the disputed words marked. |
| The gate holds it back | A wake-up request said twice. Five candidates that agree on little, an estimate of 97%: nothing is delivered. |

**From audio: four clips**, all from one of the two women in scope.

| Clip | What happens on the released recogniser |
|---|---|
| 1 | A sentence the recogniser has right: delivered as it is. |
| 2, the lead clip | The released recogniser mishears the first words of the sentence; the corrector picks the candidate that is what was said, and it is delivered as uncertain with the doubtful words marked. The SAP-tuned recogniser has the sentence right and it is delivered as it is, so this is the clip to run both ways. |
| 3 | The recogniser gives a fluent sentence that ends differently from what was said. The corrector keeps it; it is delivered as uncertain with the doubtful words marked: the layer could not repair it, and says where not to trust it. |
| 4 | The recogniser gives a fluent, plausible sentence that is not what was said: held back. |

The larger setups add to these (README, "Four setups"). After `setup_demo.py --replay` the replay also has
"Another utterance from the test set", which draws any test utterance at random within an outcome, and
`data/demo/sap_showcase_candidates.json` lists other utterances of each kind. After `setup_demo.py --torgo` the
audio part has more clips, two per outcome, among them meaning errors the layer delivers as confident, and
`data/demo/lead_clip_shortlist.json` lists other possible lead clips. In every setup the audio part also takes a
recording you upload ("Try another recording"). Utterances delivered as uncertain with no word marked are left out of what can be drawn (14 of the 2,647
test utterances): the other candidates only add words, so there is nothing on screen to point at.

## Presenting it

**Part 1, the replay.** No recogniser runs here, and none is needed: each SAP-Hypo5 row is the five-best output of
a Whisper large-v2 fine-tuned on Speech Accessibility Project speech, produced by the benchmark's authors, and the
layer reads only that list. The replay is therefore the layer's real input and its real output. The benchmark
shares the recogniser's output rather than the recordings, and published work on it is evaluated on the same lists.

1. Four buttons in the order to show them. The page opens on the first. Each shows what was said and, under it,
   what the recogniser alone produced.
2. "Show what the layer does" shows the steps: candidates, gate, corrector, and what the listener gets.

**Part 2, from audio.** The question is whether the layer, trained only on SAP-Hypo5 lists, still helps on
speakers with a different cause of dysarthria and on a recogniser never tuned to such speech. The recogniser
control changes one thing at a time: after the SAP test set of Part 1, TORGO speakers on the same SAP-tuned
recogniser, then TORGO speakers on Whisper large-v2 as released. (SAP speakers on the released recogniser is not
possible: the SAP recordings are not distributed with the benchmark.)

1. Play the lead clip, then "Transcribe this clip" with the recogniser set to "Tuned on SAP speech": only the
   speakers are new. Then switch to "Off the shelf" and transcribe the same clip: now the recogniser is new too.
2. The other clips on "Off the shelf". Clips are numbered and not labelled, so the outcome is not given away.

What was measured on TORGO, for the slide that follows: the gate still ranks wrong transcripts (AUROC 0.87 on the
SAP-tuned recogniser's lists and 0.85 on the released one's); the corrector applied to everything adds meaning
errors on the SAP-tuned lists and is neutral on the released recogniser's; gate and corrector together are neutral
on both, which is the route rule doing its work. On these speakers the SAP-tuned recogniser is no better than the
released one (WER 12.8 against 12.4).

A clip takes about 5 to 6 seconds to decode on an M1 Max (50 beams of large-v2 on the CPU) and the corrector about
2 seconds when the gate sends the utterance to it. The demo runs the evaluation recipe unchanged so that what is
shown is what was measured.

## Before the talk

- Run every clip once on both recognisers.
- Close other large applications: the backend keeps two recognisers and the corrector in memory, and with memory
  short, decoding slows from seconds to half a minute.
- Start with `HF_HUB_OFFLINE=1` so nothing depends on the room's network, and keep `--precomputed` ready in a
  second terminal tab.

## What must stay on the machine

`data/` holds transcripts from SAP-Hypo5 and TORGO, and the audio part plays TORGO recordings. They are for
showing on a screen during the talk. Do not commit them, and do not put screenshots or recordings that contain
them into shared slides or the repository. Terms and citations: [data/README.md](../data/README.md).
