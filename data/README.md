# Data

Nothing under `data/` except this file is in the repository. `scripts/setup_demo.py` fills it on your machine.

```
data/
  SAP-Hypo5/     the benchmark: five-best recogniser hypotheses, scores and the reference per utterance
  TORGO/         recordings and prompts of the four speakers in scope
  corrector/     our trained Judge-Editor adapter
  semscore/      SemScore's entailment model, and the SemScore of each pair scored so far
  demo/          what the page reads: built by the setup from the above
```

The files hold transcripts and recordings of people with dysarthria. They are for running the demo and showing it
on a screen. Do not commit them, and do not put screenshots or recordings that contain them into shared material.

## SAP-Hypo5

https://huggingface.co/datasets/xiuwenz2/SAP-Hypo5. MIT licence. Five-best lists, scores and references for
utterances by speakers with dysarthria from the Speech Accessibility Project (University of Illinois), produced by
a Whisper large-v2 fine-tuned on that project's speech. See the dataset card for the paper to cite and for the
Speech Accessibility Project's own terms. The gate was fitted on its train split; the replay's four examples are
from its development split, and the sentences that can be drawn are its test split.

## TORGO

https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html. Recordings of speakers with cerebral palsy or ALS,
with the prompts they read. Use is free for academic, non-profit purposes, the data are provided as they are, and
any publication must cite at least one of:

- Rudzicz, F., Namasivayam, A. K., Wolff, T. (2012). The TORGO database of acoustic and articulatory speech from
  speakers with dysarthria. *Language Resources and Evaluation*, 46(4), 523–541.
- Rudzicz, F., Hirst, G., Van Lieshout, P. (2012). Vocal tract representation in the recognition of cerebral
  palsied speech. *JSLHR*, 55(4), 1190–1207.
- Rudzicz, F. (2012). Using articulatory likelihoods in the recognition of dysarthric speech. *Speech
  Communication*, 54(3), 430–444.

The setup downloads the two archives of the speakers with dysarthria (1.1 GB and 2.5 GB) and unpacks only the
prompts and recordings of the four speakers the project's scope covers: the two the corpus rates mild and the two
it rates moderate.

## SemScore

https://github.com/BornaliP/SemScore. The measure the project reports: it scores a transcript against what was
said from 0 to 1, as a weighted sum of an entailment term, BERTScore and a phonetic term. It was built on Speech
Accessibility Project speech and is the second metric of the Interspeech 2025 Speech Accessibility Project
Challenge, beside word error rate.

- Phukon, B., Zheng, X., Hasegawa-Johnson, M. (2025). Aligning ASR Evaluation with Human and LLM Judgments:
  Intelligibility Metrics Using Phonetic, Semantic, and NLI Approaches. Interspeech 2025.
  https://arxiv.org/abs/2506.16528
- Zheng, X., et al. (2025). The Interspeech 2025 Speech Accessibility Project Challenge. Interspeech 2025.
  https://arxiv.org/abs/2507.22047

Its repository has no packaging and states no licence. The setup clones it to `third_party/SemScore` (git-ignored)
at the commit the project's results were produced with, for use on your machine; it is not redistributed here. Its
two models are downloaded from Hugging Face (`ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli` and
`roberta-large`).

## Models

- Whisper large-v2 through CTranslate2 (`Systran/faster-whisper-large-v2`, MIT), and the same model fine-tuned on
  Speech Accessibility Project speech (`xiuwenz2/whisper-large-v2-ft-SAP-0430-pd-merged-ct2`), the recogniser
  behind SAP-Hypo5.
- Qwen2.5-3B-Instruct (`Qwen/Qwen2.5-3B-Instruct`, Qwen research licence): the base model of the corrector. Our
  adapter for it was trained on SAP-Hypo5's train split.
