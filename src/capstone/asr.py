"""Candidate lists from audio, with an open-weights recogniser left as released.

The list is built the way the gate reads SAP-Hypo5's lists (docs/gate.md): beam search with ``beams`` beams, every
beam returned, length-normalised scores (mean log-probability), then the ``n_best`` best beams with duplicates
under ``metrics.normalize`` merged and no padding. Beams that differ only in casing or punctuation collapse, so the
list can be shorter than ``n_best``, and its length is then a signal that the search collapsed, as ``n_unique`` is
on SAP-Hypo5. This is the recipe that decoded TORGO for the transfer test (results/transfer/torgo.json).

Whisper runs through CTranslate2 (``faster-whisper``, the ``demo`` extra). The reference implementation in
``transformers`` copies the encoder states once per beam, which at 50 beams needs tens of GB; CTranslate2 decodes
the same model in a few.

    rec = Recognizer("plain")               # Whisper large-v2 as released, 50 beams, best 5
    row = rec.nbest(load_audio(path))       # 16 kHz mono float32
    row["hyps"], row["scores"], row["latency_ms"]
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np

from .metrics import normalize

SAMPLE_RATE = 16_000
_WINDOW = 3000  # Whisper's 30 s window, in feature frames

# The two recognisers of the transfer test. They differ only in fine-tuning: ``sap_tuned`` is the public large-v2
# fine-tuned on Speech Accessibility Project speech, the recogniser behind SAP-Hypo5's lists.
RECOGNISERS = {
    "plain": "large-v2",
    "sap_tuned": "xiuwenz2/whisper-large-v2-ft-SAP-0430-pd-merged-ct2",
}


def load_audio(source: Path | str | bytes) -> np.ndarray:
    """An audio file (a path, or the file's bytes) as 16 kHz mono float32.

    Read with ``soundfile`` (WAV, FLAC, OGG, MP3), the reader the stored TORGO decodes used, so a TORGO clip decoded
    here gives the list it gave then. Anything it cannot read (M4A from a phone, for one) goes through PyAV."""
    import soundfile as sf

    def opened():
        return io.BytesIO(source) if isinstance(source, bytes) else str(source)

    try:
        audio, rate = sf.read(opened(), dtype="float32", always_2d=True)
    except Exception:
        return _load_with_av(opened())
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(SAMPLE_RATE, rate)
        audio = resample_poly(audio, SAMPLE_RATE // g, rate // g).astype(np.float32)
    return audio


def _load_with_av(source) -> np.ndarray:
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks = []
    with av.open(source, mode="r") as container:
        for frame in container.decode(audio=0):
            chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def build_list(beam_texts: list[str], beam_scores: list[float], n_best: int = 5) -> tuple[list[str], list[float]]:
    """The candidate list from all beams of one utterance: the ``n_best`` best beams, then duplicates under
    ``metrics.normalize`` merged (the first, best-scored, spelling is kept). Best first; no padding."""
    order = sorted(range(len(beam_texts)), key=lambda i: -beam_scores[i])[:n_best]
    first: dict[str, tuple[str, float]] = {}
    for i in order:
        first.setdefault(normalize(beam_texts[i]), (beam_texts[i], float(beam_scores[i])))
    top = list(first.values())
    return [t for t, _ in top], [s for _, s in top]


class Recognizer:
    def __init__(self, model: str = "plain", beams: int = 50, n_best: int = 5, device: str = "cpu",
                 compute_type: str = "float32", threads: int = 8, max_tokens: int = 128):
        from faster_whisper import WhisperModel

        name = RECOGNISERS.get(model, model)
        self.wm = WhisperModel(name, device=device, compute_type=compute_type, cpu_threads=threads)
        self.tok = self.wm.hf_tokenizer
        self.prompt = [self.tok.token_to_id(t) for t in ("<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>")]
        self.beams, self.n_best, self.max_tokens = beams, n_best, max_tokens
        self.config = {"model": name, "beams": beams, "n_best": n_best, "compute_type": compute_type, "length_penalty": 1.0}

    def nbest(self, audio: np.ndarray) -> dict:
        """Decode one utterance: ``hyps`` and ``scores`` (``build_list``), ``n_distinct_in_beam`` over all beams,
        ``truncated`` (audio longer than the 30 s window; the rest is dropped) and ``latency_ms`` by stage."""
        import ctranslate2

        t0 = time.perf_counter()
        feat = self.wm.feature_extractor(np.asarray(audio, dtype=np.float32))
        truncated = feat.shape[1] > _WINDOW
        feat = feat[:, :_WINDOW]
        feat = np.pad(feat, ((0, 0), (0, _WINDOW - feat.shape[1])))[None]
        t1 = time.perf_counter()
        enc = self.wm.model.encode(ctranslate2.StorageView.from_array(feat))
        t2 = time.perf_counter()
        res = self.wm.model.generate(enc, [self.prompt], beam_size=self.beams, num_hypotheses=self.beams, length_penalty=1.0,
                                     return_scores=True, max_length=self.max_tokens)[0]
        t3 = time.perf_counter()
        texts, scores = [self.tok.decode(ids).strip() for ids in res.sequences_ids], [float(s) for s in res.scores]
        hyps, hyp_scores = build_list(texts, scores, self.n_best)
        return {"hyps": hyps, "scores": hyp_scores, "n_distinct_in_beam": len({normalize(t) for t in texts}),
                "truncated": bool(truncated),
                "latency_ms": {"features": 1000 * (t1 - t0), "encode": 1000 * (t2 - t1), "beam": 1000 * (t3 - t2)}}
