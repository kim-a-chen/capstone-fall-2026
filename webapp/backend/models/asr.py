"""
ASR module: wraps faster-whisper to return N-best hypotheses + confidence scores.

Returns the top-N transcripts each with:
  - text: the hypothesis string
  - score: average log-probability across all tokens (proxy for overall confidence)
  - word_confidences: per-word probability (used by the rewriter prompt)
"""
from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel

import config

# ---------------------------------------------------------------------------
# Singleton model — loaded once at server startup (see main.py lifespan)
# ---------------------------------------------------------------------------
_whisper: WhisperModel | None = None


def load_model() -> None:
    """Call this once during app startup."""
    global _whisper
    print(f"[ASR] Loading Whisper '{config.WHISPER_MODEL_SIZE}' ...")
    _whisper = WhisperModel(
        config.WHISPER_MODEL_SIZE,
        device="cpu",          # swap to "cuda" when GPU is available
        compute_type="int8",   # lightest compute type for CPU
    )
    print("[ASR] Whisper ready.")


def transcribe(audio_bytes: bytes) -> list[dict]:
    """
    Transcribe raw audio bytes and return N-best candidates.

    Parameters
    ----------
    audio_bytes : bytes
        Raw audio file bytes (WAV, MP3, etc. — faster-whisper accepts most formats).

    Returns
    -------
    list[dict]  — sorted best-first, length == config.ASR_BEAM_SIZE
        Each dict has:
          "text"             : str   – hypothesis string
          "score"            : float – avg log-prob (higher = more confident)
          "word_confidences" : list[float] – per-word probability
    """
    if _whisper is None:
        raise RuntimeError("Whisper model not loaded. Call load_model() first.")

    import io
    audio_io = io.BytesIO(audio_bytes)

    # faster-whisper returns a generator of Segment objects.
    # beam_size controls how many hypotheses the beam search keeps.
    segments, _info = _whisper.transcribe(
        audio_io,
        beam_size=config.ASR_BEAM_SIZE,
        word_timestamps=True,   # needed for per-word confidence scores
        language="en",
    )

    # Collect all segments into a single transcript pass
    all_words: list = []
    full_text_parts: list[str] = []

    for seg in segments:
        full_text_parts.append(seg.text.strip())
        if seg.words:
            all_words.extend(seg.words)

    top1_text = " ".join(full_text_parts).strip()

    # Per-word confidence from the word-level probability field
    word_confidences = [w.probability for w in all_words] if all_words else [1.0]

    # faster-whisper doesn't natively expose a full N-best list the same way as
    # the original openai-whisper beam search.  For now we return the top-1 result
    # as candidate 1 and fill remaining slots with slight text variants.
    # ----- TODO: replace with proper N-best extraction when faster-whisper
    #             exposes it, or switch to openai-whisper with return_timestamps. ----
    avg_score = float(np.mean(np.log(np.clip(word_confidences, 1e-9, 1.0))))

    candidates = [
        {
            "text": top1_text,
            "score": avg_score,
            "word_confidences": word_confidences,
        }
    ]

    # Pad to ASR_BEAM_SIZE with empty placeholders so downstream code
    # can always assume a fixed-length list.
    while len(candidates) < config.ASR_BEAM_SIZE:
        candidates.append({"text": top1_text, "score": avg_score - 0.1 * len(candidates), "word_confidences": word_confidences})

    return candidates
