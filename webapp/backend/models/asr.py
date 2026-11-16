"""
ASR module: wraps faster-whisper and CTranslate2 to return true N-best hypotheses + confidence scores.

Uses CTranslate2's beam search decoder with num_hypotheses > 1 to extract genuine
alternative transcriptions and their sequence log-probabilities, rather than replicating
the top-1 result.

Returns the top-N transcripts each with:
  - text: the hypothesis string
  - score: average log-probability across all tokens (proxy for overall confidence)
  - word_confidences: per-word probability estimate (used by rewriter and gate prompts)
"""
from __future__ import annotations

import io
from typing import Optional

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio, pad_or_trim

import config

# ---------------------------------------------------------------------------
# Singleton model & cached tokenizer state — loaded once at server startup
# ---------------------------------------------------------------------------
_whisper: WhisperModel | None = None
_prompt_tokens: list[int] | None = None
_eot_token: int = 50257


def load_model() -> None:
    """Call this once during app startup."""
    global _whisper, _prompt_tokens, _eot_token
    print(f"[ASR] Loading Whisper '{config.WHISPER_MODEL_SIZE}' via CTranslate2 ...")
    _whisper = WhisperModel(
        config.WHISPER_MODEL_SIZE,
        device="cpu",          # swap to "cuda" when GPU is available
        compute_type="int8",   # int8 quantization for fast, low-memory CPU inference
    )

    # Cache standard English transcription prompt token IDs from tokenizer vocab
    vocab = _whisper.hf_tokenizer.get_vocab()
    _eot_token = vocab.get("<|endoftext|>", 50257)
    _prompt_tokens = [
        vocab.get("<|startoftranscript|>", 50258),
        vocab.get("<|en|>", 50259),
        vocab.get("<|transcribe|>", 50359),
        vocab.get("<|notimestamps|>", 50363),
    ]
    print("[ASR] Whisper ready with true N-best beam search extraction.")


def transcribe(audio_bytes: bytes) -> list[dict]:
    """
    Transcribe raw audio bytes and return true N-best beam search candidates.

    Parameters
    ----------
    audio_bytes : bytes
        Raw audio file bytes (WAV, MP3, etc. — faster-whisper accepts all standard formats).

    Returns
    -------
    list[dict] — sorted best-first, length == config.ASR_BEAM_SIZE
        Each dict has:
          "text"             : str         – hypothesis string
          "score"            : float       – avg log-prob (higher = more confident)
          "word_confidences" : list[float] – per-word probability estimate [0.0, 1.0]
    """
    if _whisper is None or _prompt_tokens is None:
        raise RuntimeError("Whisper model not loaded. Call load_model() first.")

    beam_size = config.ASR_BEAM_SIZE

    # 1. Decode audio bytes into 16kHz mono float32 numpy array
    audio_io = io.BytesIO(audio_bytes)
    audio = decode_audio(audio_io, sampling_rate=16000)

    if len(audio) == 0:
        return [
            {"text": "", "score": -10.0, "word_confidences": [0.0]}
            for _ in range(beam_size)
        ]

    # 2. Extract 80-channel log-mel spectrogram
    # Note: feature_extractor pads the input waveform with 30s of zeros.
    # The actual unpadded duration corresponds to content_frames.
    features = _whisper.feature_extractor(audio)
    nb_max_frames = _whisper.feature_extractor.nb_max_frames  # 3000 frames = 30 seconds
    content_frames = max(1, features.shape[-1] - nb_max_frames)

    # 3. Process 30-second window chunks of genuine audio content
    chunk_hypotheses: list[list[dict]] = []

    for seek in range(0, content_frames, nb_max_frames):
        segment_size = min(nb_max_frames, content_frames - seek)
        chunk = features[:, seek : seek + segment_size]
        chunk = pad_or_trim(chunk, nb_max_frames)

        # Encode audio spectrogram into latent acoustic frames
        encoder_output = _whisper.encode(chunk)

        # Generate true N-best hypotheses via CTranslate2 beam search
        res = _whisper.model.generate(
            encoder_output,
            [_prompt_tokens],
            beam_size=beam_size,
            num_hypotheses=beam_size,
            return_scores=True,
            suppress_blank=True,
            suppress_tokens=[-1],
        )[0]

        hyps: list[dict] = []
        for seq, sc in zip(res.sequences_ids, res.scores):
            # Strip special control and timestamp tokens (token ID >= _eot_token)
            text_tokens = [t for t in seq if t < _eot_token]
            text = _whisper.hf_tokenizer.decode(text_tokens).strip()
            hyps.append({"text": text, "score": float(sc)})

        chunk_hypotheses.append(hyps)

    # 4. Merge chunks across corresponding beam ranks
    candidates: list[dict] = []
    for rank in range(beam_size):
        texts = [chunk[rank]["text"] for chunk in chunk_hypotheses if rank < len(chunk)]
        scores = [chunk[rank]["score"] for chunk in chunk_hypotheses if rank < len(chunk)]

        combined_text = " ".join(t for t in texts if t).strip()
        combined_score = float(np.mean(scores)) if scores else -10.0

        # Estimated word-level confidence derived from sequence log-prob
        conf_prob = float(np.exp(np.clip(combined_score, -10.0, 0.0)))
        words = combined_text.split()
        word_confidences = [conf_prob] * max(1, len(words))

        candidates.append(
            {
                "text": combined_text,
                "score": combined_score,
                "word_confidences": word_confidences,
            }
        )

    # 5. Ensure candidates list is exactly beam_size in length
    while len(candidates) < beam_size:
        last = candidates[-1] if candidates else {"text": "", "score": -10.0, "word_confidences": [0.0]}
        candidates.append(
            {
                "text": last["text"],
                "score": last["score"] - 0.5,
                "word_confidences": [float(np.exp(np.clip(last["score"] - 0.5, -10.0, 0.0)))],
            }
        )

    return candidates
