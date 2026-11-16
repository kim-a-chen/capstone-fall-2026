"""
asr_only_main.py — real Whisper ASR + trained Gate, stubbed rewriter.

Use this when you have NO local LoRA checkpoint yet but want to test
the actual audio -> Whisper -> Gate -> abstention pipeline with real audio files.

The rewriter is replaced by a stub that returns the Whisper top-1.
The frontend will show "uncertain" state with the raw top-1 as the transcript.

Usage:
    uvicorn asr_only_main:app --reload --port 8000
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from models import abstention, asr
from schemas import Candidate, TranscribeResponse

import config


@asynccontextmanager
async def lifespan(app: FastAPI):
    asr.load_model()        # loads Whisper base (~150 MB) via CTranslate2
    abstention.load_model() # loads trained Gate and pre-warms featurizer & spaCy
    yield


app = FastAPI(
    title="Companion API (ASR-only mode — rewriter stubbed)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok (asr-only mode)"}


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(audio: UploadFile = File(...)) -> TranscribeResponse:
    t_start = time.perf_counter()

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Step 1: ASR Transcription
    t_asr_0 = time.perf_counter()
    try:
        candidates = asr.transcribe(audio_bytes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ASR error: {exc}") from exc
    t_asr = time.perf_counter() - t_asr_0

    top1_raw = candidates[0]["text"] if candidates else ""

    # Step 2: Gating / Abstention Decision + Features
    t_gate_0 = time.perf_counter()
    decision, p_error, feat_dict = abstention.get_decision_and_features(candidates)
    t_gate = time.perf_counter() - t_gate_0

    # Step 3: Rewriter stub
    stub_transcript = top1_raw if decision in ("correct", "pass") else None
    stub_state = "abstain" if decision == "abstain" else (
        "confident" if decision == "pass" else "uncertain"
    )

    t_total = time.perf_counter() - t_start
    processing_ms = round(t_total * 1000, 1)

    # ---------------------------------------------------------------------------
    # Detailed Pipeline Debug Output
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 76)
    print(" PIPELINE DEBUG TRACE")
    print("=" * 76)
    print(f" [Audio Input]  Bytes: {len(audio_bytes):,} | Filename: {audio.filename or 'upload'}")
    print(f"\n [ASR Candidates (Top-{len(candidates)} Beam)] (latency: {t_asr:.2f}s):")
    for i, c in enumerate(candidates, 1):
        marker = " ➔ (Top-1)" if i == 1 else "          "
        print(f"   {i}. [score: {c['score']:>6.2f}] {c['text']!r}{marker}")

    print(f"\n [Gate Evaluation] (latency: {t_gate:.3f}s):")
    print(f"   • P(Meaning Error) : {p_error:>6.1%}")
    print(f"   • Decision         : {decision.upper()}  ==>  UI State: {stub_state.upper()}")
    if feat_dict:
        feat_str = " | ".join(f"{k}: {v}" for k, v in list(feat_dict.items())[:6])
        print(f"   • Key Features     : {feat_str}")

    print(f"\n [Latency Summary]:")
    print(f"   ├── Whisper ASR  : {t_asr:>6.2f}s ({t_asr/t_total:>5.1%})")
    print(f"   ├── Gate Decision: {t_gate:>6.3f}s ({t_gate/t_total:>5.1%})")
    print(f"   └── Total Latency: {t_total:>6.2f}s ({processing_ms:.0f} ms)")
    print("=" * 76 + "\n")

    return TranscribeResponse(
        state=stub_state,  # type: ignore[arg-type]
        transcript=stub_transcript,
        top1_raw=top1_raw,
        candidates=[Candidate(text=c["text"], score=c["score"]) for c in candidates],
        gate_p_error=round(p_error, 4),
        gate_decision=decision,
        processing_time_ms=processing_ms,
    )
