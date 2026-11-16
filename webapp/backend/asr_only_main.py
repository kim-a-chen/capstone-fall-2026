"""
asr_only_main.py — real Whisper ASR, stubbed rewriter.

Use this when you have NO local LoRA checkpoint yet but want to test
the actual audio → Whisper → abstention pipeline with real audio files.

The rewriter is replaced by a stub that just returns the Whisper top-1.
The frontend will show "uncertain" state with the raw top-1 as the transcript.

Usage:
    uvicorn asr_only_main:app --reload --port 8000

Requirements (already installed):
    pip install fastapi uvicorn faster-whisper python-multipart
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from models import abstention, asr
from schemas import Candidate, TranscribeResponse

import config


@asynccontextmanager
async def lifespan(app: FastAPI):
    asr.load_model()   # loads Whisper base (~150 MB) — runs on CPU
    abstention.load_model()  # loads trained Gate model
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
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        candidates = asr.transcribe(audio_bytes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ASR error: {exc}") from exc

    top1_raw = candidates[0]["text"] if candidates else ""
    decision, p_error = abstention.get_decision_and_score(candidates)

    # Rewriter stub: return top-1 text regardless, label as "uncertain"
    # so the UI shows "please verify" instead of silently trusting the output.
    stub_transcript = top1_raw if decision in ("correct", "pass") else None
    stub_state = "abstain" if decision == "abstain" else (
        "confident" if decision == "pass" else "uncertain"
    )

    return TranscribeResponse(
        state=stub_state,       # type: ignore[arg-type]
        transcript=stub_transcript,
        top1_raw=top1_raw,
        candidates=[Candidate(text=c["text"], score=c["score"]) for c in candidates],
        gate_p_error=round(p_error, 4),
    )
