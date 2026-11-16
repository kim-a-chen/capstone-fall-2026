"""FastAPI backend entry point for the Zero-Enrollment AI Communication Companion."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import config
from models import abstention, asr, rewriter
from schemas import Candidate, TranscribeResponse


# ---------------------------------------------------------------------------
# Startup / shutdown lifecycle — load both heavy models once
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    asr.load_model()
    abstention.load_model()
    rewriter.load_model()
    yield
    # nothing to teardown


app = FastAPI(
    title="Zero-Enrollment AI Communication Companion",
    description="Post-ASR correction layer for dysarthric speech. No enrollment required.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    """Liveness check."""
    return {"status": "ok"}


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(audio: UploadFile = File(...)) -> TranscribeResponse:
    """
    Accept an uploaded audio file, run ASR + decision layer, return a transcript.

    The response includes a `state` field:
      - 'confident'  → ASR was reliable; transcript passed through unchanged
      - 'uncertain'  → rewriter corrected the transcript
      - 'abstain'    → too uncertain to emit; ask the user to repeat
    """
    # Validate content type loosely (accept any audio/*)
    if audio.content_type and not audio.content_type.startswith("audio/"):
        raise HTTPException(
            status_code=415,
            detail=f"Expected an audio file, got '{audio.content_type}'.",
        )

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # --- Step 1: ASR → N-best candidates --------------------------------
    try:
        candidates = asr.transcribe(audio_bytes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ASR error: {exc}") from exc

    top1_raw = candidates[0]["text"] if candidates else ""

    # --- Step 2: Gating / Abstention classifier ------------------------
    decision, p_error = abstention.get_decision_and_score(candidates)

    # --- Step 3: Route to final transcript ------------------------------
    if decision == "pass":
        return TranscribeResponse(
            state="confident",
            transcript=top1_raw,
            top1_raw=top1_raw,
            candidates=[Candidate(text=c["text"], score=c["score"]) for c in candidates],
            gate_p_error=round(p_error, 4),
        )

    if decision == "abstain":
        return TranscribeResponse(
            state="abstain",
            transcript=None,
            top1_raw=top1_raw,
            candidates=[Candidate(text=c["text"], score=c["score"]) for c in candidates],
            gate_p_error=round(p_error, 4),
        )

    # decision == "correct"
    try:
        corrected = rewriter.rewrite(candidates)
    except Exception as exc:
        # Degrade gracefully: return top-1 as uncertain rather than crashing
        corrected = top1_raw
        print(f"[Rewriter] Error: {exc} — falling back to top-1.")

    return TranscribeResponse(
        state="uncertain",
        transcript=corrected,
        top1_raw=top1_raw,
        candidates=[Candidate(text=c["text"], score=c["score"]) for c in candidates],
        gate_p_error=round(p_error, 4),
    )
