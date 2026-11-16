"""FastAPI backend entry point for the Zero-Enrollment AI Communication Companion."""
from __future__ import annotations

import time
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
    t_start = time.perf_counter()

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
    t_asr_0 = time.perf_counter()
    try:
        candidates = asr.transcribe(audio_bytes)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ASR error: {exc}") from exc
    t_asr = time.perf_counter() - t_asr_0

    top1_raw = candidates[0]["text"] if candidates else ""

    # --- Step 2: Gating / Abstention classifier ------------------------
    t_gate_0 = time.perf_counter()
    decision, p_error, feat_dict = abstention.get_decision_and_features(candidates)
    t_gate = time.perf_counter() - t_gate_0

    # --- Step 3: Route to final transcript ------------------------------
    t_rewriter = 0.0
    if decision == "pass":
        final_state = "confident"
        final_transcript = top1_raw
    elif decision == "abstain":
        final_state = "abstain"
        final_transcript = None
    else:  # decision == "correct"
        final_state = "uncertain"
        t_rewriter_0 = time.perf_counter()
        try:
            final_transcript = rewriter.rewrite(candidates)
        except Exception as exc:
            final_transcript = top1_raw
            print(f"[Rewriter] Error: {exc} — falling back to top-1.")
        t_rewriter = time.perf_counter() - t_rewriter_0

    t_total = time.perf_counter() - t_start
    processing_ms = round(t_total * 1000, 1)

    # ---------------------------------------------------------------------------
    # Detailed Pipeline Debug Trace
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
    print(f"   • Decision         : {decision.upper()}  ==>  UI State: {final_state.upper()}")
    if feat_dict:
        feat_str = " | ".join(f"{k}: {v}" for k, v in list(feat_dict.items())[:6])
        print(f"   • Key Features     : {feat_str}")

    if t_rewriter > 0:
        print(f"\n [LoRA Rewriter] (latency: {t_rewriter:.2f}s):")
        print(f"   • Input Top-1 : {top1_raw!r}")
        print(f"   • Corrected   : {final_transcript!r}")

    print(f"\n [Latency Summary]:")
    print(f"   ├── Whisper ASR  : {t_asr:>6.2f}s ({t_asr/t_total:>5.1%})")
    print(f"   ├── Gate Decision: {t_gate:>6.3f}s ({t_gate/t_total:>5.1%})")
    if t_rewriter > 0:
        print(f"   ├── LoRA Rewriter: {t_rewriter:>6.2f}s ({t_rewriter/t_total:>5.1%})")
    print(f"   └── Total Latency: {t_total:>6.2f}s ({processing_ms:.0f} ms)")
    print("=" * 76 + "\n")

    return TranscribeResponse(
        state=final_state,
        transcript=final_transcript,
        top1_raw=top1_raw,
        candidates=[Candidate(text=c["text"], score=c["score"]) for c in candidates],
        gate_p_error=round(p_error, 4),
        gate_decision=decision,
        processing_time_ms=processing_ms,
    )
