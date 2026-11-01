"""
mock_main.py — zero-dependency test server for the frontend.

Starts instantly (no model loading). Returns a rotating set of fake
responses so you can exercise all three UI states without any ML models.

Usage:
    uvicorn mock_main:app --reload --port 8000

Cycle through states by uploading any audio file repeatedly:
  Request 1 → confident
  Request 2 → uncertain
  Request 3 → abstain
  Request 4 → confident  (wraps around)
"""
from __future__ import annotations

import itertools

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from schemas import Candidate, TranscribeResponse

app = FastAPI(title="Mock Companion API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rotating mock responses — one per upload
_MOCK_RESPONSES = itertools.cycle(
    [
        TranscribeResponse(
            state="confident",
            transcript="I want to go to the park",
            top1_raw="I want to go to the park",
            candidates=[
                Candidate(text="I want to go to the park", score=-0.25),
                Candidate(text="I want to go to a park", score=-0.48),
            ],
        ),
        TranscribeResponse(
            state="uncertain",
            transcript="I want to go to the park",   # corrected
            top1_raw="I want go park",                # what Whisper heard
            candidates=[
                Candidate(text="I want go park", score=-0.95),
                Candidate(text="I want to go to the park", score=-0.99),
                Candidate(text="I would go park", score=-1.10),
            ],
        ),
        TranscribeResponse(
            state="abstain",
            transcript=None,
            top1_raw="mffm uh uh",
            candidates=[
                Candidate(text="mffm uh uh", score=-2.10),
                Candidate(text="um ah ah", score=-2.12),
            ],
        ),
    ]
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok (mock)"}


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(audio: UploadFile = File(...)) -> TranscribeResponse:
    """Returns the next mock response in the rotation."""
    return next(_MOCK_RESPONSES)
