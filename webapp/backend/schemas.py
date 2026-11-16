"""Pydantic schemas for the /transcribe endpoint."""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel


class Candidate(BaseModel):
    """A single ASR hypothesis with its score."""
    text: str
    score: float  # avg log-prob from Whisper


class TranscribeResponse(BaseModel):
    """
    Response from POST /transcribe.

    state:
        'confident'  – top-1 passed through unchanged (high ASR confidence)
        'uncertain'  – rewriter corrected the transcript (medium confidence)
        'abstain'    – confidence too low to emit any transcript safely

    transcript:
        The final text to show the user. None when state == 'abstain'.

    top1_raw:
        The raw Whisper top-1 hypothesis before any correction.

    candidates:
        All N-best hypotheses with their scores (useful for dev/debug UI).
    """
    state: Literal["confident", "uncertain", "abstain"]
    transcript: Optional[str]
    top1_raw: str
    candidates: list[Candidate]
    gate_p_error: Optional[float] = None
    gate_decision: Optional[str] = None
    processing_time_ms: Optional[float] = None
