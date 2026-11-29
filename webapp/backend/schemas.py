"""Shapes of the backend's answers. ``baseline`` and ``system`` are built by ``capstone.demo.layer_view``."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel


class Candidate(BaseModel):
    text: str
    score: Optional[float] = None   # the recogniser's mean log-probability


class Baseline(BaseModel):
    """The recogniser alone: its top transcript and nothing else."""
    transcript: str


class Thresholds(BaseModel):
    abstain: float      # the gate's score from which nothing is delivered
    flag: float         # from which a delivered transcript is marked uncertain
    route: float        # from which the utterance goes to the corrector
    min_words: int      # shorter transcripts are not sent to the corrector


class Corrector(BaseModel):
    used: bool
    why_not: Optional[Literal["held_back", "below_route", "too_short"]]
    answer: Optional[str]
    picked: Optional[int]   # which candidate its answer is (0 is the top transcript); None when it wrote its own
    declined: bool          # it returned nothing


class System(BaseModel):
    """The correction layer's answer for the same candidate list."""
    state: Literal["confident", "uncertain", "not_sure"]
    transcript: Optional[str]            # None when held back
    doubtful_words: list[int]            # positions in ``transcript`` that another candidate disputes
    changed_words: list[int]             # positions in ``transcript`` where the corrector departed from the top transcript
    sent_to_corrector: bool
    corrected: bool                      # the corrector's answer differs from the top transcript
    original: Optional[str]              # the top transcript, when corrected
    gate_score: float                    # the gate's score, higher = more suspect (one minus the SemScore it predicts)
    predicted_semscore: float            # the SemScore the gate predicts for the top transcript
    gate_decision: Literal["deliver", "correct", "hold_back"]
    thresholds: Thresholds
    corrector: Corrector
    candidates: list[Candidate]


class Both(BaseModel):
    """One clip through both recognisers: ``results`` is keyed by recogniser (``sap_tuned``, ``plain``)."""
    id: str
    what_was_said: Optional[str] = None
    results: dict[str, "Utterance"]


class Utterance(BaseModel):
    id: str
    baseline: Baseline
    system: System
    what_was_said: Optional[str] = None
    outcome: Optional[str] = None        # capstone.demo.OUTCOMES, where a reference exists
    outcome_label: Optional[str] = None
    semscore: Optional[dict[str, Optional[float]]] = None   # of the recogniser's transcript and of what was delivered, where a reference exists
    recognizer: Optional[str] = None
    source: Optional[Literal["live", "stored"]] = None
    latency_ms: Optional[dict[str, float]] = None


class Example(BaseModel):
    id: str
    label: str
    lead: bool


Both.model_rebuild()
