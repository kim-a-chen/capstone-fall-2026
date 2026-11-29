"""The demo's backend (docs/demo.md).

    uv run python webapp/backend/main.py          # no models: every clip answers from its stored lists and answers
    uv run python webapp/backend/main.py --live   # loads both recognisers and the corrector, and decodes the audio

The default answers at once: each TORGO clip's candidate lists (as decoded for the transfer test) and the corrector's
stored answers are read from data/demo/, and the gate is run on them. ``--live`` decodes each clip with both
recognisers and runs the corrector, about 12 to 16 seconds a clip on a laptop, and is needed to upload audio.

Part 1 (``/replay/*``) replays the stored SAP-Hypo5 test rows and needs no model. Part 2 (``/examples/*``,
``/transcribe_both``) decodes audio with both recognisers and shows the two results side by side. Every answer has the recogniser alone (``baseline``) beside the correction layer
(``system``).
"""
from __future__ import annotations

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import service  # noqa: E402
from schemas import Both, Example, Utterance  # noqa: E402

Recogniser = Literal["plain", "sap_tuned"]
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["replay"] = service.Replay()
    state["engine"] = service.Engine(precomputed=os.environ.get("DEMO_LIVE") != "1")
    yield


app = FastAPI(title="Correction layer demo", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "precomputed": state["engine"].precomputed}


@app.get("/config")
def get_config() -> dict:
    return {**state["engine"].cfg, "precomputed": state["engine"].precomputed}


# ---- Part 1: the SAP-Hypo5 replay ------------------------------------------------------------------------------
@app.get("/replay/outcomes")
def replay_outcomes() -> list[dict]:
    return state["replay"].outcomes()


@app.get("/replay/draw", response_model=Utterance)
def replay_draw(outcome: Optional[str] = None, seed: Optional[int] = None, id: Optional[str] = None) -> dict:
    try:
        return state["replay"].draw(outcome, seed, id)
    except KeyError as exc:
        raise HTTPException(404, f"nothing to draw for {exc}") from exc


# ---- Part 2: from audio ----------------------------------------------------------------------------------------
@app.get("/examples", response_model=list[Example])
def examples(set: Literal["demo", "tests"] = "demo") -> list[dict]:
    return state["engine"].examples(set)


@app.get("/examples/outcomes")
def example_outcomes() -> list[dict]:
    return state["engine"].pool_outcomes()


@app.get("/examples/draw", response_model=Example)
def example_draw(outcome: Optional[str] = None, seed: Optional[int] = None) -> dict:
    try:
        return state["engine"].draw(outcome, seed)
    except KeyError as exc:
        raise HTTPException(404, f"no other clip to draw for {exc}") from exc


@app.get("/examples/{utt_id}/audio")
def example_audio(utt_id: str) -> FileResponse:
    clip = state["engine"].by_id.get(utt_id)
    if clip is None:
        raise HTTPException(404, "no such clip")
    return FileResponse(clip["audio"], media_type="audio/wav")


@app.post("/examples/{utt_id}/run", response_model=Utterance)
def example_run(utt_id: str, recognizer: Recogniser = "plain") -> dict:
    engine = state["engine"]
    if utt_id not in engine.by_id:
        raise HTTPException(404, "no such clip")
    if engine.precomputed and recognizer not in engine.by_id[utt_id]["stored"]:
        raise HTTPException(404, f"no stored list for this clip under {recognizer}")
    return engine.run_example(utt_id, recognizer)


@app.post("/examples/{utt_id}/run_both", response_model=Both)
def example_run_both(utt_id: str) -> dict:
    engine = state["engine"]
    if utt_id not in engine.by_id:
        raise HTTPException(404, "no such clip")
    return engine.run_both(utt_id)


def _uploaded(audio: UploadFile):
    from capstone.asr import load_audio

    engine = state["engine"]
    if engine.precomputed:
        raise HTTPException(503, "Uploads need the models: restart the backend with --live.")
    data = audio.file.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    try:
        samples = load_audio(data)
    except Exception as exc:
        raise HTTPException(415, f"Could not read this file as audio: {exc}") from exc
    if len(samples) == 0:
        raise HTTPException(400, "The file has no audio in it.")
    return samples


@app.post("/transcribe_both", response_model=Both)
def transcribe_both(audio: UploadFile = File(...)) -> dict:
    return state["engine"].run_both(audio=_uploaded(audio))


@app.post("/transcribe", response_model=Utterance)
def transcribe(audio: UploadFile = File(...), recognizer: Recogniser = "plain") -> dict:
    from capstone.asr import load_audio

    engine = state["engine"]
    if engine.precomputed:
        raise HTTPException(503, "Uploads need the models: restart the backend with --live.")
    data = audio.file.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    try:
        samples = load_audio(data)
    except Exception as exc:
        raise HTTPException(415, f"Could not read this file as audio: {exc}") from exc
    if len(samples) == 0:
        raise HTTPException(400, "The file has no audio in it.")
    return engine.run_audio(samples, recognizer)


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="load the recognisers and the corrector and decode the audio (slow; needed for uploads)")
    ap.add_argument("--precomputed", action="store_true", help="the default, kept so older commands still work: load no models")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.live and a.precomputed:
        ap.error("choose --live or --precomputed, not both")
    if a.live:
        os.environ["DEMO_LIVE"] = "1"
    uvicorn.run(app, host="127.0.0.1", port=a.port)
