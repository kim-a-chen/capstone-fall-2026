"""The demo's two parts behind the API (docs/demo.md).

``Replay``  Part 1: the stored SAP-Hypo5 test rows, one utterance at a time.
``Engine``  Part 2: audio through a recogniser, the gate and the corrector; or, with ``precomputed``, the stored
            candidate lists and answers of the prepared clips, with no model loaded.

Both build what is shown with ``capstone.demo.layer_view``.
"""
from __future__ import annotations

import json
import threading
import time

import numpy as np
import pandas as pd

import config
from capstone.demo import OUTCOMES, layer_view, needs_corrector
from capstone.pipeline import load_gate

RECOGNISER_NAMES = ("plain", "sap_tuned")


def demo_config() -> dict:
    if not config.DEMO_CONFIG.exists():
        raise FileNotFoundError(f"{config.DEMO_CONFIG} not found: run scripts/setup_demo.py (README.md)")
    return json.loads(config.DEMO_CONFIG.read_text())


class Replay:
    def __init__(self):
        self.cfg = demo_config()
        self.rows = pd.read_json(config.SAP_REPLAY, lines=True, dtype={"id": str})
        self.by_id = {r: i for i, r in enumerate(self.rows["id"])}

    def outcomes(self) -> list[dict]:
        counts = self.rows["outcome"].value_counts()
        return [{"outcome": k, "label": v, "n": int(counts.get(k, 0))} for k, v in OUTCOMES.items()]

    def utterance(self, i: int) -> dict:
        r, g = self.rows.iloc[i], self.cfg["gate"]
        view = layer_view(r["hyps"], r["scores"], r["p"], r["output"], abstain=g["abstain"], flag=g["flag"],
                          route=self.cfg["route"]["sap"], min_words=g["min_words"])
        return {"id": r["id"], **view, "what_was_said": r["ref"], "outcome": r["outcome"],
                "outcome_label": OUTCOMES[r["outcome"]], "source": "stored"}

    def draw(self, outcome: str | None, seed: int | None, utt_id: str | None) -> dict:
        if utt_id is not None:
            if utt_id not in self.by_id:
                raise KeyError(utt_id)
            return self.utterance(self.by_id[utt_id])
        pool = np.arange(len(self.rows)) if outcome is None else np.flatnonzero(self.rows["outcome"].to_numpy() == outcome)
        if len(pool) == 0:
            raise KeyError(outcome)
        return self.utterance(int(np.random.default_rng(seed).choice(pool)))


class Engine:
    def __init__(self, precomputed: bool = False):
        self.cfg = demo_config()
        self.precomputed = precomputed
        self.clips = json.loads(config.TORGO_CLIPS.read_text()) if config.TORGO_CLIPS.exists() else []
        self.by_id = {c["id"]: c for c in self.clips}
        self.gate = load_gate(config.GATE_PROTOCOL)
        self.lock = threading.Lock()          # one utterance at a time through the models
        self.recognisers, self.corrector = {}, None
        if not precomputed:
            self._load_models()

    def _load_models(self) -> None:
        from capstone.asr import Recognizer
        from capstone.corrector import load_model, resolve_run

        for name in RECOGNISER_NAMES:
            print(f"[demo] loading recogniser: {name}")
            self.recognisers[name] = Recognizer(name)
        info = resolve_run(config.CORRECTOR_CHECKPOINT)
        print(f"[demo] loading corrector: {info['model']} with {config.CORRECTOR_CHECKPOINT}")
        # Half precision, and the adapter folded into the base weights: the corrector then answers in a few seconds
        # on a laptop and leaves memory for the two recognisers. The answers are checked against the stored ones
        # (docs/demo.md, "Before the talk").
        tok, model = load_model(info["model"], adapter=info["adapter"], load_in_4bit=info["load_in_4bit"], half=True)
        self.corrector = (tok, model.merge_and_unload(), info)
        self._score(["turn on the lights", "turn off the lights"], [-0.2, -0.6])   # loads the tagger before the first request
        self._correct(["turn on the lights please", "turn off the lights please"], [-0.2, -0.6])

    def examples(self) -> list[dict]:
        return [{"id": c["id"], "label": f"Clip {i}", "lead": c["outcome"] == "lead"} for i, c in enumerate(self.clips, 1)]

    def _score(self, hyps: list[str], scores: list[float]) -> float:
        return float(self.gate.score(pd.DataFrame([{"hyps": hyps, "scores": scores}]))[0])

    def _correct(self, hyps: list[str], scores: list[float]) -> str:
        from capstone.corrector import run_rows

        tok, model, info = self.corrector
        out, _ = run_rows(model, tok, pd.DataFrame([{"hyps": hyps, "scores": scores}]), info["prompt"], info["chat_template"],
                          config.CORRECTOR_MODE, info["max_new_tokens"] or 64, batch_size=8)
        return out[0]

    def _view(self, hyps: list[str], scores: list[float], output: str | None, latency: dict[str, float]) -> dict:
        g = self.cfg["gate"]
        t = dict(abstain=g["abstain"], flag=g["flag"], route=self.cfg["route"]["torgo"], min_words=g["min_words"])
        t0 = time.perf_counter()
        p = self._score(hyps, scores)
        latency["gate"] = 1000 * (time.perf_counter() - t0)
        if output is None and needs_corrector(hyps, p, **t):
            t0 = time.perf_counter()
            output = self._correct(hyps, scores)
            latency["corrector"] = 1000 * (time.perf_counter() - t0)
        return layer_view(hyps, scores, p, output, **t)

    def run_audio(self, audio: np.ndarray, recognizer: str, utt_id: str = "upload") -> dict:
        if self.precomputed:
            raise RuntimeError("the backend was started with --precomputed: no recogniser is loaded")
        with self.lock:
            row = self.recognisers[recognizer].nbest(audio)
            latency = {"recogniser": sum(row["latency_ms"].values())}
            view = self._view(row["hyps"], row["scores"], None, latency)
        return {"id": utt_id, **view, "recognizer": recognizer, "source": "live",
                "latency_ms": {k: round(v, 1) for k, v in latency.items()}}

    def run_example(self, utt_id: str, recognizer: str) -> dict:
        clip = self.by_id[utt_id]
        if self.precomputed:
            s = clip["stored"][recognizer]
            with self.lock:
                view = self._view(s["hyps"], s["scores"], s["output"], {})
            res = {"id": utt_id, **view, "recognizer": recognizer, "source": "stored"}
        else:
            from capstone.asr import load_audio

            res = self.run_audio(load_audio(clip["audio"]), recognizer, utt_id)
        return {**res, "what_was_said": clip["what_was_said"]}

