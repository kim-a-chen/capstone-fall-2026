"""
Full End-to-End Pipeline Verification Script:
Audio -> ASR (CTranslate2 Whisper N-best) -> Gate (11 features) -> Routing Decision

Usage:
    python webapp/backend/test_pipeline.py
"""
import subprocess
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(backend_dir))

from models import asr
from capstone.gate import Gate


def run_pipeline_test():
    print("=" * 70)
    print(" END-TO-END PIPELINE TEST: ASR -> GATE -> ROUTING")
    print("=" * 70)

    # 1. Load models
    asr.load_model()
    gate_path = Path("models/boosted_meaning_error_published.joblib")
    if not gate_path.exists():
        print(f"Error: Gate model not found at {gate_path}")
        return
    gate = Gate.load(gate_path)
    print(f"[Gate] Loaded {gate_path.name}")
    print(f"       Abstain threshold: {gate.meta['abstain']:.3f} | Route threshold: {gate.meta['route']:.3f}\n")

    # 2. Synthesize 3 test scenarios:
    #    Scenario A: Clear speech -> Expect PASS (confident)
    #    Scenario B: Ambiguous / slightly slurred speech -> Expect CORRECT (uncertain -> rewriter)
    #    Scenario C: Incomprehensible noise -> Expect ABSTAIN (too broken to rewrite)
    scenarios = [
        ("Scenario A (Clear Speech)", "say 'turn on the lights in the kitchen' -o /tmp/sc_a.aiff && afconvert -f WAVE -d LEI16@16000 /tmp/sc_a.aiff /tmp/sc_a.wav", "/tmp/sc_a.wav"),
        ("Scenario B (Rapid / Ambiguous Speech)", "say -r 260 'recognize speech' -o /tmp/sc_b.aiff && afconvert -f WAVE -d LEI16@16000 /tmp/sc_b.aiff /tmp/sc_b.wav", "/tmp/sc_b.wav"),
    ]

    for name, cmd, wav_path in scenarios:
        subprocess.run(cmd, shell=True, check=True)
        with open(wav_path, "rb") as f:
            audio_bytes = f.read()
        eval_sample(name, audio_bytes, gate)

    # Scenario C: Pure noise
    import wave
    sr = 16000
    noise_samples = (np.random.default_rng(123).normal(0, 0.1, sr * 2) * 32767).astype(np.int16)
    noise_path = "/tmp/sc_c.wav"
    with wave.open(noise_path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(noise_samples.tobytes())

    with open(noise_path, "rb") as f:
        eval_sample("Scenario C (Pure Acoustic Noise)", f.read(), gate)

    # Cleanup
    subprocess.run("rm -f /tmp/sc_a.* /tmp/sc_b.* /tmp/sc_c.*", shell=True)


def eval_sample(scenario_name: str, audio_bytes: bytes, gate: Gate):
    print("-" * 70)
    print(f" {scenario_name}")
    print("-" * 70)

    # Step 1: ASR Transcription
    candidates = asr.transcribe(audio_bytes)
    print("ASR Hypotheses (5-best beam):")
    for i, c in enumerate(candidates, 1):
        print(f"  {i}. [score: {c['score']:>6.2f}] {c['text']!r}")

    # Step 2: Gate Evaluation
    df = pd.DataFrame([{
        "hyps": [c["text"] for c in candidates],
        "scores": [c["score"] for c in candidates],
    }])
    p_error = gate.score(df)[0]
    decision = gate.decide(df)[0]

    # Step 3: Route mapping
    state_map = {
        "pass": ("CONFIDENT (Green)", "Emit Top-1 directly to user (no rewriter needed)"),
        "correct": ("UNCERTAIN (Yellow)", "Send candidate list to LoRA Rewriter for correction"),
        "abstain": ("ABSTAIN (Red)", "Do not emit transcript; ask user to repeat"),
    }
    ui_state, action = state_map[decision]

    print(f"\nGate Prediction:")
    print(f"  P(Meaning Error) : {p_error:>6.1%}")
    print(f"  Pipeline Decision: {decision.upper()}")
    print(f"  UI State Rendered: {ui_state}")
    print(f"  Action Taken     : {action}\n")


if __name__ == "__main__":
    run_pipeline_test()
