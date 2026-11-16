"""
Interactive test script for ASR N-best extraction.

Usage:
  # 1. Run automated test with synthetic audio clips:
  python webapp/backend/test_asr.py

  # 2. Or test on your own audio file (WAV, MP3, M4A, etc.):
  python webapp/backend/test_asr.py path/to/your/audio.wav
"""
import subprocess
import sys
from pathlib import Path

# Add backend directory to path
backend_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(backend_dir))

from models import asr
import config


def print_candidates(title: str, candidates: list[dict]):
    print(f"\n{'='*70}")
    print(f" {title}")
    print(f"{'='*70}")
    unique_texts = set(c["text"] for c in candidates)
    print(f"Total Hypotheses: {len(candidates)} | Unique Texts: {len(unique_texts)}")
    print("-" * 70)
    for i, c in enumerate(candidates, 1):
        score = c["score"]
        conf = c["word_confidences"][0] if c.get("word_confidences") else 0.0
        print(f"  [{i}] Score: {score:>7.3f} (Conf: {conf:4.0%}) | Text: {c['text']!r}")
    print("=" * 70)


def test_file(path: str):
    print(f"\n[Test] Transcribing user audio file: {path}")
    with open(path, "rb") as f:
        audio_bytes = f.read()
    candidates = asr.transcribe(audio_bytes)
    print_candidates(f"Results for '{Path(path).name}'", candidates)


def run_automated_suite():
    print("\n[Suite] Generating synthetic audio samples using macOS speech synthesizer...")

    # Sample 1: Clear, crisp speech
    clear_wav = "/tmp/test_clear.wav"
    subprocess.run(
        "say 'Turn off the lights in the kitchen' -o /tmp/test_clear.aiff && afconvert -f WAVE -d LEI16@16000 /tmp/test_clear.aiff /tmp/test_clear.wav",
        shell=True,
        check=True,
    )

    # Sample 2: Fast, ambiguous speech (sounds like 'wreck a nice beach' or 'recognize speech')
    ambiguous_wav = "/tmp/test_ambiguous.wav"
    subprocess.run(
        "say -r 250 'recognize speech' -o /tmp/test_ambiguous.aiff && afconvert -f WAVE -d LEI16@16000 /tmp/test_ambiguous.aiff /tmp/test_ambiguous.wav",
        shell=True,
        check=True,
    )

    with open(clear_wav, "rb") as f:
        clear_bytes = f.read()
    with open(ambiguous_wav, "rb") as f:
        ambiguous_bytes = f.read()

    # Run transcription
    cands_clear = asr.transcribe(clear_bytes)
    print_candidates("Test 1: Clear Speech ('Turn off the lights in the kitchen')", cands_clear)

    cands_ambiguous = asr.transcribe(ambiguous_bytes)
    print_candidates("Test 2: Fast/Ambiguous Speech ('recognize speech')", cands_ambiguous)

    # Clean up
    subprocess.run("rm -f /tmp/test_clear.* /tmp/test_ambiguous.*", shell=True)


if __name__ == "__main__":
    asr.load_model()

    if len(sys.argv) > 1:
        test_file(sys.argv[1])
    else:
        run_automated_suite()
