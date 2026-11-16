"""
Central configuration for the backend.
All PLACEHOLDER values are marked — replace them once calibrated from EDA.
"""
import sys
from pathlib import Path

# Repo root directory
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Path to the trained LoRA adapter checkpoint
ADAPTER_PATH = str(REPO_ROOT / "models" / "checkpoint-1946")

# Path to trained gate model
GATE_MODEL_PATH = REPO_ROOT / "models" / "boosted_meaning_error_published.joblib"

# Whisper model size.  "base" is fast; swap to "medium" / "large-v3" for accuracy.
WHISPER_MODEL_SIZE = "base"

# Number of N-best hypotheses Whisper should return
ASR_BEAM_SIZE = 5

# ---------------------------------------------------------------------------
# Abstention thresholds  ⚠️  PLACEHOLDER — calibrate from EDA
# ---------------------------------------------------------------------------
# Top-1 average log-probability below this → consider the ASR unsure
# TODO: derive from EDA confidence-score distribution (e.g. percentile cutoff)
ABSTAIN_LOG_PROB_THRESHOLD: float = -1.5   # PLACEHOLDER

# Gap between top-1 and top-2 candidate scores below this → low discrimination
# TODO: derive from EDA score-gap analysis
ABSTAIN_SCORE_GAP_THRESHOLD: float = 0.05  # PLACEHOLDER

# Top-1 avg log-prob above this → pass straight through (no rewriter needed)
# TODO: derive from EDA confident-pass distribution
PASS_LOG_PROB_THRESHOLD: float = -0.4      # PLACEHOLDER

# ---------------------------------------------------------------------------
# Inference settings  (match Cell 23 / Cell 24 in notebook)
# ---------------------------------------------------------------------------
REWRITER_MAX_NEW_TOKENS = 64
REWRITER_TEMPERATURE = 0.1
REWRITER_DO_SAMPLE = False

# ---------------------------------------------------------------------------
# CORS — tighten in production
# ---------------------------------------------------------------------------
ALLOWED_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
