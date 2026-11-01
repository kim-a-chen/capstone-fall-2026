"""
Central configuration for the backend.
All PLACEHOLDER values are marked — replace them once calibrated from EDA.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Model paths
# ---------------------------------------------------------------------------
# Base LLM that the LoRA adapter was trained on top of (Cell 22 / Cell 23)
BASE_MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"

# Path to the trained LoRA adapter checkpoint (Cell 23: checkpoint-1800 on Drive)
# Update this to wherever you've downloaded / mounted the checkpoint locally.
ADAPTER_PATH = "/content/drive/MyDrive/dysarthria-rewrite-engine-1B/checkpoint-1800"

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
