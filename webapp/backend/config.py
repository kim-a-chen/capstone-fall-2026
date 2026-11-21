"""Where the demo's backend finds things. Nothing here is tuned: thresholds come from the trained gate and from
data/demo/config.json, which scripts/setup_demo.py writes."""
from capstone.corrector import RUNS_DIR
from capstone.data import DATA_DIR

DEMO_DIR = DATA_DIR / "demo"                      # git-ignored: transcripts for the screen only
SAP_REPLAY = DEMO_DIR / "sap_replay.jsonl"
TORGO_CLIPS = DEMO_DIR / "torgo_clips.json"
DEMO_CONFIG = DEMO_DIR / "config.json"

GATE_PROTOCOL = "published"
CORRECTOR_CHECKPOINT = RUNS_DIR / "judge_editor_3b" / "final"   # the system of report/corrector.md
CORRECTOR_MODE = "rerank_all"

ALLOWED_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
