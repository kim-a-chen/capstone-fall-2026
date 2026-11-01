# Zero-Enrollment AI Communication Companion — Webapp

## Testing Modes

There are three ways to run the backend depending on what you have available locally.

---

### Mode 1 — Mock (no models needed) ✅ works right now

Zero dependencies beyond FastAPI. Rotates through all three UI states
(`confident → uncertain → abstain → confident …`) on every upload.

```bash
# Terminal 1 — backend
cd webapp/backend
uvicorn mock_main:app --reload --port 8000

# Terminal 2 — frontend
cd webapp/frontend
npm run dev   # → http://localhost:5173
```

Upload any audio file (or the same file multiple times) to see each state.

---

### Mode 2 — Real ASR, stubbed rewriter (Whisper runs locally, no GPU needed)

Downloads Whisper `base` model (~150 MB) on first run. Tests real audio → ASR →
abstention pipeline. The rewriter is stubbed (returns Whisper top-1 as "uncertain").

```bash
# Terminal 1 — backend
cd webapp/backend
pip install -r requirements.txt
uvicorn asr_only_main:app --reload --port 8000

# Terminal 2 — frontend
cd webapp/frontend
npm run dev
```

> **Note:** First startup downloads the Whisper `base` model from HuggingFace (~150 MB).

---

### Mode 3 — Full stack (requires local LoRA checkpoint + GPU)

```bash
# 1. Download checkpoint-1800 from Google Drive to your machine
# 2. Update ADAPTER_PATH in backend/config.py
# 3. Run:
cd webapp/backend
uvicorn main:app --reload --port 8000
```

---

## Model path

The LoRA adapter was trained in `Capstone EDA.ipynb` (Cell 22) and saved to:

```
Google Drive → MyDrive/dysarthria-rewrite-engine-1B/checkpoint-1800
```

Download this folder locally and update `ADAPTER_PATH` in [`backend/config.py`](backend/config.py).

---

## Abstention thresholds

All three threshold values in `backend/config.py` are marked `# PLACEHOLDER`.
Calibrate from EDA confidence-score distributions before production use.

| Variable | Current value | Meaning |
|---|---|---|
| `PASS_LOG_PROB_THRESHOLD` | `-0.4` | Above this → emit top-1 directly (confident) |
| `ABSTAIN_LOG_PROB_THRESHOLD` | `-1.5` | Below this → refuse to emit (abstain) |
| `ABSTAIN_SCORE_GAP_THRESHOLD` | `0.05` | Score gap too small → abstain |

