#!/usr/bin/env bash
# Set up a fresh machine (an AWS GPU instance, or any Linux or macOS box) to train the corrector:
# uv, the environment, the two text datasets, the speaker-disjoint export, the final gate under both
# protocols, and the fast tests. Run from anywhere inside the clone; takes about fifteen minutes,
# most of it the datasets and the gates. Needs curl and git; on a GPU machine it stops early when torch
# cannot see the GPU (the locked torch wheels are CUDA 13 builds and need NVIDIA driver 580 or newer),
# before anything is downloaded. It does not install aws or tmux; the AWS Deep Learning images carry
# both. For gated Hub weights (Llama), export HF_TOKEN first; Qwen weights need no token.
#
#     git clone -b kchen git@github.com:kim-a-chen/capstone-fall-2026.git && cd capstone-fall-2026
#     bash scripts/setup_training.sh
#     uv run python scripts/train_corrector.py --data sap --out data/corrector/pilot --max-steps 50 ...   # docs/corrector.md
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "CUDA device found: installing with the gpu extra (bitsandbytes for 4-bit loading)"
    uv sync --extra gpu
    nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv,noheader
    if ! uv run python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
        echo "error: a GPU is present but torch cannot use it. The locked torch wheels are CUDA 13 builds, which need" >&2
        echo "NVIDIA driver 580 or newer: pick a newer machine image or update the driver, then run this script again." >&2
        exit 1
    fi
else
    uv sync
fi

uv run hf download xiuwenz2/SAP-Hypo5 --repo-type dataset --local-dir data/SAP-Hypo5
uv run hf download PeacefulData/HyPoradise-v0 --repo-type dataset --local-dir data/HyPoradise-v0
uv run python scripts/export_splits.py

for protocol in published speaker-disjoint; do
    if [ ! -f "models/boosted_meaning_error_${protocol}.joblib" ]; then
        uv run python scripts/train_gate.py --protocol "$protocol" --model boosted --features nbest+shape --label meaning_error
    fi
done

uv run pytest -q -m "not slow"
uv run python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| device count', torch.cuda.device_count())"
echo "ready: see docs/corrector.md for the training commands"
