#!/usr/bin/env bash
# One-time setup: creates a Python venv and installs everything.
set -e
cd "$(dirname "$0")"

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# RTX 50-series (Blackwell) GPUs need PyTorch built for CUDA 12.8
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install --no-cache-dir -r requirements.txt

# Download the model once now so the first run is fast (~1 GB)
python -c "from transformers import AutoProcessor, AutoModelForImageTextToText as M; \
m='HuggingFaceTB/SmolVLM2-500M-Video-Instruct'; AutoProcessor.from_pretrained(m); M.from_pretrained(m)"

echo "Setup done. Activate with: source $(pwd)/.venv/bin/activate"
