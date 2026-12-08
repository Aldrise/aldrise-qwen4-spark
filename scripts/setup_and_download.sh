#!/usr/bin/env bash
set -euo pipefail
HF_REPO="${ALDRISE_HF_REPO:-ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121}"
MODEL_DIR="${ALDRISE_MODEL_DIR:-$HOME/.cache/aldrise/Qwen4-35B-A3B-ALDRISE-SM121}"
SM_ARCH="${SM_ARCH:-sm_121a}"

echo "[ALDRISE] Building Docker image aldrise-qwen4:latest (SM_ARCH=${SM_ARCH})..."
docker build --build-arg SM_ARCH="${SM_ARCH}" -t aldrise-qwen4:latest .

echo "[ALDRISE] Downloading standalone 32.4 GB weight bundle (${HF_REPO}) -> ${MODEL_DIR}..."
mkdir -p "${MODEL_DIR}"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "${MODEL_DIR}:/weights" \
  aldrise-qwen4:latest \
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_REPO}', local_dir='/weights')"

echo "[ALDRISE] Ready! Launch the 1M-context OpenAI server with: ./scripts/serve_tp1.sh"
