#!/usr/bin/env bash
set -euo pipefail
HF_REPO="${ALDRISE_HF_REPO:-ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121}"
NVFP4_REPO="${ALDRISE_NVFP4_HF_REPO:-RadixArk/Qwen4-35B-A3B-NVFP4}"
MODEL_DIR="${ALDRISE_MODEL_DIR:-$HOME/.cache/aldrise/Qwen4-35B-A3B-ALDRISE-SM121}"
SM_ARCH="${SM_ARCH:-sm_121a}"
WITH_NVFP4=0

for arg in "$@"; do
  if [[ "$arg" == "--with-nvfp4-prefill" ]]; then
    WITH_NVFP4=1
  fi
done

echo "[ALDRISE] Building Docker image aldrise-qwen4:latest (SM_ARCH=${SM_ARCH})..."
docker build --build-arg SM_ARCH="${SM_ARCH}" -t aldrise-qwen4:latest .

echo "[ALDRISE] Downloading standalone 32.4 GB weight bundle (${HF_REPO}) -> ${MODEL_DIR}..."
mkdir -p "${MODEL_DIR}"
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "${MODEL_DIR}:/weights" \
  aldrise-qwen4:latest \
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_REPO}', local_dir='/weights')"

if (( WITH_NVFP4 == 1 )); then
  echo "[ALDRISE] Downloading optional NVFP4 prefill MoE shards (${NVFP4_REPO}) -> ${MODEL_DIR}/nvfp4_prefill (enables 10,000+ tok/s --disagg-nvfp4-prefill)..."
  mkdir -p "${MODEL_DIR}/nvfp4_prefill"
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "${MODEL_DIR}/nvfp4_prefill:/nvfp4" \
    aldrise-qwen4:latest \
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${NVFP4_REPO}', local_dir='/nvfp4')"
fi

echo "[ALDRISE] Ready! Launch the 1M-context OpenAI + Anthropic server with: ./scripts/serve_tp1.sh"
