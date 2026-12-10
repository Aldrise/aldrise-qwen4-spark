#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="${ALDRISE_MODEL_DIR:-$HOME/.cache/aldrise/Qwen4-35B-A3B-ALDRISE-SM121}"
NVFP4_DIR="${ALDRISE_NVFP4_MODEL_DIR:-${MODEL_DIR}/nvfp4_prefill}"
SNAP_DIR="${ALDRISE_SNAP_DIR-$HOME/.cache/aldrise/asnap_cache}"
PORT="${PORT:-8014}"
MAX_CTX="${MAX_CTX:-1048576}"
MAX_BATCH="${MAX_BATCH:-1}"
PREFILL_CHUNK="${PREFILL_CHUNK:-4096}"
IMAGE="${ALDRISE_IMAGE:-aldrise-qwen4:latest}"
SOCK_PATH="/dev/shm/aldrise_q4.sock"

if [[ "${1:-}" == "--stop" ]]; then
  docker rm -f aldrise_q4_http aldrise_q4_engine 2>/dev/null || true
  rm -f "$SOCK_PATH"
  echo "[ALDRISE] Stopped containers."
  exit 0
fi

if [[ ! -d "${MODEL_DIR}/base_dense_bf16" ]]; then
  echo "[ALDRISE] ERROR: Weights not found at ${MODEL_DIR}/base_dense_bf16 (set ALDRISE_MODEL_DIR or run ./scripts/setup_and_download.sh)." >&2
  exit 1
fi

# Auto-detect NVIDIA GB10 Cortex-X925 P-cores on DGX Spark; omit pinning on x86_64 workstations
CPUSET_ARGS=()
if lscpu 2>/dev/null | grep -qi "Cortex-X925"; then
  CPUSET_ARGS=(--cpuset-cpus="${CPUSET_PCORES:-5-9,15-19}")
fi

BATCH_STATE_ARGS=()
if (( MAX_BATCH >= 16 )); then
  BATCH_STATE_ARGS=(--gdn-state-int8 --qsa-k-bf16 --vl1-tau "${VL1_TAU:-0.08}")
fi

# Auto-enable 10,000+ tok/s disaggregated NVFP4 prefill if NVFP4 MoE shards are present (disable with DISAGG_NVFP4=0)
EXTRA_MOUNTS=()
DISAGG_ARGS=()
BASE_MODEL_CONTAINER_PATH="/weights/base_dense_bf16"
if [[ "${DISAGG_NVFP4:-1}" != "0" && -d "${NVFP4_DIR}" && -f "${NVFP4_DIR}/config.json" ]]; then
  EXTRA_MOUNTS+=(-v "${NVFP4_DIR}:/nvfp4_weights:ro")
  BASE_MODEL_CONTAINER_PATH="/nvfp4_weights"
  DISAGG_ARGS=(--disagg-nvfp4-prefill)
  echo "[ALDRISE] Disaggregated NVFP4 prefill active (10,000+ tok/s 32K cold prefill from ${NVFP4_DIR})."
fi

# Optional persistent NVMe .asnap cold-restart prefix snapshots (set ALDRISE_SNAP_DIR="" to disable)
SNAP_ARGS=()
if [[ -n "${SNAP_DIR}" ]]; then
  mkdir -p "${SNAP_DIR}"
  EXTRA_MOUNTS+=(-v "${SNAP_DIR}:/asnap")
  SNAP_ARGS=(--snap-dir /asnap)
fi

docker rm -f aldrise_q4_http aldrise_q4_engine 2>/dev/null || true
rm -f "$SOCK_PATH"

docker run -d --name aldrise_q4_engine \
  -u "$(id -u):$(id -g)" -e HOME=/tmp \
  "${CPUSET_ARGS[@]}" \
  --gpus all --ipc=host --network=host --ulimit memlock=-1 \
  -v "${MODEL_DIR}:/weights:ro" \
  "${EXTRA_MOUNTS[@]}" \
  -v "/dev/shm:/dev/shm" \
  --entrypoint /app/bin/q4_engine \
  "${IMAGE}" \
  --model "${BASE_MODEL_CONTAINER_PATH}" \
  --dense-mode fp8 --lm-pass1-1bit \
  --lm-hot-vocab /weights/vocab_q4_32768_hot.bin \
  --cache-dir /dev/shm/aldrise_q4_cache \
  --ple-4bit /weights/q4_ple_4bit_tp1.bin \
  --dspark16-dir /weights/dspark16_v3_q3 \
  --moe-qtip-w13 /weights/q4_qtip_w13_optA_tp1.bin \
  --moe-qtip-w2  /weights/q4_qtip_w2_353b_tp1.bin \
  --temp-think 0.93 --thermal-kick 1.05 \
  --max-ctx "${MAX_CTX}" --max-batch "${MAX_BATCH}" --prefill-chunk "${PREFILL_CHUNK}" \
  "${DISAGG_ARGS[@]}" "${SNAP_ARGS[@]}" \
  --tree-mode linear --tree-m 12 --dspark-bs 12 --draft-temp-cap 0.50 \
  --sam-lib /app/bin/libdual_sam_v2.so \
  --sam-min-match 6 --sam-bypass-m 160 --moe-sam-ecap 32 \
  --gdn-treewy "${BATCH_STATE_ARGS[@]}" --cuda-graph --rsm standard \
  --ipc-sock "${SOCK_PATH}"

for _ in $(seq 1 180); do
  [[ -S "${SOCK_PATH}" ]] && break
  sleep 1
done
if [[ ! -S "${SOCK_PATH}" ]]; then
  echo "[ALDRISE] ERROR: Engine IPC socket did not appear within 180s:"
  docker logs --tail 50 aldrise_q4_engine || true
  exit 1
fi

docker run -d --name aldrise_q4_http \
  -u "$(id -u):$(id -g)" -e HOME=/tmp \
  "${CPUSET_ARGS[@]}" \
  --ipc=host --network=host \
  -v "${MODEL_DIR}:/weights:ro" \
  -v "/dev/shm:/dev/shm" \
  --entrypoint python3 \
  "${IMAGE}" \
  /app/server/server_ipc.py \
  --ipc-sock "${SOCK_PATH}" \
  --tokenizer /weights/base_dense_bf16 \
  --served-model-name Qwen/Qwen4-35B-A3B \
  --default-rsm standard \
  --max-batch "${MAX_BATCH}" --max-ctx "${MAX_CTX}" \
  --host 0.0.0.0 --port "${PORT}"

echo "[ALDRISE] Live on http://127.0.0.1:${PORT}/v1 (OpenAI SSE + /tokenize + Anthropic /v1/messages for Claude Code)"
