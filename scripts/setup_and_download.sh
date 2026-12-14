#!/usr/bin/env bash
# Download only on explicit request. Runtime launches are fully offline.
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
export HF_HUB_CACHE=${HF_HUB_CACHE:-"$HOME/.cache/huggingface/hub"}
cal=${QUANT_CAL:-"$HOME/.cache/aldrise/v8/quant_cal"}
rev=7d83fac3c8f038eebf69d6373e332853fb5001a7
sidecar_repo=${V8_SIDECAR_REPO:-ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121}
command -v hf >/dev/null || { echo 'Install the Hugging Face CLI (huggingface_hub).' >&2; exit 1; }
dest=(--cache-dir "$HF_HUB_CACHE")
if [[ -n ${MODEL_DIR:-} ]]; then dest=(--local-dir "$MODEL_DIR"); fi
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision "$rev" "${dest[@]}"
if [[ $sidecar_repo != none ]]; then
  mkdir -p "$cal"
  mapfile -t files < <(awk '{print $2}' "$repo/SHA256SUMS.sidecars")
  hf download "$sidecar_repo" "${files[@]}" --local-dir "$cal"
  (cd "$cal" && sha256sum --strict -c "$repo/SHA256SUMS.sidecars")
else
  echo "Install the V8 sidecars in $cal as described in scripts/download_v8_sidecars.md."
fi
