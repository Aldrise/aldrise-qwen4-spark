#!/usr/bin/env bash
# TP 1 on GB10. Both decode policies use the same executable and Top-8 prefill.
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
fail() { echo "ALDRISE: $*" >&2; exit 1; }
usage() {
  echo 'Usage: scripts/start_aldrise_v8.sh [--check] [--verify-hashes]'
  echo 'Environment: KV_DTYPE=bf16|fp8 MIRROR=0|1 MOE_VARIANT=osaq10|osaq295|mip1 MOE_DECODE_TOPK=12|8 MOE_DECODE_THINKING_ONLY=0|1 HOT32K=0|1 DENSE_KEEP_OUT=0..5 VERIFY_HASHES=0|1'
}
check=0
verify_hashes=${VERIFY_HASHES:-0}
while (($#)); do
  case $1 in
    --check) check=1; shift ;;
    --verify-hashes) verify_hashes=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
[[ $verify_hashes == 0 || $verify_hashes == 1 ]] || fail 'VERIFY_HASHES must be 0 or 1'

cpp=/cal/aldrise_q4_dspark24_v20_deep_98k_q3
web=/cal/aldrise_q4_dspark24_v20_webpy_98k_q3
text=/cal/aldrise_q4_dspark24_v20_think_98k_q3
go=/cal/aldrise_q4_dspark24_v20_go_98k_q3
bin=$repo/build
envfile=$repo/unified_decode.env
variant=${MOE_VARIANT:-osaq295}
case $variant in
  osaq10) w13=q4_qtip_w13_w21_osaq10_tp1.bin; w2=q4_qtip_w2_w21_osaq10_tp1.bin ;;
  osaq295) w13=q4_qtip_w13_osaq295_tp1.bin; w2=q4_qtip_w2_osaq295_tp1.bin ;;
  mip1) w13=q4_qtip_w13_mip1_266b_tp1.bin; w2=q4_qtip_w2_mip1_268b_tp1.bin ;;
  *) fail 'MOE_VARIANT must be osaq10, osaq295 or mip1' ;;
esac

kv=${KV_DTYPE:-fp8}
case $kv in
  bf16) mirror=${MIRROR:-1} ;;
  fp8)  mirror=${MIRROR:-0} ;;
  *) fail 'KV_DTYPE must be bf16 or fp8' ;;
esac
[[ $mirror == 0 || $mirror == 1 ]] || fail 'MIRROR must be 0 or 1'
[[ $mirror == 0 || $kv == bf16 ]] || fail 'MIRROR=1 requires KV_DTYPE=bf16'
topk=${MOE_DECODE_TOPK:-12}
[[ $topk == 8 || $topk == 12 ]] || fail 'MOE_DECODE_TOPK must be 8 or 12'
# An explicit Top-8 selection needs no phase switching.
think_only=${MOE_DECODE_THINKING_ONLY:-$((topk == 12))}
hot32k=${HOT32K:-1}
keep_out=${DENSE_KEEP_OUT:-0}
[[ $keep_out =~ ^[0-5]$ ]] || fail 'DENSE_KEEP_OUT must be an integer from 0 to 5'
[[ $think_only == 0 || $think_only == 1 ]] || fail 'MOE_DECODE_THINKING_ONLY must be 0 or 1'
[[ $hot32k == 0 || $hot32k == 1 ]] || fail 'HOT32K must be 0 or 1'
(( !think_only || topk == 12 )) || fail 'Thinking-only routing requires MOE_DECODE_TOPK=12'

# Opt-in reasoning budget cap. Off by default in unified_decode.env (both 0).
# To enable: export Q4_THINK_BUDGET_CAP=1 and optionally Q4_MAX_THINK_TOKS=1024
# before invoking this launcher; these overrides are forwarded to the engine.
overrides=("Q4_RC20_FP8_QSA=$mirror")
for name in Q4_ARCHIVE_MAX_MB Q4_SKIP_MISS_ARCHIVE Q4_VMM_RELEASE_ON_FINISH Q4_ARCHIVE_MAX_SLOTS Q4_ARCHIVE_SNAPS_KEEP Q4_SLOT_SNAPS Q4_KV_RECLAIM_MIN_AVAIL_MB Q4_KV_RECLAIM_MIN_TOKENS Q4_KV_RECLAIM_POLL_MS Q4_SHORT_BESIDE_PREFILL Q4_TOK_LP_EVERY Q4_DISAGG_MIN_M Q4_PF_NVFP4_MASK Q4_PF_NVFP4_MIN Q4_PF_NVFP4_SKIP_EARLY Q4_PF_NVFP4_SKIP_LATE Q4_W22_ORDERED_PF Q4_V81_SINGLETON Q4_W82_FUSED_SHORTLIST Q4_W18_RTE_LOG Q4_MAX_THINK_TOKS Q4_THINK_BUDGET_CAP Q4_THINK_LOOP_BREAK Q4_W10_GDN_PIPE; do
  if [[ -v $name ]]; then
    [[ ${!name} =~ ^[0-9]+$ ]] || fail "Invalid value for $name"
    overrides+=("$name=${!name}")
  fi
done
case ${Q4_W22_ORDERED_PF:-2} in 1|2) ;; *) fail 'Q4_W22_ORDERED_PF must be 1 or 2' ;; esac
# The proposal tree uses the same depth and widths in both phases.
policy=(--moe-decode-topk "$topk" --prefix-cache --kv-dtype "$kv" --dense-qtip-keep-out "$keep_out"
  --lm-cert-pca32 /cal/q4_lm_cert_pca32.bin --v8-tree-fill 1 --draft-temp-cap 0.55
  --no-auto-0tv --temp 0 --dspark16-dir "$cpp" --dspark-2pass 0
  --dspark-pool "cpp=$cpp,web=$web,py=$web,prose=$text,go=$go" --tree-m 16
  --sam-graft-min-match 3 --template-sam-bypass-run 10 --template-sam-bypass-m 24)
if ((think_only)); then policy+=(--moe-decode-thinking-only); fi
if ((hot32k)); then policy+=(--lm-pass1-1bit --lm-hot-vocab /cal/vocab_q4_32768_hot.bin); fi

host=${HOST:-127.0.0.1}
port=${PORT:-8014}
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port <= 65535)) || fail 'Invalid port'
image=${IMAGE:-vllm/vllm-openai:qwen4}
hub=$(realpath -m -- "${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}")
rev=models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7
snapshot=$(realpath -e -- "${MODEL_DIR:-$hub/$rev}")
cal=$(realpath -e -- "${QUANT_CAL:-$HOME/.cache/aldrise/v8/quant_cal}")
# Preserve relative links through both levels of Hub blob storage.
if [[ $snapshot == "$hub/"* ]]; then
  mount=$hub
  model=/hf/${snapshot#"$hub/"}
else
  mount=$snapshot
  model=/hf
fi
[[ -f $bin/q4_engine && -s $bin/q4_engine && -x $bin/q4_engine &&
   -f $bin/libdual_sam_v2.so && -s $bin/libdual_sam_v2.so ]] || fail "Build the engine first with make -j4"
[[ -f $envfile && -s $envfile && -f $repo/server/server_ipc.py && -s $repo/server/server_ipc.py ]] || fail 'Incomplete checkout'
python3 -B "$repo/scripts/check_v8_assets.py" "$hot32k" "$w13" "$w2" "$cal" "$mount" "$snapshot" "$verify_hashes"
echo "KV=$kv mirror=$mirror experts=$variant topk=$topk thinking_only=$think_only keep_out=$keep_out hot32k=$hot32k"
if ((check)); then exit 0; fi

# No process or container is replaced. On startup failure remove only our own IDs.
engine=aldrise_v81_engine
http=aldrise_v81_http
docker image inspect "$image" >/dev/null
for name in "$engine" "$http"; do
  if docker container inspect "$name" &>/dev/null; then fail "Container $name already exists"; fi
done
listeners=$(ss -Hlt "sport = :$port")
[[ -z $listeners ]] || fail "Port $port is in use"
runtime=$(mktemp -d /dev/shm/aldrise-v81.XXXXXXXX)
sock=$runtime/engine.sock
echo "Runtime directory $runtime"
cp "$cal/q4_lt_algos_sm121.bin" "$runtime/"
sed -e 's/^export //' -e 's|=/release/|=/cal/|' "$envfile" > "$runtime/engine.env"
for pair in "${overrides[@]}"; do
  sed -i "/^${pair%%=*}=/d" "$runtime/engine.env"
  printf '%s\n' "$pair" >> "$runtime/engine.env"
done

engine_id= http_id=
cleanup() {
  local id
  for id in "$http_id" "$engine_id"; do
    [[ -n $id ]] || continue
    docker logs --tail 40 "$id" >&2 || true
    docker rm -f "$id" >/dev/null || true
  done
}
trap cleanup EXIT
trap 'exit 130' INT TERM
# Equal memory and memory+swap limits prevent anonymous container swap.
common=(--memory=120g --memory-swap=120g --pull=never --network host --ipc host --gpus all --cpuset-cpus 5-9,15-19 --init
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -v "$mount:/hf:ro" -v "$runtime:$runtime")
engine_id=$(docker create --name "$engine" "${common[@]}" --ulimit memlock=-1:-1 \
  --env-file "$runtime/engine.env" -v "$cal:/cal:ro" -v "$bin:/engine:ro" \
  --entrypoint /usr/bin/taskset "$image" -c 5-9,15-19 /engine/q4_engine \
  --model "$model" --cache-dir "$runtime" --tp 1 --threads 10 \
  --max-ctx 1048576 --max-batch 8 --prefill-chunk 8192 \
  --dense-mode fp8 --no-qtip-short-prefill --dense-qtip /cal/q4_dense_qtip_allk7_tp1.bin \
  --gdn-treewy \
  --ple-4bit /cal/q4_ple_4bit_tp1.bin --disagg-nvfp4-prefill --moe-qtip-safe25b \
  --moe-qtip-w13 "/cal/$w13" --moe-qtip-w2 "/cal/$w2" \
  --judge-max-bridges 0 --l2-pin --cuda-graph --rsm standard \
  --batch-ecap "${BATCH_ECAP:-48}" --batch-ecap-outer "${BATCH_ECAP_OUTER:-4}" \
  --dspark16-3bit --dspark-bs 24 --tree-mode dtfork \
  --sam-lib /engine/libdual_sam_v2.so --sam-bypass-m 160 --sam-min-match 9 \
  --template-sam-corpus /cal/q4_slot_sam_corpus_v4_clean.ssam3 \
  "${policy[@]}" --ipc-sock "$sock")
http_id=$(docker create --name "$http" "${common[@]}" -v "$repo/server:/server:ro" \
  -e Q4_REQUIRE_VISION_GPU=1 -e Q4_PRELOAD_VISION=1 \
  --entrypoint /usr/bin/taskset "$image" -c 5-9,15-19 python3 -Bu /server/server_ipc.py \
  --ipc-sock "$sock" --tokenizer "$model" --preload-vision --max-ctx 1048576 \
  --served-model-name Qwen/Qwen4-35B-A3B --default-rsm standard --max-batch 8 \
  --host "$host" --port "$port")
running() { [[ $(docker inspect -f '{{.State.Running}}' "$1") == true ]] || fail "Container $1 stopped"; }
docker start "$engine_id" >/dev/null
for ((n=0; n<420; n++)); do
  running "$engine_id"
  [[ -S $sock ]] && break
  sleep 1
done
[[ -S $sock ]] || fail 'Engine readiness timeout'
docker logs "$engine_id" > "$runtime/engine-start.log" 2>&1
grep -F 'DSpark pool active: 4' "$runtime/engine-start.log"
grep -F 'scratch_rows=8192' "$runtime/engine-start.log" | grep -F "kv=$kv " | grep -F 'vmm_kv=1'
if ((mirror)); then
  grep -F 'W11 FP8 QSA at M>=8192, BF16 KV, VMM mirror through 327680 tokens' "$runtime/engine-start.log"
fi
docker start "$http_id" >/dev/null
probe=$host
if [[ $host == 0.0.0.0 ]]; then probe=127.0.0.1; fi
for ((n=0; n<180; n++)); do
  running "$engine_id"; running "$http_id"
  if curl --noproxy '*' -fsS --max-time 3 "http://$probe:$port/health" 2>/dev/null; then
    echo
    docker logs "$http_id" > "$runtime/http-start.log" 2>&1
    grep -F 'Preloaded Qwen4ExpVisionModel on cuda:0' "$runtime/http-start.log"
    # GB10 uses one physical pool for the page cache and resident weights.
    python3 -IB - "$repo/scripts" "$cal" "$mount" "$snapshot" "$hot32k" "$w13" "$w2" <<'PYTHON'
"""Ask Linux to reclaim clean read-ahead for these loaded weights only."""
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from check_v8_assets import check_file, selected_files

cal, mount, model = [Path(p).resolve(strict=True) for p in sys.argv[2:5]]
names = selected_files(*sys.argv[5:])
files = [(cal, cal / f) for f in names]
shards = sorted(set(json.loads((model / "model.safetensors.index.json").read_text())["weight_map"].values()))
files += [(mount, model / s) for s in shards]
advised = 0
for root, path in files:
    check_file(root, path)
    with path.open("rb") as handle:
        try:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            continue
        advised += 1
print(f"Weight file cache release requested for {advised} of {len(files)} files")
PYTHON
    trap - EXIT INT TERM
    echo "ALDRISE V8.3 ($variant, decode topk=$topk thinking_only=$think_only hot32k=$hot32k) ready at http://$probe:$port/v1"
    exit 0
  fi
  sleep 1
done
fail 'HTTP readiness timeout'
