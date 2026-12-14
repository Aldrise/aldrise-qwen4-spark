#!/usr/bin/env bash
# TP 1 on GB10. The two profiles require different compiled verifiers.
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
fail() { echo "ALDRISE: $*" >&2; exit 1; }
usage() { echo 'Usage: scripts/start_aldrise_v8.sh [--mode standard|precision] [--check]'; }
mode=standard
check=0
while (($#)); do
  case $1 in
    --mode|--profile) (($# >= 2)) || fail "Missing mode"; mode=$2; shift 2 ;;
    --check) check=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

cpp=/cal/aldrise_q4_dspark24_v20_deep_98k_q3
web=/cal/aldrise_q4_dspark24_v20_webpy_98k_q3
text=/cal/aldrise_q4_dspark24_v20_think_98k_q3
go=/cal/aldrise_q4_dspark24_v20_go_98k_q3
case $mode in
  standard|default|speed)
    mode=standard
    bin=$repo/build
    envfile=$repo/unified_decode.env
    case ${MOE_VARIANT:-${SPEED_MOE:-osaq295}} in
      osaq295) w13=q4_qtip_w13_osaq295_tp1.bin; w2=q4_qtip_w2_osaq295_tp1.bin ;;
      mip1) w13=q4_qtip_w13_mip1_266b_tp1.bin; w2=q4_qtip_w2_mip1_268b_tp1.bin ;;
      *) fail 'MOE_VARIANT must be osaq295 or mip1' ;;
    esac
    # D=10 and 20 -> 10 come from Q4_W22_DEPTHS and Q4_W16_TRIALS.
    policy=(--prefix-cache --kv-dtype fp8 --dense-qtip-keep-out 0
      --lm-cert-pca32 /cal/q4_lm_cert_pca32.bin --v8-tree-fill 1 --draft-temp-cap 0.55
      --no-auto-0tv --temp 0 --dspark16-dir "$cpp" --dspark-2pass 0
      --dspark-pool "cpp=$cpp,web=$web,py=$web,prose=$text,go=$go" --tree-m 16
      --sam-graft-min-match 3 --template-sam-bypass-run 10 --template-sam-bypass-m 24)
    ;;
  precision|leaderboard)
    mode=precision
    bin=$repo/build/precision
    envfile=$repo/modes/precision/engine.env
    w13=q4_qtip_w13_w21_osaq10_tp1.bin
    w2=q4_qtip_w2_w21_osaq10_tp1.bin
    # Enables the prefix cache by default and accepts only the negative switch.
    policy=(--moe-short-topk 12 --kv-dtype bf16 --dense-qtip-keep-out 4
      --v8-tree-fill 0 --v8-cascade 0 --draft-temp-cap 0.50 --dspark16-dir "$text"
      --dspark-pool "prose=$text,cpp=$cpp,py=$web,go=$go,web=$web" --tree-m 24
      --sam-adaptive --template-sam-bypass-run 18 --template-sam-bypass-m 48)
    ;;
  *) fail "Unknown mode $mode" ;;
esac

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
[[ -s $bin/q4_engine && -s $bin/libdual_sam_v2.so ]] || fail "Build the $mode engine first"
[[ -s $envfile && -s $repo/server/server_ipc.py ]] || fail 'Incomplete checkout'
python3 -B "$repo/scripts/check_v8_assets.py" "$mode" "$w13" "$w2" "$cal" "$mount" "$snapshot"
if ((check)); then exit 0; fi

# No process or container is replaced. On startup failure remove only our own IDs.
engine=aldrise_v8_engine
http=aldrise_v8_http
docker image inspect "$image" >/dev/null
for name in "$engine" "$http"; do
  if docker container inspect "$name" &>/dev/null; then fail "Container $name already exists"; fi
done
listeners=$(ss -Hlt "sport = :$port")
[[ -z $listeners ]] || fail "Port $port is in use"
runtime=$(mktemp -d /dev/shm/aldrise-v8.XXXXXXXX)
sock=$runtime/engine.sock
echo "Runtime directory $runtime"
cp "$cal/q4_lt_algos_sm121.bin" "$runtime/"
sed -e 's/^export //' -e 's|=/release/|=/cal/|' "$envfile" > "$runtime/engine.env"
for name in Q4_ARCHIVE_MAX_MB Q4_SKIP_MISS_ARCHIVE; do
  if [[ -v $name ]]; then
    [[ ${!name} =~ ^[0-9]+$ ]] || fail "Invalid value for $name"
    printf '%s=%s\n' "$name" "${!name}" >> "$runtime/engine.env"
  fi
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
common=(--pull=never --network host --ipc host --gpus all --cpuset-cpus 5-9,15-19 --init
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
  -v "$mount:/hf:ro" -v "$runtime:$runtime")
engine_id=$(docker create --name "$engine" "${common[@]}" --ulimit memlock=-1:-1 \
  --env-file "$runtime/engine.env" -v "$cal:/cal:ro" -v "$bin:/engine:ro" \
  --entrypoint /usr/bin/taskset "$image" -c 5-9,15-19 /engine/q4_engine \
  --model "$model" --cache-dir "$runtime" --tp 1 --threads 10 \
  --max-ctx 1048576 --max-batch 8 --prefill-chunk 8192 \
  --dense-mode fp8 --qtip-short-prefill --dense-qtip /cal/q4_dense_qtip_allk7_tp1.bin \
  --gdn-treewy --lm-pass1-1bit --lm-hot-vocab /cal/vocab_q4_32768_hot.bin \
  --ple-4bit /cal/q4_ple_4bit_tp1.bin --disagg-nvfp4-prefill --moe-qtip-safe25b \
  --moe-qtip-w13 "/cal/$w13" --moe-qtip-w2 "/cal/$w2" \
  --judge-max-bridges 0 --l2-pin --cuda-graph --rsm standard \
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
grep -F 'scratch_rows=8192' "$runtime/engine-start.log"
if [[ $mode == precision ]]; then
  for stamp in 'Top-12 Eq.4 index mode=2' 'all phases 24->14->10' \
               'W11 FP8 QSA at M>=8192, BF16 KV' 'deferred PF128 shared gate 1'; do
    grep -F "$stamp" "$runtime/engine-start.log"
  done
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
    trap - EXIT INT TERM
    echo "ALDRISE V8.0 ($mode) ready at http://$probe:$port/v1"
    exit 0
  fi
  sleep 1
done
fail 'HTTP readiness timeout'
