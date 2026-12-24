#!/usr/bin/env bash
# ALDRISE Engine V8.3 Native Bare-Metal Launcher (Zero Docker, Zero Python Runtime)
# Runs bare-metal `build/q4_engine` + native C++17 `build/q4_http` with identical V8 decode policy flags.
set -euo pipefail

repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
fail() { echo "ALDRISE-V8.3: $*" >&2; exit 1; }
usage() {
  echo 'Usage: scripts/start_aldrise_v82_native.sh [start|stop|--check|--verify-hashes]'
  echo 'Environment: PORT=8014 HOST=127.0.0.1 KV_DTYPE=bf16|fp8 MIRROR=0|1 MOE_VARIANT=osaq10|osaq295|mip1 MOE_DECODE_TOPK=12|8 MOE_DECODE_THINKING_ONLY=0|1 HOT32K=0|1 DENSE_KEEP_OUT=0..5'
}

ACTION="start"
check=0
verify_hashes=${VERIFY_HASHES:-0}
while (($#)); do
  case $1 in
    start) ACTION="start"; shift ;;
    stop) ACTION="stop"; shift ;;
    --check) check=1; shift ;;
    --verify-hashes) verify_hashes=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

port=${PORT:-8014}
[[ $port =~ ^[1-9][0-9]{0,4}$ ]] && ((port <= 65535)) || fail 'Invalid port'
RUNTIME_FILE="/tmp/aldrise_v82_native_${port}.pids"

if [[ "$ACTION" == "stop" ]]; then
  if [[ -f "$RUNTIME_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$RUNTIME_FILE" || true
    [[ -n "${HTTP_PID:-}" ]] && kill "$HTTP_PID" 2>/dev/null || true
    [[ -n "${ENG_PID:-}" ]]  && kill "$ENG_PID" 2>/dev/null || true
    sleep 0.5
    [[ -n "${HTTP_PID:-}" ]] && kill -9 "$HTTP_PID" 2>/dev/null || true
    [[ -n "${ENG_PID:-}" ]]  && kill -9 "$ENG_PID" 2>/dev/null || true
    [[ -n "${RUNTIME_DIR:-}" && -d "${RUNTIME_DIR:-}" ]] && rm -rf "$RUNTIME_DIR" || true
    rm -f "$RUNTIME_FILE"
    echo "Stopped ALDRISE V8.3 Native instance on port $port"
  else
    echo "No PID file found at $RUNTIME_FILE"
  fi
  exit 0
fi

hub=$(realpath -m -- "${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}")
rev=models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7
model=$(realpath -e -- "${MODEL_DIR:-$hub/$rev}")
cal=$(realpath -e -- "${QUANT_CAL:-$HOME/.cache/aldrise/v8/quant_cal}")
bin="$repo/build"
envfile="$repo/unified_decode.env"

variant=${MOE_VARIANT:-osaq295}
case $variant in
  osaq10)  w13=q4_qtip_w13_w21_osaq10_tp1.bin; w2=q4_qtip_w2_w21_osaq10_tp1.bin ;;
  osaq295) w13=q4_qtip_w13_osaq295_tp1.bin;    w2=q4_qtip_w2_osaq295_tp1.bin ;;
  mip1)    w13=q4_qtip_w13_mip1_266b_tp1.bin;  w2=q4_qtip_w2_mip1_268b_tp1.bin ;;
  *) fail "Invalid MOE_VARIANT=$variant" ;;
esac

kv=${KV_DTYPE:-fp8}
case $kv in
  bf16) mirror=${MIRROR:-1} ;;
  fp8)  mirror=${MIRROR:-0} ;;
  *) fail "KV_DTYPE must be bf16 or fp8" ;;
esac
[[ $mirror == 0 || $mirror == 1 ]] || fail "MIRROR must be 0 or 1"
[[ $mirror == 0 || $kv == bf16 ]] || fail "MIRROR=1 requires KV_DTYPE=bf16"
topk=${MOE_DECODE_TOPK:-12}
[[ $topk == 8 || $topk == 12 ]] || fail "MOE_DECODE_TOPK must be 8 or 12"
think_only=${MOE_DECODE_THINKING_ONLY:-$((topk == 12))}
hot32k=${HOT32K:-1}
keep_out=${DENSE_KEEP_OUT:-0}
host=${HOST:-127.0.0.1}

[[ -x "$bin/q4_engine" && -f "$bin/libdual_sam_v2.so" && -x "$bin/q4_http" ]] || fail "Build first with make -j4"
if [[ $model == "$hub/"* ]]; then mount="$hub"; else mount="$model"; fi
python3 -B "$repo/scripts/check_v8_assets.py" "$hot32k" "$w13" "$w2" "$cal" "$mount" "$model" "$verify_hashes"
echo "KV=$kv mirror=$mirror experts=$variant topk=$topk thinking_only=$think_only keep_out=$keep_out hot32k=$hot32k"
if ((check)); then exit 0; fi

listeners=$(ss -Hlt "sport = :$port")
[[ -z $listeners ]] || fail "Port $port is already in use (pass PORT=<port> to bind another port)"

cpp="$cal/aldrise_q4_dspark24_v20_deep_98k_q3"
web="$cal/aldrise_q4_dspark24_v20_webpy_98k_q3"
text="$cal/aldrise_q4_dspark24_v20_think_98k_q3"
go="$cal/aldrise_q4_dspark24_v20_go_98k_q3"

runtime=$(mktemp -d /dev/shm/aldrise-v82.XXXXXXXX)
sock="$runtime/engine.sock"
cp "$cal/q4_lt_algos_sm121.bin" "$runtime/"

# Preserve any caller-supplied Q4_* overrides across unified_decode.env defaults.
# Opt-in reasoning budget cap: export Q4_THINK_BUDGET_CAP=1 and optionally
# Q4_MAX_THINK_TOKS=1024 before launching; unified_decode.env keeps both at 0.
# Caller exports are preserved below and override the shipped defaults.
mapfile -t _caller_q4_overrides < <(env | grep -E '^Q4_[A-Za-z0-9_]+=' || true)

sed -e 's|/release/|'"$cal"'/|g' "$envfile" > "$runtime/engine.env.sh"
set -a
# shellcheck disable=SC1090
source "$runtime/engine.env.sh"
export Q4_RC20_FP8_QSA="$mirror"
for _ov in "${_caller_q4_overrides[@]}"; do
  [[ -n "$_ov" ]] && export "${_ov?}"
done
export Q4_W82_FUSED_SHORTLIST="${Q4_W82_FUSED_SHORTLIST:-1}"
set +a

policy=(
  --moe-decode-topk "$topk" --prefix-cache --kv-dtype "$kv" --dense-qtip-keep-out "$keep_out"
  --lm-cert-pca32 "$cal/q4_lm_cert_pca32.bin" --v8-tree-fill 1 --draft-temp-cap 0.55
  --no-auto-0tv --temp 0 --dspark16-dir "$cpp" --dspark-2pass 0
  --dspark-pool "cpp=$cpp,web=$web,py=$web,prose=$text,go=$go" --tree-m 16
  --sam-graft-min-match 3 --template-sam-bypass-run 10 --template-sam-bypass-m 24
)
if ((think_only)); then policy+=(--moe-decode-thinking-only); fi
if ((hot32k)); then policy+=(--lm-pass1-1bit --lm-hot-vocab "$cal/vocab_q4_32768_hot.bin"); fi

nohup taskset -c 5-9,15-19 "$bin/q4_engine" \
  --model "$model" --cache-dir "$runtime" --tp 1 --threads 10 \
  --max-ctx 1048576 --max-batch 8 --prefill-chunk 8192 \
  --dense-mode fp8 --no-qtip-short-prefill --dense-qtip "$cal/q4_dense_qtip_allk7_tp1.bin" \
  --gdn-treewy \
  --ple-4bit "$cal/q4_ple_4bit_tp1.bin" --disagg-nvfp4-prefill --moe-qtip-safe25b \
  --moe-qtip-w13 "$cal/$w13" --moe-qtip-w2 "$cal/$w2" \
  --judge-max-bridges 0 --l2-pin --cuda-graph --rsm standard \
  --batch-ecap "${BATCH_ECAP:-36}" --batch-ecap-outer "${BATCH_ECAP_OUTER:-4}" \
  --dspark16-3bit --dspark-bs 24 --tree-mode dtfork \
  --sam-lib "$bin/libdual_sam_v2.so" --sam-bypass-m 160 --sam-min-match 9 \
  --template-sam-corpus "$cal/q4_slot_sam_corpus_v4_clean.ssam3" \
  "${policy[@]}" --ipc-sock "$sock" \
  </dev/null >"$runtime/engine.log" 2>&1 &
ENG_PID=$!

for ((n=0; n<300; n++)); do
  kill -0 "$ENG_PID" 2>/dev/null || { tail -n 40 "$runtime/engine.log" >&2; rm -rf "$runtime"; fail "q4_engine exited"; }
  [[ -S "$sock" ]] && break
  sleep 0.5
done
[[ -S "$sock" ]] || { kill "$ENG_PID" 2>/dev/null || true; fail "q4_engine socket timeout"; }

nohup taskset -c 5-9,15-19 "$bin/q4_http" \
  --ipc-sock "$sock" --tokenizer "$model" --max-ctx 1048576 \
  --served-model-name Qwen/Qwen4-35B-A3B --default-rsm standard --max-batch 8 \
  --host "$host" --port "$port" \
  </dev/null >"$runtime/http.log" 2>&1 &
HTTP_PID=$!

cat > "$RUNTIME_FILE" <<EOF
ENG_PID=$ENG_PID
HTTP_PID=$HTTP_PID
RUNTIME_DIR=$runtime
EOF

probe="$host"
[[ "$probe" == "0.0.0.0" ]] && probe="127.0.0.1"
for ((n=0; n<60; n++)); do
  kill -0 "$HTTP_PID" 2>/dev/null || { tail -n 40 "$runtime/http.log" >&2; fail "q4_http exited"; }
  if curl --noproxy '*' -fsS --max-time 2 "http://$probe:$port/health" >/dev/null 2>&1; then
    # GB10 shares one 128 GiB UMA pool across Linux page cache and CUDA allocations;
    # immediately evict clean read-ahead pages for the loaded weights and sidecars.
    python3 -IB - "$model" "$cal" "$w13" "$w2" "$cpp" "$web" "$text" "$go" <<'PYTHON' || true
import glob, os, sys
model, cal, w13, w2, *dspark_dirs = sys.argv[1:]
targets = sorted(glob.glob(os.path.join(model, "model-*.safetensors")))
for name in [
    w13, w2,
    "q4_dense_qtip_allk7_tp1.bin",
    "q4_ple_4bit_tp1.bin",
    "q4_lm_cert_pca32.bin",
    "q4_lt_algos_sm121.bin",
    "q4_slot_sam_corpus_v4_clean.ssam3",
]:
    targets.append(os.path.join(cal, name))
for ddir in set(dspark_dirs):
    targets.extend(sorted(glob.glob(os.path.join(ddir, "*"))))
advised = 0
for fp in targets:
    if not os.path.isfile(fp):
        continue
    try:
        fd = os.open(fp, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            advised += 1
        finally:
            os.close(fd)
    except (AttributeError, OSError):
        continue
print(f"Weight file cache release requested for {advised} files")
PYTHON
    echo "ALDRISE V8.3 Native C++17 ready at http://$probe:$port/v1 (runtime=$runtime, 0 Docker / 0 Python)"
    exit 0
  fi
  sleep 0.2
done
fail "q4_http readiness timeout"
