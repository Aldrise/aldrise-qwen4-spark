# ALDRISE Engine V8.3

[![ALDRISE Engine V8.3](assets/aldrise-v83-release.gif)](https://aldrise.com/assets/aldrise-v83-release.mp4)

[Watch full silent 1080p60 release video](https://aldrise.com/assets/aldrise-v83-release.mp4) · [Technical Release Notes](https://aldrise.com/releases/v8-3/) · [Weights & Sidecars (Hugging Face)](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121)

Run `Qwen4-35B-A3B` on **1 to 4 NVIDIA DGX Sparks** (`GB10 sm_121a`, stock CUDA 13.0) with up to **1,048,576 tokens** of context, eight concurrent requests (`TP = 1`), and **zero Docker or Python runtime dependencies** in native C++17 mode.

**One uncompromising build, 0 GB of new weights:** V8.3 keeps the exact shipped V8.2 weight set and Top-12 thinking-only decode routing (`osaq295` + `--moe-qtip-safe25b`), reusing the [pinned RadixArk NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) (or 4-shard `nvidia/Qwen4-35B-A3B-NVFP4`) and all 40 [V8 sidecars](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) from V8.0/V8.1/V8.2 with **zero new downloads**.

ALDRISE V8.3 ships two frontends over the same Unix-socket IPC protocol (`build/q4_engine`):
- **Native Bare-Metal C++17 Frontend (`build/q4_http` + `scripts/start_aldrise_v82_native.sh`):** Pure C++17/CUDA (`-std=c++17`) multimodal HTTP/SSE server with **native zero-Python CUDA Vision + Video** (`src/q4_vision.cu`, `src/q4_media_decode.h`, lazy-loaded 27-layer BF16 ViT with `0 B` VRAM / `0 ms` overhead on pure-text requests, supporting PNG/JPEG/WebP/BMP/TGA/GIF images, `tool`-role screenshots, animated GIF `video_url`, frame-array `video`, and optional `ffmpeg` MP4/WebM/MOV), RFC 9112 chunked SSE streaming, a **`357.1M tok/s` ARMv9 NEON + 9-thread lock-free memoized BPE tokenizer**, zero-AST pre-tokenized integer array ingestion (**`2–7 ms` warm prefix replay** out to 262K), streaming `tool_calls`, and full-token `/v1/chat/completions` `logprobs` (`top_logprobs 0..20`).
- **Containerized Multimodal Frontend (`server/server_ipc.py` + `scripts/start_aldrise_v8.sh`):** Optional Docker + FastAPI stack with PyTorch `Qwen4ExpVisionModel` image understanding alongside every V8.3 engine optimization.

## Verified Single-Spark Performance (V8.3, Stock CUDA 13.0, `TP = 1`)

All metrics below are from one continuous, strictly offline run of the single default V8.3 build (`osaq295`, FP8 KV, Top-12 thinking-only, `HOT32K=1`, `--batch-ecap 36 --batch-ecap-outer 4`, stock CUDA 13.0) on 1× NVIDIA DGX Spark. The expert cap (`--batch-ecap 36`) was on for these measurements; it is now opt-in (`BATCH_ECAP=36`):

| Workload / Metric | V8.3 Verified Result |
| :--- | ---: |
| **Cold Prefill** (`cached_tokens=0`: 8K / 32K / 65K / 131K / 262K) | **17,499** / **18,187** / **18,273** / **18,281** / **18,028 tok/s** |
| **Warm Exact Prefix Replay** (8K / 32K / 65K / 131K / 262K) | **2 ms** / **3 ms** / **3 ms** / **5 ms** / **7 ms** (**36.75M tok/s** @ 262K) |
| **Single-Stream Decode** (`15/15` gates: Code / Prose / Structured) | **272.3** (`279.9` pk) / **136.2** / **420.6 tok/s** (`437.9` pk) |
| **Staggered C=4** (16K depth, 4 streams, 1s stagger) | **10.33 s** median (`10.21 s` best, `0.79 s` max visible gap) |
| **Concurrent Aggregate** (`C=1 / 2 / 4 / 8`) | **202.3** / **206.1** / **369.3** / **480.8 tok/s** (`69.9` per stream, `0.31 s` TTFT) |
| **Executable Quality** (12 coding & agent tasks) | **11/12 PASS** (5/5 coding tasks incl. both Go tasks & `statement-redact`) |
| **Long-Context 2-Hop Needles** (16K–131K) | **24/24 (100%)** in **99.74 s** |
| **Prompt-Logprob Fidelity** (55,671 scored tokens) | **1.32710** short · **0.62313** 32K · **0.92921** overall (`0` non-finite) |

## What's New in V8.3

- **W17 Zero-Spill `sm_121a` Prefill Kernel Suite (`18.3K tok/s` Cold Prefill, `0` Register Spills):**
  - Custom `sm_121a` `128×128×K128` 2-CTA/SM zero-spill NVFP4 GEMM (`w17_nvf4_k128_k`, direct BF16 → K-major NVFP4 pack) active across all 40 layers for chunks `M >= 4096` (`Q4_PF_NVFP4_MASK=5`, `SKIP_EARLY=0`, `SKIP_LATE=0`), pushing cold prefill from `15.5–15.8K` in V8.2 to **`18,187–18,281 tok/s`** (`+15.4%` to `+19.7%` across 32K–262K) on stock CUDA 13.0.
  - Overlapped MMA/Sigmoid HC `W_up`, symmetric INT6 (`35.5 dB` SQNR) L2-discard HC residual path (`Q4_W17_H6=1`), native NVFP4 QSA indexer scorer (`Q4_W17_QSA=1`), 512-thread register-cached exact Top-512 radix selector (`Q4_W17_SEL512=1`), fused per-row FP8 GDN `BA` GEMM (`Q4_W17_BA_FP8=1`), and fused shared-gate MoE reduction (`Q4_W17_SH_GATE=1`).
- **Zero-Loss Single Build (`11/12` Quality, `10.33 s` C=4, `480.8 tok/s` C=8):**
  - Keeps exact V8.2 decode weights (`osaq295` `2.95/3.30 bpw` + `--moe-qtip-safe25b`) and Top-12 thinking-only routing.
  - Enables `HOT32K=1` (`0 / 34,939` greedy BF16 misses at `temperature = 0`; exact BF16 Top-K `w19_stoch` automatically runs at `temperature > 0`), overlapped LM head (`Q4_W18_LM_OVERLAP=1`), and tuned 24-branch verification widths (`Q4_W16_TRIALS=24-10-1-1-0-0-0-14-0`).
  - Defaults ragged short prefill (`Q4_RAGGED_SHORT_PF=1`) and burst coalescing (`Q4_BURST_WAIT_MS=3`, `Q4_BURST_NEXT_MS=2`).
  - Opt-in (`BATCH_ECAP=36`, off by default) multi-request Anchor-Exact Batch-LOD expert capping (`--batch-ecap 36 --batch-ecap-outer 4`, guarded strictly to `batch_B >= 2` so single-stream `B = 1` output is untouched; preserves `0-ULP` exact anchor-row routing across every active slot with per-slot `1/M_b` normalized draft-tree tail capping).
- **RFC 9112 Chunked SSE & Serving Hardening (`src/aldrise_q4_http.cpp`, `server/server_ipc.py`):**
  - Proper HTTP/1.1 `Transfer-Encoding: chunked` SSE streaming with explicit `0\r\n\r\n` terminator, `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`, `TCP_NODELAY`, `EAGAIN/POLLOUT` write retry, chunked request body parsing, and instant `Expect: 100-continue`.
  - **Native Zero-Python CUDA Vision + Video (Issue #38 Fix):** `build/q4_engine` + `build/q4_http` now natively serve full Qwen4 image and video inputs (`image_url`, `image`, `video_url`, `video`, `tool`-role screenshots) via a pure-CUDA 27-layer BF16 ViT (`src/q4_vision.cu`, zero register spills, `cos = 0.9977` vs PyTorch FP32, `14.25 ms` warm) and zero-dependency C++ media decoder/preprocessor (`src/q4_media_decode.h`, `stb_image.h` + optional `libwebp`/`ffmpeg`). Lazy-loaded on the first multimodal request (`Q4_VISION_PRELOAD=1` to preload at startup) with `0 B` VRAM and `0 ms` overhead on pure-text workloads.
- **Opt-In Format-Aware JSON/Diff Shadow SAM (`src/dual_sam_v2.cpp`):**
  - Set `Q4_SAM_JSON_SHADOW=1` (JSON-escaped tool strings) or `Q4_SAM_JSON_SHADOW=2` (JSON + unified diff `+`/` ` line prefixes) to lazily index format-transformed prompt views when suffix matching crosses JSON-escaped tool calls or diffs (`< 50 ns` L1 trigger check, zero build overhead on ordinary prose/code).
- **Community & Reliability Upgrades Since `v8.2.0`:**
  - Full-token chat `logprobs` (`#28`), multi-conversation prefix-cache retention with elastic VMM slot release/trim & QuickGate G9 (`#29`, `#31`), short-prompt execution beside long prefills (`#32`), opt-in 25% mid-size think-budget cap (`#33`), opt-in Batch-LOD (`#34`), streaming `tool_calls` in `q4_http` (`#35`), opt-in per-slot prompt snapshots `Q4_SLOT_SNAPS=1` (`#36`), and oldest-first prefix-archive pruning.

## Build and start

Use a GB10 Spark with 128 GiB of unified memory, stock CUDA 13.0, GNU Make, and a C++17 compiler (`libibverbs-dev` enables `build/libspark_rdma_tp3.so` for `TP = 2..4`). Build from the repository root; no weights are required at compile time:

```bash
make -j4
```

For a fresh installation, install the Hugging Face CLI and run `./scripts/setup_and_download.sh`. If you already have the [pinned checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) and [V8 sidecars](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121), reuse them directly (**0 GB of new downloads**). See the [sidecar guide](scripts/download_v8_sidecars.md) for the required files and the [checksum list](SHA256SUMS.sidecars) for all 40 digests.

### Option A: Native Bare-Metal C++17 Stack (Full Vision + Video, 0 Docker, 0 Python Runtime)

```bash
./scripts/start_aldrise_v82_native.sh --check --verify-hashes
./scripts/start_aldrise_v82_native.sh
```

Stop the native instance cleanly with `./scripts/start_aldrise_v82_native.sh stop` (or `PORT=8024 ./scripts/start_aldrise_v82_native.sh stop` if started on a custom port).

### Option B: Containerized Stack with Multimodal Vision (`Qwen4ExpVisionModel`)

```bash
./scripts/start_aldrise_v8.sh --check --verify-hashes
./scripts/start_aldrise_v8.sh
```

### Option C: Multi-Spark RoCE v2 Cluster (`TP = 2, 3, 4`)

Verify single-GPU `TP = 1..4` slice math in `~175 ms` and launch across 2, 3, or 4 Sparks (full details in [docs/MULTI_TP_TOOLS.md](docs/MULTI_TP_TOOLS.md)):

```bash
make build/tp_slice_parity && ./build/tp_slice_parity
python3 scripts/aldrise_q4_cluster.py tp4 --nodes 127.0.0.1,spark-b,spark-c,spark-d --serve
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `QUANT_CAL` | `$HOME/.cache/aldrise/v8/quant_cal` | Sidecar root |
| `HF_HUB_CACHE` | `$HOME/.cache/huggingface/hub` | Hub cache including snapshot and blobs |
| `MODEL_DIR` | Pinned snapshot under `HF_HUB_CACHE` | Override for a self-contained RadixArk or NVIDIA NVFP4 directory |
| `IMAGE` | `vllm/vllm-openai:qwen4` | Locally installed runtime image (`start_aldrise_v8.sh` only) |
| `HOST`, `PORT` | `127.0.0.1`, `8014` | HTTP listener (both launchers refuse to clobber an occupied port) |

## Decode settings

Set these variables on either launcher command. No rebuild is required.

| Variable | Default | Choices |
| --- | --- | --- |
| `KV_DTYPE` | `fp8` | Select `bf16` or `fp8` for the persistent attention cache, including decode. |
| `MIRROR` | Automatic | BF16 defaults to `1`. Set `0` to disable the E4M3 prefill copy. FP8 requires `0`. |
| `MOE_VARIANT` | `osaq295` | `osaq10`, `osaq295` or `mip1` selects a matched pair of routed expert weights. |
| `MOE_DECODE_TOPK` | `12` | `12` enables Top-12 Eq. 4 for decode and speculative verification. Use `8` for Top-8 throughout. |
| `MOE_DECODE_THINKING_ONLY` | `1` | Top-12 for reasoning and Top-8 for answers. Set `0` for the same width throughout. Top-8 automatically defaults to `0`. |
| `DENSE_KEEP_OUT` | `0` | Decode output precision. Choose 0 for K7, 1 for FP8 attention, 2 for FP8, 3 for BF16, 4 for W8G32 GDN with BF16 attention or 5 for W8G32. |
| `HOT32K` | `1` | `1` enables the 1-bit sign-sketch first pass + 32K hot vocab (`0/34,939` greedy misses at `T=0`; exact BF16 `w19_stoch` runs at `T>0`). `0` uses exact PCA-32 + 16-segment SoA bounds only. |
| `BATCH_ECAP` | `0` | Optional approximation that lowers accuracy when requests run concurrently. Set `36` to enable a multi-request (`batch_B >= 2` only) Anchor-Exact Batch-LOD expert cap across interior layers (`BATCH_ECAP_OUTER=4` protects the first 4 and last 4 layers). Always retains every slot's exact anchor Top-`K` union (`0-ULP` anchor parity) with per-slot normalized (`1/M_b`) draft-tree tail voting. `0` disables it. |

For example, check the sidecars for the default V8.3 configuration:

```bash
./scripts/start_aldrise_v82_native.sh --check
```

The engine flags are `--moe-decode-topk 12` or `--moe-decode-topk 8`, plus `--moe-decode-thinking-only` for phase switching. Prompt processing and teacher-forced log probabilities use Top-8 in either policy. The launchers select FP8 dense prefill, K7 decode inputs, and the selected KV cache. Output projections follow `DENSE_KEEP_OUT` (with optional per-family bitmasks `Q4_QTIP_KEEP_OUT_ATTN_O`, `Q4_QTIP_KEEP_OUT_GDN_OUT`, `Q4_QTIP_KEEP_OUT_GDN_IN`, `Q4_QTIP_KEEP_OUT_ATTN_QKV`). [Engine settings](unified_decode.env) configure W17 NVFP4 prefill (`Q4_PF_NVFP4_MASK=5`, `Q4_PF_NVFP4_MIN=4096`), depth 10, and the 24-branch proposal tree (`Q4_W16_TRIALS=24-10-1-1-0-0-0-14-0`).

After `/health` responds, both launchers request eviction of clean file-cache pages for the read-only weight and sidecar files via `POSIX_FADV_DONTNEED`, preserving over `42 GiB` of unified memory headroom on a 128 GiB GB10 Spark.

## Arithmetic and sampling

`Q4_W22_ORDERED_PF=2` accumulates four fixed pairs of expert ranks on the striped layout. Set it to `1` for sequential rank reduction. Eligible chunks fold the shared gate into the fixed-pair reduction (`Q4_W17_SH_GATE=1`), preserving its BF16 rounding step. `Q4_V81_SINGLETON=1` enables native dot products for singleton experts in Top-12 verification groups with 2 through 32 rows. `Q4_W82_FUSED_SHORTLIST=1` fuses 4-specialist DSpark shortlist conversion on the GPU.

Top-12 keeps the original eight routing weights and normalizes the additional four by the same denominator. Thinking-only routing tracks the phase of each sequence and stops speculative acceptance at phase transitions. Packed `TP = 1` commits stop at the first EOS, budget limit, or applicable phase transition. Requests outside the supported speculative top-k range use a full projection and sample one token per step using a stable descending sort and FP64 cumulative distribution.

## Try a request

```bash
curl -fsS http://localhost:8014/health
curl -fsS http://localhost:8014/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Write a Python function to merge two sorted lists."}],
    "enable_thinking": false,
    "temperature": 0,
    "max_tokens": 256
  }'
```

Use `"stream": true` for RFC 9112 chunked server-sent events. Both frontends support `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/tokenize`, `/v1/models`, `/metrics`, and per-request `"cache_salt"` for deterministic cold benchmarking or multi-tenant prefix isolation.

Chat requests can set `logprobs: true` and `top_logprobs` (`0` to `20`) to retrieve exact log-probabilities from the BF16 `lm_head` over the full vocabulary for every generated token in `choices[0].logprobs.content`: reasoning tokens, `</think>` and the end-of-turn token included. Streamed, each chunk carries the entries of the tokens received since the previous chunk. Slots with `logprobs` decode without speculative drafts, one token per step, interleaved on every `Q4_TOK_LP_EVERY`-th step (default 2) when other slots are active. `stop` with `logprobs` answers 400 on `server_ipc.py`.

### Reasoning budget cap (opt-in)

Requests with `64 <= max_tokens < 2048` receive no reasoning budget cap by default, so a long prompt can starve its answer: the reasoning span consumes the whole budget and the response is truncated (`finish_reason: length`) with `0` content tokens. To enable the cap, export the following before starting a launcher — the launchers forward them as caller overrides and the shipped defaults stay `0`/`0` so no cap is imposed unless you opt in:

```bash
export Q4_THINK_BUDGET_CAP=1   # enable the per-request budget-cap block
export Q4_MAX_THINK_TOKS=1024  # optional hard per-span cap (tokens); 0 disables it
```

`Q4_MAX_THINK_TOKS=1024` is optional; the budget-cap block alone already caps reasoning at `max_tokens / 4` for mid-size requests and `max_tokens * 3/4` or `max_tokens / 2` for larger budgets.

Run [QuickGate](eval/aldrise_quickgate.py) only against a dedicated test service. Isolate the client because gate seven executes generated code:

```bash
python3 eval/aldrise_quickgate.py --url http://localhost:8014 --ctx-max 1000000
```

## Contributors and license

Thanks to the contributors behind [#10](https://github.com/Aldrise/aldrise-qwen4-spark/pull/10), [#12](https://github.com/Aldrise/aldrise-qwen4-spark/pull/12), [#13](https://github.com/Aldrise/aldrise-qwen4-spark/pull/13), [#14](https://github.com/Aldrise/aldrise-qwen4-spark/pull/14), [#15](https://github.com/Aldrise/aldrise-qwen4-spark/pull/15), [#16](https://github.com/Aldrise/aldrise-qwen4-spark/pull/16), [#17](https://github.com/Aldrise/aldrise-qwen4-spark/pull/17), [#18](https://github.com/Aldrise/aldrise-qwen4-spark/pull/18), [#19](https://github.com/Aldrise/aldrise-qwen4-spark/pull/19), [#20](https://github.com/Aldrise/aldrise-qwen4-spark/pull/20), [#21](https://github.com/Aldrise/aldrise-qwen4-spark/pull/21), [#26](https://github.com/Aldrise/aldrise-qwen4-spark/pull/26), [#28](https://github.com/Aldrise/aldrise-qwen4-spark/pull/28), [#29](https://github.com/Aldrise/aldrise-qwen4-spark/pull/29), [#31](https://github.com/Aldrise/aldrise-qwen4-spark/pull/31), [#32](https://github.com/Aldrise/aldrise-qwen4-spark/pull/32), [#33](https://github.com/Aldrise/aldrise-qwen4-spark/pull/33) (`@zachisfine`), [#34](https://github.com/Aldrise/aldrise-qwen4-spark/pull/34) (`@zachisfine`), [#35](https://github.com/Aldrise/aldrise-qwen4-spark/pull/35), and [#36](https://github.com/Aldrise/aldrise-qwen4-spark/pull/36) (`@scottleimroth`), as well as issues [#6](https://github.com/Aldrise/aldrise-qwen4-spark/issues/6), [#7](https://github.com/Aldrise/aldrise-qwen4-spark/issues/7), [#25](https://github.com/Aldrise/aldrise-qwen4-spark/issues/25), and [#38](https://github.com/Aldrise/aldrise-qwen4-spark/issues/38).

Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE). The engine is released under [Apache-2.0](LICENSE). Checkpoint and sidecar licenses apply separately.
