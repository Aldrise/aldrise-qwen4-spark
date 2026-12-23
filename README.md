# ALDRISE Engine V8.2

[![ALDRISE Engine V8.2](assets/aldrise-v82-release.gif)](https://aldrise.com/assets/aldrise-v82-release.mp4)

[Watch full 1080p60 release video](https://aldrise.com/assets/aldrise-v82-release.mp4) · [Technical Release Notes](https://aldrise.com/releases/v8-2/)

Run `Qwen4-35B-A3B` on **1 to 4 NVIDIA DGX Sparks** (`GB10 sm_121a`) with up to **1,048,576 tokens** of context, eight concurrent requests (`TP = 1`), and **zero Docker or Python runtime dependencies** in native C++17 mode.

ALDRISE V8.2 ships two frontends over the same Unix-socket IPC protocol (`build/q4_engine`):
- **Native Bare-Metal C++17 Frontend (`build/q4_http` + `scripts/start_aldrise_v82_native.sh`):** Pure C++17 (`-std=c++17`) HTTP/SSE server with a **`357.1M tok/s` ARMv9 NEON + 9-thread lock-free memoized BPE tokenizer** (`2.80 ms` per `1M` chat tokens, `100%` bit-exact), zero-AST pre-tokenized integer array ingestion (`-296 MiB` heap churn, `6 ms` warm `256K` prefix replay), flat `~57 ms` multi-turn coding-agent TTFT out to `434K` tokens, and first-token `/v1/chat/completions` `logprobs` (`top_logprobs 0..20`).
- **Containerized Multimodal Frontend (`server/server_ipc.py` + `scripts/start_aldrise_v8.sh`):** Full V8.1 Docker + FastAPI stack with GPU-preloaded `Qwen4ExpVisionModel` image understanding alongside every V8.2 engine improvement.

Both frontends use the exact same [pinned NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) (or 4-shard `nvidia/Qwen4-35B-A3B-NVFP4`) and [V8 sidecars](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) — **zero new weight downloads** are required when upgrading from V8.0 or V8.1.

## What's New in V8.2

- **Native C++17 HTTP/SSE Server & `357.1M tok/s` ARMv9 NEON Tokenizer (`src/aldrise_q4_http.cpp`):** Combines a 64-byte single-cacheline lock-free seqlock word memo table (`131,072` slots = `8 MiB`), persistent 9-core Grace ARMv9 parallel chunk dispatch across invariant newline + printable-ASCII boundaries, flat integer-ID BPE merge tables, NEON 16-byte scanners, and zero-`JVal` `INT_ARR` parsing.
- **Unified `TP = 1, 2, 3, 4` Slice-on-Load RoCE v2 Scaling (`src/q4_plan.h`, `src/spark_rdma_tp3.cu`):** One engine binary scales across 1, 2, 3, or 4 DGX Sparks over `200 Gb/s` ConnectX-7 RoCE v2 (`ibverbs`), slicing standard `TP = 1` weights on load (`414.9 tok/s` `TP = 1` → `434.2 tok/s` `TP = 2` → `395.7 tok/s` `TP = 3` auto-hub/ring → **`551.9 tok/s` pure code decode / `502.5 tok/s` E2E on `TP = 4`**). See [Multi-Spark TP Guide](docs/MULTI_TP_TOOLS.md).
- **`0-ULP` 16-Segment SoA `lm_head` Bounds & Single-Kernel QSA `Top-512` (`src/q4_engine.cu`):** Cuts `lm_head` weight footprint to `15.9 MiB` inside GB10's `24 MiB` L2 cache with a `256 B` multi-rank bound exchange (`+24.6%` decode on `TP = 4`, bit-exact greedy/top-k winners) and replaces `40` per-step CUB radix launches on long-context QSA decode with one warp-cooperative top-512 kernel (`242–254 tok/s` across `12K–47K` context).
- **Chat `logprobs` (`top_logprobs 0..20`):** Exact BF16 `lm_head` + FP64 log-softmax over the full `248,320` vocabulary on `/v1/chat/completions` for every generated token (reasoning included, streamed or not), including on prefix-cache hits, across both `q4_http` and `server_ipc.py`.
- **Runtime Reasoning & Precision Controls:** Caller `Q4_*` overrides (`Q4_MAX_THINK_TOKS`, `Q4_THINK_LOOP_BREAK`, `Q4_QTIP_KEEP_OUT_*`, `Q4_W10_GDN_PIPE`, `Q4_PF_SNAP_TAIL`), automatic post-load `POSIX_FADV_DONTNEED` page-cache eviction in both native and Docker launchers, and seamless loading of 11-shard `RadixArk` or 4-shard `nvidia` NVFP4 checkpoints.

## Build and start

Use a GB10 Spark with 128 GiB of unified memory, CUDA 13, GNU Make, and a C++17 compiler (`libibverbs-dev` enables `build/libspark_rdma_tp3.so` for `TP = 2..4`). Build from the repository root; no weights are required at compile time:

```bash
make -j4
```

For a fresh installation, install the Hugging Face CLI and run `./scripts/setup_and_download.sh`. If you already have the [pinned checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) and [V8 sidecars](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121), reuse them directly. See the [sidecar guide](scripts/download_v8_sidecars.md) for the required files and the [checksum list](SHA256SUMS.sidecars) for all 40 digests.

### Option A: Native Bare-Metal C++17 Stack (0 Docker, 0 Python Runtime)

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
| `HOT32K` | `0` | `1` adds the approximate 1-bit first pass and hot vocabulary. `0` uses exact PCA-32 + 16-segment SoA bounds without Hot32K. |

For example, check the sidecars for a thinking-only configuration with OSAQ-295 and PCA-32:

```bash
MOE_VARIANT=osaq295 MOE_DECODE_THINKING_ONLY=1 HOT32K=0 \
  ./scripts/start_aldrise_v82_native.sh --check
```

The engine flags are `--moe-decode-topk 12` or `--moe-decode-topk 8`, plus `--moe-decode-thinking-only` for phase switching. Prompt processing and teacher-forced log probabilities use Top-8 in either policy. The launchers select FP8 dense prefill, K7 decode inputs, and the selected KV cache. Output projections follow `DENSE_KEEP_OUT` (with optional per-family bitmasks `Q4_QTIP_KEEP_OUT_ATTN_O`, `Q4_QTIP_KEEP_OUT_GDN_OUT`, `Q4_QTIP_KEEP_OUT_GDN_IN`, `Q4_QTIP_KEEP_OUT_ATTN_QKV`). It enables ordered NVFP4 expert reduction for eligible prefill chunks from 128 rows, with an 8,192-row macro chunk. [Engine settings](unified_decode.env) also configure depth 10 and the 20-to-10 proposal tree.

With `Q4_PF_NVFP4_MASK=1`, full 8,192-row chunks also use NVFP4 for the GDN QKVZ projection on interior layers (excluding the first 8 and last 8 layers). Smaller chunks use FP8 dense projections. After `/health` responds, both launchers request eviction of clean file-cache pages for the read-only weight and sidecar files via `POSIX_FADV_DONTNEED`, preserving over `42 GiB` of unified memory headroom on a 128 GiB GB10 Spark.

## Arithmetic and sampling

`Q4_W22_ORDERED_PF=2` accumulates four fixed pairs of expert ranks on the striped layout. Set it to `1` for sequential rank reduction. Eligible 8,192-row blocks fold the shared gate into the fixed-pair reduction, preserving its BF16 rounding step. `Q4_V81_SINGLETON=1` enables native dot products for singleton experts in Top-12 verification groups with 2 through 32 rows. `Q4_W82_FUSED_SHORTLIST=1` fuses 4-specialist DSpark shortlist conversion on the GPU.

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

Use `"stream": true` for server-sent events. Both frontends support `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/tokenize`, `/v1/models`, `/metrics`, and per-request `"cache_salt"` for deterministic cold benchmarking or multi-tenant prefix isolation.

Chat requests can set `logprobs: true` and `top_logprobs` (`0` to `20`) to retrieve exact log-probabilities from the BF16 `lm_head` over the full vocabulary for every generated token in `choices[0].logprobs.content`: reasoning tokens, `</think>` and the end-of-turn token included, as SGLang lists them. Streamed, each chunk carries the entries of the tokens received since the previous chunk. The engine scores each token on the row it samples it from (IPC flags 8 and 16). Slots with `logprobs` decode without speculative drafts, one token per step, in a step of their own next to the other slots; while other slots are active it runs on every `Q4_TOK_LP_EVERY`-th step (default 2), which limits what it costs them. Requests without `logprobs` are unchanged when none with `logprobs` run; next to them they decode as a batch without those slots. A token the reasoning guard inserts (`</think>` and its note) gets its log-probability under the row before it, so there entry 0 need not be the most likely token. `stop` with `logprobs` answers 400 on `server_ipc.py`.

### Reasoning budget cap (opt-in)

Requests with `64 <= max_tokens < 2048` receive no reasoning budget cap by default, so a long prompt can starve its answer: the reasoning span consumes the whole budget and the response is truncated (`finish_reason: length`) with `0` content tokens. To enable the cap, export the following before starting a launcher — the launchers forward them as caller overrides and the shipped defaults stay `0`/`0` so no cap is imposed unless you opt in:

```bash
export Q4_THINK_BUDGET_CAP=1   # enable the per-request budget-cap block
export Q4_MAX_THINK_TOKS=1024  # optional hard per-span cap (tokens); 0 disables it
```

`Q4_MAX_THINK_TOKS=1024` is optional; the budget-cap block alone already caps reasoning at `max_tokens / 4` for mid-size requests and `max_tokens * 3/4` or `max_tokens / 2` for larger budgets. Measured 2026-12-19 (`ecap=128`, top-12): `seq_long` reasoning ratio `1.0 -> 0.362`, content `0 -> 150` tokens, starvation cleared; concurrent scaling within noise of baseline.

Run [QuickGate](eval/aldrise_quickgate.py) only against a dedicated test service. Isolate the client because gate seven executes generated code:

```bash
python3 eval/aldrise_quickgate.py --url http://localhost:8014 --ctx-max 1000000
```

## Contributors and license

Thanks to the contributors behind [#10](https://github.com/Aldrise/aldrise-qwen4-spark/pull/10), [#12](https://github.com/Aldrise/aldrise-qwen4-spark/pull/12), [#13](https://github.com/Aldrise/aldrise-qwen4-spark/pull/13), [#14](https://github.com/Aldrise/aldrise-qwen4-spark/pull/14), [#15](https://github.com/Aldrise/aldrise-qwen4-spark/pull/15), [#16](https://github.com/Aldrise/aldrise-qwen4-spark/pull/16), [#17](https://github.com/Aldrise/aldrise-qwen4-spark/pull/17), [#18](https://github.com/Aldrise/aldrise-qwen4-spark/pull/18), [#19](https://github.com/Aldrise/aldrise-qwen4-spark/pull/19), [#20](https://github.com/Aldrise/aldrise-qwen4-spark/pull/20), [#21](https://github.com/Aldrise/aldrise-qwen4-spark/pull/21) and [#26](https://github.com/Aldrise/aldrise-qwen4-spark/pull/26), as well as issues [#6](https://github.com/Aldrise/aldrise-qwen4-spark/issues/6), [#7](https://github.com/Aldrise/aldrise-qwen4-spark/issues/7) and [#25](https://github.com/Aldrise/aldrise-qwen4-spark/issues/25).

Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE). The engine is released under [Apache-2.0](LICENSE). Checkpoint and sidecar licenses apply separately.
