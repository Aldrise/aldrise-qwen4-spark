# ALDRISE Engine V8.1

[![ALDRISE Engine V8.1](assets/aldrise-v81-release.gif)](https://aldrise.com/assets/aldrise-v81-release.mp4)

[Watch full 1080p60 silent video](https://aldrise.com/assets/aldrise-v81-release.mp4) · [Technical Release Notes](https://aldrise.com/releases/v8-1/)

Run Qwen4-35B-A3B on one NVIDIA DGX Spark with up to 1,048,576 tokens of context and eight concurrent requests. One CUDA executable supports both Top-8 and Top-12 decode. A Python HTTP frontend connects over a Unix socket and serves OpenAI chat and completions, Anthropic Messages, streaming, tools and images.

## Build and start

Use a GB10 Spark with 128 GiB of unified memory, CUDA 13, GNU Make and a C++17 compiler. The launcher uses Bash, Python 3.9+, Docker, NVIDIA Container Toolkit, `ss` and `curl`. Its local runtime image needs Python 3.10+, CUDA libraries, PyTorch, Transformers with `qwen4_exp` support, Pillow, FastAPI and Uvicorn.

Build from the repository root. The two outputs are `build/q4_engine` and its `build/libdual_sam_v2.so` plugin. Neither build step requires weights.

```bash
make -j4
```

For a fresh installation, install the Hugging Face CLI and run `./scripts/setup_and_download.sh`. If you have the [pinned checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) and [V8 sidecars](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121), reuse them. See the [sidecar guide](scripts/download_v8_sidecars.md) for the required files and the [checksum list](SHA256SUMS.sidecars) for all 40 digests.

On a dedicated Spark, run the offline check and then start the service. By default the preflight check verifies exact sidecar byte sizes and the presence of checkpoint metadata and 11 model shards in milliseconds; pass `--verify-hashes` (or `VERIFY_HASHES=1`) to run a full SHA-256 verification across all selected sidecars.

```bash
./scripts/start_aldrise_v8.sh --check --verify-hashes
./scripts/start_aldrise_v8.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `QUANT_CAL` | `$HOME/.cache/aldrise/v8/quant_cal` | Sidecar root |
| `HF_HUB_CACHE` | `$HOME/.cache/huggingface/hub` | Hub cache including snapshot and blobs |
| `MODEL_DIR` | Pinned snapshot under `HF_HUB_CACHE` | Override for a self-contained model directory |
| `IMAGE` | `vllm/vllm-openai:qwen4` | Locally installed runtime image |
| `HOST`, `PORT` | Loopback, `8014` | HTTP listener |

The launcher refuses to replace existing containers or bind an occupied port. It prints the runtime directory under `/dev/shm` and starts `aldrise_v81_engine` followed by `aldrise_v81_http`. The frontend preloads `Qwen4ExpVisionModel` on `cuda:0` before reporting readiness. Stop both containers before removing their runtime directory.

## Decode settings

Set these variables on the launcher command. No rebuild is required.

| Variable | Default | Choices |
| --- | --- | --- |
| `KV_DTYPE` | `fp8` | Select `bf16` or `fp8` for the persistent attention cache, including decode. |
| `MIRROR` | Automatic | BF16 defaults to `1`. Set `0` to disable the E4M3 prefill copy. FP8 requires `0`. |
| `MOE_VARIANT` | `osaq295` | `osaq10`, `osaq295` or `mip1` selects a matched pair of routed expert weights. |
| `MOE_DECODE_TOPK` | `12` | `12` enables Top-12 Eq. 4 for decode and speculative verification. Use `8` for Top-8 throughout. |
| `MOE_DECODE_THINKING_ONLY` | `1` | Top-12 for reasoning and Top-8 for answers. Set `0` for the same width throughout. Top-8 automatically defaults to `0`. |
| `DENSE_KEEP_OUT` | `0` | Decode output precision. Choose 0 for K7, 1 for FP8 attention, 2 for FP8, 3 for BF16, 4 for W8G32 GDN with BF16 attention or 5 for W8G32. |
| `HOT32K` | `0` | `1` adds the approximate 1-bit first pass and hot vocabulary. This can omit the greedy winner. `0` uses PCA-32 without Hot32K. Both require the PCA-32 sidecar. |

For example, check the sidecars for a thinking-only configuration with OSAQ-295 and PCA-32.

```bash
MOE_VARIANT=osaq295 MOE_DECODE_THINKING_ONLY=1 HOT32K=0 \
  ./scripts/start_aldrise_v8.sh --check
```

The engine flags are `--moe-decode-topk 12` or `--moe-decode-topk 8`, plus `--moe-decode-thinking-only` for phase switching. Prompt processing and teacher-forced log probabilities use Top-8 in either policy. The launcher selects FP8 dense prefill, K7 decode inputs and the selected KV cache. Output projections follow `DENSE_KEEP_OUT`. It enables ordered NVFP4 expert reduction for eligible prefill chunks from 128 rows, with an 8,192-row macro chunk. [Engine settings](unified_decode.env) also configure depth 10 and the 20-to-10 proposal tree. Specialist selection considers recent conversation turns and leaves the model input intact.

With `Q4_PF_NVFP4_MASK=1`, full 8,192-row chunks also use NVFP4 for the GDN QKVZ projection on interior layers. The first 8 and last 8 layers are excluded. All smaller chunks use FP8 dense projections. Set `Q4_PF_NVFP4_MASK=0` to keep those interior projections in FP8 at all sizes. The same rules apply to prompt log probabilities.

The BF16 path maintains a private E4M3 copy for sparse attention on direct prefill blocks of at least 8,192 rows ending within the first 327,680 tokens. VMM maps pages on demand, with a 3.125 GiB maximum for this single shared copy. Later blocks use BF16 directly. Prefix restores and slot changes rebuild the copy from BF16. Decode and snapshots retain the selected cache precision.

After the engine and vision model load, the launcher requests eviction of clean file cache pages for the selected read-only weight files using POSIX_FADV_DONTNEED. This advisory operation leaves mapped and resident model data intact.

The archive budget is 2,048 MiB. The engine skips archiving on complete prefix misses and still serves immediate prefix hits. Both containers use equal memory and combined memory-plus-swap limits of 120 GiB to disable container swap. The GB10 shares physical memory across both processes. The context limit applies to one long sequence. Eight simultaneous million-token sequences would exceed available memory.

The launcher disables verification bridges. Ordered reductions alone do not establish identical output distributions across verification widths or batch sizes. Check the exact build and settings before making parity or performance claims.

## Arithmetic and sampling

`Q4_W22_ORDERED_PF=2` accumulates four fixed pairs of expert ranks on the striped layout. Set it to `1` for sequential rank reduction. Eligible 8,192-row blocks fold the shared gate into the fixed-pair reduction, preserving its BF16 rounding step. Both settings keep the shared expert separate from routed expert selection. `Q4_V81_SINGLETON=1` enables native dot products for singleton experts in Top-12 verification groups with 2 through 32 rows. Grouped kernels handle larger groups. The default is `Q4_V81_SINGLETON=1`. Floating-point rounding can differ between these choices.

Top-12 keeps the original eight routing weights and normalizes the additional four by the same denominator. The last prefill row predicts token one. The decode policy controls the subsequent forward passes. Thinking-only routing tracks the phase of each sequence and stops speculative acceptance at phase transitions.

Packed TP1 commits stop at the first EOS, budget limit or applicable phase transition. When a score bin overflows, a radix selection step recovers the top 32 finite scores with ties resolved by lower token ID.

With the supplied TP1 settings, requests outside the supported speculative top-k range use a full projection and sample one token per step. The dense sampler uses a stable descending sort and an FP64 cumulative distribution over the requested support. It applies presence penalties to previously generated tokens before ranking. The launcher disables synthetic reasoning limits and leaves user token limits in force. The approximate Hot32K first pass is optional. Kernel order, cache reuse and mixed batches can affect target logits.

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

Use `"stream": true` for server-sent events. The service also supports `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/tokenize`, `/v1/models` and `/metrics`. For short title requests of up to 2,048 prompt tokens, `"title_fast": 1` requests the utility queue.

Chat requests can set `logprobs` and `top_logprobs` (0 to 20) to get the log-probabilities of the first generated token, from the BF16 `lm_head` over the full vocabulary before temperature, top-p and top-k. They need `"max_tokens": 1`, no streaming and thinking off; other combinations return 501.

Run [QuickGate](eval/aldrise_quickgate.py) only against a dedicated test service. Isolate the client because gate seven executes generated code.

```bash
python3 eval/aldrise_quickgate.py --url http://localhost:8014 --ctx-max 1000000
```

## Contributors and license

Thanks to the contributors behind [#10](https://github.com/Aldrise/aldrise-qwen4-spark/pull/10), [#12](https://github.com/Aldrise/aldrise-qwen4-spark/pull/12), [#13](https://github.com/Aldrise/aldrise-qwen4-spark/pull/13) and [#14](https://github.com/Aldrise/aldrise-qwen4-spark/pull/14). [Issue #7](https://github.com/Aldrise/aldrise-qwen4-spark/issues/7) and [issue #6](https://github.com/Aldrise/aldrise-qwen4-spark/issues/6) informed the handling of reasoning limits and incomplete turns.

Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE). The engine is released under [Apache-2.0](LICENSE). Checkpoint and sidecar licenses apply separately.
