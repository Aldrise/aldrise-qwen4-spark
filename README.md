# ALDRISE Engine V8.0

[**V8.0 Technical Paper (`aldrise.com`)**](https://aldrise.com/releases/v8-0/) · [**Weights & Sidecars (`ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121`)**](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) · [**X / Twitter (`@AldriseAI`)**](https://x.com/AldriseAI) · [**License (`Apache-2.0`)**](./LICENSE)

Run **Qwen4-35B-A3B on one NVIDIA DGX Spark** with up to 1,048,576 tokens of context. A C++17 and CUDA 13 engine serves a Python HTTP frontend over a Unix socket. The frontend supports OpenAI chat and completions, Anthropic Messages, streaming, tool calls and image input.

## Choose a profile

| Profile | Use it for | Engine settings |
| --- | --- | --- |
| `speed` (default) | Interactive coding and chat | Wave 22, OSAQ-295 experts, FP8 KV cache, draft depth 10 and a 20 → 10 code tree |
| `leaderboard` | The RC20 benchmark configuration | OSAQ10 experts, Top-12 Eq. 4 routing for short prompts and verification, Top-8 for large prefills, BF16 KV with an FP8 copy for sparse attention |

Both run at TP 1 with prefix caching, up to eight concurrent requests and 8,192-token prefill chunks. The profiles use separate engine builds and share the Wave 22 HTTP frontend. Both containers receive `--gpus all`. The HTTP server preloads vision on `cuda:0` before it accepts requests.

Wave 22 chooses a DSpark drafter using recent context and the latest user turn, so a long system prompt stays out of the routing decision. The target model still sees the full prompt.

## Build and start

Use a GB10 Spark with 128 GiB of unified memory, CUDA 13 with `nvcc` on your path, GNU Make and a C++17 compiler. Serving requires Docker, NVIDIA Container Toolkit and a local runtime image. The reference image is `vllm/vllm-openai:qwen4`. A compatible `IMAGE` must include CUDA libraries, PyTorch, Transformers with `qwen4_exp` support, Pillow, FastAPI and Uvicorn.

```bash
git clone https://github.com/Aldrise/aldrise-qwen4-spark.git
cd aldrise-qwen4-spark
make -j4
./scripts/setup_and_download.sh
```

The build needs no model files. Serving requires the pinned [RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) and the V8 sidecars from [`ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121`](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) (downloaded and SHA-256 verified automatically by `./scripts/setup_and_download.sh`). Follow the [sidecar guide](scripts/download_v8_sidecars.md) for selective profile downloads and [SHA-256 digests](SHA256SUMS.sidecars).

| Variable | Default |
| --- | --- |
| `QUANT_CAL` | `$HOME/.cache/aldrise/v8/quant_cal` |
| `HF_HUB_CACHE` | `$HOME/.cache/huggingface/hub` |
| `MODEL_DIR` | `$HF_HUB_CACHE/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| `HOST`, `PORT` | `127.0.0.1`, `8014` |

Use `--check` to verify local files and hashes offline without starting Docker. Omit it to launch the selected profile.

```bash
./scripts/start_aldrise_v8.sh --profile speed --check
./scripts/start_aldrise_v8.sh --profile speed
```

For the alternate MIP-1 expert pair, set `SPEED_MOE=mip1` for both commands. The Wave 22 results below use the default OSAQ-295 pair.

### Send a request

```bash
curl -fsS http://127.0.0.1:8014/health
curl -fsS http://127.0.0.1:8014/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Write a Python function to merge two sorted lists."}],
    "enable_thinking": false,
    "temperature": 0,
    "max_tokens": 256
  }'
```

Set `"stream": true` for server-sent events. Other endpoints include `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/tokenize`, `/v1/models` and `/metrics`.

### Switch profiles

Stop the current pair before switching. The launcher prints the runtime directory, which you can remove once both containers have stopped.

```bash
docker rm -f aldrise_v8_http aldrise_v8_engine
make -j4 leaderboard
./scripts/start_aldrise_v8.sh --profile leaderboard --check
./scripts/start_aldrise_v8.sh --profile leaderboard
```

## Measurements

Each run used one DGX Spark, GB10 `sm_121a`, TP 1. Rates are tokens per second. Cold prefill medians count only requests with zero cached tokens. Code decode is single-stream. Batch eight reports aggregate throughput.

| Configuration and test | Code | Batch eight | Cold 32K | Cold 64K | Cold 128K | 32K mean NLL ↓ | Quality | SparkIndex |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RC20 (`leaderboard`) · SparkModelBench, seven lanes | 210.734 | 337.370 | 15,362 | 15,373 | 15,155 | 0.618869 | 11/12 | 91.1 preview |
| Wave 22 (`speed`) · SparkModelBench, seven lanes | 284.966 | 498.292 | 15,046 | 15,243 | 15,041 | 0.621354 | 9/12 | 92.6 preview |

**RC20** ranked **#1 of 41 Qwen4-35B-A3B entries** in a local SparkIndex preview on 14 December 2026. That ranking applies to the pinned snapshot of SparkModelBench suite `5f2ec1a830e6`, trial `1e8701447debe33f5adf57ea`. The trial used the original RC20 frontend and passed 15/15 decode checks and 24/24 two-hop retrieval tests.

The separate RC20 **1M QuickGate** run passed 8/8 gates. A 1,015,527-token cold prompt took 96.914 seconds to first token. The run used swap at long context. Leave memory headroom for large requests.

**Wave 22** measured 272.139 tok/s on the first code test and 284.207 across three repeats (median). The three NLL observations were 0.622905, 0.619382 and 0.619927, with the first exceeding the 0.621 screening limit. A follow-up reused 11,292 tokens and reached its first token in 42 ms. The preloaded vision model identified both colors in a 1280 × 720 image, with 198 ms spent encoding on the GPU.

**Wave 21** measured 280.84 tok/s median and 293.00 peak on five RigMark code runs with the Hot32K head, batch one and prefix caching off. Changing tree width could change greedy output at a shared prefix with ordered kernels disabled. The measurements establish neither universal zero total variation nor zero KL divergence.

To run the [QuickGate suite](eval/aldrise_quickgate.py) against a dedicated test instance, use `python3 eval/aldrise_quickgate.py --url http://127.0.0.1:8014 --ctx-max 1000000`. Run the client in an isolated test environment because gate seven executes generated code.

## Contributors and license

Thanks to [@Blackwellboy](https://github.com/Blackwellboy) for the contributions integrated into V8.0 from [#10](https://github.com/Aldrise/aldrise-qwen4-spark/pull/10), [#12](https://github.com/Aldrise/aldrise-qwen4-spark/pull/12) (prefix archive preflight), [#13](https://github.com/Aldrise/aldrise-qwen4-spark/pull/13) and [#14](https://github.com/Aldrise/aldrise-qwen4-spark/pull/14).

- [Issue #7](https://github.com/Aldrise/aldrise-qwen4-spark/issues/7) from [@heavensea](https://github.com/heavensea) led to consistent reasoning limits across scalar and batched generation. The per-span cap applies even when optional loop detection is off.
- [Issue #6](https://github.com/Aldrise/aldrise-qwen4-spark/issues/6) from [@boxabirds](https://github.com/boxabirds) led to cleaner sentence endings at reasoning limits and handling of incomplete reasoning in earlier turns.

Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE). The engine is released under [Apache-2.0](LICENSE). Checkpoint and sidecar licenses apply separately.
