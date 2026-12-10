# ALDRISE Engine V5.9.2 — `Qwen4-35B-A3B` for NVIDIA DGX Spark (`sm_121a` / `sm_120a`)

[**V5.9.2 Release (`aldrise.com`)**](https://aldrise.com/releases/v5-9/) · [**Architecture Paper (`V5.8.5`)**](https://aldrise.com/releases/v5-8-5/) · [**Weights (`ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121`)**](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) · [**X / Twitter (`@AldriseAI`)**](https://x.com/AldriseAI) · [**License (`Apache-2.0`)**](./LICENSE)

**ALDRISE Engine** (`V5.9.2`) is ALDRISE's standalone C++17 / CUDA 13 inference engine and zero-PyTorch OpenAI + Anthropic SSE runtime, paired here with the **`Qwen4-35B-A3B-ALDRISE-SM121`** weight distribution and **`ALDRISE QuickGate`** 8-gate validation suite for **NVIDIA DGX Spark (`GB10`, `sm_121a`, `273 GB/s` unified LPDDR5x)** and Blackwell workstations (`SM_ARCH=sm_120a`).

On a single NVIDIA DGX Spark (`TP=1`, zero disk offload, exact `0-TV` speculative verification w.r.t. the quantized target distribution), **ALDRISE Engine `V5.9.2`** delivers:

- **`10,112.5 tok/s` `32K` cold prefill (`3.240 s` TTFT, `CALIBRATED` `+0.0058` to `+0.0071` `32K ΔNLL`):** L2-tiled `PF128_MXF4` disaggregated NVFP4 prefill MoE (`--disagg-nvfp4-prefill`, executing MoE FFN stages alone at **`38,623 tok/s`** in `45.80 GiB` resident weights; or `7,065–7,975 tok/s` in compact `28.86 GiB` QTIP-only mode), holding **`9,364–10,113 tok/s`** cold across **`8K → 262K`** tokens with **`0.017–0.027 s`** (`1.20M–1.93M tok/s`) warm `32K` prefix replay (up to **`7.89M tok/s`** @ `262K`)
- **`226.7 ms` cold-reboot restore on a `50K`-token codebase (`220,406 effective tok/s`, `28.1×` faster):** Persistent NVMe `.asnap` prefix snapshots (`--snap-dir`) asynchronously serialize the full hybrid state (`FP8 KV`, `NVFP4 QSA` index, `60 MiB` `FP32` Gated DeltaNet recurrent state, `4-bit` PLE, and drafter ring) off the TTFT path and zero-copy `mmap` it straight back into GPU memory across cold container/system restarts (`100%` bit-exact)
- **Built-in Anthropic Messages API (`POST /v1/messages` & `/v1/messages/count_tokens`, zero proxy):** Point **Claude Code CLI** directly at `:8014` (`ANTHROPIC_BASE_URL=http://127.0.0.1:8014 ANTHROPIC_MODEL=Qwen/Qwen4-35B-A3B claude`) with native SSE `thinking_delta`, `signature_delta`, and incremental `tool_use` `input_json_delta` streaming co-hosted alongside OpenAI `/v1/*` and `/tokenize`
- **`#1` on `SparkModelBench` (`96.7 / 100.0` `SPARKINDEX`, `75.0 / 75.0` clean sweep across all 5 speed & fidelity pillars):** **`9,686 / 9,992 (10,013 peak) / 9,924 / 9,762 / 9,364 tok/s`** cold `8K–262K` prefill, **`16.48 s`** staggered `C4` wall (`15.87 s` best), **`231.9 tok/s`** code / **`123.5 tok/s`** prose / **`408.2 tok/s`** structured (`15/15` gates; up to `239.6` code / `130.3` prose), **`463.9 tok/s`** `C8` aggregate (`472.0` peak), **`10/12`** RigMark Quality (`4/4` coding incl. both Go `gofmt` checks), **`24/24`** 2-hop needles (`16K–128K`), and **`+0.0071` `32K ΔNLL`** (`0.61541` `32K` NLL, `CALIBRATED`, `0` non-finite across `55,671` tokens)
- **`309.4 tok/s`** cold code generation mean (`0%` source overlap, `Q4-DSpark-16` neural drafter; **`327.2 tok/s`** C++20 mean, **`445.4 tok/s`** on `HumanEval+` — **`11.3×`** Stock vLLM BF16, **`8.1×`** Stock vLLM FP8+MTP-3; **`164.4 tok/s`** deterministic `T=0.0` `Det4` mean, `+11.4%` in `V5.9.2`, `206.1 tok/s` cold greedy C++)
- **`134.5 tok/s`** cold English prose generation mean (`0%` source overlap, `T = 0.60` `0-TV` exact via dynamic `96K` BPE sub-vocabulary extension) and **`1,539–1,847.4 tok/s`** high-overlap file & repository edits (`Dual-SAM v2.1`, `T = 0.60` `0-TV` exact, `55.8–109.0` tokens accepted per GPU step)
- **Native `1,048,576`-token (`1M`) context capacity** (`10.18 GiB` FP8 KV+QSA + `0.06 GiB` FP32 GDN state = **`39.10 GiB` total active RAM** at `1M` in compact `28.86 GiB` mode, or **`~56.0 GiB` total active RAM** at `1M` with `--disagg-nvfp4-prefill`, leaving `72–88 GiB` free on one `128 GB` Spark)
- **`2,030.1 tok/s`** aggregate decode across **`64` concurrent streams** on a single Spark (`1,517.3 tok/s` E2E wall incl. prefill via `0-TV` in-graph `VL1` draft survival cutoff `--vl1-tau 0.08`)

---

## Quickstart (3 Commands)

Requires Docker + NVIDIA Container Toolkit (`CUDA 13.0+` driver on `sm_121a` DGX Spark or `SM_ARCH=sm_120a` Blackwell GPUs). No host CUDA toolkit, vLLM, or PyTorch container required (`~2.5 GB` image build):

```bash
git clone https://github.com/aldrise/aldrise-qwen4-spark.git && cd aldrise-qwen4-spark
./scripts/setup_and_download.sh                      # Compact 28.86 GiB mode (or add --with-nvfp4-prefill for 10K+ tok/s prefill)
./scripts/serve_tp1.sh                               # Starts 1M-context C++ engine + OpenAI & Anthropic SSE server on :8014
```

Verify your server in ~40 seconds with the 8-gate hardware & streaming regression suite:

```bash
python3 eval/aldrise_quickgate.py --url http://127.0.0.1:8014 --quick
```

Point **Claude Code CLI** directly at your DGX Spark with zero proxy:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8014 ANTHROPIC_API_KEY=aldrise ANTHROPIC_MODEL=Qwen/Qwen4-35B-A3B claude
```

> **Blackwell Desktop / Workstation GPUs (`RTX 5090` / `RTX PRO 6000`):** Build with `SM_ARCH=sm_120a ./scripts/setup_and_download.sh`. Set `MAX_CTX` in `./scripts/serve_tp1.sh` according to available VRAM (e.g., `MAX_CTX=131072` on `32 GB` cards uses `~1.27 GiB` KV+QSA in compact `28.86 GiB` mode).

---

## Measured Quality & Speed (`1× NVIDIA DGX Spark`, `TP=1`, `B=1`)

All benchmarks below were measured on `1× NVIDIA DGX Spark` (`GB10`, `sm_121a`) under **`0-TV` exact speculative verification** (`2-Phase` target sampling: `T_think = 0.93 → T_code = 0.60`, `presence_penalty = 0.0`, `top_k = 20`, `top_p = 0.95`, `T_draft <= 0.50`):

| Evaluation Suite | Tasks | Metric | `ALDRISE V5.9.2` | `1× Spark` E2E Speed | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SparkModelBench` (`sparkmodelbench-v1`, 7 Lanes)** | `7 lanes` | `SPARKINDEX` | **`#1` (`96.7 / 100.0`, `75.0 / 75.0` speed+fidelity)** | **`9,992–10,113` 32K pf · `231.9` code · `123.5` prose · `408.2` struct** | `CALIBRATED` (`+0.0071` `32K ΔNLL`), `10/12` Quality, `24/24` needles, `16.48 s` `C4`, **`463.9` `C8`** |
| **`HumanEval` / `EvalPlus HumanEval+`** | `164` | `pass@1` | **`93.9%` (`154/164`) / `87.8%` (`144/164`)** | **`445.4 tok/s`** | Official base + `80×` stricter `EvalPlus` contracts (`enable_thinking=False`) |
| **`MBPP` / `EvalPlus MBPP+`** | `378` | `pass@1` | **`88.4%` (`334/378`) / `75.9%` (`287/378`)** | **`194.2 tok/s`** | Official `MBPP` + `35×` stricter `EvalPlus` test suite |
| **`AIME 2025`** | `30` | `pass@1` | **`80.0%` (`24/30`)** | **`247.5 tok/s`** | Olympiad math (`reasoning_effort="high"`, `28K` cap, `0` truncations) |
| **`GPQA-Diamond`** | `198` | `pass@1` | **`75.3%` (`149/198`)** | **`178.7 tok/s`** | Graduate physics/chemistry/biology under strict `12,288`-token budget |
| **Custom Multi-Domain Python / C++20 / SQL Suite** | `81` | `pass@1` | **`72.8%`** *(`69.1–76.5%` 2-seed)* | **`280–299 tok/s`** | Outscores our `41.69 GiB` BF16-Dense + NVFP4-MoE baseline (`65.4%` @ `147.1 tok/s`) |
| **Custom High-Effort Competitive Algorithms Suite** | `36` | `pass@1` | **`63.9%` (`23/36`)** | **`268.9 tok/s`** | Within 1 problem of `41.69 GiB` BF16-Dense (`66.7%` [`24/36`] @ `134.8 tok/s`) |
| **Cold Multi-Requirement Python / C++20 / JS Generation** | `37` | E2E `tok/s` | `100%` structural pass | **`309.4 tok/s`** | `0%` prefix reuse (`327.2 tok/s` across 18 cold C++20 tasks; `410.7 tok/s` peak) |

---

## Long-Context Scaling (`1K → 1,000,000` Tokens), NVMe `.asnap` & File Edits

| Workload / Context Length | Cold Prefill (`tok/s`) | Cold TTFT | Warm / NVMe `.asnap` TTFT | Cold Decode (`tok/s`) | Active KV + QSA RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Short Cold Code (`< 1K`)** | `880–1,870` | `0.08–0.15 s` | **`14.9 ms`** | **`309.4`** *(`327.2` C++20, `445.4` HE+)* | `< 0.02 GiB` |
| **File & Repo Edits (`2K–30.5K`, `Dual-SAM v2.1`)** | `9,686–10,113` | `0.21–3.02 s` | **`14.9–19.0 ms`** | **`1,539.1 – 1,847.4`** *(`T=0.6` `0-TV`, `AL=109`)* | `0.02–0.30 GiB` |
| **`8K` / `32K` Long-Context (`0` cached tokens)** | **`9,685.8` / `10,112.5`** | `0.85 s` / **`3.24 s`** | **`17.0–24.0 ms`** *(`1.38M–1.93M tok/s` @ 32K)* | **`211.5` / `214.5`** | `0.08` / `0.32 GiB` |
| **`50K` Cold-Reboot NVMe `.asnap` (`49,972` tok)** | `7,844–9,950` | `5.02–6.37 s` | **`226.7 ms` across cold restart (`28.1×`, `220K t/s`)** | **`216.0`** | `0.49 GiB` |
| **`64K` / `128K` Long-Context (`0` cached tokens)** | **`9,923.8` / `9,761.9`** | `6.60 s` / `13.43 s` | **`25.0–50.0 ms`** *(`2.62M–5.10M tok/s`)* | **`218.1` / `220.3`** | `0.64` / `1.27 GiB` |
| **`256K` (`262,144` Tokens, `0` cached tokens)** | **`9,363.8`** | `28.00 s` | **`33.2–55.0 ms`** *(`4.73M–7.89M tok/s` @ 262K)* | **`220.3`** | `2.54 GiB` |
| **`1M` (`999,646` Tokens, `100%` Needle Recall)** | **`2,803.8+`** *(V5.8.5 baseline)* | `< 356 s` | **`116.9 ms`** | **`122.2`** *(cold)* / **`174.0`** *(warm)* | **`10.18 GiB`** |

## Concurrency Scaling (`1 → 64` Streams on `1× DGX Spark`)

Launch multi-stream serving by setting `MAX_BATCH=64 ./scripts/serve_tp1.sh`:

| Concurrent Streams | `1` | `2` | `4` | `8` | `16` | `32` | `64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Aggregate Decode (`tok/s`)** | `205.8–309.4` | **`285.9`** | **`401.5`** | **`562.0`** | **`774.4`** | **`1,289.8`** | **`2,030.1`** |
| **E2E Wall (`tok/s` incl. prefill)** | `191.4–299.1` | `271.1` | `372.6` | `505.9` | `670.9` | `1,047.5` | **`1,517.3`** |
| **Per-Stream Active (`tok/s`)** | `213.7–309.4` | **`145.7`** | **`106.3`** | **`73.5`** | **`50.5`** | **`41.6`** | **`31.7`** |

---

## Memory Architecture (`128 GB` Unified Memory Budget)

| Component | Precision / Layout | Active Footprint |
| :--- | :--- | :---: |
| **Dense Spine (`Attn` + `GDN` + `81×` Hyper-Connections + `40×` Shared Experts + `LM Head`)** | `8-bit` FP8 `E4M3` (`m16n8k32` zero-spill Tensor Core) + `1-bit` Sign-Sketch `LM Head` Pass-1 | `4.54 GiB` |
| **Routed MoE — Decode (`40` Layers × `256` Experts, Top-8)** | `3.25-bpw` Hadamard-64 `QTIP` (`W13: 7.72 GiB` + `W2: 4.36 GiB`) | `12.08 GiB` |
| **Per-Layer Embeddings (`20B` `PLE` Table)** | `4-bit` Block-32 Gaussian Lloyd-Max LUT + FP8 Scales (`0` disk mmap) | `9.54 GiB` |
| **`Q4-DSpark-16` + `WideEngram-56` Block-Diffusion Drafter** | `3-bit` Hadamard-32 Backbone + `INT8` DP4A Markov Head + `96K` Dynamic Sub-Vocab | `2.70–2.77 GiB` |
| **Subtotal: Compact Mode Resident Weights** | **Default compact single-weight mode** | **`28.86 GiB`** |
| **Optional Disaggregated NVFP4 Prefill Sidecar (`--disagg-nvfp4-prefill`)** | L2-tiled `PF128_MXF4` NVFP4 `W4A4` prefill MoE (`M >= 3,072` chunks at `38,623 tok/s` MoE-only) | `+16.94 GiB` (`45.80 GiB` total) |
| **`30×` Gated DeltaNet Recurrent State** | Constant `O(1)` `[30, 32, 128, 128]` FP32 State (`60.0 MiB`) | `0.06 GiB` |
| **`10×` Full-Attention `1,048,576`-Token KV + QSA Index** | `10.00 GiB` `FP8 E4M3` KV (`10,240 B/tok`) + `0.18 GiB` `NVFP4` QSA Summary Index | `10.18 GiB` |
| **Total Active Footprint at Full `1,048,576`-Token Capacity** | **`39.10 GiB` (compact) or `56.04 GiB` (`--disagg-nvfp4-prefill`, leaving `72–88 GiB` free)** | **`39.10 / 56.04 GiB`** |

---

## Key Architectural Innovations

1. **Phase-Disaggregated `PF128_MXF4` Prefill + `3.25-bpw` Hadamard-64 QTIP Decode (`10,112.5 tok/s` `32K` Cold Prefill):** Specializes compute-bound long-context prefill (`M >= 3,072`) onto L2-tiled `PF128_MXF4` NVFP4 Tensor-Core MoE kernels (shrinking the active `y_buf` L2 slice `16×` from `16 MiB → 1 MiB` for `38,623 tok/s` MoE throughput) while keeping short multi-turn tool turns (`M < 2,048`) and memory-bound decode on `3.25-bpw` Hadamard-64 `QTIP` (`0` phase drift across multi-turn agentic coding).
2. **Persistent NVMe `.asnap` Cold-Restart Prefix Snapshots (`226.7 ms` on `50K` Tokens, `28.1×` Faster):** Background post-socket serialization + zero-copy `mmap → GPU H2D` restore of `FP8 KV`, `NVFP4 QSA`, `60 MiB` `FP32` Gated DeltaNet state, `4-bit` PLE, and drafter ring across cold container/system restarts (`100%` bit-exact).
3. **`0-TV` Proposal-Temperature Decoupling, Temperature-Aware Block Verify & `Dual-SAM v2.1` (`M` up to `160`):** Combines `Q4-DSpark-16 + WideEngram-56` (`309.4 tok/s` cold code, `134.5 tok/s` cold prose, `164.4 tok/s` greedy `T=0.0`) with zero-VRAM `Dual-SAM v2.1` Dirac point-mass suffix verification (`1,539–1,847.4 tok/s` file & repo edits) and `0-TV` `VL1` survival cutoff (`2,030.1 tok/s` @ `64` streams).
4. **24 MiB L2 HC Ring, Single-Wave `V32` Chunk-64 WY GDN & Blackwell `m16n8k32` FP8 Union-16 QSA:** Cuts the graphed 40-layer `M = 4,096` prefill step from `808.9 ms` (`V5.8.5`) → `507.3 ms` (`V5.9.1`) → **`405.4 ms`** (`V5.9.2`), tightening `32K` teacher-forced NLL drift to `+0.0058` to `+0.0071` nats (`CALIBRATED`).
5. **Zero-PyTorch Unix-Socket Binary IPC with Native OpenAI + Anthropic `/v1/messages` Endpoints:** Exposes OpenAI `/v1/chat/completions`, `/v1/completions` (FP64 teacher-forced prompt logprobs), `POST /tokenize`, and native Anthropic `POST /v1/messages` + `POST /v1/messages/count_tokens` for zero-proxy Claude Code CLI.

See the full engineering breakdown, kernel diagrams, and ablation studies at **[aldrise.com](https://aldrise.com)**.

---

## Configuration, OpenAI & Claude Code Usage

`./scripts/serve_tp1.sh` exposes drop-in OpenAI `/v1/*`, `POST /tokenize`, and native Anthropic `/v1/messages` endpoints on `:8014`:

```bash
curl http://127.0.0.1:8014/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Write a lock-free MPMC ring buffer in C++20."}],
    "stream": true
  }'
```

Common environment overrides for `./scripts/serve_tp1.sh`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PORT` | `8014` | HTTP listen port for the OpenAI + Anthropic FastAPI/Uvicorn server |
| `MAX_CTX` | `1048576` | Maximum context length (`4096` to `1048576`) |
| `MAX_BATCH` | `1` | Max concurrent streams (`1` for lowest single-user latency; `8` for `SparkModelBench`; up to `64` for `2,030 tok/s` serving) |
| `PREFILL_CHUNK` | `4096` | Tokens per prefill chunk (`4096` keeps activations inside GB10's `24 MiB` L2 cache for `10,000+ tok/s` prefill) |
| `ALDRISE_MODEL_DIR` | `~/.cache/aldrise/Qwen4-35B-A3B-ALDRISE-SM121` | Local path to the downloaded Hugging Face weight bundle |
| `ALDRISE_NVFP4_MODEL_DIR` | `${ALDRISE_MODEL_DIR}/nvfp4_prefill` | Optional path to `RadixArk/Qwen4-35B-A3B-NVFP4` shards for `10,000+ tok/s` `--disagg-nvfp4-prefill` (`DISAGG_NVFP4=0` disables) |
| `ALDRISE_SNAP_DIR` | `~/.cache/aldrise/asnap_cache` | Persistent NVMe `.asnap` prefix snapshot directory (`226.7 ms` `50K` cold-reboot restore; set `""` to disable) |
| `Q4_DSPARK_VOCAB` | `98304` | Dynamic BPE sub-vocabulary size for `B=1` prose drafting (`98304` for `100%` prose coverage; `32768` for base `2.70 GiB` footprint) |

Stop the running containers cleanly at any time with `./scripts/serve_tp1.sh --stop`.

---

## Acknowledgments & References

Built upon **`Qwen4-35B-A3B`** by the **Qwen Team** (`Apache-2.0`), **Tseng et al. (2024)** (*QTIP: Quantization with Trellises and Incoherence Processing*), **Chee et al. (2023)** (*QuIP* / LDLQ), **Leviathan et al. (2023) & Chen et al. (2023)** (*Speculative Decoding*), **Sun et al. (2024)** (*Block Verification*), **Saxena (2023) & He et al. (2024)** (*Prompt Lookup / REST*), **Tang et al. (2024)** (*Quest*), and **`DFlash` / `RadixArk`** block-diffusion drafting.

## License

Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE). Released under the [Apache-2.0 License](./LICENSE).
