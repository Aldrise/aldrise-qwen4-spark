# ALDRISE Engine V5.9.1 — `Qwen4-35B-A3B` for NVIDIA DGX Spark (`sm_121a` / `sm_120a`)

[**V5.9.1 Release (`aldrise.com`)**](https://aldrise.com/releases/v5-9/) · [**Architecture Paper (`V5.8.5`)**](https://aldrise.com/releases/v5-8-5/) · [**Weights (`ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121`)**](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) · [**X / Twitter (`@AldriseAI`)**](https://x.com/AldriseAI) · [**License (`Apache-2.0`)**](./LICENSE)

**ALDRISE Engine** (`V5.9.1`) is ALDRISE's standalone C++17 / CUDA 13 inference engine and zero-PyTorch OpenAI-compatible SSE runtime, paired here with the **`Qwen4-35B-A3B-ALDRISE-SM121`** weight distribution and **`ALDRISE QuickGate`** 8-gate validation suite for **NVIDIA DGX Spark (`GB10`, `sm_121a`, `273 GB/s` unified LPDDR5x)** and Blackwell workstations (`SM_ARCH=sm_120a`).

Running in a single default configuration (**`26.16 GiB` quantized target weights + `2.70 GiB` `Q4-DSpark-16` drafter = `28.86 GiB` resident weights**, zero disk offload, exact `0-TV` speculative verification w.r.t. the quantized target distribution), one DGX Spark delivers:

- **`#1` on `SparkModelBench` (`96.7 / 100.0` `SPARKINDEX`, `75.0 / 75.0` across all 5 speed & fidelity pillars):** **`7,974.7 tok/s`** cold `32K` prefill (**`0.02 s`** / **`1.89M tok/s`** exact-prefix replay; **`7.89M tok/s`** @ `262K`), **`17.17 s`** staggered `C4` wall, **`228.6 tok/s`** code / **`121.2 tok/s`** prose / **`416.3 tok/s`** structured (`15/15` gates), **`433.6 tok/s`** `C8` aggregate, **`24/24`** 2-hop needles (`16K–128K`), and **`+0.0086` `32K ΔNLL`** (`CALIBRATED`, `0` non-finite across `55,671` tokens)
- **`309.4 tok/s`** cold code generation mean (`0%` source overlap, `Q4-DSpark-16` neural drafter; **`327.2 tok/s`** C++20 mean, **`445.4 tok/s`** on `HumanEval+` — **`11.3×`** Stock vLLM BF16, **`8.1×`** Stock vLLM FP8+MTP-3)
- **`134.5 tok/s`** cold English prose generation mean (`0%` source overlap, `T = 0.60` `0-TV` exact via dynamic `96K` BPE sub-vocabulary extension: **`127.8 tok/s`** literary & historical essays, **`144.6 tok/s`** technical & product prose; **`975–1,325 tok/s`** high-overlap prose document edits)
- **`1,539–1,846 tok/s`** file & repository edits *(high-overlap editing workload, reported separately from cold synthesis; `Dual-SAM v2.1`, `T=0.60` `0-TV` exact w.r.t. quantized target, `55.8–82.4` tokens accepted per GPU step, **`14.9–16.0 ms`** warm TTFT)*
- **`7,065–7,975 tok/s`** cold prefill (`8K–262K`, `1.59×` faster than `V5.8.5` via L2-resident 8-warp `PF64_8W` QTIP MoE + fused SMEM FP16 Hadamard-64 + single-wave `V32` Chunk-64 WY GDN) and **`208.3–233.3 tok/s`** flat cold long-context decode out to `256K`
- **Native `1,048,576`-token (`1M`) context capacity** (`10.18 GiB` FP8 KV+QSA + `0.06 GiB` FP32 GDN state = **`39.10 GiB` total active RAM** at `1M` capacity, leaving `~88 GiB` free on one Spark; `116.9 ms` exact-prefix warm TTFT, `122.2 tok/s` cold decode, verbatim `1M` passcode addressing check)
- **`2,013.3 tok/s`** aggregate decode across **`64` concurrent streams** on a single Spark (`1,510.4 tok/s` E2E wall incl. prefill; `+6.2%` over `V5.8.5` via L2-resident `M <= 512` fused Hyper-Connection transitions & dynamic `M_TILE=16` batched QTIP tiling)

---

## Quickstart (3 Commands)

Requires Docker + NVIDIA Container Toolkit (`CUDA 13.0+` driver on `sm_121a` DGX Spark or `SM_ARCH=sm_120a` Blackwell GPUs). No host CUDA toolkit, vLLM, or PyTorch container required (`~2.5 GB` image build):

```bash
git clone https://github.com/aldrise/aldrise-qwen4-spark.git && cd aldrise-qwen4-spark
./scripts/setup_and_download.sh     # Builds aldrise-qwen4:latest + pulls 30.5 GiB (32.7 GB) HF weight bundle
./scripts/serve_tp1.sh              # Starts 1M-context C++ engine + OpenAI SSE server on :8014
```

Verify your server in ~30 seconds with the 8-gate hardware & streaming regression suite:

```bash
python3 eval/aldrise_quickgate.py --url http://127.0.0.1:8014 --quick
```

> **Blackwell Desktop / Workstation GPUs (`RTX 5090` / `RTX PRO 6000`):** Build with `SM_ARCH=sm_120a ./scripts/setup_and_download.sh`. Set `MAX_CTX` in `./scripts/serve_tp1.sh` according to available VRAM (e.g., `MAX_CTX=131072` on `32 GB` cards uses `~1.27 GiB` KV+QSA).

---

## Measured Quality & Speed (`1× NVIDIA DGX Spark`, `TP=1`, `B=1`)

All benchmarks below were measured on the **exact same default `28.86 GiB` `ALDRISE V5.9.1` configuration** (`8-bit` FP8 Dense / `81×` Hyper-Connections / `40×` Shared Experts + `3.25-bpw` Hadamard-64 QTIP `256`-Expert MoE + `4-bit` Block-32 Gaussian PLE + `3-bit` `Q4-DSpark-16` drafter) under **`0-TV` exact speculative verification** (`2-Phase` target sampling: `T_think = 0.93 → T_code = 0.60`, `presence_penalty = 0.0`, `top_k = 20`, `top_p = 0.95`, `T_draft <= 0.50`):

| Evaluation Suite | Tasks | Metric | `ALDRISE V5.9.1` (`26.16 GiB` Target) | `1× Spark` E2E Speed | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SparkModelBench` (`sparkmodelbench-v1`, 7 Lanes)** | `7 lanes` | `SPARKINDEX` | **`#1` (`96.7 / 100.0`, `75.0 / 75.0` speed+fidelity)** | **`7,975` pf · `228.6` code · `121.2` prose · `416.3` struct** | `CALIBRATED` (`+0.0086` `32K ΔNLL`), `24/24` 2-hop needles, `17.17 s` Stag. `C4`, `433.6` `C8` |
| **`HumanEval` / `EvalPlus HumanEval+`** | `164` | `pass@1` | **`93.9%` (`154/164`) / `87.8%` (`144/164`)** | **`445.4 tok/s`** | Official base + `80×` stricter `EvalPlus` contracts (`enable_thinking=False`) |
| **`MBPP` / `EvalPlus MBPP+`** | `378` | `pass@1` | **`88.4%` (`334/378`) / `75.9%` (`287/378`)** | **`194.2 tok/s`** | Official `MBPP` + `35×` stricter `EvalPlus` test suite |
| **`AIME 2025`** | `30` | `pass@1` | **`80.0%` (`24/30`)** | **`247.5 tok/s`** | Olympiad math (`reasoning_effort="high"`, `28K` cap, `0` truncations) |
| **`GPQA-Diamond`** | `198` | `pass@1` | **`75.3%` (`149/198`)** | **`178.7 tok/s`** | Graduate physics/chemistry/biology under strict `12,288`-token budget |
| **Custom Multi-Domain Python / C++20 / SQL Suite** | `81` | `pass@1` | **`72.8%`** *(`69.1–76.5%` 2-seed)* | **`280–299 tok/s`** | Outscores our `41.69 GiB` BF16-Dense + NVFP4-MoE baseline (`65.4%` @ `147.1 tok/s`) |
| **Custom High-Effort Competitive Algorithms Suite** | `36` | `pass@1` | **`63.9%` (`23/36`)** | **`268.9 tok/s`** | Within 1 problem of `41.69 GiB` BF16-Dense (`66.7%` [`24/36`] @ `134.8 tok/s`) |
| **Cold Multi-Requirement Python / C++20 / JS Generation** | `37` | E2E `tok/s` | `100%` structural pass | **`309.4 tok/s`** | `0%` prefix reuse (`327.2 tok/s` across 18 cold C++20 tasks; `410.7 tok/s` peak) |

---

## Long-Context Scaling (`1K → 1,000,000` Tokens) & File Edits

| Workload / Context Length | Cold Prefill (`tok/s`) | Cold TTFT | Warm Cache TTFT | Cold Decode (`tok/s`) | Active KV + QSA RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Short Cold Code (`< 1K`)** | `880–1,870` | `0.08–0.15 s` | **`14.9 ms`** | **`309.4`** *(`327.2` C++20, `445.4` HE+)* | `< 0.02 GiB` |
| **File & Repo Edits (`2K–16K`, `Dual-SAM v2.1`)** | `7,668–7,884` | `0.26–2.12 s` | **`14.9–16.0 ms`** | **`1,539.1 – 1,845.7`** *(`T=0.6` `0-TV`)* | `0.02–0.16 GiB` |
| **`8K` / `32K` Long-Context (`0` cached tokens)** | **`7,884.4` / `7,974.7`** | `1.04 s` / `4.11 s` | **`16.0–17.3 ms`** *(`1.89M tok/s` @ 32K)* | **`211.5` / `214.5`** | `0.08` / `0.32 GiB` |
| **`64K` / `128K` Long-Context (`0` cached tokens)** | **`7,835.7` / `7,613.3`** | `8.36 s` / `17.22 s` | **`19.6–25.7 ms`** *(`5.10M tok/s` @ 128K)* | **`218.1` / `220.3`** | `0.64` / `1.27 GiB` |
| **`256K` (`262,144` Tokens, `0` cached tokens)** | **`7,065.3`** | `37.10 s` | **`33.2 ms`** *(`7.89M tok/s` @ 262K)* | **`220.3`** | `2.54 GiB` |
| **`1M` (`999,646` Tokens, `100%` Needle Recall)** | **`2,803.8+`** *(V5.8.5 baseline)* | `< 356 s` | **`116.9 ms`** | **`122.2`** *(cold)* / **`174.0`** *(warm)* | **`10.18 GiB`** |

## Concurrency Scaling (`1 → 64` Streams on `1× DGX Spark`)

Launch multi-stream serving by setting `MAX_BATCH=64 ./scripts/serve_tp1.sh`:

| Concurrent Streams | `1` | `2` | `4` | `8` | `16` | `32` | `64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Aggregate Decode (`tok/s`)** | `205.8–309.4` | **`285.9`** | **`401.5`** | **`562.0`** | **`774.4`** | **`1,289.8`** | **`2,013.3`** |
| **E2E Wall (`tok/s` incl. prefill)** | `191.4–299.1` | `271.1` | `372.6` | `505.9` | `670.9` | `1,047.5` | **`1,510.4`** |
| **Per-Stream Active (`tok/s`)** | `213.7–309.4` | **`145.7`** | **`106.3`** | **`73.5`** | **`50.5`** | **`41.6`** | **`31.5`** |

---

## Memory Architecture (`128 GB` Unified Memory Budget)

| Component | Precision / Layout | Active Footprint |
| :--- | :--- | :---: |
| **Dense Spine (`Attn` + `GDN` + `81×` Hyper-Connections + `40×` Shared Experts + `LM Head`)** | `8-bit` FP8 `E4M3` (`m16n8k32` zero-spill Tensor Core) + `1-bit` Sign-Sketch `LM Head` Pass-1 | `4.54 GiB` |
| **Routed MoE (`40` Layers × `256` Experts, Top-8)** | `3.25-bpw` Hadamard-64 `QTIP` (`W13: 7.72 GiB` + `W2: 4.36 GiB`) | `12.08 GiB` |
| **Per-Layer Embeddings (`20B` `PLE` Table)** | `4-bit` Block-32 Gaussian Lloyd-Max LUT + FP8 Scales (`0` disk mmap) | `9.54 GiB` |
| **`Q4-DSpark-16` + `WideEngram-56` Block-Diffusion Drafter** | `3-bit` Hadamard-32 Backbone + `INT8` DP4A Markov Head + `32K` Hot Sub-Vocab | `2.70 GiB` |
| **Subtotal: Target + Drafter Resident Weights** | — | **`28.86 GiB`** |
| **`30×` Gated DeltaNet Recurrent State** | Constant `O(1)` `[30, 32, 128, 128]` FP32 State (`60.0 MiB`) | `0.06 GiB` |
| **`10×` Full-Attention `1,048,576`-Token KV + QSA Index** | `10.00 GiB` `FP8 E4M3` KV (`10,240 B/tok`) + `0.18 GiB` `NVFP4` QSA Summary Index | `10.18 GiB` |
| **Total Active Footprint at Full `1,048,576`-Token Capacity** | **`28.86 + 0.06 + 10.18 GiB` (Leaves `~88 GiB` free on a `128 GB` DGX Spark)** | **`39.10 GiB`** |

---

## Key Architectural Innovations

1. **Asymmetric `8-Bit` Spine vs. `3.25-bpw` Rotated Experts:** Keeps the shared dense spine (`Attn`, `GDN`, `81×` Hyper-Connections, and `40×` always-active Shared Experts) in custom zero-spill `8-bit` FP8 Tensor-Core kernels while rotating the `256` sparse routed experts into `3.25-bpw` Hadamard-64 `QTIP` (`16- bit` shift-register Viterbi trellis decoding in registers).
2. **`0-TV` Proposal-Temperature Decoupling + `2-Phase` Target Sampling:** Capping the drafter's proposal temperature (`--draft-temp-cap 0.50`) while running exact Leviathan–Chen rejection verification against the target's true temperature (`T_think = 0.93 → T_code = 0.60`) accelerates stochastic `<think>` reasoning by up to **`+52.6%`** with **zero Total-Variation (`0-TV`) divergence** from the target model's output distribution.
3. **`Dual-SAM v2.1` Dirac Point-Mass Suffix Verification (`M` up to `160`):** Zero-VRAM C++17 suffix automaton + exact intrusive reverse-chain hash index over prompt and generated tokens, verifying up to `160` edit tokens in a single GPU pass even at non-greedy `T = 0.6`.
4. **8-Warp `PF64_8W` QTIP MoE + Fused SMEM FP16 Hadamard-64 & Single-Wave `V32` Chunk-64 WY GDN Prefill (`7,065–7,975 tok/s`):** Keeps `4,096`-token prefill activations inside GB10's `24 MiB` L2 cache (`88.7%` of physical `273 GB/s` LPDDR5X MoE weight-pin limit), fuses Stage-1 → Stage-2 Hadamard-64 in FP16 shared memory (`+0.0086` `32K ΔNLL`), evaluates `Qwen4`'s 30 linear-attention layers in a single `128`-CTA Tensor-Core wave (`V32`), and verifies/rolls back multi-token speculative drafts in a single fused Tree-WY kernel.
5. **In-Register Block-8 QSA Scoring + Union-Deduplicated `NVFP4` `1M` QSA + Pre-Warmed Prefix Snapshots:** Eliminates linear KV-bandwidth decay out to `256K–1M` tokens and delivers `0.017–0.033 s` (`1.89M–7.89M tok/s`) warm exact-prefix replay.
6. **Zero-PyTorch Unix-Socket Binary IPC, `POST /tokenize`, & Teacher-Forced Prompt Logprobs:** Exposes `/v1/chat/completions`, `/v1/completions` (including exact BF16 `lm_head` FP64-accumulated `echo + logprobs` / `prompt_logprobs=0` distribution fidelity), and `llama.cpp`-compatible `POST /tokenize`, with incremental `delta.tool_calls` (`75–102 ms` max inter-chunk gap) and `~111 ms` stream-cancel GPU release.

See the full engineering breakdown, kernel diagrams, and ablation studies at **[aldrise.com](https://aldrise.com)**.

---

## Configuration & OpenAI API Usage

`./scripts/serve_tp1.sh` exposes drop-in OpenAI `/v1/chat/completions`, `/v1/completions` (with `echo + logprobs`), and `POST /tokenize` endpoints on `:8014`:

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
| `PORT` | `8014` | HTTP listen port for the OpenAI-compatible FastAPI/Uvicorn server |
| `MAX_CTX` | `1048576` | Maximum context length (`4096` to `1048576`) |
| `MAX_BATCH` | `1` | Max concurrent streams (`1` for lowest single-user latency; `8` for `SparkModelBench`; up to `64` for high-throughput serving) |
| `PREFILL_CHUNK` | `4096` | Tokens per prefill chunk (`4096` keeps MoE activations inside GB10's `24 MiB` L2 cache for `~8,000 tok/s` prefill) |
| `ALDRISE_MODEL_DIR` | `~/.cache/aldrise/Qwen4-35B-A3B-ALDRISE-SM121` | Local path to the downloaded Hugging Face weight bundle |
| `Q4_DSPARK_VOCAB` | `98304` | Dynamic BPE sub-vocabulary size for `B=1` prose drafting (`98304` slices `+0.07 GiB` from `base_dense_bf16` at startup for `100%` prose coverage; set `32768` for base `2.70 GiB` footprint) |

Stop the running containers cleanly at any time with `./scripts/serve_tp1.sh --stop`.

---

## Acknowledgments & References

Built upon **`Qwen4-35B-A3B`** by the **Qwen Team** (`Apache-2.0`), **Tseng et al. (2024)** (*QTIP: Quantization with Trellises and Incoherence Processing*), **Chee et al. (2023)** (*QuIP* / LDLQ), **Leviathan et al. (2023) & Chen et al. (2023)** (*Speculative Decoding*), **Saxena (2023) & He et al. (2024)** (*Prompt Lookup / REST*), **Tang et al. (2024)** (*Quest*), and **`DFlash` / `RadixArk`** block-diffusion drafting.

## License

Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE). Released under the [Apache-2.0 License](./LICENSE).
