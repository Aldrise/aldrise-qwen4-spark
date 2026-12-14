# V8 weights and checksums

The source build needs no weights. Serving needs the base checkpoint and a matching set of ALDRISE sidecars. [SHA256SUMS.sidecars](../SHA256SUMS.sidecars) lists all 40 files by path relative to `QUANT_CAL`. The complete set occupies 55.52 GiB, plus about 43.70 GiB for the checkpoint.

## Install

Run these commands from the repository root. The defaults keep weights outside Git.

```bash
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export QUANT_CAL="${QUANT_CAL:-$HOME/.cache/aldrise/v8/quant_cal}"
mkdir -p "$QUANT_CAL"
hf download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 \
  --cache-dir "$HF_HUB_CACHE"
```

Keep the entire [pinned checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7), including its tokenizer, vision processor, index and 11 model shards. The Hub cache uses relative links into `blobs/`. Preserve the cache structure when moving it, or set `MODEL_DIR` to a self-contained snapshot with the files copied in full.

Obtain the V8 sidecars from [`ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121`](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121) (default) or a mirror with the exact paths below. V8 sidecar hosting is separate from the base model. The older V5.x SM121 files alone are incomplete for V8. Run the setup helper with the `hf` CLI installed (optionally override `V8_SIDECAR_REPO` for a custom mirror):

```bash
./scripts/setup_and_download.sh
```

## Choose a profile

All profiles use the shared files and four specialist directories below. Add the corresponding files for one row. Keep each pair of routed-expert weights together.

| Profile | Sidecar size | Routed experts | Other profile files |
| --- | ---: | --- | --- |
| `speed` (default) | 34.28 GiB | `q4_qtip_w13_osaq295_tp1.bin`, `q4_qtip_w2_osaq295_tp1.bin` | Speed files |
| `speed` with `SPEED_MOE=mip1` | 33.40 GiB | `q4_qtip_w13_mip1_266b_tp1.bin`, `q4_qtip_w2_mip1_268b_tp1.bin` | Speed files |
| `leaderboard` | 34.56 GiB | `q4_qtip_w13_w21_osaq10_tp1.bin`, `q4_qtip_w2_w21_osaq10_tp1.bin` | `poe.f32`, `wide.f32` |

**Shared files**

```text
q4_ple_4bit_tp1.bin
q4_dense_qtip_allk7_tp1.bin
vocab_q4_32768_hot.bin
q4_lt_algos_sm121.bin
q4_slot_sam_corpus_v4_clean.ssam3
spancast_v28.tc3
models/mix5_fp16.bin
models/mix13_fp16.bin
```

**Specialists** use the directories `aldrise_q4_dspark24_v20_{deep,webpy,think,go}_98k_q3/`. Each directory contains these five files. Python and web requests share the `webpy` specialist.

```text
config.json
model.safetensors
q4_dspark16_3bit_had32.bin
q4_dspark16_markov_int8.bin
vocab_q4_dspark_98304.bin
```

**Speed files**

```text
q4_lm_cert_pca32.bin
models/mix12.bin
models/mix12_longcode_fp16.bin
models/mix16.bin
```

## Verify offline

For a full pack, verify all 40 files against the manifest from this checkout.

```bash
manifest="$PWD/SHA256SUMS.sidecars"
(cd "$QUANT_CAL" && sha256sum --strict -c "$manifest")
```

For a single profile, run the corresponding command after `make -j4` for speed or `make -j4 leaderboard` for RC20. These checks start no service.

```bash
./scripts/start_aldrise_v8.sh --profile speed --check
SPEED_MOE=mip1 ./scripts/start_aldrise_v8.sh --profile speed --check
./scripts/start_aldrise_v8.sh --profile leaderboard --check
```

If a digest fails, replace the named file with the matching V8 artifact and repeat the check. Regenerating the manifest would discard the release integrity check.
