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

Obtain the V8 sidecars from [`ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121`](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121/tree/c3ec3195aad055550da53d7508ea34936b79fd0b) (default, pinned revision) or a mirror with the exact paths below. V8 sidecar hosting is separate from the base model. The older V5.x SM121 files alone are incomplete for V8. Install the `hf` CLI to run the setup helper. For a mirror, set `V8_SIDECAR_REPO` and `V8_SIDECAR_REVISION` to its repository and immutable commit. The helper verifies the same 40 digests.

```bash
./scripts/setup_and_download.sh
```

## Select a subset

V8.1 uses the same sidecar manifest as V8.0. For a smaller installation, use all shared files, the four specialist directories and **one** row from the table. Each row is a matched pair. The launcher checks the selected files on every start.

| `MOE_VARIANT` | W13 | W2 |
| --- | --- | --- |
| `osaq10` (default) | `q4_qtip_w13_w21_osaq10_tp1.bin` | `q4_qtip_w2_w21_osaq10_tp1.bin` |
| `osaq295` | `q4_qtip_w13_osaq295_tp1.bin` | `q4_qtip_w2_osaq295_tp1.bin` |
| `mip1` | `q4_qtip_w13_mip1_266b_tp1.bin` | `q4_qtip_w2_mip1_268b_tp1.bin` |

**Shared files**

```text
q4_ple_4bit_tp1.bin
q4_dense_qtip_allk7_tp1.bin
q4_lt_algos_sm121.bin
q4_slot_sam_corpus_v4_clean.ssam3
spancast_v28.tc3
q4_lm_cert_pca32.bin
models/mix5_fp16.bin
models/mix12.bin
models/mix12_longcode_fp16.bin
models/mix13_fp16.bin
models/mix16.bin
```

Add `vocab_q4_32768_hot.bin` for `HOT32K=1` (optional). The earlier `poe.f32` and `wide.f32` files remain in the complete manifest for compatibility. The unified launcher uses the `models/` files above.

**Specialists** use the directories `aldrise_q4_dspark24_v20_{deep,webpy,think,go}_98k_q3/`. Each directory contains these five files. Python and web requests share the `webpy` specialist.

```text
config.json
model.safetensors
q4_dspark16_3bit_had32.bin
q4_dspark16_markov_int8.bin
vocab_q4_dspark_98304.bin
```

## Verify offline

For a full pack, verify all 40 files against the manifest from this checkout.

```bash
manifest="$PWD/SHA256SUMS.sidecars"
(cd "$QUANT_CAL" && sha256sum --strict -c "$manifest")
```

After `make -j4`, choose the matching offline check for a smaller installation. These commands start no service.

```bash
./scripts/start_aldrise_v8.sh --check
MOE_VARIANT=osaq295 ./scripts/start_aldrise_v8.sh --check
MOE_VARIANT=mip1 ./scripts/start_aldrise_v8.sh --check
HOT32K=0 ./scripts/start_aldrise_v8.sh --check
```

If a digest fails, replace the named file with the matching V8 artifact and repeat the check. Regenerating the manifest would discard the release integrity check.
