#!/usr/bin/env python3
"""
Exports the standalone 32.44 GB Apache-2.0 Hugging Face weight bundle (`Qwen4-35B-A3B-ALDRISE-SM121`):
  - Extracts ONLY the 5.76 GB BF16 dense/HC/shared/lm_head tensors + official Qwen4 tokenizer into `base_dense_bf16/`
    (skipping 41.16 GB of unused FP8 PLE, NVFP4 MoE, and vision shards!)
  - Copies `q4_ple_4bit_tp1.bin`, `q4_qtip_w13_optA_tp1.bin`, `q4_qtip_w2_353b_tp1.bin`, `vocab_q4_32768_hot.bin`,
    and the required `dspark16_v3_q3/` runtime files (excluding internal training/report JSONs) with clean metadata.
"""
import argparse, glob, json, os, shutil, struct

SKIP_PREFIXES = ("mtp.", "model.visual.")
SKIP_SUBSTRS  = (".per_layer_embeddings.", ".ple_embedding.ngram_embedding.shard_", ".experts.")

def export_pruned_dense_bf16(src_snap: str, dst_dir: str) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    idx_path = os.path.join(src_snap, "model.safetensors.index.json")
    idx = json.load(open(idx_path))
    wmap = idx["weight_map"]
    keep_by_shard: dict[str, list[str]] = {}
    for k, shard in wmap.items():
        if k.startswith(SKIP_PREFIXES) or any(s in k for s in SKIP_SUBSTRS):
            continue
        keep_by_shard.setdefault(shard, []).append(k)

    # Copy tokenizer & config JSON/py files
    for fn in os.listdir(src_snap):
        if (fn.endswith((".json", ".py", ".txt", ".tiktoken", ".model", ".jinja")) or fn == "LICENSE") and fn != "model.safetensors.index.json":
            shutil.copy2(os.path.join(src_snap, fn), os.path.join(dst_dir, fn))
        elif fn == "tokenizer-compat" and os.path.isdir(os.path.join(src_snap, fn)):
            shutil.copytree(os.path.join(src_snap, fn), os.path.join(dst_dir, fn), dirs_exist_ok=True)

    # Repack kept BF16 tensors into clean metadata-free safetensors shards
    new_wmap: dict[str, str] = {}
    total_bytes = 0
    out_shard = "model-00001-of-00001.safetensors"
    headers_out: dict[str, dict] = {}
    blobs: list[tuple[str, int, int]] = []
    cur_off = 0
    for shard, keys in sorted(keep_by_shard.items()):
        sp = os.path.join(src_snap, shard)
        with open(sp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            shdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 8 + hlen
        for k in sorted(keys):
            info = shdr[k]
            s0, s1 = info["data_offsets"]
            nbytes = s1 - s0
            headers_out[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [cur_off, cur_off + nbytes]}
            blobs.append((sp, data_base + s0, nbytes))
            new_wmap[k] = out_shard
            cur_off += nbytes
            total_bytes += nbytes

    hdr_bytes = json.dumps(headers_out, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(os.path.join(dst_dir, out_shard), "wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        for sp, off, nb in blobs:
            with open(sp, "rb") as in_f:
                in_f.seek(off)
                rem = nb
                while rem > 0:
                    chunk = in_f.read(min(16 * 1024 * 1024, rem))
                    if not chunk:
                        break
                    out_f.write(chunk)
                    rem -= len(chunk)
    json.dump({"metadata": {"total_size": total_bytes}, "weight_map": new_wmap},
              open(os.path.join(dst_dir, "model.safetensors.index.json"), "w"), indent=2)
    print(f"Exported metadata-free base_dense_bf16 ({total_bytes / 1e9:.2f} GB, {len(new_wmap)} tensors)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-model", required=True)
    ap.add_argument("--quant-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    export_pruned_dense_bf16(args.src_model, os.path.join(args.out_dir, "base_dense_bf16"))
    for fn in ("q4_ple_4bit_tp1.bin", "q4_qtip_w13_optA_tp1.bin", "q4_qtip_w2_353b_tp1.bin", "vocab_q4_32768_hot.bin"):
        shutil.copy2(os.path.join(args.quant_dir, fn), os.path.join(args.out_dir, fn))
    ds_src = os.path.join(args.quant_dir, "aldrise_q4_dspark16_v3_q3")
    ds_dst = os.path.join(args.out_dir, "dspark16_v3_q3")
    os.makedirs(ds_dst, exist_ok=True)
    for fn in ("config.json", "model.safetensors", "q4_dspark16_3bit_had32.bin", "q4_dspark16_markov_int8.bin", "vocab_q4_dspark_32768.bin"):
        shutil.copy2(os.path.join(ds_src, fn), os.path.join(ds_dst, fn))
    print("Standalone Hugging Face bundle ready at:", args.out_dir)

if __name__ == "__main__":
    main()
