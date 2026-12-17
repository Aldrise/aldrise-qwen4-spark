"""Offline validation for the model checkpoint and V8 sidecars."""
from pathlib import Path
import hashlib
import json
import sys

SIDECAR_SIZES = {
    "aldrise_q4_dspark24_v20_deep_98k_q3/config.json": 4998,
    "aldrise_q4_dspark24_v20_deep_98k_q3/model.safetensors": 3298980872,
    "aldrise_q4_dspark24_v20_deep_98k_q3/q4_dspark16_3bit_had32.bin": 192973472,
    "aldrise_q4_dspark24_v20_deep_98k_q3/q4_dspark16_markov_int8.bin": 25559064,
    "aldrise_q4_dspark24_v20_deep_98k_q3/vocab_q4_dspark_98304.bin": 393216,
    "aldrise_q4_dspark24_v20_go_98k_q3/config.json": 4996,
    "aldrise_q4_dspark24_v20_go_98k_q3/model.safetensors": 3298980872,
    "aldrise_q4_dspark24_v20_go_98k_q3/q4_dspark16_3bit_had32.bin": 192973472,
    "aldrise_q4_dspark24_v20_go_98k_q3/q4_dspark16_markov_int8.bin": 25559064,
    "aldrise_q4_dspark24_v20_go_98k_q3/vocab_q4_dspark_98304.bin": 393216,
    "aldrise_q4_dspark24_v20_think_98k_q3/config.json": 4997,
    "aldrise_q4_dspark24_v20_think_98k_q3/model.safetensors": 3298980872,
    "aldrise_q4_dspark24_v20_think_98k_q3/q4_dspark16_3bit_had32.bin": 192973472,
    "aldrise_q4_dspark24_v20_think_98k_q3/q4_dspark16_markov_int8.bin": 25559064,
    "aldrise_q4_dspark24_v20_think_98k_q3/vocab_q4_dspark_98304.bin": 393216,
    "aldrise_q4_dspark24_v20_webpy_98k_q3/config.json": 4997,
    "aldrise_q4_dspark24_v20_webpy_98k_q3/model.safetensors": 3298980872,
    "aldrise_q4_dspark24_v20_webpy_98k_q3/q4_dspark16_3bit_had32.bin": 192973472,
    "aldrise_q4_dspark24_v20_webpy_98k_q3/q4_dspark16_markov_int8.bin": 25559064,
    "aldrise_q4_dspark24_v20_webpy_98k_q3/vocab_q4_dspark_98304.bin": 393216,
    "models/mix12.bin": 432404,
    "models/mix12_longcode_fp16.bin": 432404,
    "models/mix13_fp16.bin": 433428,
    "models/mix16.bin": 432404,
    "models/mix5_fp16.bin": 433428,
    "poe.f32": 156,
    "q4_dense_qtip_allk7_tp1.bin": 560769088,
    "q4_lm_cert_pca32.bin": 17016960,
    "q4_lt_algos_sm121.bin": 9088,
    "q4_ple_4bit_tp1.bin": 10400233088,
    "q4_qtip_w13_mip1_266b_tp1.bin": 7162382336,
    "q4_qtip_w13_osaq295_tp1.bin": 7277242368,
    "q4_qtip_w13_w21_osaq10_tp1.bin": 7600293888,
    "q4_qtip_w2_mip1_268b_tp1.bin": 3612772352,
    "q4_qtip_w2_osaq295_tp1.bin": 4441253888,
    "q4_qtip_w2_w21_osaq10_tp1.bin": 4438067200,
    "q4_slot_sam_corpus_v4_clean.ssam3": 28896765,
    "spancast_v28.tc3": 3194880,
    "vocab_q4_32768_hot.bin": 131072,
    "wide.f32": 160,
}


def check_file(root, path, expected_size=None):
    resolved = path.resolve(strict=True)
    size = resolved.stat().st_size if resolved.is_file() else 0
    if not resolved.is_relative_to(root) or not size:
        raise ValueError(f"Missing, empty or outside the read-only mount: {path}")
    if expected_size is not None and size != expected_size:
        raise ValueError(f"Sidecar size mismatch for {path.name}: got {size} B, expected {expected_size} B")
    with resolved.open("rb") as file:
        file.read(1)


def selected_files(hot32k, w13, w2):
    files = ["q4_ple_4bit_tp1.bin", "q4_dense_qtip_allk7_tp1.bin",
             "q4_lt_algos_sm121.bin", "q4_slot_sam_corpus_v4_clean.ssam3", "spancast_v28.tc3",
             "models/mix5_fp16.bin", "models/mix13_fp16.bin", w13, w2]
    files.extend(["q4_lm_cert_pca32.bin", "models/mix12.bin", "models/mix12_longcode_fp16.bin",
                  "models/mix16.bin"])
    if hot32k == "1":
        files.append("vocab_q4_32768_hot.bin")
    elif hot32k != "0":
        raise ValueError("HOT32K must be 0 or 1")
    for domain in ("deep", "think", "webpy", "go"):
        files.extend(f"aldrise_q4_dspark24_v20_{domain}_98k_q3/{file}" for file in (
            "config.json", "model.safetensors", "vocab_q4_dspark_98304.bin",
            "q4_dspark16_3bit_had32.bin", "q4_dspark16_markov_int8.bin"))
    return files


def verify(hot32k, w13, w2, quant_cal, mount, model_dir, verify_hashes="0"):
    if verify_hashes not in ("0", "1"):
        raise ValueError("VERIFY_HASHES must be 0 or 1")
    cal, mount, model = [Path(p).resolve(strict=True) for p in (quant_cal, mount, model_dir)]
    for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json"):
        check_file(mount, model / name)
    if not ((model / "tokenizer.json").is_file() or (model / "tiktoken.model").is_file()):
        raise ValueError("Expected tokenizer.json or tiktoken.model in model directory")
    if (model / "tokenizer.json").is_file():
        check_file(mount, model / "tokenizer.json")
    if (model / "tiktoken.model").is_file():
        check_file(mount, model / "tiktoken.model")
    shards = set(json.loads((model / "model.safetensors.index.json").read_text())["weight_map"].values())
    valid_11 = {f"model-{n:05d}-of-00011.safetensors" for n in range(1, 12)}
    valid_4 = {f"model-{n:05d}-of-00004.safetensors" for n in range(1, 5)}
    if shards not in (valid_11, valid_4):
        raise ValueError("Expected all 11 RadixArk or 4 NVIDIA shards of the NVFP4 checkpoint")
    for shard in sorted(shards):
        check_file(mount, model / shard)
    manifest = Path(__file__).resolve().parents[1] / "SHA256SUMS.sidecars"
    hashes = {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}
    files = selected_files(hot32k, w13, w2)
    for name in files:
        if name not in hashes or name not in SIDECAR_SIZES:
            raise ValueError(f"Missing manifest entry for {name}")
        check_file(cal, cal / name, expected_size=SIDECAR_SIZES[name])
    if verify_hashes == "1":
        for name in files:
            digest = hashlib.sha256()
            with (cal / name).open("rb") as file:
                for block in iter(lambda: file.read(4 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != hashes[name]:
                raise ValueError(f"Sidecar SHA-256 mismatch: {name}")
        print(f"V8.2 verified {len(files)} sidecar SHA-256 hashes and {len(shards)} checkpoint shards.")
    else:
        print(f"V8.2 verified {len(files)} sidecar sizes and {len(shards)} checkpoint shards (pass --verify-hashes for full SHA-256).")


if __name__ == "__main__":
    try:
        verify(*sys.argv[1:])
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"V8.2 preflight failed: {error}")
