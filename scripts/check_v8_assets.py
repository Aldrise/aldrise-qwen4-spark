"""Offline validation for the files visible inside the two serving containers."""
from pathlib import Path
import hashlib
import json
import sys


def check_file(root, path):
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file() or not resolved.stat().st_size:
        raise ValueError(f"Missing, empty or outside the read-only mount: {path}")
    with resolved.open("rb") as file:
        file.read(1)


def selected_files(mode, w13, w2):
    files = ["q4_ple_4bit_tp1.bin", "q4_dense_qtip_allk7_tp1.bin", "vocab_q4_32768_hot.bin",
             "q4_lt_algos_sm121.bin", "q4_slot_sam_corpus_v4_clean.ssam3", "spancast_v28.tc3",
             "models/mix5_fp16.bin", "models/mix13_fp16.bin", w13, w2]
    if mode in ("standard", "default", "speed"):
        files.extend(["q4_lm_cert_pca32.bin", "models/mix12.bin", "models/mix12_longcode_fp16.bin",
                      "models/mix16.bin"])
    elif mode in ("precision", "leaderboard"):
        files.extend(["poe.f32", "wide.f32"])
    else:
        raise ValueError(f"Unknown mode {mode}")
    for domain in ("deep", "think", "webpy", "go"):
        files.extend(f"aldrise_q4_dspark24_v20_{domain}_98k_q3/{file}" for file in (
            "config.json", "model.safetensors", "vocab_q4_dspark_98304.bin",
            "q4_dspark16_3bit_had32.bin", "q4_dspark16_markov_int8.bin"))
    return files


def verify(profile, w13, w2, quant_cal, mount, model_dir):
    cal, mount, model = [Path(p).resolve(strict=True) for p in (quant_cal, mount, model_dir)]
    for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json",
                 "tiktoken.model", "tokenization_qwen4.py", "processor_config.json",
                 "preprocessor_config.json", "processing_qwen4.py", "encoding_qwen4.py"):
        check_file(mount, model / name)
    shards = set(json.loads((model / "model.safetensors.index.json").read_text())["weight_map"].values())
    if shards != {f"model-{n:05d}-of-00011.safetensors" for n in range(1, 12)}:
        raise ValueError("Expected all 11 shards of the pinned NVFP4 checkpoint")
    for shard in shards:
        check_file(mount, model / shard)
    manifest = Path(__file__).resolve().parents[1] / "SHA256SUMS.sidecars"
    hashes = {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}
    files = selected_files(profile, w13, w2)
    for name in files:
        check_file(cal, cal / name)
        if name not in hashes:
            raise ValueError(f"Missing manifest entry for {name}")
    for name in files:
        digest = hashlib.sha256()
        with (cal / name).open("rb") as file:
            for block in iter(lambda: file.read(4 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != hashes[name]:
            raise ValueError(f"Sidecar SHA-256 mismatch: {name}")
    print(f"{profile} verified {len(files)} sidecar hashes and {len(shards)} checkpoint paths.")


if __name__ == "__main__":
    try:
        verify(*sys.argv[1:])
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"V8 preflight failed: {error}")
