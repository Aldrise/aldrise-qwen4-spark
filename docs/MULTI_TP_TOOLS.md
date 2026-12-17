# Multi-Spark Tensor Parallelism (`TP = 2, 3, 4`) — `tp_slice_parity` & `aldrise_q4_cluster.py`

Companion guide for running and verifying ALDRISE Engine V8.2 across 2, 3, or 4 NVIDIA DGX Spark (`GB10 sm_121a`) systems interconnected over ConnectX-7 RoCE v2 (`200 Gb/s` `ibverbs`).

Every rank loads and slices its own tensor-parallel shards directly from the standard `TP = 1` NVFP4 checkpoint and V8 sidecar directory on load — **zero pre-sharded weight files** are required.

Two tools cover single-GPU sharding verification and multi-Spark cluster orchestration:

1. **`build/tp_slice_parity`** ([src/tp_slice_parity.cu](../src/tp_slice_parity.cu)) — single-GPU kernel-slice math verification across `TP = 1, 2, 3, 4` in `~175 ms` with zero checkpoint load.
2. **`scripts/aldrise_q4_cluster.py`** ([scripts/aldrise_q4_cluster.py](../scripts/aldrise_q4_cluster.py)) — 2–4 Spark RoCE v2 cluster launcher, SHA-256 binary preflight gate, `--serve` mode, and standardized benchmark harness.

---

## 1. Single-GPU Kernel-Slice Parity (`tp_slice_parity`)

Runs `TP = 1` reference kernels and `TP = 2, 3, 4` rank slices sequentially on a single GPU using deterministic synthetic quantized weights (`xorshift32` seeds + deterministic 256-entry HYB-2048 LUT) and checks numerical parity (`max_abs` thresholds) before touching a multi-node cluster.

```bash
make build/tp_slice_parity
./build/tp_slice_parity --json
```

### Suites Verified

| Suite | What It Verifies | Threshold |
| --- | --- | ---: |
| `plan` | `Q4RankDims` contiguous offsets and exact totals (`hk=16`, `hv=32`, `hq=16`, `moe=512`, `vocab=248320`) across `TP = 1..4` | exact |
| `dense` | `had64_prerot_k4096_k` + `launch_dense_qtip_bf16` K-slicing (`{1536,1024,1536}` and `{1536,1536,1024}` at `TP = 3`) | `<= 0.15` |
| `attn` | FP8 and BF16 KV GQA head slicing (`hq_off`, `hkv_off`), split-K decode and prefill | `<= 1e-3` |
| `shared` | Shared-expert QTIP Stage-1 split-K=4 + Had64 reduce + Stage-2 combine across `NB = 32, 16, 12, 8` | `<= 0.15` |
| `moe` | Routed MoE `moe_qtip_stage1_tc_k` + `moe_qtip_stage2_tc_k` across `NB = 32, 16, 12, 8` | `<= 0.15` |
| `gdn` | GDN tap-major `[4, qkv_dim]` Conv1D, TreeWY and exact recurrence, Gated RMSNorm | `<= 1e-2` |

### `Q4RankDims` Sharding Plan ([src/q4_plan.h](../src/q4_plan.h))

| TP | Rank | `hk` (off) | `hv` (off) | `hq` (off) | `hkv` (off) | `attn_o_in` | `moe / nb` (off) | `vocab` (off) |
| ---: | ---: | --- | --- | --- | --- | ---: | --- | --- |
| 1 | 0 | `16` (0) | `32` (0) | `16` (0) | `2` (0) | 4096 | `512 / 32` (0) | `248320` (0) |
| 2 | 0 | `8` (0) | `16` (0) | `8` (0) | `1` (0) | 2048 | `256 / 16` (0) | `124160` (0) |
| 2 | 1 | `8` (8) | `16` (16) | `8` (8) | `1` (1) | 2048 | `256 / 16` (256) | `124160` (124160) |
| 3 | 0 | `6` (0) | `12` (0) | `6` (0) | `1` (0) | 1536 | `192 / 12` (0) | `82944` (0) |
| 3 | 1 | `6` (6) | `12` (12) | `4` (6) | `2` (0) | 1024 | `192 / 12` (192) | `82944` (82944) |
| 3 | 2 | `4` (12) | `8` (24) | `6` (10) | `1` (1) | 1536 | `128 / 8` (384) | `82432` (165888) |
| 4 | 0 | `4` (0) | `8` (0) | `4` (0) | `1` (0) | 1024 | `128 / 8` (0) | `62208` (0) |
| 4 | 1 | `4` (4) | `8` (8) | `4` (4) | `1` (0) | 1024 | `128 / 8` (128) | `62208` (62208) |
| 4 | 2 | `4` (8) | `8` (16) | `4` (8) | `1` (1) | 1024 | `128 / 8` (256) | `62208` (124416) |
| 4 | 3 | `4` (12) | `8` (24) | `4` (12) | `1` (1) | 1024 | `128 / 8` (384) | `61696` (186624) |

`TP = 3` uses asymmetric `6 / 4 / 6` query heads, `1 / 2 / 1` KV heads (`offsets {0, 0, 1}`), and `192 / 192 / 128` MoE intermediate channels. In `src/spark_rdma_tp3.cu`, the 3-node transport automatically probes all three RoCE pairs at startup and selects either `TOPO_MESH_3` (when all 3 Sparks form a closed triangle) or `TOPO_HUB_3` (automatic 2-hop relay over any 3-of-4 open chain).

---

## 2. Multi-Spark Cluster Launcher (`scripts/aldrise_q4_cluster.py`)

Requires `libibverbs-dev` during `make -j4` (so `build/libspark_rdma_tp3.so` is built alongside `build/q4_engine`, `build/libdual_sam_v2.so`, and `build/q4_http`) and passwordless SSH (`BatchMode=yes`) to remote Sparks.

### Serve a `TP = 2`, `TP = 3`, or `TP = 4` Cluster

```bash
# Build engine, native C++17 HTTP frontend, SAM plugin, and RoCE v2 transport
make -j4

# Serve TP=2 across local Spark (Rank 0) + spark-b (Rank 1) on port 8032
python3 scripts/aldrise_q4_cluster.py tp2 --nodes 127.0.0.1,spark-b --serve

# Serve TP=3 across any 3 Sparks (ring or 3-of-4 chain) on port 8033
python3 scripts/aldrise_q4_cluster.py tp3 --nodes 127.0.0.1,spark-b,spark-c --serve

# Serve TP=4 across a 4-Spark dual-rail 200GbE ring on port 8034
python3 scripts/aldrise_q4_cluster.py tp4 --nodes 127.0.0.1,spark-b,spark-c,spark-d --serve

# Tear down cluster ranks cleanly via recorded per-rank PIDs
python3 scripts/aldrise_q4_cluster.py stop --nodes 127.0.0.1,spark-b,spark-c,spark-d
```

### Heterogeneous Paths (`--cluster-config`)

If participating Sparks store the model checkpoint or V8 sidecars in different paths, pass a JSON file via `--cluster-config` (or `ALDRISE_CLUSTER_CONFIG`):

```json
{
  "spark-a": { "host": "127.0.0.1" },
  "spark-b": { "host": "spark-b", "model_dir": "/data/qwen4-nvfp4", "quant_cal": "/data/v8-sidecars" }
}
```

### Run the Standardized Multi-Spark Benchmark Suite

Omit `--serve` to sync and verify SHA-256 binary parity, boot the cluster, measure free UMA per node, median SSE TTFT, cold prefill, and four single-stream decode workloads, save `results_qwen4_tp{2,3,4}.json`, and automatically tear down all ranks:

```bash
python3 scripts/aldrise_q4_cluster.py tp4 --nodes 127.0.0.1,spark-b,spark-c,spark-d --out-dir ./cluster_results
```
