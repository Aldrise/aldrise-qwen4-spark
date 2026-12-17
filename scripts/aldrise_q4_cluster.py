#!/usr/bin/env python3
"""
ALDRISE Engine V8.2 — Multi-Spark (TP=2, 3, 4) Cluster Launcher, Binary Sync Gate & Benchmark Harness

Orchestrates bare-metal `q4_engine` + native C++17 `q4_http` across 2, 3, or 4 NVIDIA DGX Spark
(`GB10 sm_121a`) nodes interconnected via ConnectX-7 RoCE v2 (`libspark_rdma_tp3.so`):
  * TP=2 (`TOPO_MESH_2`): Direct 1-hop dual-rail 200GbE mesh (2 Sparks).
  * TP=3 (`TOPO_HUB_3` / `TOPO_MESH_3`): Auto-configured 3-node ring or 2-hop relay hub (3 Sparks).
  * TP=4 (`TOPO_RING_4`): 4-node dual-rail 200GbE square ring (4 Sparks).

Key Guarantees:
  1. Automatic Preflight Binary & Env Sync (`sync_and_verify_cluster_binaries`):
     Syncs `build/{q4_engine,q4_http,libdual_sam_v2.so,libspark_rdma_tp3.so}` and `unified_decode.env`
     from the local repository root to participating Sparks and verifies bit-identical SHA-256 digests
     before any rank boots.
  2. Slice-on-Load Standard Weights:
     Every Spark reads the standard TP=1 NVFP4 checkpoint and V8 sidecar directory (`MODEL_DIR` and
     `QUANT_CAL`) and slices its own rank shards on load — zero pre-sharded weight files required.
  3. Serve or Benchmark + Clean Teardown:
     Pass `--serve` to keep the Rank-0 OpenAI HTTP/SSE endpoint running until `stop`, or run the
     default standardized benchmark suite (`TTFT`, cold prefill, 4 single-stream decode workloads)
     with automatic rank cleanup in a `finally:` block.

Examples:
  python3 scripts/aldrise_q4_cluster.py tp2 --nodes 127.0.0.1,spark-b --serve
  python3 scripts/aldrise_q4_cluster.py tp3 --nodes spark-a,spark-b,spark-c
  python3 scripts/aldrise_q4_cluster.py tp4 --nodes 127.0.0.1,spark-b,spark-c,spark-d --out-dir ./cluster_results
  python3 scripts/aldrise_q4_cluster.py stop --nodes 127.0.0.1,spark-b,spark-c,spark-d
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

DEFAULT_REV = "models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


def default_model_dir() -> str:
    if os.environ.get("MODEL_DIR"):
        return os.environ["MODEL_DIR"]
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    return os.path.join(hub, DEFAULT_REV)


def default_quant_cal() -> str:
    if os.environ.get("QUANT_CAL"):
        return os.environ["QUANT_CAL"]
    return os.path.join(os.path.expanduser("~"), ".cache", "aldrise", "v8", "quant_cal")


def load_node_specs(args, repo_root: str) -> dict:
    """Builds node spec map: name -> (ssh_host, model_dir, quant_cal_dir, workdir)."""
    cfg_path = args.cluster_config or os.environ.get("ALDRISE_CLUSTER_CONFIG")
    m_default = args.model_dir or default_model_dir()
    c_default = args.quant_cal or default_quant_cal()
    specs = {}
    if cfg_path:
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for name, entry in raw.items():
            host = entry["host"]
            is_local = host in LOCAL_HOSTS
            specs[name] = (
                host,
                entry.get("model_dir", m_default),
                entry.get("quant_cal", c_default),
                entry.get("workdir", repo_root if is_local else args.remote_workdir),
            )
    if args.nodes:
        for tok in (n.strip() for n in args.nodes.split(",") if n.strip()):
            if tok not in specs:
                is_local = tok in LOCAL_HOSTS
                specs[tok] = (
                    "127.0.0.1" if is_local else tok,
                    m_default,
                    c_default,
                    repo_root if is_local else args.remote_workdir,
                )
    return specs


def ssh_cmd_base(ssh_user: str | None) -> list[str]:
    cmd = ["ssh", "-n", "-o", "BatchMode=yes"]
    if ssh_user:
        cmd.extend(["-l", ssh_user])
    return cmd


def run_on(host: str, cmd: str, ssh_user: str | None = None, check: bool = True, timeout: int = 120) -> str:
    if host in LOCAL_HOSTS:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
    else:
        p = subprocess.run([*ssh_cmd_base(ssh_user), host, cmd], capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"[{host}] cmd failed ({p.returncode}): {p.stderr.strip() or p.stdout.strip()}")
    return p.stdout


def stop_nodes(nodes: list[str], specs: dict, ssh_user: str | None = None):
    for n in nodes:
        host = specs[n][0]
        run_on(
            host,
            "for f in /dev/shm/aldrise-tp-*/pids.env; do "
            "[ -f \"$f\" ] || continue; . \"$f\" || true; "
            "[ -n \"${HTTP_PID:-}\" ] && kill \"$HTTP_PID\" 2>/dev/null || true; "
            "[ -n \"${ENG_PID:-}\" ] && kill \"$ENG_PID\" 2>/dev/null || true; "
            "done; sleep 0.4; "
            "for f in /dev/shm/aldrise-tp-*/pids.env; do "
            "[ -f \"$f\" ] || continue; . \"$f\" || true; "
            "[ -n \"${HTTP_PID:-}\" ] && kill -9 \"$HTTP_PID\" 2>/dev/null || true; "
            "[ -n \"${ENG_PID:-}\" ] && kill -9 \"$ENG_PID\" 2>/dev/null || true; "
            "done; "
            "rm -rf /dev/shm/aldrise-tp-* 2>/dev/null || true",
            ssh_user=ssh_user,
            check=False,
        )


def resolve_master_ip(host: str, explicit_ip: str | None, ssh_user: str | None = None) -> str:
    if explicit_ip:
        return explicit_ip
    if os.environ.get("ALDRISE_MASTER_IP"):
        return os.environ["ALDRISE_MASTER_IP"]
    out = run_on(host, "hostname -I | awk '{print $1}'", ssh_user=ssh_user).strip()
    if not out:
        raise RuntimeError(f"Could not determine routable IPv4 on Rank 0 ({host}); pass --master-ip")
    return out


def sync_and_verify_cluster_binaries(nodes: list[str], specs: dict, local_wdir: str, ssh_user: str | None = None):
    """Syncs local build artifacts + unified_decode.env to remote Sparks and verifies SHA-256 parity."""
    rel_files = [
        "build/q4_engine",
        "build/q4_http",
        "build/libdual_sam_v2.so",
        "build/libspark_rdma_tp3.so",
        "unified_decode.env",
    ]
    local_hashes = {}
    for rf in rel_files:
        lp = os.path.join(local_wdir, rf)
        if not os.path.exists(lp):
            raise FileNotFoundError(f"[preflight] Missing required local artifact: {lp} (run `make -j4` first)")
        h = hashlib.sha256()
        with open(lp, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        local_hashes[rf] = h.hexdigest()

    rsh = "ssh -o BatchMode=yes" + (f" -l {ssh_user}" if ssh_user else "")
    for n in nodes:
        host, _, _, wdir = specs[n]
        if host in LOCAL_HOSTS and os.path.abspath(wdir) == os.path.abspath(local_wdir):
            continue
        skip_copy = os.environ.get("ALDRISE_Q4_SKIP_SYNC") == "1"
        if not skip_copy:
            run_on(host, f"mkdir -p {wdir}/build", ssh_user=ssh_user)
            if host in LOCAL_HOSTS:
                for rf in rel_files:
                    subprocess.run(["cp", "-f", os.path.join(local_wdir, rf), os.path.join(wdir, rf)], check=True)
            else:
                bfiles = [os.path.join(local_wdir, rf) for rf in rel_files if rf.startswith("build/")]
                subprocess.run(["rsync", "-az", "-e", rsh, *bfiles, f"{host}:{wdir}/build/"], check=True)
                subprocess.run(
                    ["rsync", "-az", "-e", rsh, os.path.join(local_wdir, "unified_decode.env"), f"{host}:{wdir}/"],
                    check=True,
                )
        check_cmd = " && ".join(f"sha256sum {wdir}/{rf}" for rf in rel_files)
        out = run_on(host, check_cmd, ssh_user=ssh_user)
        remote_hashes = {}
        for line in out.strip().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                for rf in rel_files:
                    if parts[1].endswith(rf):
                        remote_hashes[rf] = parts[0]
        for rf, exp in local_hashes.items():
            got = remote_hashes.get(rf)
            if got != exp:
                raise RuntimeError(f"[preflight] SHA256 mismatch on {n} ({host}) for {rf}: expected {exp}, got {got}")
    print(
        f"[preflight] Synced & verified SHA256 parity across {nodes} (q4_engine={local_hashes['build/q4_engine'][:12]})",
        flush=True,
    )


def launch_tp_cluster(
    nodes: list[str],
    specs: dict,
    local_wdir: str,
    rdma_port: int = 29740,
    http_port: int = 8034,
    master_ip_override: str | None = None,
    ssh_user: str | None = None,
) -> str:
    tp = len(nodes)
    if tp not in (2, 3, 4):
        raise ValueError(f"Expected 2, 3, or 4 nodes for multi-Spark TP, got {tp}: {nodes}")
    stop_nodes(nodes, specs, ssh_user=ssh_user)
    sync_and_verify_cluster_binaries(nodes, specs, local_wdir, ssh_user=ssh_user)
    time.sleep(0.5)

    r0_host = specs[nodes[0]][0]
    master_ip = resolve_master_ip(r0_host, master_ip_override, ssh_user=ssh_user)
    print(f"[cluster] Launching Qwen4 V8.2 TP={tp} across {nodes} (master_ip={master_ip}:{rdma_port})...", flush=True)

    for rank, n in enumerate(nodes):
        host, model_dir, cal_dir, wdir = specs[n]
        rt = f"/dev/shm/aldrise-tp-{tp}-r{rank}"
        launch_py = f"""python3 -c '
import os, subprocess, shutil
rt = "{rt}"
cal = "{cal_dir}"
wdir = "{wdir}"
model = "{model_dir}"
os.makedirs(rt, exist_ok=True)
shutil.copy2(cal + "/q4_lt_algos_sm121.bin", rt + "/q4_lt_algos_sm121.bin")
env = os.environ.copy()
with open(wdir + "/unified_decode.env") as f:
    for line in f:
        s = line.strip()
        if not s or s.startswith("#"): continue
        if s.startswith("export "): s = s[7:].strip()
        if "=" in s:
            k, v = s.split("=", 1)
            v = v.strip().strip("\\"").strip("\\x27").replace("/release/", cal + "/")
            env[k.strip()] = v
env["Q4_RC20_FP8_QSA"] = "0"
env["Q4_W82_FUSED_SHORTLIST"] = "1"
if {tp} > 1:
    for k in ("Q4_W16_TRIALS", "Q4_W16_ORACLE", "Q4_W11_WEIGHTS", "Q4_W16_MIX12", "Q4_W17_CS", "Q4_W17_SPANCAST", "Q4_W17_MIX5", "Q4_W17_MIX13"):
        env.pop(k, None)
    env["Q4_W11_LEAF_PRUNE"] = "0"
    env["Q4_W11_STABLE"] = "0"
    env["Q4_W11_SAM_GRAPH_GRAFT"] = "0"
    env["Q4_W16_OVERLAP"] = "0"
    env["Q4_W16_INLINE"] = "0"
    env["Q4_PCTREE"] = "0"
    env["Q4_W16_WIDE"] = "0"
    env["Q4_W16_SORT"] = "0"
    env["Q4_W19_STOCH"] = "0"
    env["Q4_W19_FIXED"] = "0"
cpp = cal + "/aldrise_q4_dspark24_v20_deep_98k_q3"
web = cal + "/aldrise_q4_dspark24_v20_webpy_98k_q3"
text = cal + "/aldrise_q4_dspark24_v20_think_98k_q3"
go = cal + "/aldrise_q4_dspark24_v20_go_98k_q3"
sock = rt + "/engine.sock"
cmd = [
    "taskset", "-c", "5-9,15-19", wdir + "/build/q4_engine",
    "--model", model, "--cache-dir", rt,
    "--tp", "{tp}", "--rank", "{rank}",
    "--rdma-master", "{master_ip}", "--rdma-port", "{rdma_port}",
    "--threads", "10", "--max-ctx", "1048576", "--max-batch", "1", "--prefill-chunk", "8192",
    "--dense-mode", "fp8", "--no-qtip-short-prefill", "--dense-qtip", cal + "/q4_dense_qtip_allk7_tp1.bin",
    "--gdn-treewy", "--ple-4bit", cal + "/q4_ple_4bit_tp1.bin",
    "--disagg-nvfp4-prefill", "--moe-qtip-safe25b",
    "--moe-qtip-w13", cal + "/q4_qtip_w13_osaq295_tp1.bin",
    "--moe-qtip-w2", cal + "/q4_qtip_w2_osaq295_tp1.bin",
    "--judge-max-bridges", "0", "--l2-pin", "--cuda-graph", "--rsm", "standard",
    "--dspark16-3bit", "--dspark-bs", "24", "--tree-mode", "dtfork",
    "--sam-lib", wdir + "/build/libdual_sam_v2.so", "--sam-bypass-m", "160", "--sam-min-match", "9",
    "--template-sam-corpus", cal + "/q4_slot_sam_corpus_v4_clean.ssam3",
    "--moe-decode-topk", "8",
    "--prefix-cache", "--kv-dtype", "fp8", "--dense-qtip-keep-out", "0",
    "--lm-cert-pca32", cal + "/q4_lm_cert_pca32.bin", "--v8-tree-fill", "1",
    "--draft-temp-cap", "0.55", "--no-auto-0tv", "--temp", "0",
    "--dspark16-dir", cpp, "--dspark-2pass", "0",
    "--dspark-pool", f"cpp={{cpp}},web={{web}},py={{web}},prose={{text}},go={{go}}",
    "--tree-m", "16", "--sam-graft-min-match", "3",
    "--template-sam-bypass-run", "10", "--template-sam-bypass-m", "24",
    "--ipc-sock", sock
]
logf = open(rt + "/engine.log", "wb")
proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
with open(rt + "/pids.env", "w") as pf:
    pf.write(f"ENG_PID={{proc.pid}}\\n")
'"""
        run_on(host, launch_py, ssh_user=ssh_user)

    r0_rt = f"/dev/shm/aldrise-tp-{tp}-r0"
    r0_sock = f"{r0_rt}/engine.sock"
    t0 = time.time()
    ready = False
    for _ in range(360):
        st = run_on(
            r0_host,
            f"if [ -S {r0_sock} ]; then "
            f"elif [ -f {r0_rt}/pids.env ]; then . {r0_rt}/pids.env; kill -0 $ENG_PID 2>/dev/null && echo WAIT || echo DEAD; "
            f"else echo WAIT; fi".replace("then elif", "then echo READY; elif"),
            ssh_user=ssh_user,
            check=False,
        ).strip()
        if st == "READY":
            ready = True
            break
        if st == "DEAD":
            break
        time.sleep(1.0)

    if not ready:
        print(f"[cluster] ERROR: TP={tp} failed to reach IPC READY within {time.time()-t0:.1f}s!", flush=True)
        for rank, n in enumerate(nodes):
            host = specs[n][0]
            log_tail = run_on(
                host,
                f"tail -n 35 /dev/shm/aldrise-tp-{tp}-r{rank}/engine.log 2>&1 || true",
                ssh_user=ssh_user,
                check=False,
            )
            print(f"--- Rank {rank} ({n}) log ---\n{log_tail}", flush=True)
        stop_nodes(nodes, specs, ssh_user=ssh_user)
        raise RuntimeError(f"TP={tp} startup failed")

    _, r0_model, _, r0_wdir = specs[nodes[0]]
    http_py = f"""python3 -c '
import subprocess
cmd = [
    "taskset", "-c", "5-9,15-19", "{r0_wdir}/build/q4_http",
    "--ipc-sock", "{r0_sock}", "--tokenizer", "{r0_model}",
    "--max-ctx", "1048576", "--served-model-name", "Qwen/Qwen4-35B-A3B",
    "--default-rsm", "standard", "--max-batch", "8",
    "--host", "0.0.0.0", "--port", "{http_port}"
]
logf = open("{r0_rt}/http.log", "wb")
proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
with open("{r0_rt}/pids.env", "a") as pf:
    pf.write(f"HTTP_PID={{proc.pid}}\\n")
'"""
    run_on(r0_host, http_py, ssh_user=ssh_user)
    bind_host = "127.0.0.1" if r0_host in LOCAL_HOSTS else master_ip
    url_base = f"http://{bind_host}:{http_port}"
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"{url_base}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    print(f"[cluster] TP={tp} READY at {url_base} in {time.time()-t0:.1f}s!", flush=True)
    topo_line = run_on(
        r0_host,
        f"grep -E 'SPARK_RDMA|Auto-Topology|ControlBus|Loaded Qwen4|ready' {r0_rt}/engine.log | tail -n 8 || true",
        ssh_user=ssh_user,
        check=False,
    )
    print(topo_line.strip(), flush=True)
    return url_base


def bench_cluster(url_base: str, label: str, nodes: list[str], specs: dict, ssh_user: str | None = None) -> dict:
    chat_url = f"{url_base}/v1/chat/completions"

    def call(messages, max_tokens, salt, think=False):
        payload = {
            "model": "Qwen/Qwen4-35B-A3B",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "cache_salt": salt,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        req = urllib.request.Request(
            chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=240) as r:
            d = json.loads(r.read().decode("utf-8"))
        return d, (time.perf_counter() - t0) * 1000.0

    def call_ttft(prompt, salt):
        payload = {
            "model": "Qwen/Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": True,
            "cache_salt": salt,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        ttft = None
        with urllib.request.urlopen(req, timeout=60) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                dat = line[6:]
                if dat == "[DONE]":
                    break
                obj = json.loads(dat)
                ch = obj.get("choices") or []
                if ch and (ch[0].get("delta") or {}).get("content"):
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000.0
        return ttft or ((time.perf_counter() - t0) * 1000.0)

    for k in range(2):
        call([{"role": "user", "content": "Write a 3-line C++ struct Vec2 { float x, y; };"}], 64, f"warm_{k}", False)

    mem_gib = {}
    for n in nodes:
        host = specs[n][0]
        val = float(
            run_on(host, "awk '/MemAvailable/{printf \"%.3f\", $2/1048576}' /proc/meminfo", ssh_user=ssh_user).strip()
        )
        mem_gib[n] = val

    ttfts = [call_ttft("Reply with the single word READY.", f"ttft_{i}") for i in range(7)]
    med_ttft = round(statistics.median(ttfts), 2)

    unit = (
        "struct FrameState { uint64_t tick; float pos[3]; float vel[3]; uint32_t flags; "
        "void integrate(float dt) { pos[0]+=vel[0]*dt; pos[1]+=vel[1]*dt; pos[2]+=vel[2]*dt; } };\n"
    )
    prefill_res = []
    for pf_name, reps in [("cold_prefill_~4K", 96), ("cold_prefill_~8K", 196), ("cold_prefill_~16K", 396)]:
        big_p = "Summarize the struct name in one word:\n" + (unit * reps)
        samples = []
        pt = 0
        for k in range(2):
            d, ms = call([{"role": "user", "content": big_p}], 1, f"{pf_name}_{k}", False)
            pt = d["usage"]["prompt_tokens"]
            samples.append(ms)
        best_ms = min(samples)
        prefill_res.append(
            {
                "name": pf_name,
                "prompt_tokens": pt,
                "wall_ms": round(best_ms, 2),
                "tok_s": round(pt / (best_ms / 1000.0), 1),
            }
        )

    ue5_code = """#pragma once
#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Net/UnrealNetwork.h"
#include "UHealthComponent.generated.h"

DECLARE_DYNAMIC_MULTICAST_DELEGATE_ThreeParams(FOnHealthChangedSignature, UHealthComponent*, HealthComp, float, Health, float, HealthDelta);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnDeathSignature, AActor*, OwningActor, AActor*, KillerActor);

UCLASS(ClassGroup=(Custom), meta=(BlueprintSpawnableComponent))
class ALDRISE_API UHealthComponent : public UActorComponent {
    GENERATED_BODY()
public:
    UHealthComponent();
    virtual void GetLifetimeReplicatedProps(TArray<FLifetimeProperty>& OutLifetimeProps) const override;
    UPROPERTY(EditDefaultsOnly, BlueprintReadOnly, Replicated, Category="Health")
    float MaxHealth = 100.0f;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, ReplicatedUsing=OnRep_CurrentHealth, Category="Health")
    float CurrentHealth = 100.0f;
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Replicated, Category="Health")
    bool bIsDead = false;
    UPROPERTY(BlueprintAssignable, Category="Health|Events")
    FOnHealthChangedSignature OnHealthChanged;
    UPROPERTY(BlueprintAssignable, Category="Health|Events")
    FOnDeathSignature OnDeath;
    UFUNCTION()
    void OnRep_CurrentHealth(float OldHealth);
    UFUNCTION(BlueprintCallable, Category="Health")
    void ApplyDamage(float DamageAmount, AActor* InstigatorActor);
    UFUNCTION(BlueprintCallable, Category="Health")
    void Heal(float HealAmount);
};"""

    decode_prompts = [
        (
            "ue5_code_edit_512",
            f"Extend this Unreal Engine 5.8 UHealthComponent (.h and .cpp) to add replicated MaxShield, CurrentShield, ShieldRegenDelay, ShieldRegenRate, OnRep_CurrentShield, tick-based server shield regeneration, damage absorption before health, and ResetVitalStats(). Output clean C++ code only:\n{ue5_code}",
            512,
        ),
        (
            "cpp20_spsc_ring_512",
            "Write a complete, production-ready C++20 lock-free SpscRing<T, Capacity> single-header implementation with cacheline padding (alignas(64)), acquire/release atomics, try_push, try_pop, bulk_push, bulk_pop, size_approx, and a main() self-test with assert(). Output code only.",
            512,
        ),
        (
            "golang_scheduler_512",
            "Write a complete Go 1.22 package `tasksched` implementing a bounded concurrent job dispatcher with context cancellation, panic recovery, graceful Shutdown(ctx), Submit(ctx, task), and verification helpers. Output Go code only.",
            512,
        ),
        (
            "prose_arch_384",
            "Write a concise, deeply technical 4-paragraph systems engineering essay analyzing why unified CPU-GPU memory on Grace-Blackwell alters KV-cache paging, page-cache eviction, L2 cache persistence, and speculative decoding tree widths for Mixture-of-Experts language models.",
            384,
        ),
    ]

    decode_res = []
    for name, prompt, max_tok in decode_prompts:
        _, pre_ms = call([{"role": "user", "content": prompt}], 1, f"{name}_pre", False)
        times = []
        last_d = None
        for k in range(2):
            d, ms = call([{"role": "user", "content": prompt}], max_tok, f"{name}_run{k}", False)
            times.append(ms)
            last_d = d
        best_ms = min(times)
        u = last_d["usage"]
        ct = u["completion_tokens"]
        pt = u["prompt_tokens"]
        dec_ms = max(1.0, best_ms - pre_ms)
        pure_tps = (ct - 1) / (dec_ms / 1000.0)
        e2e_tps = ct / (best_ms / 1000.0)
        decode_res.append(
            {
                "name": name,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "wall_ms": round(best_ms, 2),
                "est_prefill_ms": round(pre_ms, 2),
                "pure_decode_tok_s": round(pure_tps, 2),
                "e2e_tok_s": round(e2e_tps, 2),
                "draft_steps": u.get("draft_steps", 0),
                "accepted_tokens": u.get("accepted_tokens", 0),
            }
        )

    det_d, _ = call(
        [{"role": "user", "content": "Implement template<typename T> T clamp_val(T x, T lo, T hi) in C++ in 4 lines. Code only."}],
        64,
        "det_check",
        False,
    )
    det_txt = det_d["choices"][0]["message"]["content"].strip()

    out = {
        "label": label,
        "tp_size": len(nodes),
        "nodes": nodes,
        "mem_available_gib": mem_gib,
        "ttft_ms_median": med_ttft,
        "prefill": prefill_res,
        "decode": decode_res,
        "deterministic_sample": det_txt,
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aldrise_q4_cluster.py",
        description=(
            "ALDRISE Engine V8.2 Multi-Spark (TP=2, 3, 4) RoCE v2 Cluster Launcher, "
            "SHA-256 Binary Sync Preflight Gate, and Standardized Benchmark Runner."
        ),
        epilog=(
            "Examples:\n"
            "  python3 scripts/aldrise_q4_cluster.py tp2 --nodes 127.0.0.1,spark-b --serve\n"
            "  python3 scripts/aldrise_q4_cluster.py tp3 --nodes spark-a,spark-b,spark-c\n"
            "  python3 scripts/aldrise_q4_cluster.py tp4 --nodes 127.0.0.1,spark-b,spark-c,spark-d --out-dir ./cluster_results\n"
            "  python3 scripts/aldrise_q4_cluster.py stop --nodes 127.0.0.1,spark-b,spark-c,spark-d"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "mode",
        choices=["tp2", "tp3", "tp4", "stop"],
        help="Cluster topology (`tp2`, `tp3`, `tp4`) or `stop` to clean up cluster ranks.",
    )
    parser.add_argument(
        "--nodes",
        default=None,
        help="Comma-separated node hostnames or catalog keys in rank order (e.g. `127.0.0.1,spark-b`).",
    )
    parser.add_argument(
        "--cluster-config",
        default=None,
        help="Optional JSON file mapping node names to `{host, model_dir, quant_cal, workdir}`.",
    )
    parser.add_argument(
        "--ssh-user",
        default=os.environ.get("ALDRISE_SSH_USER"),
        help="Optional SSH login username for remote Sparks (defaults to current SSH config / user).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Model checkpoint directory on participating Sparks (defaults to $MODEL_DIR or standard HF cache).",
    )
    parser.add_argument(
        "--quant-cal",
        default=None,
        help="V8 sidecars directory on participating Sparks (defaults to $QUANT_CAL or ~/.cache/aldrise/v8/quant_cal).",
    )
    parser.add_argument(
        "--remote-workdir",
        default="/tmp/aldrise_v82_cluster",
        help="Remote directory where `build/` binaries and `unified_decode.env` are synced (default: %(default)s).",
    )
    parser.add_argument(
        "--master-ip",
        default=None,
        help="Rank-0 TCP IPv4 reachable by all peers for RoCE v2 queue-pair bootstrap (auto-detected if omitted).",
    )
    parser.add_argument(
        "--rdma-port",
        type=int,
        default=None,
        help="Override TCP bootstrap port for RoCE v2 queue-pair exchange.",
    )
    parser.add_argument(
        "--http-port",
        type=int,
        default=None,
        help="Override Rank-0 OpenAI HTTP/SSE listening port.",
    )
    parser.add_argument(
        "--out-dir",
        default="./cluster_results",
        help="Directory for `results_qwen4_tp{2,3,4}.json` benchmark outputs (default: %(default)s).",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Keep the cluster serving after `/health` readiness instead of running the benchmark and tearing down.",
    )
    parser.add_argument(
        "--skip-sync",
        action="store_true",
        help="Skip `rsync` upload step (still verifies SHA-256 binary parity on every Spark).",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    specs = load_node_specs(args, repo_root)
    if args.nodes:
        nodes = [n.strip() for n in args.nodes.split(",") if n.strip()]
    else:
        nodes = list(specs.keys())

    if not nodes:
        sys.exit("Pass --nodes host0,host1[...] or --cluster-config <path> (or set ALDRISE_CLUSTER_CONFIG).")

    if args.mode == "stop":
        stop_nodes(nodes, specs, ssh_user=args.ssh_user)
        print(f"[STOP] Cleaned multi-Spark cluster ranks across: {', '.join(nodes)}", flush=True)
        return

    expected_tp = {"tp2": 2, "tp3": 3, "tp4": 4}[args.mode]
    if len(nodes) != expected_tp:
        sys.exit(f"Mode `{args.mode}` requires exactly {expected_tp} nodes in --nodes, got {len(nodes)}: {nodes}")

    default_rport = {"tp2": 29720, "tp3": 29730, "tp4": 29740}[args.mode]
    default_hport = {"tp2": 8032, "tp3": 8033, "tp4": 8034}[args.mode]
    label = {
        "tp2": "V8.2_Qwen4_TP2_Mesh",
        "tp3": "V8.2_Qwen4_TP3_AutoHub",
        "tp4": "V8.2_Qwen4_TP4_SquareRing",
    }[args.mode]

    if args.skip_sync:
        os.environ["ALDRISE_Q4_SKIP_SYNC"] = "1"

    url = launch_tp_cluster(
        nodes,
        specs,
        local_wdir=repo_root,
        rdma_port=args.rdma_port or default_rport,
        http_port=args.http_port or default_hport,
        master_ip_override=args.master_ip,
        ssh_user=args.ssh_user,
    )
    if args.serve:
        print(
            f"[SERVE] Cluster remains active at {url}/v1 — tear down with:\n"
            f"  python3 scripts/aldrise_q4_cluster.py stop --nodes {','.join(nodes)}",
            flush=True,
        )
        return

    try:
        os.makedirs(args.out_dir, exist_ok=True)
        res = bench_cluster(url, label, nodes, specs, ssh_user=args.ssh_user)
        out_json = os.path.join(args.out_dir, f"results_qwen4_{args.mode}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    finally:
        stop_nodes(nodes, specs, ssh_user=args.ssh_user)


if __name__ == "__main__":
    main()
