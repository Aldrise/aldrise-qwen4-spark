// Checked 64-bit preflight memory planner (ASTRA Section 2).
//
// Pure C++ so the host regression test can validate the exact production
// arithmetic.  All products/additions are overflow-checked before use.
#pragma once

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <cstdio>
#include "q4_plan.h"

namespace q4_eng {

// Read Linux /proc/meminfo MemAvailable (in bytes) for unified-memory integrated GPUs (GB10).
static inline uint64_t read_proc_mem_available_bytes(const char* path = "/proc/meminfo") {
    FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long v = 0;
            if (std::sscanf(line + 13, "%llu", &v) == 1) {
                kb = static_cast<uint64_t>(v);
                break;
            }
        }
    }
    std::fclose(f);
    return kb * 1024ull;
}

// Keep the mirror independent of request concurrency. Larger prefixes use BF16.
inline constexpr int QSA_MIRROR_ROWS = 320 * 1024;

struct MemoryPlanInputs {
    uint64_t weight_bytes = 0;
    uint64_t drafter_bytes = 0;
    uint64_t disagg_bytes = 0;          // optional NVFP4 prefill copy
    uint64_t snapshot_bytes = 0;
    uint64_t host_available_bytes = 0;  // free unified memory
    int  max_batch = 1;
    int  max_ctx = 1048576;
    int  prefill_chunk = 4096;
    int  mp_rows = 4096;
    uint64_t scratch_bytes_per_row = 326692; // 59 MP-proportional scratch arrays
    int  kv_elem_bytes = 1;             // FP8 KV = 1, BF16 = 2
    int  gdn_state_bytes = 4;           // FP32 = 4, FP16 = 2, INT8 = 1
    bool qsa_k_bf16 = false;
    bool qsa_mirror = false;
    bool vmm_kv = true;                 // VMM elastic KV allocates lazily
    bool gdn_asym = true;               // 192-row slot 0 + narrow other slots
    int  gdn_other_depth = 16;
    uint64_t graph_headroom_bytes = 2ull * 1024 * 1024 * 1024;
    uint64_t misc_headroom_bytes  = 4ull * 1024 * 1024 * 1024;
};

struct MemoryPlan {
    uint64_t weights = 0, drafter = 0, disagg = 0, snapshot = 0;
    uint64_t kv = 0, qsa = 0, gdn_state = 0, gdn_rollback = 0;
    uint64_t scratch = 0, graph = 0, misc = 0;
    uint64_t total = 0, available = 0;
    bool feasible = false;
    const char* reason = "";
    char suggestion[320] = {0};
};

static inline bool q4_mp_add(uint64_t& acc, uint64_t v) {
    if (acc > UINT64_MAX - v) return false;
    acc += v;
    return true;
}
static inline bool q4_mp_mul(uint64_t a, uint64_t b, uint64_t& out) {
#if defined(__SIZEOF_INT128__)
    unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
    if (p > static_cast<unsigned __int128>(UINT64_MAX)) return false;
    out = static_cast<uint64_t>(p);
    return true;
#else
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
#endif
}

// On unified-memory GPUs (e.g. GB10 DGX Spark, cudaDevAttrIntegrated == 1),
// cudaMemGetInfo's free_b excludes reclaimable Linux page/buffer cache.
// Reading MemAvailable from /proc/meminfo reflects true allocatable unified RAM.
static inline uint64_t read_linux_mem_available_bytes(const char* meminfo_path = "/proc/meminfo") {
    FILE* f = fopen(meminfo_path, "r");
    if (!f) return 0;
    char line[256];
    uint64_t avail_bytes = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long kb = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            if (!q4_mp_mul(static_cast<uint64_t>(kb), 1024ull, avail_bytes)) {
                avail_bytes = 0;
            }
            break;
        }
    }
    fclose(f);
    return avail_bytes;
}

static inline MemoryPlan compute_memory_plan(const MemoryPlanInputs& in) {
    MemoryPlan p{};
    const uint64_t B = static_cast<uint64_t>(in.max_batch < 1 ? 1 : in.max_batch);
    const uint64_t ctx = static_cast<uint64_t>(in.max_ctx < 1 ? 1 : in.max_ctx);
    const uint64_t gl = static_cast<uint64_t>(Q4Plan::NUM_GDN_LAYERS);
    const uint64_t al = static_cast<uint64_t>(Q4Plan::NUM_ATTN_LAYERS);
    uint64_t u = 0;
    bool ok = true;

    p.weights = in.weight_bytes ? in.weight_bytes : (28ull * 1024 * 1024 * 1024 + 900ull * 1024 * 1024);
    p.drafter = in.drafter_bytes;
    p.disagg  = in.disagg_bytes;
    p.snapshot = in.snapshot_bytes;

    // KV (both K and V = 2 arrays): VMM elastic KV maps only min(ctx, 16384) tokens/slot initially when ctx >= 32768.
    const uint64_t kv_tokens = (in.vmm_kv && ctx >= 32768ull) ? 16384ull : ctx;
    ok &= q4_mp_mul(kv_tokens, 2ull * al * Q4Plan::ATTN_KV_DIM, u);
    ok &= q4_mp_mul(u, B * static_cast<uint64_t>(in.kv_elem_bytes), p.kv);

    // Match the per-slot allocation in Q4Engine, including --qsa-k-bf16.
    const uint64_t qsa_group = in.qsa_k_bf16 ? 256ull : 72ull;
    ok &= q4_mp_mul((ctx + 3) / 4, al, u);
    ok &= q4_mp_mul(u, B * qsa_group, p.qsa);

    // Charge one long stream alongside the other VMM slot floors in either
    // precision. Without VMM the full capacity is already budgeted above.
    ok &= q4_mp_mul(ctx - kv_tokens, 2ull * al * Q4Plan::ATTN_KV_DIM, u);
    ok &= q4_mp_mul(u, static_cast<uint64_t>(in.kv_elem_bytes), u);
    ok &= q4_mp_add(p.kv, u);
    if (in.qsa_mirror) {
        // The private mirror survives a transition to a longer BF16 prefix.
        const uint64_t rows = ctx < QSA_MIRROR_ROWS ? ctx : QSA_MIRROR_ROWS;
        ok &= q4_mp_mul(rows, 2ull * al * Q4Plan::ATTN_KV_DIM, u);
        ok &= q4_mp_add(p.qsa, u);
        ok &= q4_mp_add(p.qsa, al * sizeof(int));
    }

    // GDN recurrent state (30 layers).
    ok &= q4_mp_mul(gl * Q4Plan::GDN_HV * 128ull * 128ull, B * static_cast<uint64_t>(in.gdn_state_bytes), p.gdn_state);
    ok &= q4_mp_add(p.gdn_state, B * gl * Q4Plan::GDN_HV * 128ull * (in.gdn_state_bytes == 1 ? 4ull : 0ull));
    // Conv state 3*8192 BF16.
    ok &= q4_mp_add(p.gdn_state, B * gl * 3ull * Q4Plan::GDN_QKV_DIM * 2ull);

    // GDN rollback stashes (double-buffered c/k/vt/decay).
    uint64_t row = 0;
    ok &= q4_mp_add(row, static_cast<uint64_t>(Q4Plan::GDN_QKV_DIM) * 2ull);            // conv BF16
    // The FP32 state path allocates K and Vt as float. Both compact
    // state modes keep these two rollback buffers in BF16.
    const uint64_t stash_bytes = in.gdn_state_bytes == 4 ? 4ull : 2ull;
    ok &= q4_mp_add(row, static_cast<uint64_t>(Q4Plan::GDN_HK) * 128ull * stash_bytes);
    ok &= q4_mp_add(row, static_cast<uint64_t>(Q4Plan::GDN_HV) * 128ull * stash_bytes);
    ok &= q4_mp_add(row, static_cast<uint64_t>(Q4Plan::GDN_HV) * 4ull);                 // decay FP32
    uint64_t rows = B * 192ull;
    if (in.gdn_asym && in.max_batch > 1) {
        rows = 192ull + (B - 1) * static_cast<uint64_t>(in.gdn_other_depth < 1 ? 1 : in.gdn_other_depth);
    }
    ok &= q4_mp_mul(row, 2ull * gl * rows, p.gdn_rollback);

    // Target scratch (right-sized by MP rows).
    ok &= q4_mp_mul(static_cast<uint64_t>(in.mp_rows < 1 ? 1 : in.mp_rows), in.scratch_bytes_per_row, p.scratch);

    p.graph = in.graph_headroom_bytes;
    p.misc  = in.misc_headroom_bytes;
    p.available = in.host_available_bytes;

    uint64_t total = 0;
    for (uint64_t v : {p.weights, p.drafter, p.disagg, p.snapshot, p.kv, p.qsa,
                       p.gdn_state, p.gdn_rollback, p.scratch, p.graph, p.misc}) {
        ok &= q4_mp_add(total, v);
    }
    p.total = total;

    if (!ok) {
        p.feasible = false;
        p.reason = "64-bit allocation arithmetic overflow";
        snprintf(p.suggestion, sizeof(p.suggestion), "reduce --max-batch/--max-ctx");
        return p;
    }
    p.feasible = (p.available == 0) || (p.total <= p.available);
    if (!p.feasible) {
        p.reason = "requested configuration exceeds available unified memory";
        const uint64_t over = p.total - p.available;
        if (B >= 16 && ctx >= (1u << 20)) {
            snprintf(p.suggestion, sizeof(p.suggestion),
                     "needs %.1f GiB more: enable VMM elastic KV (Q4_VMM_KV=1) and/or use compact <=32K per slot for %llu streams",
                     static_cast<double>(over) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<unsigned long long>(B));
        } else {
            snprintf(p.suggestion, sizeof(p.suggestion),
                     "needs %.1f GiB more: reduce --max-batch, reduce --max-ctx, or enable VMM elastic KV",
                     static_cast<double>(over) / (1024.0 * 1024.0 * 1024.0));
        }
    } else {
        p.reason = "fits";
        snprintf(p.suggestion, sizeof(p.suggestion), "ok");
    }
    return p;
}

} // namespace q4_eng
