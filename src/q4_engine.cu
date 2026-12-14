// ALDRISE Engine Q4 — Standalone C++/CUDA Inference Engine for Qwen4-35B-A3B + 5L GQA-8 DFlash2
// Forked cleanly from q36_engine_v32 (TP=1, sm_121a Blackwell GB10).
//
// Architectural support (100% faithful to modeling_qwen4_moe.py & SGLang PR #55182):
//   1. 4-Stream Hyper-Connections (Qwen4MoeTextGatedResidual, hc_count=4, hc_lowrank=256)
//   2. Layer-1 PLE N-gram Embedding (128-shard contiguous ~20.48 GB FP8 table + dilated causal conv1d k=4 dil=3)
//   3. 30x Gated DeltaNet with sigmoid output gate (output_gate_type="sigmoid") + rollback/commit
//   4. 10x Full-Attention + QSA Indexer (4Q+1K D=128, 4-tok group compression, exact Top-512 radix select + tail)
//   5. 256-Expert NVFP4 MoE (Top-8 + 1 Shared Expert, ecap_coalesce) + Exact BF16 lm_head (+ 1-bit hot-vocab Pass-1)
//   6. 5L GQA-8 DFlash2 Speculative Drafter (block_size=8, SWA=2048, causal, 5-tap [20,24,28,32,36], linear + UBTree + Dual-SAM)
//   7. CUDA Graphs (short-ctx dense & long-ctx QSA), Binary IPC server, --debug-dump, --profile!
//
// Compile:
//   nvcc -O3 -arch=sm_121a -std=c++17 --use_fast_math \
//        q4_engine.cu q4_weight_loader.cpp -o q4_engine -lcublasLt -lcublas -ldl -lpthread

#include "q4_plan.h"
#include "q4_weight_loader.h"
#include "q4_core_kernels.cuh"
#include "q4_sm120_mxf4_moe.cuh"
#include "q4_arch_kernels.cuh"
#include "q4_qtip_kernels.cuh"
#include "q4_2bit_kernels.cuh"
#include "q4_batch_kernels.cuh"
#include "q4_b64_fast_kernels.cuh"
#include "q4_v58_fp8_kernels.cuh"
#include "q4_v58_wy_prefill.cuh"
#include "q4_v58_looped.cuh"

#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace q4_eng;

// ============================================================================
// Dual-Rail 200G ConnectX-7 RoCE v2 RDMA Dynamic Loader (loaded ONLY when tp_size == 2!)
// Keeps TP=1 100% free of libspark_rdma_tp3.so / libibverbs runtime link dependencies.
// ============================================================================
struct SparkRdmaDynApi {
    void* handle = nullptr;
    int (*tp_init)(int, int, const char*, uint32_t, uint32_t, uint32_t, int, const char*, int, int) = nullptr;
    void (*set_pdl)(int) = nullptr;
    void (*allreduce_bf16_oop)(const void*, void*, int, cudaStream_t) = nullptr;
    void (*allgather_u64)(const void*, void*, int, cudaStream_t) = nullptr;
    uint32_t (*get_error_flag)() = nullptr;
    uint64_t (*get_gpu_seq)() = nullptr;
    void (*shutdown)() = nullptr;

    bool ensure_loaded() {
        if (handle) return true;
        const char* env_p = getenv("ALDRISE_RDMA_LIB");
        std::vector<std::string> cands;
        if (env_p && env_p[0]) cands.emplace_back(env_p);
        char exe_buf[4096] = {0};
        ssize_t elen = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (elen > 0) {
            std::string ep(exe_buf, static_cast<size_t>(elen));
            auto slash = ep.find_last_of('/');
            if (slash != std::string::npos) {
                cands.emplace_back(ep.substr(0, slash + 1) + "libspark_rdma_tp3.so");
            }
        }
        cands.emplace_back("./libspark_rdma_tp3.so");
        cands.emplace_back("libspark_rdma_tp3.so");
        for (const auto& p : cands) {
            handle = dlopen(p.c_str(), RTLD_NOW);
            if (handle) break;
        }
        if (!handle) {
            fprintf(stderr, "[q4_engine] FATAL: --tp 2 requires libspark_rdma_tp3.so (%s)\n", dlerror());
            return false;
        }
        tp_init            = reinterpret_cast<decltype(tp_init)>(dlsym(handle, "spark_rdma_tp_init"));
        set_pdl            = reinterpret_cast<decltype(set_pdl)>(dlsym(handle, "spark_rdma_tp3_set_pdl"));
        allreduce_bf16_oop = reinterpret_cast<decltype(allreduce_bf16_oop)>(dlsym(handle, "spark_rdma_tp3_allreduce_bf16_oop"));
        allgather_u64      = reinterpret_cast<decltype(allgather_u64)>(dlsym(handle, "spark_rdma_tp3_allgather_u64"));
        get_error_flag     = reinterpret_cast<decltype(get_error_flag)>(dlsym(handle, "spark_rdma_tp3_get_error_flag"));
        get_gpu_seq        = reinterpret_cast<decltype(get_gpu_seq)>(dlsym(handle, "spark_rdma_tp3_get_gpu_seq"));
        shutdown           = reinterpret_cast<decltype(shutdown)>(dlsym(handle, "spark_rdma_tp3_shutdown"));
        if (!tp_init || !set_pdl || !allreduce_bf16_oop || !allgather_u64 || !shutdown) {
            fprintf(stderr, "[q4_engine] FATAL: missing RDMA symbols in libspark_rdma_tp3.so\n");
            dlclose(handle);
            handle = nullptr;
            return false;
        }
        return true;
    }
};
static SparkRdmaDynApi g_rdma_api;

static inline int spark_rdma_tp_init(
    int world_size, int rank, const char* dev_names_csv,
    uint32_t peer_mask_0, uint32_t peer_mask_1, uint32_t peer_mask_2,
    int gid_index, const char* master_ip, int port, int dual_min_bytes
) {
    if (!g_rdma_api.ensure_loaded()) return -99;
    return g_rdma_api.tp_init(world_size, rank, dev_names_csv, peer_mask_0, peer_mask_1, peer_mask_2, gid_index, master_ip, port, dual_min_bytes);
}
static inline void spark_rdma_tp3_set_pdl(int enable) {
    if (g_rdma_api.set_pdl) g_rdma_api.set_pdl(enable);
}
static inline void spark_rdma_tp3_allreduce_bf16_oop(const void* in_data, void* out_data, int num_elems, cudaStream_t stream) {
    g_rdma_api.allreduce_bf16_oop(in_data, out_data, num_elems, stream);
}
static inline void spark_rdma_tp3_allgather_u64(const void* local_in, void* gathered_out, int n_u64, cudaStream_t stream) {
    g_rdma_api.allgather_u64(local_in, gathered_out, n_u64, stream);
}
static inline void spark_rdma_tp3_shutdown() {
    if (g_rdma_api.shutdown) g_rdma_api.shutdown();
}

__global__ void q4_tp2_reduce_top1_u64_k(
    const uint64_t* __restrict__ gathered,
    unsigned long long* __restrict__ top1_packed,
    int M, int stride_per_tok
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const int rank_stride = M * stride_per_tok;
    uint64_t best = 0ull;
    for (int c = 0; c < stride_per_tok; ++c) {
        const uint64_t p0 = gathered[0 * rank_stride + m * stride_per_tok + c];
        const uint64_t p1 = gathered[1 * rank_stride + m * stride_per_tok + c];
        if (p0 > best) best = p0;
        if (p1 > best) best = p1;
    }
    top1_packed[m] = static_cast<unsigned long long>(best);
}

// Host TCP ControlBus for TP=2 lockstep coordination (Rank 0 <-> Rank 1 on rdma_port + 1)
struct ControlBusTP2 {
    int tp_size = 1;
    int rank = 0;
    int peer_fd = -1;
    int listen_fd = -1;

    static bool send_all(int fd, const void* buf, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    static bool recv_all(int fd, void* buf, size_t len) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t got = 0;
        while (got < len) {
            ssize_t n = ::recv(fd, p + got, len - got, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            got += static_cast<size_t>(n);
        }
        return true;
    }

    bool init(int world, int r, const char* master_ip, int ctrl_port) {
        tp_size = world;
        rank = r;
        if (tp_size <= 1) return true;
        int one = 1;
        if (rank == 0) {
            listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (listen_fd < 0) { perror("ControlBusTP2 socket"); return false; }
            ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = INADDR_ANY;
            addr.sin_port = htons(static_cast<uint16_t>(ctrl_port));
            if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
                perror("ControlBusTP2 bind");
                return false;
            }
            if (::listen(listen_fd, 4) != 0) {
                perror("ControlBusTP2 listen");
                return false;
            }
            peer_fd = ::accept(listen_fd, nullptr, nullptr);
            if (peer_fd < 0) { perror("ControlBusTP2 accept"); return false; }
            ::setsockopt(peer_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        } else {
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(ctrl_port));
            ::inet_pton(AF_INET, master_ip, &addr.sin_addr);
            for (int attempt = 0; attempt < 300; ++attempt) {
                int s = ::socket(AF_INET, SOCK_STREAM, 0);
                if (s < 0) return false;
                ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                if (::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                    peer_fd = s;
                    break;
                }
                ::close(s);
                ::usleep(100000); // 100 ms retry up to 30 s
            }
            if (peer_fd < 0) {
                fprintf(stderr, "[ControlBusTP2] Rank %d failed to connect to %s:%d\n", rank, master_ip, ctrl_port);
                return false;
            }
        }
        return barrier();
    }

    bool bcast_bytes(void* data, size_t n) const {
        if (tp_size <= 1 || n == 0) return true;
        if (peer_fd < 0) return false;
        return (rank == 0) ? send_all(peer_fd, data, n) : recv_all(peer_fd, data, n);
    }

    bool bcast_i32(int32_t& v) const {
        return bcast_bytes(&v, sizeof(int32_t));
    }

    bool bcast_vec_i32(std::vector<int32_t>& vec) const {
        if (tp_size <= 1) return true;
        int32_t n = (rank == 0) ? static_cast<int32_t>(vec.size()) : 0;
        if (!bcast_i32(n)) return false;
        if (n < 0) return false;
        if (rank != 0) vec.resize(static_cast<size_t>(n));
        return (n == 0) ? true : bcast_bytes(vec.data(), static_cast<size_t>(n) * sizeof(int32_t));
    }

    bool barrier() const {
        if (tp_size <= 1) return true;
        if (peer_fd < 0) return false;
        uint32_t tok = 0x54503242u;
        if (rank == 0) {
            return send_all(peer_fd, &tok, sizeof(tok)) && recv_all(peer_fd, &tok, sizeof(tok));
        } else {
            return recv_all(peer_fd, &tok, sizeof(tok)) && send_all(peer_fd, &tok, sizeof(tok));
        }
    }

    void destroy() {
        if (peer_fd >= 0) { ::close(peer_fd); peer_fd = -1; }
        if (listen_fd >= 0) { ::close(listen_fd); listen_fd = -1; }
    }
};

// ============================================================================
// Pinned Host Step Transfer Block & Generation Telemetry
// ============================================================================

__global__ void q4_set_i32_k(int32_t* __restrict__ p, int32_t v) { *p = v; }

struct PinnedStepBuf {
    int32_t  pos_base;
    int32_t  dr_pos_base;
    int32_t  dr_ctx_pos_base;
    int32_t  tok_ids[ENG_MAX_BATCH * 16];
    int32_t  dr_tok_ids[ENG_MAX_BATCH * 16];
    int32_t  vout[ENG_MAX_SPEC_M + 8];
    unsigned long long top1_p[ENG_MAX_BATCH * 16];
    DrHeadMeta     hm;
    VerifyStepMeta vm;
    PendingGdnCommit pending_gdn;
    int32_t  recent_hist[64];
    int32_t  ds_hist5[5]; // Stage 3C: Q4-DSpark-16 WideEngram-56 5-token history {t5, t4, t3, t2, anchor}!
    float    dr_conf[16]; // V5.6: Zero-lag DSpark-16 calibrated drafter confidence [0..K-1]!
    float    dr_res_gain[16]; // V5.9.1-RH: Decoupled-temp residual fork gain [0..K-1]!
    // Continuous Batching (B=1..ENG_MAX_BATCH=64) pinned transfer arrays
    BatchPackMeta  bmeta;
    int32_t        slot_ids_b[ENG_MAX_BATCH];
    int32_t        commit_pos_b[ENG_MAX_BATCH];
    int32_t        commit_L_b[ENG_MAX_BATCH];
    int32_t        ds_hist5_b[ENG_MAX_BATCH][5];
    int32_t        dr_pos_base_b[ENG_MAX_BATCH];
    int32_t        dr_ctx_pos_b[ENG_MAX_BATCH];
    int32_t        dr_tok_ids_b[ENG_MAX_BATCH][ENG_MAX_SPEC_M];
    DrHeadMeta     hm_b[ENG_MAX_BATCH];
    VerifyStepMeta vm_b[ENG_MAX_BATCH];
    int32_t        vout_b[ENG_MAX_BATCH][32];
    int32_t        recent_hist_b[ENG_MAX_BATCH][64];
};

struct GenResult {
    std::vector<int32_t> generated_ids;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prompt_tokens = 0;
    int decode_steps = 0;
    int draft_steps = 0;
    int draft_tokens = 0;
    int accepted_tokens = 0;
    int accepted_per_pos[ENG_MAX_SPEC_M] = {0};
    int sam_bypass_steps = 0;
    int branch_win_steps = 0;
    int prefix_queries = 0;
    int prefix_hits = 0;
};

struct CapturedGraph {
    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
    void destroy() {
        if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph);    graph = nullptr; }
    }
};

// ============================================================================
// Multi-Slot Qwen4 Prefix Cache (8 LRU Slots, Snapshots ALL 5 Qwen4 States!)
//   1. 30L GDN FP32 SSM states + 30L GDN BF16 Conv1D states
//   2. Layer-1 PLE prev_toks[2] + PLE dilated Conv1D state [9, 8192] BF16
//   3. 10L QSA Indexer incomplete k_tail [10, 4, 128] BF16
//   4. Archive slots store 10L Target KV + 10L QSA k_cache + 5L DFlash2 SWA KV!
// ============================================================================
struct Q4SnapBlobPool {
    static constexpr size_t POOL_BLOB_BYTES = 84ull * 1024 * 1024; // >= ~75 MiB max active snapshot blob!
    static constexpr size_t MAX_POOLED      = 8;
    static std::vector<uint8_t*>& pool() {
        static std::vector<uint8_t*> p;
        return p;
    }
    static uint8_t* acquire(size_t bytes, size_t& alloc_out) {
        if (bytes <= POOL_BLOB_BYTES && !pool().empty()) {
            uint8_t* ptr = pool().back();
            pool().pop_back();
            alloc_out = POOL_BLOB_BYTES;
            return ptr;
        }
        const size_t sz = std::max(bytes, POOL_BLOB_BYTES);
        uint8_t* ptr = nullptr;
        ENG_CUDA_CHECK(cudaMalloc(&ptr, sz));
        alloc_out = sz;
        return ptr;
    }
    static void release(uint8_t* ptr, size_t alloc_bytes) {
        if (!ptr) return;
        if (alloc_bytes == POOL_BLOB_BYTES && pool().size() < MAX_POOLED) {
            pool().push_back(ptr);
        } else {
            cudaFree(ptr);
        }
    }
    static void prewarm(int n = 2) {
        while (static_cast<int>(pool().size()) < n) {
            uint8_t* ptr = nullptr;
            ENG_CUDA_CHECK(cudaMalloc(&ptr, POOL_BLOB_BYTES));
            pool().push_back(ptr);
        }
    }
    static void drain() {
        for (uint8_t* p : pool()) if (p) cudaFree(p);
        pool().clear();
    }
};

struct Q4PrefixSnapshot {
    int pos = 0; // exact state AFTER committing tokens [0 .. pos - 1]
    bool gdn_is_fp16 = false;
    bool on_gpu = false;
    // Host-resident backing (used by archived slots -> 0 VRAM!)
    std::vector<float>    gdn_ssm;
    std::vector<uint16_t> gdn_ssm_f16;
    std::vector<float>    gdn_ssm_sc;
    std::vector<uint16_t> gdn_conv;
    int32_t               ple_prev_toks[2] = {Q4Plan::EOS_TOKEN_ID, Q4Plan::EOS_TOKEN_ID};
    std::vector<uint16_t> ple_conv;
    std::vector<uint16_t> qsa_k_tail;
    // Stage 3A: Exact BF16 SWA=2048 circular ring drafter KV snapshot (<= 10 MiB constant at ANY ctx up to 1M!)
    int                   dr_ring_rows = 0;
    std::vector<uint16_t> dr_k_ring; // [5, dr_ring_rows, 256] BF16
    std::vector<uint16_t> dr_v_ring; // [5, dr_ring_rows, 256] BF16

    // Stage 3B: Single contiguous GPU-resident blob for Active snapshots (~75 MiB D2D = 0.3 ms!)
    uint8_t* d_blob = nullptr;
    size_t   d_blob_bytes = 0;
    size_t   d_blob_cap = 0;
    size_t   off_ssm = 0, off_ssm_sc = 0, off_gconv = 0, off_ple_prev = 0, off_ple_conv = 0;
    size_t   off_qtail = 0, off_dr_k = 0, off_dr_v = 0;
    size_t   n_ssm_e = 0, n_sc_e = 0, n_gconv_e = 0, n_pconv_e = 0, n_qtail_e = 0, n_dr_e = 0;

    Q4PrefixSnapshot() = default;
    Q4PrefixSnapshot(const Q4PrefixSnapshot&) = delete;
    Q4PrefixSnapshot& operator=(const Q4PrefixSnapshot&) = delete;
    ~Q4PrefixSnapshot() {
        if (d_blob) Q4SnapBlobPool::release(d_blob, d_blob_cap);
    }

    size_t byte_size() const {
        if (on_gpu) return d_blob_bytes;
        return (gdn_ssm.size() + gdn_ssm_sc.size()) * sizeof(float)
             + (gdn_ssm_f16.size() + gdn_conv.size() + ple_conv.size() + qsa_k_tail.size()
                + dr_k_ring.size() + dr_v_ring.size()) * sizeof(uint16_t)
             + sizeof(ple_prev_toks);
    }
};

using Q4PrefixSnapshotPtr = std::shared_ptr<const Q4PrefixSnapshot>;

__global__ void q4_teacher_logprob_f32_k(
    const float* __restrict__ logits,       // [M, V]
    const int32_t* __restrict__ target_ids, // [M]
    float* __restrict__ out_lps,            // [M]
    int V,
    int V_off = 0
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<size_t>(m) * V;

    float lmax = -1e30f;
    for (int v = tid; v < V; v += 256) lmax = fmaxf(lmax, row[v]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float rmax = sw[0];

    double lsum = 0.0;
    for (int v = tid; v < V; v += 256) lsum += exp(static_cast<double>(row[v] - rmax));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
    __shared__ double dsw[8];
    if (lane == 0) dsw[wid] = lsum;
    __syncthreads();
    if (tid == 0) {
        double s = dsw[0] + dsw[1] + dsw[2] + dsw[3] + dsw[4] + dsw[5] + dsw[6] + dsw[7];
        const double log_z = static_cast<double>(rmax) + log(fmax(s, 1e-300));
        const int32_t loc_t = target_ids[m] - V_off;
        const double tv = (loc_t >= 0 && loc_t < V) ? static_cast<double>(row[loc_t]) : (static_cast<double>(rmax) - 50.0);
        out_lps[m] = static_cast<float>(tv - log_z);
    }
}

static inline bool q4_is_eos_tok(int32_t tk, int eos_id) {
    if (eos_id == 0x7FFFFFFF) return false; // ignore_eos=True
    return (tk == eos_id || tk == 248046 || tk == 248044);
}

struct Q4ArchivedPrefixSlot {
    int    saved_pos = 0;
    bool   kv_is_bf16 = false;
    bool   qsa_k_bf16 = false;
    bool   has_drafter = false;
    uint64_t salt_tag = 0;
    size_t total_bytes = 0;
    std::vector<int32_t>             cached_tokens;
    std::vector<Q4PrefixSnapshotPtr> snaps;
    std::vector<uint8_t>             attn_k;      // [10, saved_pos, 512 * (1 or 2)]
    std::vector<uint8_t>             attn_v;      // [10, saved_pos, 512 * (1 or 2)]
    std::vector<uint16_t>            qsa_k_cache; // [10, saved_pos >> 2, 128] BF16 (when qsa_k_bf16)
    std::vector<uint4>               qsa_k_q4;    // [10, saved_pos >> 2, 4] NVFP4 (when !qsa_k_bf16)
    std::vector<uint32_t>            qsa_k_s8;    // [10, saved_pos >> 2, 2] FP8 scales (when !qsa_k_bf16)
};

struct Q4PrefixCache {
    static constexpr int    MAX_ARCHIVE_SLOTS = 8;
    static constexpr size_t MAX_ARCHIVE_BYTES = 12ull * 1024 * 1024 * 1024; // 12 GiB unified RAM budget on GB10
    static constexpr int    ARCHIVE_MIN_POS   = 32;
    static constexpr int    MAX_SNAPS_PER_SLOT = 32;

    bool enabled = true;
    int  snap_stride = 32768;
    std::string snap_dir = "";      // Wave A5: --snap-dir <path> persistent NVMe .asnap snapshots!
    int  snap_min_tokens = 1024;    // Wave A5: minimum prefix tokens to persist to .asnap on disk
    int  last_disk_snap_pos = 0;    // Wave A.2: avoids redundant back-to-back disk writes within snap_min_tokens
    std::thread asnap_writer_thread;
    uint64_t active_salt_tag = 0;
    std::vector<int32_t>             cached_tokens;
    std::vector<Q4PrefixSnapshotPtr> snaps;
    std::vector<Q4ArchivedPrefixSlot> archived; // LRU: front=oldest, back=MRU

    void flush_writer() {
        if (asnap_writer_thread.joinable()) asnap_writer_thread.join();
    }
    ~Q4PrefixCache() {
        flush_writer();
    }
    void clear_active() {
        active_salt_tag = 0;
        last_disk_snap_pos = 0;
        cached_tokens.clear();
        snaps.clear();
    }
    void clear() {
        clear_active();
        archived.clear();
    }

    static int find_best_snap_in(
        const std::vector<int32_t>& tokens,
        const std::vector<Q4PrefixSnapshotPtr>& snap_vec,
        const std::vector<int32_t>& prompt_ids
    ) {
        if (tokens.empty() || snap_vec.empty() || prompt_ids.size() <= 1) return -1;
        // Always leave at least the final prompt token to evaluate for first_tok logits!
        const int max_lcp = static_cast<int>(std::min(tokens.size(), prompt_ids.size() - 1));
        int lcp = 0;
        while (lcp < max_lcp && tokens[lcp] == prompt_ids[lcp]) ++lcp;
        if (lcp <= 0) return -1;
        int best = -1;
        for (int i = 0; i < static_cast<int>(snap_vec.size()); ++i) {
            if (snap_vec[i]->pos <= lcp && (best < 0 || snap_vec[i]->pos > snap_vec[best]->pos)) {
                best = i;
            }
        }
        return best;
    }

    void evict_to_budget() {
        auto tot_bytes = [&]() {
            size_t b = 0;
            for (const auto& s : archived) b += s.total_bytes;
            return b;
        };
        while (archived.size() > 1 &&
               (static_cast<int>(archived.size()) > MAX_ARCHIVE_SLOTS || tot_bytes() > MAX_ARCHIVE_BYTES)) {
            archived.erase(archived.begin());
        }
    }
};

// Zero-Syscall Host-RAM Structural N-Gram Hybrid Drafter (MM=3..5, <200 ns/step, 100% lossless via target verify!)
struct StructuralNgramDrafter {
    static constexpr uint32_t TBL_MASK = (1u << 16) - 1u; // 65,536 entries (~768 KB total across 3/4/5-grams)
    std::vector<int32_t> tbl3, tbl4, tbl5; // end_pos in history (0 = empty)
    size_t indexed_upto = 0;
    int cooldown = 0;
    int last_used = 0; // 0=none, 1=bypass, 2=partial_blend

    static inline uint32_t h3(int32_t a, int32_t b, int32_t c) {
        uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ull)
                   ^ (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4Full)
                   ^ (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667B19E3779F9ull);
        x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33;
        return static_cast<uint32_t>(x) & TBL_MASK;
    }
    static inline uint32_t h4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ull)
                   ^ (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4Full)
                   ^ (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667B19E3779F9ull)
                   ^ (static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x27D4EB2F165667C5ull);
        x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33;
        return static_cast<uint32_t>(x) & TBL_MASK;
    }
    static inline uint32_t h5(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) {
        uint64_t x = (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ull)
                   ^ (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4Full)
                   ^ (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667B19E3779F9ull)
                   ^ (static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x27D4EB2F165667C5ull)
                   ^ (static_cast<uint64_t>(static_cast<uint32_t>(e)) * 0x94D049BB133111EBull);
        x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33;
        return static_cast<uint32_t>(x) & TBL_MASK;
    }

    void reset() {
        tbl3.assign(TBL_MASK + 1, 0);
        tbl4.assign(TBL_MASK + 1, 0);
        tbl5.assign(TBL_MASK + 1, 0);
        indexed_upto = 0;
        cooldown = 0;
        last_used = 0;
    }

    void ingest(const std::vector<int32_t>& hist, size_t max_len) {
        const size_t n = std::min(hist.size(), max_len);
        if (n <= 1 || tbl3.empty()) return;
        // Prompt-only indexing (V5.5 Anti-Loop Law: NEVER draft from generated history -> 0/8 loops guaranteed!)
        const size_t limit = n - 1;
        while (indexed_upto < limit) {
            const size_t end = indexed_upto + 1;
            if (end >= 3) tbl3[h3(hist[end - 3], hist[end - 2], hist[end - 1])] = static_cast<int32_t>(end);
            if (end >= 4) tbl4[h4(hist[end - 4], hist[end - 3], hist[end - 2], hist[end - 1])] = static_cast<int32_t>(end);
            if (end >= 5) tbl5[h5(hist[end - 5], hist[end - 4], hist[end - 3], hist[end - 2], hist[end - 1])] = static_cast<int32_t>(end);
            ++indexed_upto;
        }
    }

    int query(const std::vector<int32_t>& hist, size_t prompt_len, int min_mm, int max_k,
              int32_t* out_toks, int& out_avail, bool& out_from_prompt) const {
        out_avail = 0;
        out_from_prompt = false;
        const size_t n = hist.size();
        if (n < 5 || prompt_len < 6 || tbl3.empty()) return 0;
        auto check_cand = [&](int mm, int32_t end_pos) -> bool {
            if (end_pos < mm || static_cast<size_t>(end_pos) >= prompt_len) return false;
            const size_t ep = static_cast<size_t>(end_pos);
            if (n - ep < static_cast<size_t>(mm)) return false;
            for (int i = 0; i < mm; ++i) {
                if (hist[ep - mm + i] != hist[n - mm + i]) return false;
            }
            const int avail = std::min<int>(max_k, static_cast<int>(prompt_len - ep));
            if (avail < 3) return false;
            for (int i = 0; i < avail; ++i) out_toks[i] = hist[ep + i];
            out_avail = avail;
            out_from_prompt = true;
            return true;
        };
        if (min_mm <= 5 && check_cand(5, tbl5[h5(hist[n - 5], hist[n - 4], hist[n - 3], hist[n - 2], hist[n - 1])])) return 5;
        if (min_mm <= 4 && check_cand(4, tbl4[h4(hist[n - 4], hist[n - 3], hist[n - 2], hist[n - 1])])) return 4;
        if (min_mm <= 3 && check_cand(3, tbl3[h3(hist[n - 3], hist[n - 2], hist[n - 1])])) return 3;
        return 0;
    }
};

// ============================================================================
// Q4Engine: Clean TP=1 Inference Engine for Qwen4-35B-A3B + 5L GQA-8 DFlash2
// ============================================================================

struct Q4Engine {
    TargetModelWeights  target{};
    DrafterModelWeights drafter{};
    DynLtFp8            lt{};
    cudaStream_t        stream = nullptr;
    cudaStream_t        aux_stream = nullptr;
    cudaEvent_t         ev_moe_fork = nullptr;
    cudaEvent_t         ev_moe_join = nullptr;
    PinnedStepBuf*      h_pin  = nullptr;

    // Runtime configuration
    int  tp_size = 1;
    int  rank = 0;
    std::string rdma_master = "127.0.0.1";
    int  rdma_port = 29870;
    std::string rdma_devs = "";
    int  rdma_gid = 3;
    int  rdma_dual_min = 8192;
    bool rdma_ready = false;
    ControlBusTP2 ctrl_bus{};
    Q4RankDims dims() const { return Q4RankDims::make(tp_size, rank); }

    int  max_ctx = 65536;
    int  max_groups = 16384;
    int  prefill_chunk = 4096;
    bool kv_is_bf16 = false;
    bool qsa_k_bf16 = false;        // Stage 3B: default NVFP4 QSA K-cache (180 MiB @ 1M); --qsa-k-bf16 for BF16 fallback
    bool use_cuda_graph = false;
    bool use_lm_1bit = false;
    bool use_lm_nvfp4 = false;
    TreeMode tree_mode = TreeMode::NONE;
    int  spec_m = 8;                // M for linear DFlash2 (block_size=8) or DT-Fork/UBTree (e.g. 10/12)
    int  dspark_bs = 0;             // Stage 3C: optional Q4-DSpark-16 adaptive block_size override (2..16; 0=auto!)
    int  dspark_2pass = 0;          // Engine V5.1: 2-Pass Iterative Diffusion Denoising (1..3 unmasked prefix tokens; 0=off!)
    int  dspark_2pass_mode = 0;     // V5.9.1-RH: 0=all, 1=non-prose (code+<think>), 2=<think>-only, 3=prose+<think>, 4=low-EMA
    bool rsm_force_block = false;   // V5.9.1-RH: Force Sun Exact 0-TV Joint Block Verify (with per-step STANDARD fallback on Dual-SAM!)
    bool auto_0tv_dispatch = true;  // Wave A4: Temperature-Aware 0-TV Auto-Dispatch (T>0 B=1 -> Sun BLOCK w/ SAM guard; T==0 -> conf_dtfork=1)!
    int  conf_dtfork = 0;           // V5.9.1-RH: 0=off, 1=adaptive tile-slack, 2=prose<=8, 3=monotonic same-tile + SAM-branch
    float conf_dtfork_margin = 1.005f;
    float vl1_tau = 0.0f;           // Wave A4: 0-TV In-Graph VL1 survival cutoff + MoE tail expert dedup (--vl1-tau / Q4_VL1_TAU)!
    bool  vl1_step_active = false;
    bool is_tree_mode() const { return tree_mode == TreeMode::UBTREE || tree_mode == TreeMode::DTFORK; }
    int  tree_kind_code() const { return (tree_mode == TreeMode::DTFORK) ? 2 : ((tree_mode == TreeMode::UBTREE) ? 1 : 0); }
    int  moe_ecap = 0;
    int  moe_ecap_coalesce = 0;
    int  moe_ecap_outer = 4;
    int  moe_ecap_outer_cap = 24;
    int  moe_outer_exact_depth = 0;
    int  moe_code_ecap = -1;       // Stage 2C: Context-Aware Code-Exact MoE (-1=off, 0=exact Top-8 in code blocks!)
    int  moe_think_ecap = -1;      // Optional <think> MoE ecap override (-1=use moe_ecap)
    int  moe_sam_ecap = -1;        // Zero-Loss SAM-Only MoE ecap (-1=off; >0 applies ecap ONLY on sam_bypass verbatim-copy steps -> 69.4% BF16-parity on CODE108 + 1000+ tok/s on edits!)
    bool unsafe_raw_sam_ecap = false; // Debug-only override to disable V5.8 BUG-2 auto-coalesce/hero-protect guard
    bool moe_sam_2bit = false;     // Dual-Mipmap LOD: keep BOTH MIP-0 (QTIP 3.25b) & MIP-2 (2.0-bit) resident in 128 GB RAM; sample 2.0-bit ONLY on moe_prof==3 (SAM Hyper-Warp)!
    bool moe_sam_tail_qtip = false; // Dual-Mipmap LOD: sample Multi-Copy Viterbi Tail QTIP on moe_prof==3 (SAM Hyper-Warp)!
    int  moe_hero_mipmap = 0;      // Anisotropic Per-Expert Mipmap ("Nanite for MoE"): Top-H experts -> MIP-0 (QTIP 3.25b), Tail -> Tail QTIP or 2-bit!
    int  moe_sam_hero_mipmap = -1; // Optional Hero-K override strictly on moe_prof==3 SAM steps (-1=use moe_hero_mipmap; 0=pure MIP-0 or SAM-2bit)
    int  moe_hero_outer = 0;       // Optional outer walls kept 100% MIP-0 Hero (0=all 40L anisotropic)
    float moe_topp = 1.0f;         // Per-Token Adaptive Cumulative-Mass Top-K (min_k=2; e.g. 0.80/0.85)
    float moe_weight_min = 0.0f;   // Game-Dev Occlusion Culling: drop tail experts with w_k < moe_weight_min (protects Top-2 heroes!)
    int  moe_weight_min_outer = 4; // Outer wall layers protected at exact Top-K when --moe-weight-min is active!
    int  moe_hero_ecap_prot = 0;   // >0: protect every token's Top-P hero experts from ecap eviction!
    float moe_sticky_eps = 0.0f;   // Game-Dev VRS Sticky-Expert L2 Hysteresis: +eps logit bias to L2-hot experts across M!
    float moe_code_sticky_eps = -1.0f; // Context-Aware VRS Sticky in code blocks (-1=use moe_sticky_eps, 0=exact in code!)
    int  moe_sticky_outer = 0;     // Optional outer walls kept 100% exact (0=all 40L sticky)
    int  moe_odd_topk = 0;         // Game-Dev Different Tick Rates (Half-Tick): >0 uses top-K (e.g. 6) on odd middle layers!
    int  moe_odd_outer = 4;        // Outer wall layers protected at full Top-8 when --moe-odd-topk is active!
    int  moe_all_topk = 0;         // >0 uses top-K on ALL middle layers (outside moe_odd_outer walls)!
    int  moe_front_protect = 0;    // Engine V5.2 Asymmetric Depth-Cascade: >0 protects L00..front-1 & L39 exact, compresses deep L_front..L38!
    int  moe_deep_topk = 0;        // Engine V5.2: Top-K (e.g. 6) applied strictly to deep L_front..L38 layers!
    bool sam_adaptive = false;     // Engine V5.2 Adaptive SAM Horizon (M=48/64 on short prose edits, M=128/160/192 on long spans!)
    int  moe_depth_start = 0;      // Game-Dev Cascaded Shadow Maps / Distance Culling: apply depth_topk/depth_sticky for tree depth >= depth_start!
    int  moe_depth_topk = 0;       // Far-camera Top-K for depth >= moe_depth_start
    float moe_depth_sticky = 0.0f; // Far-camera +eps L2-hot hysteresis for depth >= moe_depth_start
    int  moe_depth_outer = 4;      // Outer wall layers protected at full exact depth when depth-culling is active!
    bool moe_async = false;        // Game-Dev Async Compute Queue: overlap Hero/Tail + Shared S1 on aux_stream inside CUDA Graph!
    bool l2_pin = false;           // Game-Dev PVS Resident Pool: pin hot activation/LUT buffers in GB10 L2 cache!
    bool moe_ecap_q4_sched = false; // Stage 3A: Depth-scheduled Qwen4 ecap (L09-15: ecap, L02-08/16-20: mid, L00-01/21-39: deep)
    int  moe_ecap_mid = 24;
    int  moe_ecap_deep = 28;
    bool enable_hc_fusion = true;   // Stage 3A: HC Mega-Fusion A+B+C (--no-hc-fusion to disable for parity testing!)
    bool enable_c1_lazy_gdn = true; // Stage 3A: Lazy next-step FP32 GDN commit at C=1 (--no-lazy-gdn to disable!)
    int  c1_pend_L = 0;
    int  c1_pend_use_path = 0;
    int  c1_pend_parity = 0;
    bool enable_gdn_treewy = false; // Ozaki 3-Term FP16 Tensor Core TreeWY GDN (--gdn-treewy)
    bool gdn_state_fp16 = false;    // Block-Scaled FP16 GDN SSM State (--gdn-state-fp16)
    bool gdn_state_int8 = false;    // Per-Row Scaled INT8 GDN SSM State + Single-MMA FP16 TreeWY (--gdn-state-int8)
    int  max_batch = 1;             // Continuous Batching B=1..64 (--max-batch)
    int  batch_mb_override = 0;     // Optional override for batched spec block size M_b (--batch-mb 1..8)
    int  moe_batch_ecap_b2 = 36;
    int  moe_batch_ecap_b3 = 42;
    int  moe_batch_ecap_b4 = 48;
    int  moe_batch_outer_add = 0;
    int  batch_ecap = 0;            // ALDRISE Batch-LOD: C=64 global batch expert cap out of 256 (0=off, e.g. 128/160/192)
    int  batch_ecap_outer = 4;      // Protect outer layers L00..outer-1 & L40-outer..39 as 100% exact!
    float ubtree_depth_bonus = 0.05f;
    bool enable_profile = false;
    std::string debug_dump_dir = "";
    Q4PrefixCache prefix_cache{};
    StructuralNgramDrafter ngram_dr{};

    // Stage 2C: Car #2 v6 Prose Judge (hard-locked off inside code/identifiers!)
    std::string judge_lut_path = "";
    std::vector<uint8_t> h_tok_safety_lut;
    uint8_t* d_tok_safety_lut = nullptr;
    float*   d_judge_emb_cos  = nullptr;
    float*   d_judge_h_cos    = nullptr;
    int32_t* d_recent_hist    = nullptr;
    uint8_t* d_gen_seen       = nullptr;
    int   judge_lut_ver       = 6;
    int   judge_code_strict   = 1;
    int   judge_max_bridges   = 2;
    int   judge_min_cont      = 1;
    float judge_hmin          = 0.45f;
    float judge_dz            = 2.8f;
    float judge_pmin          = 0.01f;
    float judge_cos_min       = 0.25f;
    float judge_soft_beta     = 0.0f;
    float judge_direct_p      = 0.0f;
    float judge_direct_dz     = 0.0f;
    float judge_think_mult    = 1.0f;
    int   tree_car2_primary_only = 0;

    // V5.8.1 Phase-Aware Sampling & Adaptive Thermal-Kick + V5.8.3 0-TV Drafter Proposal Temp Decoupling!
    float temp_think          = -1.0f; // --temp-think (e.g. 0.93f inside <think> when base_temp > 0)
    float temp_code           = -1.0f; // --temp-code  (e.g. 0.30f inside ```code``` fences when base_temp > 0)
    float thermal_kick_temp   = -1.0f; // --thermal-kick (e.g. 1.05f transient burst on <think> n-gram loop)
    int   thermal_kick_steps  = 4;     // --thermal-kick-steps (default 4 spec steps ≈ 16-20 tokens)
    float draft_temp_cap      = 0.50f; // --draft-temp-cap (0-TV lossless cap on 3-bit drafter proposal T_draft; <= 0 disables)

    bool has_phase_temp_cfg() const {
        return (temp_think >= 0.0f) || (temp_code >= 0.0f) || (thermal_kick_temp > 0.0f);
    }
    float resolve_phase_temp(float base_temp, bool in_think, bool in_code_fence, int kick_rem) const {
        if (base_temp <= 0.0f) return base_temp; // keep T=0.0 strictly deterministic
        if (thermal_kick_temp > 0.0f && kick_rem > 0) return thermal_kick_temp;
        if (in_think) {
            if (temp_think >= 0.0f) return temp_think;
            return base_temp;
        }
        if (in_code_fence && temp_code >= 0.0f) return temp_code;
        return base_temp;
    }
    float resolve_draft_temp(float step_temp) const {
        if (step_temp <= 0.0f) return 0.0f;
        static const float s_env_cap = []() {
            const char* e = getenv("Q4_DRAFT_TEMP_CAP");
            return e ? static_cast<float>(atof(e)) : -999.0f;
        }();
        const float cap = (s_env_cap > -100.0f) ? s_env_cap : draft_temp_cap;
        return (cap > 0.0f && step_temp > cap) ? cap : step_temp;
    }

    // Stage 2C: Online Session-TAGE Engram (L2-resident 8 MiB, FULL 248,320 vocab!)
    bool  enable_session_tage = false;
    float session_tage_scale  = 0.85f;
    int   session_tage_min_l  = 3;
    SessionTageSlot* d_tage_tbl = nullptr;
    int32_t*         d_tage_ingest_buf = nullptr;
    size_t           tage_ingest_cap   = 0;

    bool has_code_moe_cfg() const {
        return (moe_ecap > 0 && moe_code_ecap >= 0 && moe_code_ecap != moe_ecap)
            || (moe_sticky_eps > 0.0f && moe_code_sticky_eps >= 0.0f && moe_code_sticky_eps != moe_sticky_eps);
    }

    // Optional Dual-SAM
    void* sam_dl = nullptr;
    fn_sam_query_upd_t  sam_query_upd  = nullptr;
    fn_sam_query_tree_t sam_query_tree = nullptr;
    fn_sam_clear_t      sam_clear      = nullptr;
    fn_sam_decide_t     sam_decide     = nullptr;
    bool enable_sam = false;
    int  sam_min_match = 6;
    int  sam_graft_min_match = 3;
    int  sam_bypass_m = 0;          // Dynamic Dual-SAM Hyper-Warp M (up to ENG_MAX_SPEC_M=128; works in both linear & dtfork!)
    // Game-Dev Dynamic Frustum Culling (0.000% intelligence drop! Adapts verify M to live acceptance EMA!)
    bool adaptive_m = false;
    int  adaptive_m_lo  = 4;
    int  adaptive_m_mid = 6;
    int  adaptive_m_hi  = 8;
    float adaptive_m_tlo = 2.2f;
    float adaptive_m_thi = 3.4f;

    // Persistent Target State (per-slot strided for max_batch = 1..4!)
    int cur_pos = 0;
    int dr_ctx_pos = 0;
    float*         gdn_ssm_state = nullptr;      // [max_batch, 30, 32, 128, 128] FP32 (when !gdn_state_fp16 && !gdn_state_int8)
    __half*        gdn_ssm_state_f16 = nullptr;  // [max_batch, 30, 32, 128, 128] FP16 (when gdn_state_fp16)
    int8_t*        gdn_ssm_state_i8  = nullptr;  // [max_batch, 30, 32, 128, 128] INT8 (when gdn_state_int8)
    float*         gdn_ssm_scales_f16 = nullptr; // [max_batch, 30, 32, 128] FP32
    __nv_bfloat16* gdn_conv_state = nullptr;     // [max_batch, 30, 3, 8192] BF16
    __nv_bfloat16* gdn_conv_stash = nullptr;     // [max_batch, 2, 30, 24, 8192]
    float*         gdn_stash_k = nullptr;        // [max_batch, 2, 30, 24, 16, 128]
    float*         gdn_stash_vt = nullptr;       // [max_batch, 2, 30, 24, 32, 128]
    __nv_bfloat16* gdn_stash_k_bf16 = nullptr;   // [max_batch, 2, 30, 24, 16, 128] (when gdn_state_fp16)
    __nv_bfloat16* gdn_stash_vt_bf16 = nullptr;  // [max_batch, 2, 30, 24, 32, 128] (when gdn_state_fp16)
    float*         gdn_stash_dec = nullptr;      // [max_batch, 2, 30, 24, 32]
    __half*        gdn_tree_snap = nullptr;      // [8, 32, 128, 128]
    float*         gdn_tree_snap_s = nullptr;    // [8, 32, 128]

    // Ozaki 3-Term TC TreeWY GDN scratch
    __half2*       tw_kq_hi = nullptr;
    __half2*       tw_kq_lo = nullptr;
    float*         tw_gkk   = nullptr;
    float*         tw_gkq   = nullptr;
    float*         tw_ell   = nullptr;
    float*         tw_beta  = nullptr;
    float*         tw_ab    = nullptr;
    uint32_t*      tw_anc   = nullptr;

    // Stage 2D Continuous Batching device scratch
    BatchPackMeta* d_bmeta          = nullptr;
    int32_t*       d_b_slot_ids     = nullptr; // [SB]
    int32_t*       d_b_commit_pos   = nullptr; // [SB]
    int32_t*       d_b_commit_L     = nullptr; // [SB]
    int32_t*       d_dr_pos_base_b  = nullptr; // [SB]
    int32_t*       d_dr_ctx_pos_b   = nullptr; // [4]
    int32_t*       d_dr_tok_ids_b   = nullptr; // [4, 24]
    DrHeadMeta*    d_hm_b           = nullptr; // [4]
    VerifyStepMeta* d_vm_b          = nullptr; // [4]
    int32_t*       d_vout_b         = nullptr; // [4, 32]
    int32_t*       d_recent_hist_b  = nullptr; // [4, 64]
    int32_t*       d_b_draft_toks   = nullptr; // [4, 24]
    int32_t*       d_b_q_ids        = nullptr; // [4, 24, 32]
    double*        d_b_q_probs      = nullptr; // [4, 24, 32]
    int32_t*       d_b_q_lens       = nullptr; // [4, 24]

    // Looped-Qwen4 v2.2 Recurrence Bridge (L12..27 x T passes, zero base weight modification!)
    std::string loop_ckpt_path;
    int loop_passes = 1;
    float loop_cd_omega = 0.0f;
    bool loop_cd_ref_first = true;
    LoopedQwen4Adapter loop_adapter{};
    int eff_loop_passes() const { return (loop_adapter.loaded && loop_adapter.num_passes > 1) ? loop_adapter.num_passes : 1; }
    int num_gdn_slots()   const { return Q4Plan::NUM_GDN_LAYERS  + 12 * (eff_loop_passes() - 1); }
    int num_attn_slots()  const { return Q4Plan::NUM_ATTN_LAYERS +  4 * (eff_loop_passes() - 1); }

    // Per-slot stride helpers (exact match to batched kernels & per-rank TP=1/TP=2 dims!)
    size_t slot_gdn_ssm_elems()    const { return static_cast<size_t>(num_gdn_slots()) * dims().gdn_hv * 128 * 128; }
    size_t slot_gdn_sc_elems()     const { return static_cast<size_t>(num_gdn_slots()) * dims().gdn_hv * 128; }
    size_t slot_gdn_conv_elems()   const { return static_cast<size_t>(num_gdn_slots()) * 3 * dims().gdn_qkv_dim; }
    size_t slot_gdn_cstash_elems() const { return 2ull * num_gdn_slots() * ENG_MAX_SPEC_M * dims().gdn_qkv_dim; }
    size_t slot_gdn_k_elems()      const { return 2ull * num_gdn_slots() * ENG_MAX_SPEC_M * dims().gdn_hk * 128; }
    size_t slot_gdn_vt_elems()     const { return 2ull * num_gdn_slots() * ENG_MAX_SPEC_M * dims().gdn_hv * 128; }
    size_t slot_gdn_dec_elems()    const { return 2ull * num_gdn_slots() * ENG_MAX_SPEC_M * dims().gdn_hv; }
    size_t slot_ple_conv_elems()   const { return 9ull * Q4Plan::HC_HIDDEN; }
    size_t slot_ple_st_gv_elems()  const { return static_cast<size_t>(ENG_MAX_SPEC_M) * Q4Plan::HC_HIDDEN; }
    size_t slot_attn_kv_elems()    const { return static_cast<size_t>(num_attn_slots()) * max_ctx * dims().attn_kv_dim; }
    size_t slot_qsa_k_elems()      const { return static_cast<size_t>(num_attn_slots()) * max_groups * 128; }
    size_t slot_qsa_kq4_elems()    const { return static_cast<size_t>(num_attn_slots()) * max_groups * 4; }
    size_t slot_qsa_ks8_elems()    const { return static_cast<size_t>(num_attn_slots()) * max_groups * 2; }
    size_t slot_qsa_tail_elems()   const { return static_cast<size_t>(num_attn_slots()) * 4 * 128; }
    size_t slot_qsa_stash_elems()  const { return static_cast<size_t>(num_attn_slots()) * ENG_MAX_SPEC_M * 128; }
    size_t slot_dr_kv_elems()      const { return static_cast<size_t>(Q4Plan::DRAFT_NUM_LAYERS) * ENG_DR_RING_CAP * Q4Plan::DRAFT_HKV * 128; }

    // Layer-1 PLE State
    int32_t*       ple_prev_toks = nullptr;     // [2]
    __nv_bfloat16* ple_conv_state = nullptr;    // [9, 8192]
    int32_t*       ple_stash_toks = nullptr;    // [24]
    __nv_bfloat16* ple_stash_gv_norm = nullptr; // [24, 8192]

    // 10L Full-Attn KV & QSA State
    __nv_fp8_e4m3* attn_k_fp8 = nullptr;       // [10, max_ctx, 2, 256]
    __nv_fp8_e4m3* attn_v_fp8 = nullptr;
    __nv_bfloat16* attn_k_bf16 = nullptr;      // [10, max_ctx, 2, 256] (if kv_is_bf16)
    __nv_bfloat16* attn_v_bf16 = nullptr;
    __nv_bfloat16* qsa_k_cache = nullptr;      // [10, max_groups, 128] (only if qsa_k_bf16)
    uint4*         qsa_k_q4 = nullptr;         // [10, max_groups, 4] Stage 3B NVFP4 QSA K (160 MiB @ 1M!)
    uint32_t*      qsa_k_s8 = nullptr;         // [10, max_groups, 2] Stage 3B FP8 scales (20 MiB @ 1M!)
    __nv_bfloat16* qsa_k_tail = nullptr;       // [10, 4, 128]
    __nv_bfloat16* qsa_stash_k = nullptr;      // [10, 24, 128]
    __nv_bfloat16* qsa_tree_extra_k = nullptr; // [24, 6, 128]
    const __nv_bfloat16** d_qsa_k_nw_ptrs = nullptr; // [10]
    float*         qsa_scores = nullptr;       // [ENG_QSA_SCORE_BATCH=64, max_groups] (64 MiB @ 1M!)
    int32_t*       qsa_sel_groups = nullptr;   // [ENG_MAX_PREFILL_CHUNK, 512]
    int32_t*       qsa_n_sel = nullptr;        // [ENG_MAX_PREFILL_CHUNK]
    // Stage 3B Fast 1M QSA Radix + Union Scratch (< 10 MiB total!)
    uint32_t*      d_qsa_hist256 = nullptr;    // [64, 256]
    int32_t*       d_qsa_b0 = nullptr;         // [64]
    uint32_t*      d_qsa_cnts = nullptr;       // [64, 2]
    int32_t*       d_qsa_cand_gt = nullptr;    // [64, 512]
    uint64_t*      d_qsa_cand_eq = nullptr;    // [64, ENG_QSA_EQ_CAP]
    int32_t*       d_qsa_ugroups = nullptr;    // [ENG_MAX_SPEC_M * 512]
    uint64_t*      d_qsa_umasks = nullptr;     // [ENG_MAX_SPEC_M * 512]
    int32_t*       d_qsa_ulen = nullptr;       // [1]
    uint32_t*      d_qsa_loc_sel = nullptr;    // [ENG_MAX_SPEC_M]
    int32_t*       d_pf_ugroups = nullptr;     // [(ENG_MAX_PREFILL_CHUNK / 8) * 4096]
    uint8_t*       d_pf_umasks = nullptr;      // [(ENG_MAX_PREFILL_CHUNK / 8) * 4096]
    int32_t*       d_pf_ulen = nullptr;        // [ENG_MAX_PREFILL_CHUNK / 8]
    uint8_t*       d_pf_loc_mask = nullptr;    // [ENG_MAX_PREFILL_CHUNK]

    // Target Scratch Buffers (sized for ENG_MAX_PREFILL_CHUNK = 1024)
    int32_t*       d_tok_ids = nullptr;        // [1024]
    int32_t*       d_pos_base = nullptr;       // [1]
    PendingGdnCommit* d_pending_gdn = nullptr; // [1]
    int32_t*       d_pending_path = nullptr;   // [24] (Stage 3A C=1 lazy GDN tree path!)
    int32_t*       d_commit_path = nullptr;    // [24]
    __nv_bfloat16* h_buf = nullptr;            // [1024, 8192]
    __nv_bfloat16* hn_buf = nullptr;           // [1024, 8192]
    __nv_fp8_e4m3* hn_fp8 = nullptr;           // [1024, 8192]
    __half2*       hn_h2 = nullptr;            // [24, 4096]
    float*         hn_sc = nullptr;            // [24]
    float*         hn_sc4 = nullptr;           // [24, 4] (Stage 3A HC Mega-Fusion C per-stream scales!)
    float*         hc_down_part = nullptr;     // [16, MS, 256] (sm_120a 16-split HC L2 partials!)
    float*         hc_inj_part = nullptr;      // [16, MS, 4]
    float*         dense_sk3_part = nullptr;   // [3, 24, 2048] (sm_120a 192-CTA Split-K=3 dense out!)
    float*         sh_down_f32 = nullptr;      // [24, 2048] (sm_120a overlapped Shared out!)
    __nv_bfloat16* hc_low = nullptr;           // [1024, 256]
    __nv_fp8_e4m3* hc_low_fp8 = nullptr;       // [1024, 256]
    __half2*       hc_low_h2 = nullptr;        // [24, 128]
    float*         hc_low_sc = nullptr;        // [24]
    __nv_bfloat16* hc_up = nullptr;            // [1024, 8192]
    __nv_bfloat16* hc_inj = nullptr;           // [1024, 4]
    __nv_bfloat16* x_buf = nullptr;            // [1024, 2048]
    __nv_fp8_e4m3* x_fp8 = nullptr;            // [1024, 2048]
    __half2*       x_h2 = nullptr;             // [1024, 1024]
    float*         x_sc = nullptr;             // [1024]
    __half2*       x_had_h2 = nullptr;         // [24, 1024]
    float*         x_had_sc = nullptr;         // [24]
    __nv_bfloat16* y_buf = nullptr;            // [1024, 2048]

    // Layer-1 PLE scratch
    __nv_bfloat16* ple_emb = nullptr;          // [1024, 2048]
    __nv_bfloat16* ple_key = nullptr;          // [1024, 8192]
    __nv_bfloat16* ple_val = nullptr;          // [1024, 2048]
    __nv_bfloat16* ple_kv_out = nullptr;       // [24, 10240] (Stage 3A fused NVFP4 PLE key||val!)
    __nv_bfloat16* ple_gv = nullptr;           // [1024, 8192]
    __nv_bfloat16* ple_gv_norm = nullptr;      // [1024, 8192]

    // GDN scratch
    __nv_bfloat16* gdn_qkvz = nullptr;         // [1024, 12288]
    float*         gdn_ba = nullptr;           // [1024, 64]
    __nv_bfloat16* gdn_conv_out = nullptr;     // [1024, 8192]
    __nv_bfloat16* gdn_out = nullptr;          // [1024, 4096]
    float*         gdn_sum_sq = nullptr;       // [1024, 32, 8]
    __nv_fp8_e4m3* gdn_norm_fp8 = nullptr;     // [1024, 4096]
    __half2*       gdn_norm_h2 = nullptr;      // [24, 2048]

    // Full-Attn scratch
    __nv_bfloat16* attn_qkv = nullptr;         // [1024, 9216]
    __nv_bfloat16* attn_q = nullptr;           // [1024, 4096]
    __nv_bfloat16* attn_gate = nullptr;        // [1024, 4096]
    __nv_bfloat16* attn_out_bf16 = nullptr;    // [1024, 4096]
    __nv_fp8_e4m3* attn_out_fp8 = nullptr;     // [1024, 4096]
    __half2*       attn_out_h2 = nullptr;      // [24, 2048]
    __nv_bfloat16* qsa_qk_raw = nullptr;       // [1024, 640]
    __nv_bfloat16* qsa_q = nullptr;            // [1024, 512]
    float*         attn_part_o = nullptr;      // [24, 16, 32, 256]
    float*         attn_part_m = nullptr;      // [24, 16, 32]
    float*         attn_part_l = nullptr;      // [24, 16, 32]

    // MoE + Shared scratch
    float*         router_out = nullptr;       // [1024, 272]
    int32_t*       topk_ids = nullptr;         // [1024, 8]
    float*         topk_wts = nullptr;         // [1024, 8]
    float*         sh_gate_sig = nullptr;      // [1024]
    int32_t*       moe_active_exps = nullptr;  // [256]
    int32_t*       moe_active_offs = nullptr;  // [256]
    int32_t*       moe_num_active = nullptr;   // [1]
    int32_t*       moe_hero_exps = nullptr;    // [256] Bindless compact Hero active experts
    int32_t*       moe_hero_offs = nullptr;    // [256]
    int32_t*       moe_hero_num  = nullptr;    // [1]
    int32_t*       moe_tail_exps = nullptr;    // [256] Bindless compact Tail active experts
    int32_t*       moe_tail_offs = nullptr;    // [256]
    int32_t*       moe_tail_num  = nullptr;    // [1]
    int32_t*       moe_exp_counts = nullptr;   // [256]
    int32_t*       moe_exp_toks = nullptr;     // [1024 * 8]
    int32_t*       moe_exp_slots = nullptr;    // [1024 * 8]
    float*         moe_exp_wts = nullptr;      // [1024 * 8]
    float*         moe_inter = nullptr;        // [1024 * 8, 512]
    uint32_t*      x_mxf4_q = nullptr;         // [MP, 256] sm_120a native mxf4nvf4 MoE activations
    uint32_t*      x_mxf4_s = nullptr;         // [MP, 32]
    float*         x_mxf4_sc = nullptr;        // [MP]
    uint32_t*      moe_inter_mxf4_q = nullptr; // [MP * 8, 64]
    uint32_t*      moe_inter_mxf4_s = nullptr; // [MP * 8, 8]
    __half2*       moe_inter_had_h2 = nullptr; // [1024 * 8, 256] (Single-pass pre-rotated Had-64 for M > 24 QTIP W2!)
    float*         moe_inter_amax = nullptr;   // [1024 * 8]
    MoePfTile*     d_moe_pf_tiles = nullptr;   // [(MP * 8)/64 + 512] V5.8.7 Flattened QTIP Prefill Tile Worklist!
    float*         d_batch_exp_mass = nullptr; // [256] ALDRISE Batch-LOD C=64 mass accumulator
    float*         d_sam_rt_escore = nullptr;  // [256] Engine V5.4 Multi-CTA SAM Router
    int32_t*       d_sam_rt_ecnt = nullptr;    // [256]
    uint8_t*       d_sam_rt_keep = nullptr;    // [256]
    int32_t*       d_sam_rt_kept_list = nullptr; // [64]
    int32_t*       d_sam_rt_nkept = nullptr;   // [1]
    uint8_t*       d_batch_exp_keep = nullptr; // [256] ALDRISE Batch-LOD C=64 kept expert mask
    uint8_t*       moe_exp_hero_mask = nullptr;// [256] ALDRISE Anisotropic Mipmap: 1=MIP-0 Hero (QTIP), 0=MIP-2 Tail (2-bit)!
    __nv_bfloat16* moe_slot_out = nullptr;     // [1024, 8, 2048]
    __nv_bfloat16* sh_gu_bf16 = nullptr;       // [1024, 1024]
    __nv_bfloat16* sh_act_bf16 = nullptr;      // [1024, 512]
    __nv_fp8_e4m3* sh_act_fp8 = nullptr;       // [1024, 512] (Fast large-M FP8 Shared Expert!)
    __nv_bfloat16* sh_down_bf16 = nullptr;     // [1024, 2048]
    float*         sh_part = nullptr;          // [1024, 4, 1024]
    float*         sh_inter = nullptr;         // [1024, 512]
    float*         sh_blk_amax = nullptr;      // [1024, 32]
    float*         sh_s1_part = nullptr;       // [4, 24, 1024] (Stage 3A Shared Split-K=4 L2 partials!)
    float*         sh_act_sc = nullptr;        // [1024] V5.8 per-row dynamic FP8 scale for Shared Expert SwiGLU!
    GdnWy64Scratch wy64_scr;                   // V5.8 Chunk-64 WY Ozaki Tensor-Core GDN Prefill Scratch
    __half2*       sh_had_h2 = nullptr;        // [24, 256] (Stage 3A Single-Pass Had-64!)
    float*         sh_had_sc = nullptr;        // [24]
    float*         d_tok_reach = nullptr;      // [24]

    // lm_head scratch
    unsigned long long* d_top1_packed = nullptr; // [24]
    uint64_t*      d_lm_cta_top32 = nullptr;     // [24, 240, 32]
    int32_t*       d_lm_cand_ids = nullptr;      // [24, 128]
    float*         d_lm_cand_vals = nullptr;     // [24, 128]
    uint64_t*      d_lm_top32_u64 = nullptr;     // [24, 32]
    uint64_t*      d_lm_gathered_top32_u64 = nullptr; // [2, 24, 32] (TP=2 RDMA AllGather U64!)
    float*         d_lm_full_logits = nullptr;   // [24, vocab_local]
    const uint64_t* lm_top32_dist_ptr() const {
        return (tp_size == 2) ? d_lm_gathered_top32_u64 : d_lm_top32_u64;
    }

    // Verification scratch (T>0 exact Block/Leviathan/UBTree)
    int32_t*       d_p_ids = nullptr;          // [24, 32]
    double*        d_p_probs = nullptr;        // [24, 32]
    int32_t*       d_p_lens = nullptr;         // [24]
    float*         d_p_logits = nullptr;       // [24, 32]
    float*         d_p_ent = nullptr;          // [24]
    int32_t*       d_vout = nullptr;           // [32]
    float*         d_dr_conf_probs = nullptr;  // [MS] V5.6 temperature-invariant drafter confidence!
    float*         d_dr_res_gain = nullptr;    // [MS] V5.9.1-RH decoupled-temp residual fork gain!
    int32_t*       d_vl1_src_row = nullptr;    // [MP] Wave A4 VL1 router source row index!
    int32_t*       d_vl1_k_cap = nullptr;      // [ENG_MAX_BATCH] Wave A4 VL1 0-TV device draft cutoff!
    VerifyStepMeta* d_vm = nullptr;            // [1]

    // 5L GQA-8 DFlash2 Drafter buffers (Stage 3A: Exact BF16 SWA=2048 circular ring KV = 10 MiB constant @ 1M!)
    __nv_bfloat16* tap_feats = nullptr;        // [1024, 10240]
    __half2*       tap_had_h2 = nullptr;       // [24, 5120] (Stage 3A 3-bit fc_w_q3 pre-rot!)
    __half2*       dr_fc_had_h2 = nullptr;     // [24, 1024] (Stage 3A 3-bit w_qkv_q3 KV pre-rot!)
    __nv_bfloat16* dr_k_ctx = nullptr;         // [5, 2048, 2, 128] BF16 circular ring!
    __nv_bfloat16* dr_v_ctx = nullptr;
    __nv_bfloat16* dr_k_blk = nullptr;         // [24, 2, 128] BF16
    __nv_bfloat16* dr_v_blk = nullptr;
    int32_t*       d_dr_pos_base = nullptr;    // [1]
    int32_t*       d_dr_ctx_pos = nullptr;     // [1]
    int32_t*       d_dr_tok_ids = nullptr;     // [24]
    __nv_bfloat16* dr_fc_out = nullptr;        // [1024, 2048]
    __nv_bfloat16* dr_x = nullptr;             // [MB, 2048]
    __nv_fp8_e4m3* dr_x_fp8 = nullptr;         // [MB, 2048]
    __nv_bfloat16* dr_norm = nullptr;          // [MB, 2048]
    __nv_bfloat16* dr_conv_dyn = nullptr;      // [24, 512]
    __nv_bfloat16* dr_conv_out = nullptr;      // [24, 2048]
    __nv_fp8_e4m3* dr_conv_fp8 = nullptr;      // [24, 2048]
    __half2*       dr_conv_h2 = nullptr;       // [24, 1024]
    float*         dr_conv_sc = nullptr;       // [24]
    __nv_bfloat16* dr_qkv = nullptr;           // [1024, 2560]
    __nv_bfloat16* dr_q = nullptr;             // [24, 2048]
    float*         dr_part_o = nullptr;        // [24, 16, 16, 128]
    float*         dr_part_m = nullptr;        // [24, 16, 16]
    float*         dr_part_l = nullptr;        // [24, 16, 16]
    __nv_bfloat16* dr_attn_out = nullptr;      // [24, 2048]
    __nv_fp8_e4m3* dr_attn_fp8 = nullptr;      // [24, 2048]
    __half2*       dr_attn_h2 = nullptr;       // [24, 1024]
    float*         dr_attn_sc = nullptr;       // [24]
    __nv_bfloat16* dr_gu = nullptr;            // [24, 12288]
    __nv_bfloat16* dr_act = nullptr;           // [24, 6144]
    __nv_fp8_e4m3* dr_act_fp8 = nullptr;       // [24, 6144]
    __half2*       dr_act_h2 = nullptr;        // [24, 3072]
    float*         dr_act_sc = nullptr;        // [24]
    __nv_bfloat16* dr_sub_out = nullptr;       // [24, 2048]
    DrHeadMeta*    d_hm = nullptr;             // [1]
    int32_t*       dr_cand_ids = nullptr;      // [8, 16]
    float*         dr_cand_unary = nullptr;    // [8, 16]
    __nv_bfloat16* dr_hproj = nullptr;         // [8, 256]
    float*         dr_edge_lprobs = nullptr;   // [8, 16, 16]
    int32_t*       d_draft_toks = nullptr;     // [24]
    int32_t*       d_tree_parent = nullptr;    // [24]
    int32_t*       d_tree_depth = nullptr;     // [ENG_MAX_SPEC_M]
    uint64_t*      d_tree_anc_mask = nullptr;  // [ENG_MAX_SPEC_M]
    int32_t*       d_tree_fork_slot = nullptr; // [24]
    int32_t*       d_tree_is_branch = nullptr; // [24]
    int32_t*       d_q_ids = nullptr;          // [24, 32]
    double*        d_q_probs = nullptr;        // [24, 32]
    int32_t*       d_q_lens = nullptr;         // [24]
    float*         d_dr_top1_probs = nullptr;  // [24]
    // Stage 3C: ALDRISE Q4-DSpark-16 + WideEngram-56 + INT8 DP4A Markov scratch (~10 MiB total!)
    __half2*       tap_hc4_had_h2 = nullptr;   // [24, 4096]
    __nv_bfloat16* dr_hc4_out = nullptr;       // [MP, 2048]
    __nv_bfloat16* d_ds_base_bf16 = nullptr;   // [24, 32768]
    float*         d_ds_hp = nullptr;          // [24, 256]
    float*         d_ds_q34 = nullptr;         // [24, 64]
    float*         d_ds_q56 = nullptr;         // [24, 64]
    int32_t*       d_ds_hist_init = nullptr;   // [5]
    int32_t*       d_ds_hist_cur = nullptr;    // [5]
    int8_t*        d_ds_ei8 = nullptr;         // [SB, 256]
    __nv_fp8_e4m3* d_ds_efp8 = nullptr;        // [SB, 256] (Increment C3 FP8 TC Markov!)
    __nv_bfloat16* d_ds_mk_bf16 = nullptr;     // [SB, 32768] (Increment C3 FP8 TC Markov output!)
    float*         d_ds_esc = nullptr;         // [SB]
    int32_t*       d_ds_blk_ids = nullptr;     // [128, 8]
    float*         d_ds_blk_vals = nullptr;    // [128, 8]
    float*         d_ds_blk_max = nullptr;     // [128]
    float*         d_ds_blk_sum = nullptr;     // [128]
    float*         d_ds_cand_lprobs = nullptr; // [24, 32]
    int32_t*       d_ds_cand_sub_ids = nullptr;// [24, 32]
    int32_t*       d_ds_spine_pick = nullptr;  // [24]

    // CUDA Graph caches (keyed by (M, is_qsa, is_tree, is_stoch, lm_mode))
    std::unordered_map<uint64_t, CapturedGraph> target_graphs;
    std::unordered_map<uint64_t, CapturedGraph> drafter_graphs;
    std::unordered_map<uint64_t, CapturedGraph> verify_graphs;
    std::unordered_map<uint64_t, CapturedGraph> post_commit_graphs;

    template <typename T>
    static void alloc_dev(T** ptr, size_t count) {
        ENG_CUDA_CHECK(cudaMalloc(ptr, count * sizeof(T)));
    }

    void init_runtime() {
        ENG_CUDA_CHECK(cudaSetDevice(0));
        ENG_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        ENG_CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking));
        ENG_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_fork, cudaEventDisableTiming));
        ENG_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_join, cudaEventDisableTiming));
        ENG_CUBLAS_CHECK(cublasLtCreate(&lt.lt));
        lt.ws_bytes = 32ull * 1024 * 1024;
        ENG_CUDA_CHECK(cudaMalloc(&lt.ws, lt.ws_bytes));
        ENG_CUDA_CHECK(cudaMalloc(&lt.d_one, sizeof(float)));
        float one = 1.0f;
        ENG_CUDA_CHECK(cudaMemcpy(lt.d_one, &one, sizeof(float), cudaMemcpyHostToDevice));
        ENG_CUDA_CHECK(cudaMallocHost(&h_pin, sizeof(PinnedStepBuf)));
        memset(h_pin, 0, sizeof(PinnedStepBuf));

        if (!loop_ckpt_path.empty() && loop_passes > 1) {
            if (!loop_adapter.load(loop_ckpt_path, loop_passes, ENG_MAX_PREFILL_CHUNK, loop_cd_omega, loop_cd_ref_first)) {
                fprintf(stderr, "[q4_engine] FATAL: failed to load Looped-Qwen4 checkpoint %s\n", loop_ckpt_path.c_str());
                exit(1);
            }
        }
        {
            const int64_t n_gdn_s  = static_cast<int64_t>(num_gdn_slots());
            const int64_t n_attn_s = static_cast<int64_t>(num_attn_slots());
            ENG_CUDA_CHECK(cudaMemcpyToSymbol(c_num_gdn_slots,  &n_gdn_s,  sizeof(int64_t)));
            ENG_CUDA_CHECK(cudaMemcpyToSymbol(c_num_attn_slots, &n_attn_s, sizeof(int64_t)));
        }

        if (moe_sam_ecap > 0 && !unsafe_raw_sam_ecap) {
            if (moe_ecap_coalesce == 0 || moe_hero_ecap_prot < 1) {
                fprintf(stderr, "[q4_engine] V5.8 Safety Guard (BUG-2 fix): --moe-sam-ecap %d auto-enabled --moe-ecap-coalesce --moe-hero-ecap-prot %d!\n",
                        moe_sam_ecap, std::max(1, moe_hero_ecap_prot));
            }
            moe_ecap_coalesce = 1;
            moe_hero_ecap_prot = std::max(1, moe_hero_ecap_prot);
        }
        max_batch = std::max(1, std::min(ENG_MAX_BATCH, max_batch));
        if (max_batch > 1 && kv_is_bf16) {
            fprintf(stderr, "[q4_engine] WARNING: --max-batch > 1 uses FP8 KV cache; overriding --kv-dtype to fp8\n");
            kv_is_bf16 = false;
        }
        max_groups = (max_ctx + 3) / 4;
        const size_t MP = ENG_MAX_PREFILL_CHUNK;
        const size_t MS = ENG_MAX_SPEC_M;
        const size_t SB = static_cast<size_t>(max_batch);
        const size_t MB_PER_STREAM = (batch_mb_override > 0) ? static_cast<size_t>(batch_mb_override) : (drafter.loaded ? 8ull : 1ull);
        const size_t MB = std::min<size_t>(MP, std::max<size_t>(MS, SB * std::max<size_t>(1ull, MB_PER_STREAM)));

        // GDN state & stash (per-slot strided for max_batch = 1..64!)
        if (gdn_state_int8) {
            gdn_state_fp16 = false;
            prefix_cache.enabled = false;
            alloc_dev(&gdn_ssm_state_i8,   SB * slot_gdn_ssm_elems());
            alloc_dev(&gdn_ssm_scales_f16, SB * slot_gdn_sc_elems());
            alloc_dev(&gdn_stash_k_bf16,   SB * slot_gdn_k_elems());
            alloc_dev(&gdn_stash_vt_bf16,  SB * slot_gdn_vt_elems());
        } else if (gdn_state_fp16) {
            alloc_dev(&gdn_ssm_state_f16,  SB * slot_gdn_ssm_elems());
            alloc_dev(&gdn_ssm_scales_f16, SB * slot_gdn_sc_elems());
            alloc_dev(&gdn_stash_k_bf16,   SB * slot_gdn_k_elems());
            alloc_dev(&gdn_stash_vt_bf16,  SB * slot_gdn_vt_elems());
        } else {
            alloc_dev(&gdn_ssm_state, SB * slot_gdn_ssm_elems());
            alloc_dev(&gdn_stash_k,   SB * slot_gdn_k_elems());
            alloc_dev(&gdn_stash_vt,  SB * slot_gdn_vt_elems());
        }
        alloc_dev(&gdn_conv_state,  SB * slot_gdn_conv_elems());
        alloc_dev(&gdn_conv_stash,  SB * slot_gdn_cstash_elems());
        alloc_dev(&gdn_stash_dec,   SB * slot_gdn_dec_elems());
        alloc_dev(&gdn_tree_snap,   8ull * Q4Plan::GDN_HV * 128 * 128);
        alloc_dev(&gdn_tree_snap_s, 8ull * Q4Plan::GDN_HV * 128);

        // TreeWY GDN scratch (Ozaki 3-Term FP16 OR Single-MMA FP16 + INT8 state, M <= ENG_MAX_TREEWY_M = 32!)
        if (enable_gdn_treewy) {
            const size_t TW = ENG_MAX_TREEWY_M;
            alloc_dev(&tw_kq_hi, SB * Q4Plan::GDN_HK * 2 * TW * 64);
            alloc_dev(&tw_kq_lo, SB * Q4Plan::GDN_HK * 2 * TW * 64);
            alloc_dev(&tw_gkk,   SB * Q4Plan::GDN_HK * TW * TW);
            alloc_dev(&tw_gkq,   SB * Q4Plan::GDN_HK * TW * TW);
            alloc_dev(&tw_ell,   SB * Q4Plan::GDN_HV * TW);
            alloc_dev(&tw_beta,  SB * Q4Plan::GDN_HV * TW);
            alloc_dev(&tw_ab,    SB * Q4Plan::GDN_HV * 2 * TW * 128);
            alloc_dev(&tw_anc,   TW);
            fprintf(stderr, "[q4_engine] %s TreeWY GDN active (state_int8=%d, state_fp16=%d, max_batch=%d)\n",
                    gdn_state_int8 ? "Single-MMA FP16 TC + INT8-State" : "Ozaki 3-Term FP16 TC",
                    gdn_state_int8 ? 1 : 0, gdn_state_fp16 ? 1 : 0, max_batch);
        } else if (gdn_state_int8) {
            fprintf(stderr, "[q4_engine] Per-Row Scaled INT8 GDN SSM state active (max_batch=%d)\n", max_batch);
        } else if (gdn_state_fp16) {
            fprintf(stderr, "[q4_engine] Block-Scaled FP16 GDN SSM state active (max_batch=%d)\n", max_batch);
        }

        // PLE state (per-slot strided)
        alloc_dev(&ple_prev_toks,     SB * 2);
        alloc_dev(&ple_conv_state,    SB * slot_ple_conv_elems());
        alloc_dev(&ple_stash_toks,    SB * MS);
        alloc_dev(&ple_stash_gv_norm, SB * slot_ple_st_gv_elems());

        // Full-Attn KV & QSA state (per-slot strided)
        const size_t kv_elems = SB * slot_attn_kv_elems();
        if (kv_is_bf16) {
            alloc_dev(&attn_k_bf16, kv_elems);
            alloc_dev(&attn_v_bf16, kv_elems);
        } else {
            alloc_dev(&attn_k_fp8, kv_elems);
            alloc_dev(&attn_v_fp8, kv_elems);
        }
        if (qsa_k_bf16) {
            alloc_dev(&qsa_k_cache,  SB * slot_qsa_k_elems());
        } else {
            alloc_dev(&qsa_k_q4,     SB * slot_qsa_kq4_elems());
            alloc_dev(&qsa_k_s8,     SB * slot_qsa_ks8_elems());
        }
        alloc_dev(&qsa_k_tail,       SB * slot_qsa_tail_elems());
        alloc_dev(&qsa_stash_k,      SB * slot_qsa_stash_elems());

        // Continuous Batching scratch (B=1..max_batch)
        alloc_dev(&d_bmeta, 1);
        alloc_dev(&d_b_slot_ids,    SB);
        alloc_dev(&d_b_commit_pos,  SB);
        alloc_dev(&d_b_commit_L,    SB);
        alloc_dev(&d_dr_pos_base_b, SB);
        alloc_dev(&d_dr_ctx_pos_b,  SB);
        alloc_dev(&d_dr_tok_ids_b,  SB * MS);
        alloc_dev(&d_hm_b,          SB);
        alloc_dev(&d_vm_b,          SB);
        alloc_dev(&d_vout_b,        SB * 32);
        alloc_dev(&d_recent_hist_b, SB * 64);
        alloc_dev(&d_b_draft_toks,  SB * MS);
        alloc_dev(&d_b_q_ids,       SB * MS * 32);
        alloc_dev(&d_b_q_probs,     SB * MS * 32);
        alloc_dev(&d_b_q_lens,      SB * MS);
        if (max_batch > 1) {
            fprintf(stderr, "[q4_engine] Stage 2D Continuous Batching active: max_batch=%d (ecap_b2=%d, b3=%d, b4=%d, outer_add=%d)\n",
                    max_batch, moe_batch_ecap_b2, moe_batch_ecap_b3, moe_batch_ecap_b4, moe_batch_outer_add);
        }
        alloc_dev(&qsa_tree_extra_k, MS * 6 * 128);
        alloc_dev(&d_qsa_k_nw_ptrs,  num_attn_slots());
        {
            std::vector<const __nv_bfloat16*> h_k_nw;
            h_k_nw.reserve(num_attn_slots());
            const int T_lp = eff_loop_passes();
            const int c_end = (T_lp > 1) ? LoopedQwen4Adapter::CORE_END : Q4Plan::NUM_LAYERS;
            for (int l = 0; l < c_end; ++l) {
                if (target.layers[l].is_full_attn) h_k_nw.push_back(target.layers[l].qsa_k_norm_w);
            }
            for (int p = 1; p < T_lp; ++p) {
                for (int l = LoopedQwen4Adapter::CORE_START; l < LoopedQwen4Adapter::CORE_END; ++l) {
                    if (target.layers[l].is_full_attn) h_k_nw.push_back(target.layers[l].qsa_k_norm_w);
                }
            }
            if (T_lp > 1) {
                for (int l = LoopedQwen4Adapter::CORE_END; l < Q4Plan::NUM_LAYERS; ++l) {
                    if (target.layers[l].is_full_attn) h_k_nw.push_back(target.layers[l].qsa_k_norm_w);
                }
            }
            ENG_CUDA_CHECK(cudaMemcpy(d_qsa_k_nw_ptrs, h_k_nw.data(), h_k_nw.size() * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice));
        }
        const size_t QS_B = (max_batch > 1) ? std::max<size_t>(ENG_QSA_SCORE_BATCH, MB) : static_cast<size_t>(ENG_QSA_SCORE_BATCH);
        alloc_dev(&qsa_scores,     QS_B * max_groups);
        alloc_dev(&qsa_sel_groups, MP * Q4Plan::QSA_GROUP_BUDGET);
        alloc_dev(&qsa_n_sel,      MP);
        // Stage 3B Fast 1M QSA Radix + Union Scratch (< 10 MiB total!)
        alloc_dev(&d_qsa_hist256,  static_cast<size_t>(ENG_QSA_SCORE_BATCH) * 256);
        alloc_dev(&d_qsa_b0,       static_cast<size_t>(ENG_QSA_SCORE_BATCH));
        alloc_dev(&d_qsa_cnts,     static_cast<size_t>(ENG_QSA_SCORE_BATCH) * 2);
        alloc_dev(&d_qsa_cand_gt,  static_cast<size_t>(ENG_QSA_SCORE_BATCH) * Q4Plan::QSA_GROUP_BUDGET);
        alloc_dev(&d_qsa_cand_eq,  static_cast<size_t>(ENG_QSA_SCORE_BATCH) * ENG_QSA_EQ_CAP);
        alloc_dev(&d_qsa_ugroups,  MS * Q4Plan::QSA_GROUP_BUDGET);
        alloc_dev(&d_qsa_umasks,   MS * Q4Plan::QSA_GROUP_BUDGET);
        alloc_dev(&d_qsa_ulen,     1);
        alloc_dev(&d_qsa_loc_sel,  MS);
        const size_t pf_blks   = (MP + 7) / 8;
        const size_t pf_blks16 = (MP + 15) / 16;
        alloc_dev(&d_pf_ugroups,   std::max(pf_blks * 4096, pf_blks16 * 8192));
        alloc_dev(&d_pf_umasks,    std::max(pf_blks * 4096, pf_blks16 * 8192 * sizeof(uint16_t)));
        alloc_dev(&d_pf_ulen,      pf_blks);
        alloc_dev(&d_pf_loc_mask,  MP);
        ENG_CUDA_CHECK(cudaFuncSetAttribute(
            q4_attn_qsa_union_fp8_tc_splitk_k<3>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            ENG_MP3_DYN_SMEM_BYTES));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(
            q4_qsa_union_merge_k,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<size_t>(48) * Q4Plan::QSA_GROUP_BUDGET * sizeof(int32_t)));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(
            moe_router_topk_and_buckets_fused_k,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<size_t>(128) * 256 * sizeof(__half)));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(
            q4_attn_qsa_prefill_union_fp8_tc_k,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100));
        ENG_CUDA_CHECK(cudaFuncSetAttribute(
            q4_attn_qsa_prefill_union16_fp8_tc_k,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100));
        if (ENG_U16_DYN_SMEM_BYTES > 0) {
            ENG_CUDA_CHECK(cudaFuncSetAttribute(
                q4_attn_qsa_prefill_union16_fp8_tc_k,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                ENG_U16_DYN_SMEM_BYTES));
        }
        ENG_CUDA_CHECK(cudaFuncSetAttribute(
            q4_hc_combine_norm_winj_pf_k,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100));
        if (prefix_cache.enabled) {
            Q4SnapBlobPool::prewarm(4);
        }
        fprintf(stderr, "[q4_engine] Stage 3B 1M QSA active: qsa_k=%s (%.1f MiB @ ctx=%d), qsa_scores=%.1f MiB, prefill_chunk=%d\n",
                qsa_k_bf16 ? "bf16" : "nvfp4",
                qsa_k_bf16 ? (slot_qsa_k_elems() * 2.0 / (1024.0 * 1024.0))
                           : ((slot_qsa_kq4_elems() * 16.0 + slot_qsa_ks8_elems() * 4.0) / (1024.0 * 1024.0)),
                max_ctx, (QS_B * max_groups * 4.0) / (1024.0 * 1024.0), prefill_chunk);

        // Target scratch
        alloc_dev(&d_tok_ids, MP);
        alloc_dev(&d_pos_base, 1);
        alloc_dev(&d_pending_gdn, 1);
        alloc_dev(&d_pending_path, MS);
        alloc_dev(&d_commit_path, MS);
        alloc_dev(&h_buf, MP * 8192);
        alloc_dev(&hn_buf, MP * 8192);
        alloc_dev(&hn_fp8, MP * 8192);
        alloc_dev(&hn_h2, MS * 4096);
        alloc_dev(&hn_sc, MS);
        alloc_dev(&hn_sc4, MS * 4);
        alloc_dev(&hc_down_part, 16 * MS * 256);
        alloc_dev(&hc_inj_part, 16 * MS * 4);
        alloc_dev(&dense_sk3_part, 4 * 24 * 2048);
        alloc_dev(&sh_down_f32, 24 * 2048);
        alloc_dev(&hc_low, MP * 256);
        alloc_dev(&hc_low_fp8, MP * 256);
        alloc_dev(&hc_low_h2, MP * 128);
        alloc_dev(&hc_low_sc, MP);
        alloc_dev(&hc_up, MP * 8192);
        alloc_dev(&hc_inj, MP * 4);
        alloc_dev(&x_buf, MP * 2048);
        alloc_dev(&x_fp8, MP * 2048);
        alloc_dev(&x_h2, MP * 1024);
        alloc_dev(&x_sc, MP);
        alloc_dev(&x_had_h2, MP * 1024);
        alloc_dev(&x_had_sc, MP);
        alloc_dev(&y_buf, MP * 2048);

        alloc_dev(&ple_emb, MP * 2048);
        alloc_dev(&ple_key, MP * 8192);
        alloc_dev(&ple_val, MP * 2048);
        alloc_dev(&ple_kv_out, MS * 10240);
        alloc_dev(&ple_gv, MP * 8192);
        alloc_dev(&ple_gv_norm, MP * 8192);

        alloc_dev(&gdn_qkvz, MP * 12288);
        alloc_dev(&gdn_ba, MP * 64);
        alloc_dev(&gdn_conv_out, MP * 8192);
        alloc_dev(&gdn_out, MP * 4096);
        alloc_dev(&gdn_sum_sq, MP * 32 * 8);
        alloc_dev(&gdn_norm_fp8, MP * 4096);
        alloc_dev(&gdn_norm_h2, MS * 2048);

        alloc_dev(&attn_qkv, MP * 9216);
        alloc_dev(&attn_q, MP * 4096);
        alloc_dev(&attn_gate, MP * 4096);
        alloc_dev(&attn_out_bf16, MP * 4096);
        alloc_dev(&attn_out_fp8, MP * 4096);
        alloc_dev(&attn_out_h2, MS * 2048);
        alloc_dev(&qsa_qk_raw, MP * 640);
        alloc_dev(&qsa_q, MP * 512);
        alloc_dev(&attn_part_o, MB * 16 * ENG_ATTN_SPLIT_K * 256);
        alloc_dev(&attn_part_m, MB * 16 * ENG_ATTN_SPLIT_K);
        alloc_dev(&attn_part_l, MB * 16 * ENG_ATTN_SPLIT_K);

        alloc_dev(&router_out, MP * 272);
        alloc_dev(&topk_ids, MP * 8);
        alloc_dev(&topk_wts, MP * 8);
        alloc_dev(&sh_gate_sig, MP);
        alloc_dev(&moe_active_exps, 256);
        alloc_dev(&moe_active_offs, 256);
        alloc_dev(&moe_num_active, 1);
        alloc_dev(&moe_hero_exps, 256);
        alloc_dev(&moe_hero_offs, 256);
        alloc_dev(&moe_hero_num, 1);
        alloc_dev(&moe_tail_exps, 256);
        alloc_dev(&moe_tail_offs, 256);
        alloc_dev(&moe_tail_num, 1);
        alloc_dev(&moe_exp_counts, 256);
        alloc_dev(&moe_exp_toks, MP * 8);
        alloc_dev(&moe_exp_slots, MP * 8);
        alloc_dev(&moe_exp_wts, MP * 8);
        alloc_dev(&moe_inter, MP * 8 * 512);
        alloc_dev(&x_mxf4_q, MP * 256);
        alloc_dev(&x_mxf4_s, MP * 32);
        alloc_dev(&x_mxf4_sc, MP);
        alloc_dev(&moe_inter_mxf4_q, MP * 8 * 64);
        alloc_dev(&moe_inter_mxf4_s, MP * 8 * 8);
        alloc_dev(&moe_inter_had_h2, MP * 8 * 256);
        alloc_dev(&moe_inter_amax, MP * 8);
        alloc_dev(&d_batch_exp_mass, 256);
        alloc_dev(&d_sam_rt_escore, 256);
        alloc_dev(&d_sam_rt_ecnt, 256);
        alloc_dev(&d_sam_rt_keep, 256);
        alloc_dev(&d_sam_rt_kept_list, 64);
        alloc_dev(&d_sam_rt_nkept, 1);
        if (l2_pin) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 2ull * 1024 * 1024);
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = static_cast<void*>(moe_inter);
            attr.accessPolicyWindow.num_bytes = 2ull * 1024 * 1024;
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
            cudaStreamSetAttribute(aux_stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        alloc_dev(&d_batch_exp_keep, 256);
        alloc_dev(&moe_exp_hero_mask, 256);
        alloc_dev(&d_moe_pf_tiles, (MP * 8) / 64 + 512);
        ENG_CUDA_CHECK(cudaMemset(d_batch_exp_mass, 0, 256 * sizeof(float)));
        ENG_CUDA_CHECK(cudaMemset(d_sam_rt_escore, 0, 256 * sizeof(float)));
        ENG_CUDA_CHECK(cudaMemset(d_sam_rt_ecnt, 0, 256 * sizeof(int32_t)));
        ENG_CUDA_CHECK(cudaMemset(d_sam_rt_keep, 0, 256 * sizeof(uint8_t)));
        ENG_CUDA_CHECK(cudaMemset(d_sam_rt_kept_list, 0, 64 * sizeof(int32_t)));
        ENG_CUDA_CHECK(cudaMemset(d_sam_rt_nkept, 0, sizeof(int32_t)));
        ENG_CUDA_CHECK(cudaMemset(d_batch_exp_keep, 1, 256 * sizeof(uint8_t)));
        ENG_CUDA_CHECK(cudaMemset(moe_exp_hero_mask, 1, 256 * sizeof(uint8_t)));
        alloc_dev(&moe_slot_out, MP * 8 * 2048);
        alloc_dev(&sh_gu_bf16, MP * 1024);
        alloc_dev(&sh_act_bf16, MP * 512);
        alloc_dev(&sh_act_fp8, MP * 512);
        alloc_dev(&sh_down_bf16, MP * 2048);
        alloc_dev(&sh_part, MP * 4 * 1024);
        alloc_dev(&sh_inter, MP * 512);
        alloc_dev(&sh_blk_amax, MP * 32);
        alloc_dev(&sh_s1_part, 4 * MS * 1024);
        alloc_dev(&sh_act_sc, MP);
        wy64_scr.alloc();
        alloc_dev(&sh_had_h2, MS * 256);
        alloc_dev(&sh_had_sc, MS);
        alloc_dev(&d_tok_reach, MB);

        alloc_dev(&d_top1_packed, MB);
        alloc_dev(&d_lm_cta_top32, MS * ENG_LM_CTA_GRID * 32);
        alloc_dev(&d_lm_cand_ids, MB * ENG_LM_TOPK_CAND);
        alloc_dev(&d_lm_cand_vals, MB * ENG_LM_TOPK_CAND);
        alloc_dev(&d_lm_top32_u64, MB * 32);
        alloc_dev(&d_lm_gathered_top32_u64, 2ull * MB * 32);
        alloc_dev(&d_lm_full_logits, MB * static_cast<size_t>(dims().vocab_local));

        alloc_dev(&d_p_ids, MB * 32);
        alloc_dev(&d_p_probs, MB * 32);
        alloc_dev(&d_p_lens, MB);
        alloc_dev(&d_p_logits, MB * 32);
        alloc_dev(&d_p_ent, MB);
        alloc_dev(&d_vout, MS + 8);
        alloc_dev(&d_dr_conf_probs, MS + 8);
        alloc_dev(&d_dr_res_gain, MS + 8);
        alloc_dev(&d_vl1_src_row, MP);
        alloc_dev(&d_vl1_k_cap, ENG_MAX_BATCH);
        alloc_dev(&d_vm, 1);
        alloc_dev(&d_judge_emb_cos, MB);
        alloc_dev(&d_judge_h_cos, MB);
        alloc_dev(&d_recent_hist, 64);
        alloc_dev(&d_gen_seen, SB * static_cast<size_t>(Q4Plan::VOCAB_SIZE));
        ENG_CUDA_CHECK(cudaMemset(d_gen_seen, 0, SB * static_cast<size_t>(Q4Plan::VOCAB_SIZE)));

        if (!judge_lut_path.empty()) {
            FILE* jf = fopen(judge_lut_path.c_str(), "rb");
            if (!jf) {
                fprintf(stderr, "[q4_engine] WARNING: failed to open --judge-lut %s\n", judge_lut_path.c_str());
            } else {
                struct JLutHdr { char magic[8]; uint32_t vocab_size; uint32_t version; } jh{};
                if (fread(&jh, sizeof(jh), 1, jf) == 1 && memcmp(jh.magic, "Q36JLUT1", 8) == 0 && jh.vocab_size == Q4Plan::VOCAB_SIZE) {
                    h_tok_safety_lut.resize(jh.vocab_size);
                    if (fread(h_tok_safety_lut.data(), 1, jh.vocab_size, jf) == jh.vocab_size) {
                        judge_lut_ver = static_cast<int>(jh.version);
                        alloc_dev(&d_tok_safety_lut, jh.vocab_size);
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_safety_lut, h_tok_safety_lut.data(), jh.vocab_size, cudaMemcpyHostToDevice, stream));
                        fprintf(stderr, "[q4_engine] Car #2 v%d Prose Judge LUT loaded: %s (code_strict=%d, bridges=%d, dz=%.2f, hmin=%.2f, pmin=%.3f, jbeta=%.2f)\n",
                                judge_lut_ver, judge_lut_path.c_str(), judge_code_strict, judge_max_bridges,
                                judge_dz, judge_hmin, judge_pmin, judge_soft_beta);
                    }
                } else {
                    fprintf(stderr, "[q4_engine] WARNING: invalid --judge-lut header in %s\n", judge_lut_path.c_str());
                }
                fclose(jf);
            }
        }
        if (has_code_moe_cfg()) {
            fprintf(stderr, "[q4_engine] Context-Aware Code-Exact MoE active: code_ecap=%d, prose_ecap=%d (outer=%dL@%d), think_ecap=%d\n",
                    moe_code_ecap, moe_ecap, moe_ecap_outer, moe_ecap_outer_cap,
                    (moe_think_ecap >= 0) ? moe_think_ecap : moe_ecap);
        }
        if (enable_session_tage) {
            alloc_dev(&d_tage_tbl, ENG_TAGE_TOTAL_SLOTS);
            ENG_CUDA_CHECK(cudaMemsetAsync(d_tage_tbl, 0, ENG_TAGE_TOTAL_SLOTS * sizeof(SessionTageSlot), stream));
            fprintf(stderr, "[q4_engine] Online Session-TAGE Engram active (8 MiB L2-friendly, scale=%.2f, min_l=%d)\n",
                    session_tage_scale, session_tage_min_l);
        }

        // Drafter buffers (if loaded)
        if (drafter.loaded) {
            alloc_dev(&tap_feats, MP * Q4Plan::DRAFT_FC_IN_DIM);
            alloc_dev(&tap_had_h2, MS * (Q4Plan::DRAFT_FC_IN_DIM / 2));
            alloc_dev(&dr_fc_had_h2, MS * 1024);
            const size_t dr_kv = SB * slot_dr_kv_elems();
            alloc_dev(&dr_k_ctx, dr_kv);
            alloc_dev(&dr_v_ctx, dr_kv);
            alloc_dev(&dr_k_blk, MB * Q4Plan::DRAFT_HKV * 128);
            alloc_dev(&dr_v_blk, MB * Q4Plan::DRAFT_HKV * 128);
            alloc_dev(&d_dr_pos_base, 1);
            alloc_dev(&d_dr_ctx_pos, 1);
            alloc_dev(&d_dr_tok_ids, MB);
            alloc_dev(&dr_fc_out, MP * 2048);
            alloc_dev(&dr_x, MB * 2048);
            alloc_dev(&dr_x_fp8, MB * 2048);
            alloc_dev(&dr_norm, MB * 2048);
            alloc_dev(&dr_conv_dyn, MB * 512);
            alloc_dev(&dr_conv_out, MB * 2048);
            alloc_dev(&dr_conv_fp8, MB * 2048);
            alloc_dev(&dr_conv_h2, MB * 1024);
            alloc_dev(&dr_conv_sc, MB);
            alloc_dev(&dr_qkv, MP * Q4Plan::DRAFT_QKV_DIM);
            alloc_dev(&dr_q, MB * Q4Plan::DRAFT_O_IN_DIM);
            alloc_dev(&dr_part_o, MB * Q4Plan::DRAFT_HQ * ENG_DR_ATTN_SPLIT_K * 128);
            alloc_dev(&dr_part_m, MB * Q4Plan::DRAFT_HQ * ENG_DR_ATTN_SPLIT_K);
            alloc_dev(&dr_part_l, MB * Q4Plan::DRAFT_HQ * ENG_DR_ATTN_SPLIT_K);
            alloc_dev(&dr_attn_out, MB * 2048);
            alloc_dev(&dr_attn_fp8, MB * 2048);
            alloc_dev(&dr_attn_h2, MB * 1024);
            alloc_dev(&dr_attn_sc, MB);
            alloc_dev(&dr_gu, MB * 2 * Q4Plan::DRAFT_INTERMEDIATE);
            alloc_dev(&dr_act, MB * Q4Plan::DRAFT_INTERMEDIATE);
            alloc_dev(&dr_act_fp8, MB * Q4Plan::DRAFT_INTERMEDIATE);
            alloc_dev(&dr_act_h2, MB * (Q4Plan::DRAFT_INTERMEDIATE / 2));
            alloc_dev(&dr_act_sc, MB);
            alloc_dev(&dr_sub_out, MB * 2048);
            alloc_dev(&d_hm, 1);
            alloc_dev(&dr_cand_ids, MS * 32);
            alloc_dev(&dr_cand_unary, MS * 16);
            alloc_dev(&dr_hproj, MS * 256);
            alloc_dev(&dr_edge_lprobs, 8 * 16 * 16);
            alloc_dev(&d_draft_toks, MS);
            alloc_dev(&d_tree_parent, MS);
            alloc_dev(&d_tree_depth, MS);
            alloc_dev(&d_tree_anc_mask, MS);
            alloc_dev(&d_tree_fork_slot, MS);
            alloc_dev(&d_tree_is_branch, MS);
            alloc_dev(&d_q_ids, MS * 32);
            alloc_dev(&d_q_probs, MS * 32);
            alloc_dev(&d_q_lens, MS);
            alloc_dev(&d_dr_top1_probs, MS);
            if (drafter.is_dspark16) {
                alloc_dev(&tap_hc4_had_h2, MS * 4096);
                alloc_dev(&dr_hc4_out, MP * 2048);
                alloc_dev(&d_ds_base_bf16, MB * static_cast<size_t>(std::max(32768, drafter.draft_vocab_size)));
                alloc_dev(&d_ds_hp, MB * 256);
                alloc_dev(&d_ds_q34, MB * 64);
                alloc_dev(&d_ds_q56, MB * 64);
                alloc_dev(&d_ds_hist_init, SB * 5);
                alloc_dev(&d_ds_hist_cur, SB * 5);
                alloc_dev(&d_ds_ei8, SB * 256);
                alloc_dev(&d_ds_efp8, SB * 256);
                alloc_dev(&d_ds_mk_bf16, SB * static_cast<size_t>(std::max(32768, drafter.markov_vocab_size)));
                alloc_dev(&d_ds_esc, SB);
                const size_t n_ds_blks_alloc = std::max<size_t>(512, (static_cast<size_t>(std::max(32768, drafter.draft_vocab_size)) + 255) / 256);
                alloc_dev(&d_ds_blk_ids, SB * n_ds_blks_alloc * 8);
                alloc_dev(&d_ds_blk_vals, SB * n_ds_blks_alloc * 8);
                alloc_dev(&d_ds_blk_max, SB * n_ds_blks_alloc);
                alloc_dev(&d_ds_blk_sum, SB * n_ds_blks_alloc);
                alloc_dev(&d_ds_cand_lprobs, MS * 32);
                alloc_dev(&d_ds_cand_sub_ids, MS * 32);
                alloc_dev(&d_ds_spine_pick, MS);
            }
        }

        // Initialize constant zero pending_gdn
        PendingGdnCommit zpend{0, 0, 0, 0};
        ENG_CUDA_CHECK(cudaMemcpy(d_pending_gdn, &zpend, sizeof(zpend), cudaMemcpyHostToDevice));

        // Hardware L2 Persistence Pinning (GB10: 24 MiB L2, 18 MiB maxPersistingL2CacheSize!)
        {
            static const int s_l2_pin = []() { const char* e = getenv("Q4_L2_PIN"); return e ? atoi(e) : 0; }();
            int max_persist = 0, l2_bytes = 0;
            cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, 0);
            cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0);
            if (s_l2_pin > 0 && max_persist >= 4 * 1024 * 1024) {
                const size_t pin_cap = std::min<size_t>(static_cast<size_t>(max_persist), 16ull * 1024 * 1024);
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_cap);
                if (s_l2_pin == 2 && drafter.loaded && drafter.is_dspark16 && drafter.sel_succ_i8 != nullptr) {
                    cudaStreamAttrValue attr{};
                    attr.accessPolicyWindow.base_ptr = const_cast<int8_t*>(drafter.sel_succ_i8);
                    attr.accessPolicyWindow.num_bytes = std::min<size_t>(pin_cap, static_cast<size_t>(drafter.markov_vocab_size) * 256ull);
                    attr.accessPolicyWindow.hitRatio = 1.0f;
                    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
                    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
                } else if (s_l2_pin == 3 && gdn_ssm_state != nullptr) {
                    cudaStreamAttrValue attr{};
                    attr.accessPolicyWindow.base_ptr = gdn_ssm_state;
                    attr.accessPolicyWindow.num_bytes = pin_cap;
                    attr.accessPolicyWindow.hitRatio = 1.0f;
                    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
                    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
                }
            }
        }

        reset_kv();

        if (tp_size == 2) {
            const std::string devs = !rdma_devs.empty()
                ? rdma_devs
                : ((rank == 0) ? "rocep1s0f0,roceP2p1s0f0" : "rocep1s0f1,roceP2p1s0f1");
            const uint32_t pm0 = (rank == 0) ? 0u : 3u;
            const uint32_t pm1 = (rank == 0) ? 3u : 0u;
            fprintf(stderr, "[q4_engine] Initializing TP=2 Dual-Rail 200G ConnectX-7 RoCE v2 RDMA (rank=%d, devs=%s, gid=%d, master=%s:%d, dual_min=%d)...\n",
                    rank, devs.c_str(), rdma_gid, rdma_master.c_str(), rdma_port, rdma_dual_min);
            int rc = spark_rdma_tp_init(2, rank, devs.c_str(), pm0, pm1, 0u, rdma_gid, rdma_master.c_str(), rdma_port, rdma_dual_min);
            if (rc != 0) {
                fprintf(stderr, "[q4_engine] FATAL: spark_rdma_tp_init failed (rc=%d) on rank %d\n", rc, rank);
                exit(1);
            }
            spark_rdma_tp3_set_pdl(0);
            rdma_ready = true;
            if (!ctrl_bus.init(2, rank, rdma_master.c_str(), rdma_port + 1)) {
                fprintf(stderr, "[q4_engine] FATAL: ControlBusTP2 init failed on rank %d (%s:%d)\n",
                        rank, rdma_master.c_str(), rdma_port + 1);
                exit(1);
            }
            fprintf(stderr, "[q4_engine] TP=2 RoCE v2 RDMA + ControlBusTP2 ready on rank %d!\n", rank);
        }
    }

    void flush_c1_pending_gdn() {
        if (c1_pend_L <= 0) return;
        const Q4RankDims d = dims();
        const int prev_par = c1_pend_parity ^ 1;
        const int32_t* cpath = c1_pend_use_path ? d_pending_path : nullptr;
        const size_t csh_half = slot_gdn_cstash_elems() / 2;
        const size_t k_half   = slot_gdn_k_elems() / 2;
        const size_t vt_half  = slot_gdn_vt_elems() / 2;
        const size_t dec_half = slot_gdn_dec_elems() / 2;

        gdn_conv1d_commit_all30_k<<<dim3(d.gdn_qkv_dim / 256, num_gdn_slots()), 256, 0, stream>>>(
            gdn_conv_state, gdn_conv_stash + static_cast<size_t>(prev_par) * csh_half, cpath, d.gdn_qkv_dim, c1_pend_L);
        const float* sdec = gdn_stash_dec + static_cast<size_t>(prev_par) * dec_half;
        if (gdn_state_int8 || gdn_state_fp16) {
            gdn_ssm_commit_all30_k<true><<<dim3(ENG_GDN_NV, num_gdn_slots() * d.gdn_hv), 256, 0, stream>>>(
                nullptr, nullptr, nullptr, sdec, cpath, d.gdn_hk, d.gdn_hv, c1_pend_L,
                gdn_state_fp16 ? gdn_ssm_state_f16 : nullptr, gdn_ssm_scales_f16,
                gdn_stash_k_bf16 + static_cast<size_t>(prev_par) * k_half,
                gdn_stash_vt_bf16 + static_cast<size_t>(prev_par) * vt_half,
                gdn_state_int8 ? gdn_ssm_state_i8 : nullptr);
        } else {
            gdn_ssm_commit_all30_k<false><<<dim3(ENG_GDN_NV, num_gdn_slots() * d.gdn_hv), 256, 0, stream>>>(
                gdn_ssm_state,
                gdn_stash_k + static_cast<size_t>(prev_par) * k_half,
                gdn_stash_vt + static_cast<size_t>(prev_par) * vt_half,
                sdec, cpath, d.gdn_hk, d.gdn_hv, c1_pend_L);
        }
        c1_pend_L = 0;
        c1_pend_use_path = 0;
        c1_pend_parity = 0;
        h_pin->pending_gdn = PendingGdnCommit{0, 0, 0, 0};
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_pending_gdn, &h_pin->pending_gdn, sizeof(PendingGdnCommit), cudaMemcpyHostToDevice, stream));
    }

    void reset_kv_slot(int slot_id) {
        if (slot_id == 0) {
            c1_pend_L = 0;
            c1_pend_use_path = 0;
            c1_pend_parity = 0;
            h_pin->pending_gdn = PendingGdnCommit{0, 0, 0, 0};
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_pending_gdn, &h_pin->pending_gdn, sizeof(PendingGdnCommit), cudaMemcpyHostToDevice, stream));
            cur_pos = 0;
            dr_ctx_pos = 0;
        }
        if (gdn_state_int8) {
            ENG_CUDA_CHECK(cudaMemsetAsync(gdn_ssm_state_i8 + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems(), 0, slot_gdn_ssm_elems() * sizeof(int8_t), stream));
            ENG_CUDA_CHECK(cudaMemsetAsync(gdn_ssm_scales_f16 + static_cast<size_t>(slot_id) * slot_gdn_sc_elems(), 0, slot_gdn_sc_elems() * sizeof(float), stream));
        } else if (gdn_state_fp16) {
            ENG_CUDA_CHECK(cudaMemsetAsync(gdn_ssm_state_f16 + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems(), 0, slot_gdn_ssm_elems() * sizeof(__half), stream));
            ENG_CUDA_CHECK(cudaMemsetAsync(gdn_ssm_scales_f16 + static_cast<size_t>(slot_id) * slot_gdn_sc_elems(), 0, slot_gdn_sc_elems() * sizeof(float), stream));
        } else {
            ENG_CUDA_CHECK(cudaMemsetAsync(gdn_ssm_state + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems(), 0, slot_gdn_ssm_elems() * sizeof(float), stream));
        }
        ENG_CUDA_CHECK(cudaMemsetAsync(gdn_conv_state + static_cast<size_t>(slot_id) * slot_gdn_conv_elems(), 0, slot_gdn_conv_elems() * sizeof(__nv_bfloat16), stream));
        int32_t eos2[2] = {Q4Plan::EOS_TOKEN_ID, Q4Plan::EOS_TOKEN_ID};
        ENG_CUDA_CHECK(cudaMemcpyAsync(ple_prev_toks + static_cast<size_t>(slot_id) * 2, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemsetAsync(ple_conv_state + static_cast<size_t>(slot_id) * slot_ple_conv_elems(), 0, slot_ple_conv_elems() * sizeof(__nv_bfloat16), stream));
        ENG_CUDA_CHECK(cudaMemsetAsync(qsa_k_tail + static_cast<size_t>(slot_id) * slot_qsa_tail_elems(), 0, slot_qsa_tail_elems() * sizeof(__nv_bfloat16), stream));
        if (d_gen_seen) {
            ENG_CUDA_CHECK(cudaMemsetAsync(d_gen_seen + static_cast<size_t>(slot_id) * Q4Plan::VOCAB_SIZE, 0, Q4Plan::VOCAB_SIZE, stream));
        }
        if (enable_sam && sam_clear) sam_clear(0, slot_id);
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void reset_kv() {
        for (int s = 0; s < max_batch; ++s) reset_kv_slot(s);
    }

    // ---- Multi-Slot Qwen4 Prefix Cache (Stage 3B: GPU-Resident Active Snapshots = 0.3 ms D2D + Host-Archived Slots!) ----
    static size_t align256(size_t x) { return (x + 255ull) & ~255ull; }

    Q4PrefixSnapshotPtr snapshot_to_host(const Q4PrefixSnapshot& src) {
        if (!src.on_gpu) return nullptr;
        auto h = std::make_shared<Q4PrefixSnapshot>();
        h->pos = src.pos;
        h->gdn_is_fp16 = src.gdn_is_fp16;
        h->on_gpu = false;
        h->dr_ring_rows = src.dr_ring_rows;
        if (src.gdn_is_fp16) {
            h->gdn_ssm_f16.resize(src.n_ssm_e);
            h->gdn_ssm_sc.resize(src.n_sc_e);
            ENG_CUDA_CHECK(cudaMemcpyAsync(h->gdn_ssm_f16.data(), src.d_blob + src.off_ssm, src.n_ssm_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(h->gdn_ssm_sc.data(), src.d_blob + src.off_ssm_sc, src.n_sc_e * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else {
            h->gdn_ssm.resize(src.n_ssm_e);
            ENG_CUDA_CHECK(cudaMemcpyAsync(h->gdn_ssm.data(), src.d_blob + src.off_ssm, src.n_ssm_e * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        h->gdn_conv.resize(src.n_gconv_e);
        h->ple_conv.resize(src.n_pconv_e);
        h->qsa_k_tail.resize(src.n_qtail_e);
        ENG_CUDA_CHECK(cudaMemcpyAsync(h->gdn_conv.data(), src.d_blob + src.off_gconv, src.n_gconv_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(h->ple_prev_toks, src.d_blob + src.off_ple_prev, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(h->ple_conv.data(), src.d_blob + src.off_ple_conv, src.n_pconv_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(h->qsa_k_tail.data(), src.d_blob + src.off_qtail, src.n_qtail_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        if (src.n_dr_e > 0) {
            h->dr_k_ring.resize(src.n_dr_e);
            h->dr_v_ring.resize(src.n_dr_e);
            ENG_CUDA_CHECK(cudaMemcpyAsync(h->dr_k_ring.data(), src.d_blob + src.off_dr_k, src.n_dr_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(h->dr_v_ring.data(), src.d_blob + src.off_dr_v, src.n_dr_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
        return h;
    }

    void save_prefix_snapshot(int pos, bool allow_disk = true) {
        if (!prefix_cache.enabled || !debug_dump_dir.empty() || pos <= 0) return;
        flush_c1_pending_gdn();
        if (!prefix_cache.snaps.empty() && prefix_cache.snaps.back()->pos == pos) {
            if (allow_disk && !prefix_cache.snap_dir.empty() && pos >= prefix_cache.snap_min_tokens &&
                (prefix_cache.last_disk_snap_pos <= 0 || std::abs(pos - prefix_cache.last_disk_snap_pos) >= prefix_cache.snap_min_tokens) &&
                static_cast<int>(prefix_cache.cached_tokens.size()) >= pos) {
                persist_asnap_to_disk(pos, prefix_cache.snaps.back());
            }
            return;
        }

        auto sp = std::make_shared<Q4PrefixSnapshot>();
        sp->pos = pos;
        sp->gdn_is_fp16 = gdn_state_fp16;
        sp->on_gpu = true;
        sp->n_ssm_e   = slot_gdn_ssm_elems();
        sp->n_sc_e    = slot_gdn_sc_elems();
        sp->n_gconv_e = slot_gdn_conv_elems();
        sp->n_pconv_e = slot_ple_conv_elems();
        sp->n_qtail_e = slot_qsa_tail_elems();
        const int n_ring = drafter.loaded ? std::min(pos, ENG_DR_RING_CAP) : 0;
        sp->dr_ring_rows = n_ring;
        const size_t dr_row_e = static_cast<size_t>(Q4Plan::DRAFT_HKV) * 128;
        const size_t dr_cpy_e = static_cast<size_t>(n_ring) * dr_row_e;
        sp->n_dr_e = static_cast<size_t>(Q4Plan::DRAFT_NUM_LAYERS) * dr_cpy_e;

        size_t off = 0;
        sp->off_ssm = off;
        off += align256(sp->n_ssm_e * (gdn_state_fp16 ? sizeof(uint16_t) : sizeof(float)));
        if (gdn_state_fp16) {
            sp->off_ssm_sc = off;
            off += align256(sp->n_sc_e * sizeof(float));
        }
        sp->off_gconv    = off; off += align256(sp->n_gconv_e * sizeof(uint16_t));
        sp->off_ple_prev = off; off += align256(2 * sizeof(int32_t));
        sp->off_ple_conv = off; off += align256(sp->n_pconv_e * sizeof(uint16_t));
        sp->off_qtail    = off; off += align256(sp->n_qtail_e * sizeof(uint16_t));
        if (sp->n_dr_e > 0) {
            sp->off_dr_k = off; off += align256(sp->n_dr_e * sizeof(uint16_t));
            sp->off_dr_v = off; off += align256(sp->n_dr_e * sizeof(uint16_t));
        }
        sp->d_blob_bytes = off;
        sp->d_blob = Q4SnapBlobPool::acquire(sp->d_blob_bytes, sp->d_blob_cap);

        if (gdn_state_fp16) {
            ENG_CUDA_CHECK(cudaMemcpyAsync(sp->d_blob + sp->off_ssm, gdn_ssm_state_f16, sp->n_ssm_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(sp->d_blob + sp->off_ssm_sc, gdn_ssm_scales_f16, sp->n_sc_e * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else {
            ENG_CUDA_CHECK(cudaMemcpyAsync(sp->d_blob + sp->off_ssm, gdn_ssm_state, sp->n_ssm_e * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        ENG_CUDA_CHECK(cudaMemcpyAsync(sp->d_blob + sp->off_gconv, gdn_conv_state, sp->n_gconv_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(sp->d_blob + sp->off_ple_prev, ple_prev_toks, 2 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(sp->d_blob + sp->off_ple_conv, ple_conv_state, sp->n_pconv_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(sp->d_blob + sp->off_qtail, qsa_k_tail, sp->n_qtail_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));

        if (sp->n_dr_e > 0) {
            const size_t dr_gpu_e = static_cast<size_t>(ENG_DR_RING_CAP) * dr_row_e;
            uint16_t* dst_dk = reinterpret_cast<uint16_t*>(sp->d_blob + sp->off_dr_k);
            uint16_t* dst_dv = reinterpret_cast<uint16_t*>(sp->d_blob + sp->off_dr_v);
            for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(dst_dk + static_cast<size_t>(dl) * dr_cpy_e,
                                               dr_k_ctx + static_cast<size_t>(dl) * dr_gpu_e,
                                               dr_cpy_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(dst_dv + static_cast<size_t>(dl) * dr_cpy_e,
                                               dr_v_ctx + static_cast<size_t>(dl) * dr_gpu_e,
                                               dr_cpy_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
            }
        }

        if (static_cast<int>(prefix_cache.snaps.size()) >= Q4PrefixCache::MAX_SNAPS_PER_SLOT) {
            prefix_cache.snaps.erase(prefix_cache.snaps.begin());
        }
        // M1 Fix: Cap active GPU-resident snapshots to <= 3 (~180..370 MiB max even at T=3 Looped-Qwen4),
        // demoting older active snapshots to host RAM so 32-slot long-prompt runs never consume 2.3..3.95 GiB VRAM!
        static constexpr int kMaxGpuActiveSnaps = 4;
        int gpu_cnt = 0;
        for (int si = static_cast<int>(prefix_cache.snaps.size()) - 1; si >= 0; --si) {
            if (prefix_cache.snaps[si] && prefix_cache.snaps[si]->on_gpu) {
                ++gpu_cnt;
                if (gpu_cnt >= kMaxGpuActiveSnaps) {
                    auto h_snap = snapshot_to_host(*prefix_cache.snaps[si]);
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (h_snap) prefix_cache.snaps[si] = std::move(h_snap);
                }
            }
        }
        prefix_cache.snaps.push_back(std::move(sp));
        if (allow_disk && !prefix_cache.snap_dir.empty() && pos >= prefix_cache.snap_min_tokens &&
            (prefix_cache.last_disk_snap_pos <= 0 || std::abs(pos - prefix_cache.last_disk_snap_pos) >= prefix_cache.snap_min_tokens) &&
            static_cast<int>(prefix_cache.cached_tokens.size()) >= pos) {
            persist_asnap_to_disk(pos, prefix_cache.snaps.back());
        }
    }

    // ========================================================================
    // Wave A5: Persistent NVMe .asnap Prefix & 60 MiB GDN State Snapshots!
    //   - Atomic temp-file write + zero-copy mmap/H2D cold-restart restore (< 100-200 ms!)
    //   - Checksums + verifies exact int32_t[pos] token prefix + model/quant signature!
    // ========================================================================
    struct AsnapDiskHeader {
        char     magic[8];          // "ASNAPv01"
        uint32_t pos;
        uint32_t flags;             // bit0=kv_bf16, bit1=qsa_bf16, bit2=gdn_fp16, bit3=has_drafter
        uint64_t salt_tag;
        uint64_t tok_hash;
        uint32_t dr_ring_rows;
        int32_t  ple_prev_toks[2];
        uint32_t reserved;
        uint64_t sz_tokens;
        uint64_t sz_ssm;
        uint64_t sz_ssm_sc;
        uint64_t sz_gconv;
        uint64_t sz_pconv;
        uint64_t sz_qtail;
        uint64_t sz_dr_k;
        uint64_t sz_dr_v;
        uint64_t sz_attn_k;
        uint64_t sz_attn_v;
        uint64_t sz_qsa_a;
        uint64_t sz_qsa_b;
    };

    static uint64_t compute_asnap_hash(const int32_t* toks, int n, uint64_t salt, uint32_t flags) {
        uint64_t h = 0xCBF29CE484222325ull ^ salt ^ (static_cast<uint64_t>(flags) << 32) ^ static_cast<uint64_t>(n);
        for (int i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
            h *= 0x100000001B3ull;
        }
        return h;
    }

    uint32_t current_asnap_flags() const {
        return (kv_is_bf16 ? 1u : 0u)
             | (qsa_k_bf16 ? 2u : 0u)
             | (gdn_state_fp16 ? 4u : 0u)
             | (drafter.loaded ? 8u : 0u);
    }

    void persist_asnap_to_disk(int pos, const Q4PrefixSnapshotPtr& snap_in_ptr) {
        if (!snap_in_ptr || prefix_cache.snap_dir.empty() || pos < prefix_cache.snap_min_tokens) return;
        const Q4PrefixSnapshot& snap_in = *snap_in_ptr;
        mkdir(prefix_cache.snap_dir.c_str(), 0755);
        const uint32_t flg = current_asnap_flags();
        const uint64_t th  = compute_asnap_hash(prefix_cache.cached_tokens.data(), pos, prefix_cache.active_salt_tag, flg);
        char fname[512];
        snprintf(fname, sizeof(fname), "%s/q4snap_%07d_%016llx.asnap",
                 prefix_cache.snap_dir.c_str(), pos, static_cast<unsigned long long>(th));
        struct stat st_chk{};
        if (stat(fname, &st_chk) == 0 && st_chk.st_size > static_cast<off_t>(sizeof(AsnapDiskHeader))) {
            prefix_cache.last_disk_snap_pos = pos;
            return; // Already persisted on disk!
        }

        Q4PrefixSnapshotPtr h_holder = snap_in.on_gpu ? snapshot_to_host(snap_in) : snap_in_ptr;
        const Q4PrefixSnapshot& sp_host = *h_holder;

        const size_t elem_b = kv_is_bf16 ? 2 : 1;
        const size_t row_b  = static_cast<size_t>(dims().attn_kv_dim) * elem_b;
        const size_t layer_b = static_cast<size_t>(pos) * row_b;
        const size_t gpu_layer_b = static_cast<size_t>(max_ctx) * row_b;
        std::vector<uint8_t> h_ak(static_cast<size_t>(num_attn_slots()) * layer_b);
        std::vector<uint8_t> h_av(static_cast<size_t>(num_attn_slots()) * layer_b);
        const uint8_t* src_k = kv_is_bf16 ? reinterpret_cast<const uint8_t*>(attn_k_bf16) : reinterpret_cast<const uint8_t*>(attn_k_fp8);
        const uint8_t* src_v = kv_is_bf16 ? reinterpret_cast<const uint8_t*>(attn_v_bf16) : reinterpret_cast<const uint8_t*>(attn_v_fp8);
        for (int a = 0; a < num_attn_slots(); ++a) {
            ENG_CUDA_CHECK(cudaMemcpyAsync(h_ak.data() + static_cast<size_t>(a) * layer_b,
                                           src_k + static_cast<size_t>(a) * gpu_layer_b, layer_b, cudaMemcpyDeviceToHost, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(h_av.data() + static_cast<size_t>(a) * layer_b,
                                           src_v + static_cast<size_t>(a) * gpu_layer_b, layer_b, cudaMemcpyDeviceToHost, stream));
        }

        const int n_groups = pos >> 2;
        std::vector<uint8_t> h_qa, h_qb;
        if (n_groups > 0) {
            if (qsa_k_bf16) {
                const size_t ql_e = static_cast<size_t>(n_groups) * 128;
                const size_t qg_e = static_cast<size_t>(max_groups) * 128;
                h_qa.resize(static_cast<size_t>(num_attn_slots()) * ql_e * sizeof(uint16_t));
                for (int a = 0; a < num_attn_slots(); ++a) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(h_qa.data() + static_cast<size_t>(a) * ql_e * sizeof(uint16_t),
                                                   qsa_k_cache + static_cast<size_t>(a) * qg_e,
                                                   ql_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                }
            } else {
                const size_t q4_l = static_cast<size_t>(n_groups) * 4;
                const size_t q4_g = static_cast<size_t>(max_groups) * 4;
                const size_t s8_l = static_cast<size_t>(n_groups) * 2;
                const size_t s8_g = static_cast<size_t>(max_groups) * 2;
                h_qa.resize(static_cast<size_t>(num_attn_slots()) * q4_l * sizeof(uint4));
                h_qb.resize(static_cast<size_t>(num_attn_slots()) * s8_l * sizeof(uint32_t));
                for (int a = 0; a < num_attn_slots(); ++a) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(h_qa.data() + static_cast<size_t>(a) * q4_l * sizeof(uint4),
                                                   qsa_k_q4 + static_cast<size_t>(a) * q4_g,
                                                   q4_l * sizeof(uint4), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(h_qb.data() + static_cast<size_t>(a) * s8_l * sizeof(uint32_t),
                                                   qsa_k_s8 + static_cast<size_t>(a) * s8_g,
                                                   s8_l * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                }
            }
        }
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));

        AsnapDiskHeader hdr{};
        memcpy(hdr.magic, "ASNAPv01", 8);
        hdr.pos            = static_cast<uint32_t>(pos);
        hdr.flags          = flg;
        hdr.salt_tag       = prefix_cache.active_salt_tag;
        hdr.tok_hash       = th;
        hdr.dr_ring_rows   = static_cast<uint32_t>(sp_host.dr_ring_rows);
        hdr.ple_prev_toks[0] = sp_host.ple_prev_toks[0];
        hdr.ple_prev_toks[1] = sp_host.ple_prev_toks[1];
        hdr.sz_tokens = static_cast<uint64_t>(pos) * sizeof(int32_t);
        hdr.sz_ssm    = sp_host.gdn_is_fp16 ? (sp_host.gdn_ssm_f16.size() * sizeof(uint16_t)) : (sp_host.gdn_ssm.size() * sizeof(float));
        hdr.sz_ssm_sc = sp_host.gdn_is_fp16 ? (sp_host.gdn_ssm_sc.size() * sizeof(float)) : 0ull;
        hdr.sz_gconv  = sp_host.gdn_conv.size() * sizeof(uint16_t);
        hdr.sz_pconv  = sp_host.ple_conv.size() * sizeof(uint16_t);
        hdr.sz_qtail  = sp_host.qsa_k_tail.size() * sizeof(uint16_t);
        hdr.sz_dr_k   = sp_host.dr_k_ring.size() * sizeof(uint16_t);
        hdr.sz_dr_v   = sp_host.dr_v_ring.size() * sizeof(uint16_t);
        hdr.sz_attn_k = h_ak.size();
        hdr.sz_attn_v = h_av.size();
        hdr.sz_qsa_a  = h_qa.size();
        hdr.sz_qsa_b  = h_qb.size();

        prefix_cache.flush_writer();
        prefix_cache.last_disk_snap_pos = pos;
        std::string fname_s(fname);
        std::string tmp_s = fname_s + ".tmp." + std::to_string(static_cast<int>(getpid()));
        std::vector<int32_t> tok_copy(prefix_cache.cached_tokens.begin(), prefix_cache.cached_tokens.begin() + pos);
        Q4PrefixSnapshotPtr sp_ptr = h_holder;

        prefix_cache.asnap_writer_thread = std::thread(
            [hdr, fname_s = std::move(fname_s), tmp_s = std::move(tmp_s),
             tok_copy = std::move(tok_copy), sp_ptr = std::move(sp_ptr),
             h_ak = std::move(h_ak), h_av = std::move(h_av),
             h_qa = std::move(h_qa), h_qb = std::move(h_qb)]() {
                FILE* fp = fopen(tmp_s.c_str(), "wb");
                if (!fp) return;
                auto wr = [&](const void* p, size_t n) -> bool { return n == 0 || fwrite(p, 1, n, fp) == n; };
                const Q4PrefixSnapshot& sp = *sp_ptr;
                bool ok = wr(&hdr, sizeof(hdr))
                       && wr(tok_copy.data(), hdr.sz_tokens)
                       && wr(sp.gdn_is_fp16 ? static_cast<const void*>(sp.gdn_ssm_f16.data()) : static_cast<const void*>(sp.gdn_ssm.data()), hdr.sz_ssm)
                       && wr(sp.gdn_ssm_sc.data(), hdr.sz_ssm_sc)
                       && wr(sp.gdn_conv.data(), hdr.sz_gconv)
                       && wr(sp.ple_conv.data(), hdr.sz_pconv)
                       && wr(sp.qsa_k_tail.data(), hdr.sz_qtail)
                       && wr(sp.dr_k_ring.data(), hdr.sz_dr_k)
                       && wr(sp.dr_v_ring.data(), hdr.sz_dr_v)
                       && wr(h_ak.data(), hdr.sz_attn_k)
                       && wr(h_av.data(), hdr.sz_attn_v)
                       && wr(h_qa.data(), hdr.sz_qsa_a)
                       && wr(h_qb.data(), hdr.sz_qsa_b);
                fclose(fp);
                if (ok) {
                    rename(tmp_s.c_str(), fname_s.c_str());
                } else {
                    unlink(tmp_s.c_str());
                }
            });
    }

    bool try_restore_asnap_from_disk(const std::vector<int32_t>& prompt_ids, uint64_t req_salt, int min_better_pos, int& restored_pos) {
        if (prefix_cache.snap_dir.empty() || prompt_ids.size() <= 1) return false;
        prefix_cache.flush_writer();
        const int max_pos = static_cast<int>(prompt_ids.size()) - 1;
        if (max_pos <= min_better_pos) return false;

        DIR* dir = opendir(prefix_cache.snap_dir.c_str());
        if (!dir) return false;
        struct CandFile { int pos; std::string path; };
        std::vector<CandFile> cands;
        while (struct dirent* de = readdir(dir)) {
            int p = 0;
            unsigned long long h_ign = 0;
            if (sscanf(de->d_name, "q4snap_%d_%llx.asnap", &p, &h_ign) == 2) {
                if (p > min_better_pos && p <= max_pos && p < max_ctx) {
                    cands.push_back(CandFile{p, prefix_cache.snap_dir + "/" + de->d_name});
                }
            }
        }
        closedir(dir);
        if (cands.empty()) return false;
        std::sort(cands.begin(), cands.end(), [](const CandFile& a, const CandFile& b) { return a.pos > b.pos; });

        const uint32_t want_flg = current_asnap_flags();
        for (const auto& cf : cands) {
            int fd = open(cf.path.c_str(), O_RDONLY);
            if (fd < 0) continue;
            struct stat st{};
            if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(AsnapDiskHeader))) {
                close(fd);
                continue;
            }
            const size_t fsz = static_cast<size_t>(st.st_size);
            const uint8_t* map = static_cast<const uint8_t*>(mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0));
            close(fd);
            if (map == MAP_FAILED) continue;

            const auto* hdr = reinterpret_cast<const AsnapDiskHeader*>(map);
            const int p = static_cast<int>(hdr->pos);
            const size_t expected_sz = sizeof(AsnapDiskHeader) + hdr->sz_tokens + hdr->sz_ssm + hdr->sz_ssm_sc
                + hdr->sz_gconv + hdr->sz_pconv + hdr->sz_qtail + hdr->sz_dr_k + hdr->sz_dr_v
                + hdr->sz_attn_k + hdr->sz_attn_v + hdr->sz_qsa_a + hdr->sz_qsa_b;
            const bool hdr_ok = (memcmp(hdr->magic, "ASNAPv01", 8) == 0)
                && (p == cf.pos)
                && (expected_sz == fsz)
                && (hdr->salt_tag == req_salt)
                && ((hdr->flags & 7u) == (want_flg & 7u))
                && (!drafter.loaded || (hdr->flags & 8u) != 0u);
            if (!hdr_ok) {
                munmap(const_cast<uint8_t*>(map), fsz);
                continue;
            }
            const int32_t* f_toks = reinterpret_cast<const int32_t*>(map + sizeof(AsnapDiskHeader));
            if (memcmp(f_toks, prompt_ids.data(), static_cast<size_t>(p) * sizeof(int32_t)) != 0) {
                munmap(const_cast<uint8_t*>(map), fsz);
                continue;
            }

            // Exact token match confirmed! Stream mmap regions directly onto GPU!
            archive_active_prefix();
            size_t off = sizeof(AsnapDiskHeader) + hdr->sz_tokens;
            const uint8_t* p_ssm    = map + off; off += hdr->sz_ssm;
            const uint8_t* p_ssm_sc = map + off; off += hdr->sz_ssm_sc;
            const uint8_t* p_gconv  = map + off; off += hdr->sz_gconv;
            const uint8_t* p_pconv  = map + off; off += hdr->sz_pconv;
            const uint8_t* p_qtail  = map + off; off += hdr->sz_qtail;
            const uint8_t* p_dr_k   = map + off; off += hdr->sz_dr_k;
            const uint8_t* p_dr_v   = map + off; off += hdr->sz_dr_v;
            const uint8_t* p_ak     = map + off; off += hdr->sz_attn_k;
            const uint8_t* p_av     = map + off; off += hdr->sz_attn_v;
            const uint8_t* p_qa     = map + off; off += hdr->sz_qsa_a;
            const uint8_t* p_qb     = map + off; off += hdr->sz_qsa_b;

            c1_pend_L = 0; c1_pend_use_path = 0; c1_pend_parity = 0;
            h_pin->pending_gdn = PendingGdnCommit{0, 0, 0, 0};
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_pending_gdn, &h_pin->pending_gdn, sizeof(PendingGdnCommit), cudaMemcpyHostToDevice, stream));
            if (gdn_state_fp16) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state_f16, p_ssm, hdr->sz_ssm, cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_scales_f16, p_ssm_sc, hdr->sz_ssm_sc, cudaMemcpyHostToDevice, stream));
            } else {
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state, p_ssm, hdr->sz_ssm, cudaMemcpyHostToDevice, stream));
            }
            ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_conv_state, p_gconv, hdr->sz_gconv, cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(ple_prev_toks, hdr->ple_prev_toks, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(ple_conv_state, p_pconv, hdr->sz_pconv, cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_tail, p_qtail, hdr->sz_qtail, cudaMemcpyHostToDevice, stream));

            if (drafter.loaded && hdr->dr_ring_rows > 0 && hdr->sz_dr_k > 0) {
                const size_t dr_row_e = static_cast<size_t>(Q4Plan::DRAFT_HKV) * 128;
                const size_t dr_cpy_b = static_cast<size_t>(hdr->dr_ring_rows) * dr_row_e * sizeof(uint16_t);
                const size_t dr_gpu_e = static_cast<size_t>(ENG_DR_RING_CAP) * dr_row_e;
                for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dr_k_ctx + static_cast<size_t>(dl) * dr_gpu_e,
                                                   p_dr_k + static_cast<size_t>(dl) * dr_cpy_b, dr_cpy_b, cudaMemcpyHostToDevice, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dr_v_ctx + static_cast<size_t>(dl) * dr_gpu_e,
                                                   p_dr_v + static_cast<size_t>(dl) * dr_cpy_b, dr_cpy_b, cudaMemcpyHostToDevice, stream));
                }
            }

            const size_t elem_b = kv_is_bf16 ? 2 : 1;
            const size_t row_b  = static_cast<size_t>(dims().attn_kv_dim) * elem_b;
            const size_t layer_b = static_cast<size_t>(p) * row_b;
            const size_t gpu_layer_b = static_cast<size_t>(max_ctx) * row_b;
            uint8_t* dst_k = kv_is_bf16 ? reinterpret_cast<uint8_t*>(attn_k_bf16) : reinterpret_cast<uint8_t*>(attn_k_fp8);
            uint8_t* dst_v = kv_is_bf16 ? reinterpret_cast<uint8_t*>(attn_v_bf16) : reinterpret_cast<uint8_t*>(attn_v_fp8);
            for (int a = 0; a < num_attn_slots(); ++a) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(dst_k + static_cast<size_t>(a) * gpu_layer_b,
                                               p_ak + static_cast<size_t>(a) * layer_b, layer_b, cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(dst_v + static_cast<size_t>(a) * gpu_layer_b,
                                               p_av + static_cast<size_t>(a) * layer_b, layer_b, cudaMemcpyHostToDevice, stream));
            }

            const int n_groups = p >> 2;
            if (n_groups > 0) {
                if (qsa_k_bf16 && hdr->sz_qsa_a > 0) {
                    const size_t ql_b = static_cast<size_t>(n_groups) * 128 * sizeof(uint16_t);
                    const size_t qg_e = static_cast<size_t>(max_groups) * 128;
                    for (int a = 0; a < num_attn_slots(); ++a) {
                        ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_cache + static_cast<size_t>(a) * qg_e,
                                                       p_qa + static_cast<size_t>(a) * ql_b, ql_b, cudaMemcpyHostToDevice, stream));
                    }
                } else if (!qsa_k_bf16 && hdr->sz_qsa_a > 0) {
                    const size_t q4_b = static_cast<size_t>(n_groups) * 4 * sizeof(uint4);
                    const size_t q4_g = static_cast<size_t>(max_groups) * 4;
                    const size_t s8_b = static_cast<size_t>(n_groups) * 2 * sizeof(uint32_t);
                    const size_t s8_g = static_cast<size_t>(max_groups) * 2;
                    for (int a = 0; a < num_attn_slots(); ++a) {
                        ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_q4 + static_cast<size_t>(a) * q4_g,
                                                       p_qa + static_cast<size_t>(a) * q4_b, q4_b, cudaMemcpyHostToDevice, stream));
                        ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_s8 + static_cast<size_t>(a) * s8_g,
                                                       p_qb + static_cast<size_t>(a) * s8_b, s8_b, cudaMemcpyHostToDevice, stream));
                    }
                }
            }
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            munmap(const_cast<uint8_t*>(map), fsz);

            cur_pos = p;
            dr_ctx_pos = p;
            prefix_cache.active_salt_tag = req_salt;
            prefix_cache.last_disk_snap_pos = p;
            prefix_cache.cached_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + p);
            prefix_cache.snaps.clear();
            save_prefix_snapshot(p, false); // Pins active GPU snapshot in Q4SnapBlobPool for 0.3 ms subsequent warm hits!
            if (enable_sam && sam_clear) sam_clear(0, 0);
            restored_pos = p;
            return true;
        }
        return false;
    }

    void archive_active_prefix() {
        if (!prefix_cache.enabled || !debug_dump_dir.empty()) return;
        flush_c1_pending_gdn();
        if (prefix_cache.snaps.empty() || cur_pos < Q4PrefixCache::ARCHIVE_MIN_POS) return;
        if (static_cast<int>(prefix_cache.cached_tokens.size()) < cur_pos) return;

        // Avoid duplicating an identical or shorter prefix already archived
        for (const auto& ex : prefix_cache.archived) {
            if (ex.kv_is_bf16 == kv_is_bf16 && ex.qsa_k_bf16 == qsa_k_bf16 && ex.saved_pos >= cur_pos &&
                std::equal(prefix_cache.cached_tokens.begin(), prefix_cache.cached_tokens.begin() + cur_pos, ex.cached_tokens.begin())) {
                return;
            }
        }

        // Collapse short utility/title-gen prompts (<= 2048 tok) into at most 1 short archive slot
        // so repeated utility calls NEVER evict long multi-turn 15K+ agent sessions!
        if (cur_pos <= 2048) {
            for (auto it = prefix_cache.archived.begin(); it != prefix_cache.archived.end(); ) {
                if (it->saved_pos <= 2048) it = prefix_cache.archived.erase(it);
                else ++it;
            }
        }

        Q4ArchivedPrefixSlot slot{};
        slot.saved_pos = cur_pos;
        slot.kv_is_bf16 = kv_is_bf16;
        slot.qsa_k_bf16 = qsa_k_bf16;
        slot.has_drafter = drafter.loaded;
        slot.salt_tag = prefix_cache.active_salt_tag;
        slot.cached_tokens.assign(prefix_cache.cached_tokens.begin(), prefix_cache.cached_tokens.begin() + cur_pos);
        for (const auto& s : prefix_cache.snaps) {
            if (s->pos <= cur_pos) {
                slot.snaps.push_back(s->on_gpu ? snapshot_to_host(*s) : s);
            }
        }
        if (slot.snaps.empty()) return;

        // Copy 10L Target KV [10, cur_pos, attn_kv_dim * elem_b]
        const size_t elem_b = kv_is_bf16 ? 2 : 1;
        const size_t row_b = static_cast<size_t>(dims().attn_kv_dim) * elem_b;
        const size_t layer_b = static_cast<size_t>(cur_pos) * row_b;
        const size_t gpu_layer_b = static_cast<size_t>(max_ctx) * row_b;
        slot.attn_k.resize(static_cast<size_t>(num_attn_slots()) * layer_b);
        slot.attn_v.resize(static_cast<size_t>(num_attn_slots()) * layer_b);
        const uint8_t* src_k = kv_is_bf16 ? reinterpret_cast<const uint8_t*>(attn_k_bf16) : reinterpret_cast<const uint8_t*>(attn_k_fp8);
        const uint8_t* src_v = kv_is_bf16 ? reinterpret_cast<const uint8_t*>(attn_v_bf16) : reinterpret_cast<const uint8_t*>(attn_v_fp8);
        for (int a = 0; a < num_attn_slots(); ++a) {
            ENG_CUDA_CHECK(cudaMemcpyAsync(slot.attn_k.data() + static_cast<size_t>(a) * layer_b,
                                           src_k + static_cast<size_t>(a) * gpu_layer_b, layer_b, cudaMemcpyDeviceToHost, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(slot.attn_v.data() + static_cast<size_t>(a) * layer_b,
                                           src_v + static_cast<size_t>(a) * gpu_layer_b, layer_b, cudaMemcpyDeviceToHost, stream));
        }

        // Copy 10L QSA Indexer compressed K-cache (NVFP4 72B/g OR BF16 256B/g)
        const int n_groups = cur_pos >> 2;
        if (n_groups > 0) {
            if (qsa_k_bf16) {
                const size_t qsa_layer_e = static_cast<size_t>(n_groups) * 128;
                const size_t qsa_gpu_e   = static_cast<size_t>(max_groups) * 128;
                slot.qsa_k_cache.resize(static_cast<size_t>(num_attn_slots()) * qsa_layer_e);
                for (int a = 0; a < num_attn_slots(); ++a) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(slot.qsa_k_cache.data() + static_cast<size_t>(a) * qsa_layer_e,
                                                   qsa_k_cache + static_cast<size_t>(a) * qsa_gpu_e,
                                                   qsa_layer_e * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                }
            } else {
                const size_t q4_layer_e = static_cast<size_t>(n_groups) * 4;
                const size_t q4_gpu_e   = static_cast<size_t>(max_groups) * 4;
                const size_t s8_layer_e = static_cast<size_t>(n_groups) * 2;
                const size_t s8_gpu_e   = static_cast<size_t>(max_groups) * 2;
                slot.qsa_k_q4.resize(static_cast<size_t>(num_attn_slots()) * q4_layer_e);
                slot.qsa_k_s8.resize(static_cast<size_t>(num_attn_slots()) * s8_layer_e);
                for (int a = 0; a < num_attn_slots(); ++a) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(slot.qsa_k_q4.data() + static_cast<size_t>(a) * q4_layer_e,
                                                   qsa_k_q4 + static_cast<size_t>(a) * q4_gpu_e,
                                                   q4_layer_e * sizeof(uint4), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(slot.qsa_k_s8.data() + static_cast<size_t>(a) * s8_layer_e,
                                                   qsa_k_s8 + static_cast<size_t>(a) * s8_gpu_e,
                                                   s8_layer_e * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                }
            }
        }
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));

        slot.total_bytes = slot.attn_k.size() + slot.attn_v.size()
                         + slot.qsa_k_cache.size() * sizeof(uint16_t)
                         + slot.qsa_k_q4.size() * sizeof(uint4)
                         + slot.qsa_k_s8.size() * sizeof(uint32_t)
                         + slot.cached_tokens.size() * sizeof(int32_t);
        for (const auto& s : slot.snaps) slot.total_bytes += s->byte_size();

        prefix_cache.archived.push_back(std::move(slot));
        prefix_cache.evict_to_budget();
    }

    void restore_snapshot_states(const Q4PrefixSnapshot& sp) {
        c1_pend_L = 0; c1_pend_use_path = 0; c1_pend_parity = 0;
        h_pin->pending_gdn = PendingGdnCommit{0, 0, 0, 0};
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_pending_gdn, &h_pin->pending_gdn, sizeof(PendingGdnCommit), cudaMemcpyHostToDevice, stream));
        if (sp.on_gpu && sp.d_blob) {
            if (sp.gdn_is_fp16 && gdn_state_fp16) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state_f16, sp.d_blob + sp.off_ssm, sp.n_ssm_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_scales_f16, sp.d_blob + sp.off_ssm_sc, sp.n_sc_e * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else {
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state, sp.d_blob + sp.off_ssm, sp.n_ssm_e * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_conv_state, sp.d_blob + sp.off_gconv, sp.n_gconv_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(ple_prev_toks, sp.d_blob + sp.off_ple_prev, 2 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(ple_conv_state, sp.d_blob + sp.off_ple_conv, sp.n_pconv_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_tail, sp.d_blob + sp.off_qtail, sp.n_qtail_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
            if (drafter.loaded && sp.dr_ring_rows > 0 && sp.n_dr_e > 0) {
                const size_t dr_row_e = static_cast<size_t>(Q4Plan::DRAFT_HKV) * 128;
                const size_t dr_cpy_e = static_cast<size_t>(sp.dr_ring_rows) * dr_row_e;
                const size_t dr_gpu_e = static_cast<size_t>(ENG_DR_RING_CAP) * dr_row_e;
                const uint16_t* src_dk = reinterpret_cast<const uint16_t*>(sp.d_blob + sp.off_dr_k);
                const uint16_t* src_dv = reinterpret_cast<const uint16_t*>(sp.d_blob + sp.off_dr_v);
                for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dr_k_ctx + static_cast<size_t>(dl) * dr_gpu_e,
                                                   src_dk + static_cast<size_t>(dl) * dr_cpy_e,
                                                   dr_cpy_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dr_v_ctx + static_cast<size_t>(dl) * dr_gpu_e,
                                                   src_dv + static_cast<size_t>(dl) * dr_cpy_e,
                                                   dr_cpy_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
                }
            }
            return;
        }
        if (sp.gdn_is_fp16 && gdn_state_fp16) {
            ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state_f16, sp.gdn_ssm_f16.data(), sp.gdn_ssm_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_scales_f16, sp.gdn_ssm_sc.data(), sp.gdn_ssm_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        } else {
            ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state, sp.gdn_ssm.data(), sp.gdn_ssm.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_conv_state, sp.gdn_conv.data(), sp.gdn_conv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(ple_prev_toks, sp.ple_prev_toks, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(ple_conv_state, sp.ple_conv.data(), sp.ple_conv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_tail, sp.qsa_k_tail.data(), sp.qsa_k_tail.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        if (drafter.loaded && sp.dr_ring_rows > 0 && !sp.dr_k_ring.empty()) {
            const size_t dr_row_e = static_cast<size_t>(Q4Plan::DRAFT_HKV) * 128;
            const size_t dr_cpy_e = static_cast<size_t>(sp.dr_ring_rows) * dr_row_e;
            const size_t dr_gpu_e = static_cast<size_t>(ENG_DR_RING_CAP) * dr_row_e;
            for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(dr_k_ctx + static_cast<size_t>(dl) * dr_gpu_e,
                                               sp.dr_k_ring.data() + static_cast<size_t>(dl) * dr_cpy_e,
                                               dr_cpy_e * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(dr_v_ctx + static_cast<size_t>(dl) * dr_gpu_e,
                                               sp.dr_v_ring.data() + static_cast<size_t>(dl) * dr_cpy_e,
                                               dr_cpy_e * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            }
        }
    }

    bool find_and_restore_prefix(const std::vector<int32_t>& prompt_ids, int& restored_pos, uint64_t req_salt = 0, bool force_no_restore = false) {
        restored_pos = 0;
        flush_c1_pending_gdn();
        if (!prefix_cache.enabled || !debug_dump_dir.empty()) {
            reset_kv_slot(0);
            prefix_cache.clear_active();
            return false;
        }
        if (force_no_restore) {
            if (prefix_cache.active_salt_tag == 0) archive_active_prefix();
            reset_kv_slot(0);
            prefix_cache.clear_active();
            prefix_cache.active_salt_tag = req_salt;
            return false;
        }

        const int act_idx = (prefix_cache.active_salt_tag == req_salt)
            ? Q4PrefixCache::find_best_snap_in(prefix_cache.cached_tokens, prefix_cache.snaps, prompt_ids)
            : -1;
        const int act_pos = (act_idx >= 0) ? prefix_cache.snaps[act_idx]->pos : 0;

        int best_arch_slot = -1;
        int best_arch_snap = -1;
        int best_arch_pos  = 0;
        for (int si = 0; si < static_cast<int>(prefix_cache.archived.size()); ++si) {
            const auto& sl = prefix_cache.archived[si];
            if (sl.salt_tag != req_salt) continue;
            if (sl.kv_is_bf16 != kv_is_bf16 || sl.qsa_k_bf16 != qsa_k_bf16) continue;
            if (drafter.loaded && !sl.has_drafter) continue;
            int idx = Q4PrefixCache::find_best_snap_in(sl.cached_tokens, sl.snaps, prompt_ids);
            if (idx >= 0 && sl.snaps[idx]->pos > best_arch_pos) {
                best_arch_pos = sl.snaps[idx]->pos;
                best_arch_slot = si;
                best_arch_snap = idx;
            }
        }

        const int best_mem_pos = std::max(act_pos, best_arch_pos);
        if (!prefix_cache.snap_dir.empty() &&
            try_restore_asnap_from_disk(prompt_ids, req_salt, best_mem_pos, restored_pos)) {
            return true;
        }

        if (act_pos > 0 && act_pos >= best_arch_pos) {
            // Fast Active Hit: pure async D2D (~0.3 ms, ZERO sync before M=1 graphed prefill!)
            const auto& snap = *prefix_cache.snaps[act_idx];
            restore_snapshot_states(snap);
            cur_pos = act_pos;
            dr_ctx_pos = act_pos;
            prefix_cache.cached_tokens.resize(act_pos);
            std::vector<Q4PrefixSnapshotPtr> kept;
            for (const auto& s : prefix_cache.snaps) {
                if (s->pos <= act_pos) kept.push_back(s);
            }
            prefix_cache.snaps = std::move(kept);
            if (enable_sam && sam_clear) sam_clear(0, 0);
            restored_pos = act_pos;
            return true;
        }

        if (best_arch_pos > 0 && best_arch_slot >= 0) {
            // Archived Slot Hit: pull chosen slot, archive active session, restore all 5 states + KV + BF16 ring drafter KV!
            Q4ArchivedPrefixSlot chosen = std::move(prefix_cache.archived[best_arch_slot]);
            prefix_cache.archived.erase(prefix_cache.archived.begin() + best_arch_slot);
            archive_active_prefix();

            const auto& snap = *chosen.snaps[best_arch_snap];
            restore_snapshot_states(snap);

            // Restore 10L Target KV [0 .. best_arch_pos - 1]
            const size_t elem_b = kv_is_bf16 ? 2 : 1;
            const size_t row_b = static_cast<size_t>(dims().attn_kv_dim) * elem_b;
            const size_t src_layer_b = static_cast<size_t>(chosen.saved_pos) * row_b;
            const size_t cpy_layer_b = static_cast<size_t>(best_arch_pos) * row_b;
            const size_t gpu_layer_b = static_cast<size_t>(max_ctx) * row_b;
            uint8_t* dst_k = kv_is_bf16 ? reinterpret_cast<uint8_t*>(attn_k_bf16) : reinterpret_cast<uint8_t*>(attn_k_fp8);
            uint8_t* dst_v = kv_is_bf16 ? reinterpret_cast<uint8_t*>(attn_v_bf16) : reinterpret_cast<uint8_t*>(attn_v_fp8);
            for (int a = 0; a < num_attn_slots(); ++a) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(dst_k + static_cast<size_t>(a) * gpu_layer_b,
                                               chosen.attn_k.data() + static_cast<size_t>(a) * src_layer_b,
                                               cpy_layer_b, cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(dst_v + static_cast<size_t>(a) * gpu_layer_b,
                                               chosen.attn_v.data() + static_cast<size_t>(a) * src_layer_b,
                                               cpy_layer_b, cudaMemcpyHostToDevice, stream));
            }

            // Restore 10L QSA compressed K-cache [0 .. (best_arch_pos >> 2) - 1]
            const int n_groups = best_arch_pos >> 2;
            const int src_groups = chosen.saved_pos >> 2;
            if (n_groups > 0) {
                if (qsa_k_bf16 && !chosen.qsa_k_cache.empty()) {
                    const size_t src_qsa_e = static_cast<size_t>(src_groups) * 128;
                    const size_t cpy_qsa_e = static_cast<size_t>(n_groups) * 128;
                    const size_t gpu_qsa_e = static_cast<size_t>(max_groups) * 128;
                    for (int a = 0; a < num_attn_slots(); ++a) {
                        ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_cache + static_cast<size_t>(a) * gpu_qsa_e,
                                                       chosen.qsa_k_cache.data() + static_cast<size_t>(a) * src_qsa_e,
                                                       cpy_qsa_e * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                    }
                } else if (!qsa_k_bf16 && !chosen.qsa_k_q4.empty()) {
                    const size_t src_q4_e = static_cast<size_t>(src_groups) * 4;
                    const size_t cpy_q4_e = static_cast<size_t>(n_groups) * 4;
                    const size_t gpu_q4_e = static_cast<size_t>(max_groups) * 4;
                    const size_t src_s8_e = static_cast<size_t>(src_groups) * 2;
                    const size_t cpy_s8_e = static_cast<size_t>(n_groups) * 2;
                    const size_t gpu_s8_e = static_cast<size_t>(max_groups) * 2;
                    for (int a = 0; a < num_attn_slots(); ++a) {
                        ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_q4 + static_cast<size_t>(a) * gpu_q4_e,
                                                       chosen.qsa_k_q4.data() + static_cast<size_t>(a) * src_q4_e,
                                                       cpy_q4_e * sizeof(uint4), cudaMemcpyHostToDevice, stream));
                        ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_s8 + static_cast<size_t>(a) * gpu_s8_e,
                                                       chosen.qsa_k_s8.data() + static_cast<size_t>(a) * src_s8_e,
                                                       cpy_s8_e * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
                    }
                }
            }

            cur_pos = best_arch_pos;
            dr_ctx_pos = best_arch_pos;
            prefix_cache.active_salt_tag = chosen.salt_tag;
            prefix_cache.cached_tokens.assign(chosen.cached_tokens.begin(), chosen.cached_tokens.begin() + best_arch_pos);
            prefix_cache.snaps.clear();
            for (const auto& s : chosen.snaps) {
                if (s->pos <= best_arch_pos) prefix_cache.snaps.push_back(s);
            }
            if (enable_sam && sam_clear) sam_clear(0, 0);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            restored_pos = best_arch_pos;
            return true;
        }

        // Complete miss: archive current active session (if un-salted) and reset slot 0 ONLY!
        if (prefix_cache.active_salt_tag == 0) archive_active_prefix();
        reset_kv_slot(0);
        prefix_cache.clear_active();
        prefix_cache.active_salt_tag = req_salt;
        return false;
    }

    // ---- Debug dump helper ----
    void dump_bf16_last_row(const std::string& path, const __nv_bfloat16* d_ptr, int row_idx, int cols) {
        std::vector<uint16_t> h_bf(cols);
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        ENG_CUDA_CHECK(cudaMemcpy(h_bf.data(), d_ptr + static_cast<size_t>(row_idx) * cols, cols * 2, cudaMemcpyDeviceToHost));
        std::vector<float> h_f(cols);
        for (int i = 0; i < cols; ++i) {
            uint32_t u = static_cast<uint32_t>(h_bf[i]) << 16;
            memcpy(&h_f[i], &u, 4);
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(h_f.data()), cols * sizeof(float));
    }

    void dump_f32_row(const std::string& path, const float* d_ptr, int row_idx, int cols) {
        std::vector<float> h_f(cols);
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        ENG_CUDA_CHECK(cudaMemcpy(h_f.data(), d_ptr + static_cast<size_t>(row_idx) * cols, cols * 4, cudaMemcpyDeviceToHost));
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(h_f.data()), cols * sizeof(float));
    }

    // ---- Multi-Slot Shared-Prefix Restore (read-only D2D from slot 0 or H2D from archive -> slot dst_slot > 0) ----
    bool restore_snapshot_states_to_slot(const Q4PrefixSnapshot& sp, int dst_slot) {
        const size_t sid = static_cast<size_t>(dst_slot);
        if (sp.on_gpu && sp.d_blob) {
            if (gdn_state_int8) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state_i8 + sid * slot_gdn_ssm_elems(), sp.d_blob + sp.off_ssm, sp.n_ssm_e * sizeof(int8_t), cudaMemcpyDeviceToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_scales_f16 + sid * slot_gdn_sc_elems(), sp.d_blob + sp.off_ssm_sc, sp.n_sc_e * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else if (sp.gdn_is_fp16 && gdn_state_fp16) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state_f16 + sid * slot_gdn_ssm_elems(), sp.d_blob + sp.off_ssm, sp.n_ssm_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_scales_f16 + sid * slot_gdn_sc_elems(), sp.d_blob + sp.off_ssm_sc, sp.n_sc_e * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else {
                ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state + sid * slot_gdn_ssm_elems(), sp.d_blob + sp.off_ssm, sp.n_ssm_e * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_conv_state + sid * slot_gdn_conv_elems(), sp.d_blob + sp.off_gconv, sp.n_gconv_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(ple_prev_toks + sid * 2, sp.d_blob + sp.off_ple_prev, 2 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(ple_conv_state + sid * slot_ple_conv_elems(), sp.d_blob + sp.off_ple_conv, sp.n_pconv_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_tail + sid * slot_qsa_tail_elems(), sp.d_blob + sp.off_qtail, sp.n_qtail_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
            if (drafter.loaded && sp.dr_ring_rows > 0 && sp.n_dr_e > 0) {
                const size_t dr_row_e = static_cast<size_t>(Q4Plan::DRAFT_HKV) * 128;
                const size_t dr_cpy_e = static_cast<size_t>(sp.dr_ring_rows) * dr_row_e;
                const size_t dr_gpu_e = static_cast<size_t>(ENG_DR_RING_CAP) * dr_row_e;
                const size_t dr_slot_off = sid * slot_dr_kv_elems();
                const uint16_t* src_dk = reinterpret_cast<const uint16_t*>(sp.d_blob + sp.off_dr_k);
                const uint16_t* src_dv = reinterpret_cast<const uint16_t*>(sp.d_blob + sp.off_dr_v);
                for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dr_k_ctx + dr_slot_off + static_cast<size_t>(dl) * dr_gpu_e,
                                                   src_dk + static_cast<size_t>(dl) * dr_cpy_e,
                                                   dr_cpy_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dr_v_ctx + dr_slot_off + static_cast<size_t>(dl) * dr_gpu_e,
                                                   src_dv + static_cast<size_t>(dl) * dr_cpy_e,
                                                   dr_cpy_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
                }
            }
            return true;
        }
        if (gdn_state_int8) return false; // Host-archived INT8 snapshots fall back cleanly on non-zero slots
        if (sp.gdn_is_fp16 && gdn_state_fp16) {
            if (sp.gdn_ssm_f16.empty()) return false;
            ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state_f16 + sid * slot_gdn_ssm_elems(), sp.gdn_ssm_f16.data(), sp.gdn_ssm_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_scales_f16 + sid * slot_gdn_sc_elems(), sp.gdn_ssm_sc.data(), sp.gdn_ssm_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        } else {
            if (sp.gdn_ssm.empty()) return false;
            ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_ssm_state + sid * slot_gdn_ssm_elems(), sp.gdn_ssm.data(), sp.gdn_ssm.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        ENG_CUDA_CHECK(cudaMemcpyAsync(gdn_conv_state + sid * slot_gdn_conv_elems(), sp.gdn_conv.data(), sp.gdn_conv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(ple_prev_toks + sid * 2, sp.ple_prev_toks, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(ple_conv_state + sid * slot_ple_conv_elems(), sp.ple_conv.data(), sp.ple_conv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_tail + sid * slot_qsa_tail_elems(), sp.qsa_k_tail.data(), sp.qsa_k_tail.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        if (drafter.loaded && sp.dr_ring_rows > 0 && !sp.dr_k_ring.empty()) {
            const size_t dr_row_e = static_cast<size_t>(Q4Plan::DRAFT_HKV) * 128;
            const size_t dr_cpy_e = static_cast<size_t>(sp.dr_ring_rows) * dr_row_e;
            const size_t dr_gpu_e = static_cast<size_t>(ENG_DR_RING_CAP) * dr_row_e;
            const size_t dr_slot_off = sid * slot_dr_kv_elems();
            for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(dr_k_ctx + dr_slot_off + static_cast<size_t>(dl) * dr_gpu_e,
                                               sp.dr_k_ring.data() + static_cast<size_t>(dl) * dr_cpy_e,
                                               dr_cpy_e * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(dr_v_ctx + dr_slot_off + static_cast<size_t>(dl) * dr_gpu_e,
                                               sp.dr_v_ring.data() + static_cast<size_t>(dl) * dr_cpy_e,
                                               dr_cpy_e * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            }
        }
        return true;
    }

    bool find_and_restore_prefix_to_slot(int dst_slot, const std::vector<int32_t>& prompt_ids, int& restored_pos, uint64_t req_salt = 0, bool force_no_restore = false) {
        restored_pos = 0;
        static const int s_ms_prefix = []() { const char* e = getenv("Q4_MULTISLOT_PREFIX"); return e ? atoi(e) : 1; }();
        if (dst_slot <= 0 || s_ms_prefix <= 0 || !prefix_cache.enabled || !debug_dump_dir.empty() || force_no_restore) {
            reset_kv_slot(dst_slot);
            return false;
        }
        int act_idx = (prefix_cache.active_salt_tag == req_salt)
            ? Q4PrefixCache::find_best_snap_in(prefix_cache.cached_tokens, prefix_cache.snaps, prompt_ids)
            : -1;
        int act_pos = (act_idx >= 0) ? prefix_cache.snaps[act_idx]->pos : 0;
        if (act_pos > cur_pos) { act_idx = -1; act_pos = 0; }

        int best_arch_slot = -1;
        int best_arch_snap = -1;
        int best_arch_pos  = 0;
        for (int si = 0; si < static_cast<int>(prefix_cache.archived.size()); ++si) {
            const auto& sl = prefix_cache.archived[si];
            if (sl.salt_tag != req_salt) continue;
            if (sl.kv_is_bf16 != kv_is_bf16 || sl.qsa_k_bf16 != qsa_k_bf16) continue;
            if (drafter.loaded && !sl.has_drafter) continue;
            int idx = Q4PrefixCache::find_best_snap_in(sl.cached_tokens, sl.snaps, prompt_ids);
            if (idx >= 0 && sl.snaps[idx]->pos > best_arch_pos) {
                best_arch_pos = sl.snaps[idx]->pos;
                best_arch_slot = si;
                best_arch_snap = idx;
            }
        }

        const size_t sid = static_cast<size_t>(dst_slot);
        const size_t elem_b = kv_is_bf16 ? 2 : 1;
        const size_t row_b = static_cast<size_t>(dims().attn_kv_dim) * elem_b;
        const size_t gpu_layer_b = static_cast<size_t>(max_ctx) * row_b;
        const size_t slot_kv_b = slot_attn_kv_elems() * elem_b;
        uint8_t* base_k = kv_is_bf16 ? reinterpret_cast<uint8_t*>(attn_k_bf16) : reinterpret_cast<uint8_t*>(attn_k_fp8);
        uint8_t* base_v = kv_is_bf16 ? reinterpret_cast<uint8_t*>(attn_v_bf16) : reinterpret_cast<uint8_t*>(attn_v_fp8);

        if (act_pos > 0 && act_pos >= best_arch_pos) {
            const auto& snap = *prefix_cache.snaps[act_idx];
            if (restore_snapshot_states_to_slot(snap, dst_slot)) {
                const size_t cpy_layer_b = static_cast<size_t>(act_pos) * row_b;
                uint8_t* dst_k = base_k + sid * slot_kv_b;
                uint8_t* dst_v = base_v + sid * slot_kv_b;
                for (int a = 0; a < num_attn_slots(); ++a) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dst_k + static_cast<size_t>(a) * gpu_layer_b,
                                                   base_k + static_cast<size_t>(a) * gpu_layer_b,
                                                   cpy_layer_b, cudaMemcpyDeviceToDevice, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dst_v + static_cast<size_t>(a) * gpu_layer_b,
                                                   base_v + static_cast<size_t>(a) * gpu_layer_b,
                                                   cpy_layer_b, cudaMemcpyDeviceToDevice, stream));
                }
                const int n_groups = act_pos >> 2;
                if (n_groups > 0) {
                    if (qsa_k_bf16) {
                        const size_t cpy_qsa_e = static_cast<size_t>(n_groups) * 128;
                        const size_t gpu_qsa_e = static_cast<size_t>(max_groups) * 128;
                        const size_t s_off = sid * slot_qsa_k_elems();
                        for (int a = 0; a < num_attn_slots(); ++a) {
                            ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_cache + s_off + static_cast<size_t>(a) * gpu_qsa_e,
                                                           qsa_k_cache + static_cast<size_t>(a) * gpu_qsa_e,
                                                           cpy_qsa_e * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
                        }
                    } else {
                        const size_t cpy_q4_e = static_cast<size_t>(n_groups) * 4;
                        const size_t gpu_q4_e = static_cast<size_t>(max_groups) * 4;
                        const size_t cpy_s8_e = static_cast<size_t>(n_groups) * 2;
                        const size_t gpu_s8_e = static_cast<size_t>(max_groups) * 2;
                        const size_t s_q4_off = sid * slot_qsa_kq4_elems();
                        const size_t s_s8_off = sid * slot_qsa_ks8_elems();
                        for (int a = 0; a < num_attn_slots(); ++a) {
                            ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_q4 + s_q4_off + static_cast<size_t>(a) * gpu_q4_e,
                                                           qsa_k_q4 + static_cast<size_t>(a) * gpu_q4_e,
                                                           cpy_q4_e * sizeof(uint4), cudaMemcpyDeviceToDevice, stream));
                            ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_s8 + s_s8_off + static_cast<size_t>(a) * gpu_s8_e,
                                                           qsa_k_s8 + static_cast<size_t>(a) * gpu_s8_e,
                                                           cpy_s8_e * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }
                if (d_gen_seen) {
                    ENG_CUDA_CHECK(cudaMemsetAsync(d_gen_seen + sid * Q4Plan::VOCAB_SIZE, 0, Q4Plan::VOCAB_SIZE, stream));
                }
                if (enable_sam && sam_clear) sam_clear(0, dst_slot);
                if (!snap.on_gpu) ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                restored_pos = act_pos;
                return true;
            }
        }

        if (best_arch_pos > 0 && best_arch_slot >= 0) {
            const auto& chosen = prefix_cache.archived[best_arch_slot];
            const auto& snap = *chosen.snaps[best_arch_snap];
            if (restore_snapshot_states_to_slot(snap, dst_slot)) {
                const size_t src_layer_b = static_cast<size_t>(chosen.saved_pos) * row_b;
                const size_t cpy_layer_b = static_cast<size_t>(best_arch_pos) * row_b;
                uint8_t* dst_k = base_k + sid * slot_kv_b;
                uint8_t* dst_v = base_v + sid * slot_kv_b;
                for (int a = 0; a < num_attn_slots(); ++a) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dst_k + static_cast<size_t>(a) * gpu_layer_b,
                                                   chosen.attn_k.data() + static_cast<size_t>(a) * src_layer_b,
                                                   cpy_layer_b, cudaMemcpyHostToDevice, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(dst_v + static_cast<size_t>(a) * gpu_layer_b,
                                                   chosen.attn_v.data() + static_cast<size_t>(a) * src_layer_b,
                                                   cpy_layer_b, cudaMemcpyHostToDevice, stream));
                }
                const int n_groups = best_arch_pos >> 2;
                const int src_groups = chosen.saved_pos >> 2;
                if (n_groups > 0) {
                    if (qsa_k_bf16 && !chosen.qsa_k_cache.empty()) {
                        const size_t src_qsa_e = static_cast<size_t>(src_groups) * 128;
                        const size_t cpy_qsa_e = static_cast<size_t>(n_groups) * 128;
                        const size_t gpu_qsa_e = static_cast<size_t>(max_groups) * 128;
                        const size_t s_off = sid * slot_qsa_k_elems();
                        for (int a = 0; a < num_attn_slots(); ++a) {
                            ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_cache + s_off + static_cast<size_t>(a) * gpu_qsa_e,
                                                           chosen.qsa_k_cache.data() + static_cast<size_t>(a) * src_qsa_e,
                                                           cpy_qsa_e * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                        }
                    } else if (!qsa_k_bf16 && !chosen.qsa_k_q4.empty()) {
                        const size_t src_q4_e = static_cast<size_t>(src_groups) * 4;
                        const size_t cpy_q4_e = static_cast<size_t>(n_groups) * 4;
                        const size_t gpu_q4_e = static_cast<size_t>(max_groups) * 4;
                        const size_t src_s8_e = static_cast<size_t>(src_groups) * 2;
                        const size_t cpy_s8_e = static_cast<size_t>(n_groups) * 2;
                        const size_t gpu_s8_e = static_cast<size_t>(max_groups) * 2;
                        const size_t s_q4_off = sid * slot_qsa_kq4_elems();
                        const size_t s_s8_off = sid * slot_qsa_ks8_elems();
                        for (int a = 0; a < num_attn_slots(); ++a) {
                            ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_q4 + s_q4_off + static_cast<size_t>(a) * gpu_q4_e,
                                                           chosen.qsa_k_q4.data() + static_cast<size_t>(a) * src_q4_e,
                                                           cpy_q4_e * sizeof(uint4), cudaMemcpyHostToDevice, stream));
                            ENG_CUDA_CHECK(cudaMemcpyAsync(qsa_k_s8 + s_s8_off + static_cast<size_t>(a) * gpu_s8_e,
                                                           chosen.qsa_k_s8.data() + static_cast<size_t>(a) * src_s8_e,
                                                           cpy_s8_e * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
                        }
                    }
                }
                if (d_gen_seen) {
                    ENG_CUDA_CHECK(cudaMemsetAsync(d_gen_seen + sid * Q4Plan::VOCAB_SIZE, 0, Q4Plan::VOCAB_SIZE, stream));
                }
                if (enable_sam && sam_clear) sam_clear(0, dst_slot);
                ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                restored_pos = best_arch_pos;
                return true;
            }
        }

        reset_kv_slot(dst_slot);
        return false;
    }

    void dump_i32_row(const std::string& path, const int32_t* d_ptr, int row_idx, int cols) {
        std::vector<int32_t> h_i(cols);
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        ENG_CUDA_CHECK(cudaMemcpy(h_i.data(), d_ptr + static_cast<size_t>(row_idx) * cols, cols * 4, cudaMemcpyDeviceToHost));
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(h_i.data()), cols * sizeof(int32_t));
    }

    // ---- Hyper-Connection Mix Helper (Stage 3A NVFP4 + Stage 3C QTIP HC Mega-Fusion A + B + C!) ----
    void enqueue_hc_mix(
        const HyperConnWeights& hc, int M, bool already_normed,
        int tap_idx, bool capture_taps, bool need_x_fp8, bool need_x_h2,
        bool need_x_had64 = false, bool winj_already_computed = false
    ) {
        const DenseMode dm = target.dense_mode;
        const bool use_fp8 = (dm == DenseMode::FP8) || (dm == DenseMode::NVFP4 && M > 24);
        const bool use_hc_qtip = (M <= 24 && hc.has_qtip());
        const bool use_nvfp4 = (dm == DenseMode::NVFP4 && M <= 24 && !use_hc_qtip);

        if (use_hc_qtip) {
            if (!already_normed) {
                q4_hc_group_norm_k<<<dim3(M, 4), 256, 0, stream>>>(
                    h_buf, hc.hc_norm_w, hn_buf, nullptr, M, Q4Plan::RMS_NORM_EPS, 1.0f, hn_h2, hn_sc4, true);
            }
            const dim3 g_down(hc.has_combine ? 9 : 8, 8);
            const __nv_bfloat16* winj_p = hc.has_combine ? hc.w_inj : nullptr;
            float* pinj_p = hc.has_combine ? hc_inj_part : nullptr;
            auto disp_dn = [&](auto kb_tag) {
                constexpr int KB = decltype(kb_tag)::value;
                if (M <= 8)       eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_qtip_k<KB, 1>, hn_h2, hn_sc4, hn_buf, hc.w_down_qtip_q, hc.w_down_qtip_rs, target.qtip_lut_hyb2048, winj_p, hc_down_part, pinj_p, M);
                else if (M <= 16) eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_qtip_k<KB, 2>, hn_h2, hn_sc4, hn_buf, hc.w_down_qtip_q, hc.w_down_qtip_rs, target.qtip_lut_hyb2048, winj_p, hc_down_part, pinj_p, M);
                else              eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_qtip_k<KB, 3>, hn_h2, hn_sc4, hn_buf, hc.w_down_qtip_q, hc.w_down_qtip_rs, target.qtip_lut_hyb2048, winj_p, hc_down_part, pinj_p, M);
            };
            switch (hc.w_down_qtip_bits) {
                case 4: disp_dn(EngIntTag<4>{}); break;
                case 5: disp_dn(EngIntTag<5>{}); break;
                case 6: disp_dn(EngIntTag<6>{}); break;
                case 7: disp_dn(EngIntTag<7>{}); break;
            }
            eng_launch_pdl(dim3(M), 256, 0, stream, q4_hc_down_silu_reduce_k,
                hc_down_part, pinj_p, hc_low_h2, hc_low_sc, hc.has_combine ? hc_inj : nullptr, M, true);

            __half2* xh2_p   = need_x_h2 ? x_h2 : nullptr;
            float*   xsc_p   = need_x_h2 ? x_sc : nullptr;
            __half2* had_p   = need_x_had64 ? x_had_h2 : nullptr;
            float*   hadsc_p = need_x_had64 ? x_had_sc : nullptr;
            __nv_fp8_e4m3* xfp8_p = need_x_fp8 ? x_fp8 : nullptr;
            __nv_bfloat16* tap_p = (capture_taps && tap_idx >= 0) ? tap_feats : nullptr;
            auto disp_up = [&](auto kb_tag) {
                constexpr int KB = decltype(kb_tag)::value;
                if (M <= 8)       eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_sigmoid_mean_had64_qtip_k<KB, 1>, hc_low_h2, hc_low_sc, hc.w_up_qtip_q, hc.w_up_qtip_rs, target.qtip_lut_hyb2048, hn_buf, x_buf, xh2_p, xsc_p, had_p, hadsc_p, tap_p, tap_idx, M, xfp8_p);
                else if (M <= 16) eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_sigmoid_mean_had64_qtip_k<KB, 2>, hc_low_h2, hc_low_sc, hc.w_up_qtip_q, hc.w_up_qtip_rs, target.qtip_lut_hyb2048, hn_buf, x_buf, xh2_p, xsc_p, had_p, hadsc_p, tap_p, tap_idx, M, xfp8_p);
                else              eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_sigmoid_mean_had64_qtip_k<KB, 3>, hc_low_h2, hc_low_sc, hc.w_up_qtip_q, hc.w_up_qtip_rs, target.qtip_lut_hyb2048, hn_buf, x_buf, xh2_p, xsc_p, had_p, hadsc_p, tap_p, tap_idx, M, xfp8_p);
            };
            switch (hc.w_up_qtip_bits) {
                case 4: disp_up(EngIntTag<4>{}); break;
                case 5: disp_up(EngIntTag<5>{}); break;
                case 6: disp_up(EngIntTag<6>{}); break;
                case 7: disp_up(EngIntTag<7>{}); break;
            }
            return;
        }

        if (use_nvfp4 && enable_hc_fusion) {
            if (!already_normed) {
                q4_hc_group_norm_k<<<dim3(M, 4), 256, 0, stream>>>(
                    h_buf, hc.hc_norm_w, hn_buf, nullptr, M, Q4Plan::RMS_NORM_EPS, 1.0f, hn_h2, hn_sc4);
            }
            const __nv_bfloat16* winj_p = hc.has_combine ? hc.w_inj : nullptr;
            float* pinj_p = hc.has_combine ? hc_inj_part : nullptr;
            __half2* xh2_p  = need_x_h2 ? x_h2 : nullptr;
            float*   xsc_p  = need_x_h2 ? x_sc : nullptr;
            __nv_bfloat16* tap_p = (capture_taps && tap_idx >= 0) ? tap_feats : nullptr;
            if (!need_x_had64) {
                // sm_120a 188-SM Fast Path: 144-CTA Split-K=16 W_down + 64-CTA 8-warp Fused Reduce+W_up (ZERO silu_reduce launch!)
                const dim3 g_down(hc.has_combine ? 9 : 8, 16);
                if (M <= 8) {
                    static const int s_hc_mode = []() { const char* e = getenv("Q4_HC128"); return e ? atoi(e) : 1; }();
                    eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_nvfp4_k<1, 16>,
                        hn_h2, hn_sc4, hn_buf, hc.w_down_q, hc.w_down_s, hc.ws2_down, winj_p, hc_down_part, pinj_p, M);
                    if (s_hc_mode) {
                        eng_launch_pdl(dim3(M), 256, 0, stream, q4_hc_down_silu_reduce_sk16_k,
                            hc_down_part, pinj_p, hc_low_h2, hc_low_sc, hc.has_combine ? hc_inj : nullptr, M);
                        eng_launch_pdl(dim3(128), 256, 0, stream, q4_hc_up_128cta_sm120_k<1>,
                            hc_low_h2, hc_low_sc, hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf, x_buf, xh2_p, xsc_p, tap_p, tap_idx, M);
                    } else {
                        eng_launch_pdl(dim3(64), 256, 0, stream, q4_hc_up_fused_red_nvfp4_sm120_k<1, 16>,
                            hc_down_part, pinj_p, hc.has_combine ? hc_inj : nullptr,
                            hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf, x_buf, xh2_p, xsc_p, tap_p, tap_idx, M);
                    }
                } else if (M <= 16) {
                    q4_hc_down_inj_splitk_nvfp4_k<2, 16><<<g_down, 128, 0, stream>>>(
                        hn_h2, hn_sc4, hn_buf, hc.w_down_q, hc.w_down_s, hc.ws2_down, winj_p, hc_down_part, pinj_p, M);
                    q4_hc_up_fused_red_nvfp4_sm120_k<2, 16><<<64, 256, 0, stream>>>(
                        hc_down_part, pinj_p, hc.has_combine ? hc_inj : nullptr,
                        hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf, x_buf, xh2_p, xsc_p, tap_p, tap_idx, M);
                } else {
                    q4_hc_down_inj_splitk_nvfp4_k<3, 16><<<g_down, 128, 0, stream>>>(
                        hn_h2, hn_sc4, hn_buf, hc.w_down_q, hc.w_down_s, hc.ws2_down, winj_p, hc_down_part, pinj_p, M);
                    q4_hc_up_fused_red_nvfp4_sm120_k<3, 16><<<64, 256, 0, stream>>>(
                        hc_down_part, pinj_p, hc.has_combine ? hc_inj : nullptr,
                        hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf, x_buf, xh2_p, xsc_p, tap_p, tap_idx, M);
                }
                return;
            }
            static const int s_hc_had64 = []() { const char* e = getenv("Q4_HC_HAD64"); return e ? atoi(e) : 0; }();
            if (M <= 8 && s_hc_had64 > 0) {
                // GB10 sm_121a 48-SM Fast Path for QTIP Had-64 HC: 144-CTA (3x48) Split-K=16 W_down + PDL!
                const dim3 g_down16(hc.has_combine ? 9 : 8, 16);
                eng_launch_pdl(g_down16, 128, 0, stream, q4_hc_down_inj_splitk_nvfp4_k<1, 16>,
                    hn_h2, hn_sc4, hn_buf, hc.w_down_q, hc.w_down_s, hc.ws2_down, winj_p, hc_down_part, pinj_p, M);
                if (s_hc_had64 == 1) {
                    eng_launch_pdl(dim3(M), 256, 0, stream, q4_hc_down_silu_reduce_sk16_k,
                        hc_down_part, pinj_p, hc_low_h2, hc_low_sc, hc.has_combine ? hc_inj : nullptr, M);
                    eng_launch_pdl(dim3(128), 256, 0, stream, q4_hc_up_128cta_sm120_k<1>,
                        hc_low_h2, hc_low_sc, hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf, x_buf, xh2_p, xsc_p, tap_p, tap_idx, M);
                    eng_launch_pdl(dim3(M), 256, 0, stream, had64_prerot_k2048_scaled_k, x_buf, x_had_h2, x_had_sc, M);
                } else if (s_hc_had64 == 2) {
                    eng_launch_pdl(dim3(64), 256, 0, stream, q4_hc_up_fused_red_nvfp4_sm120_k<1, 16>,
                        hc_down_part, pinj_p, hc.has_combine ? hc_inj : nullptr,
                        hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf, x_buf, xh2_p, xsc_p, tap_p, tap_idx, M);
                    eng_launch_pdl(dim3(M), 256, 0, stream, had64_prerot_k2048_scaled_k, x_buf, x_had_h2, x_had_sc, M);
                } else {
                    eng_launch_pdl(dim3(M), 256, 0, stream, q4_hc_down_silu_reduce_sk16_k,
                        hc_down_part, pinj_p, hc_low_h2, hc_low_sc, hc.has_combine ? hc_inj : nullptr, M);
                    eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_sigmoid_mean_had64_nvfp4_k<1>,
                        hc_low_h2, hc_low_sc, hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf,
                        x_buf, xh2_p, xsc_p, x_had_h2, x_had_sc, tap_p, tap_idx, M);
                }
                return;
            }
            const dim3 g_down(hc.has_combine ? 9 : 8, 8);
            if (M <= 8) {
                eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_nvfp4_k<1, 8>,
                    hn_h2, hn_sc4, hn_buf, hc.w_down_q, hc.w_down_s, hc.ws2_down, winj_p, hc_down_part, pinj_p, M);
            } else if (M <= 16) {
                eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_nvfp4_k<2, 8>,
                    hn_h2, hn_sc4, hn_buf, hc.w_down_q, hc.w_down_s, hc.ws2_down, winj_p, hc_down_part, pinj_p, M);
            } else {
                eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_nvfp4_k<3, 8>,
                    hn_h2, hn_sc4, hn_buf, hc.w_down_q, hc.w_down_s, hc.ws2_down, winj_p, hc_down_part, pinj_p, M);
            }
            __half2* had_p  = need_x_had64 ? x_had_h2 : nullptr;
            float*   hadsc_p = need_x_had64 ? x_had_sc : nullptr;
            static const int s_hc_fused_red = []() { const char* e = getenv("Q4_HC_FUSED_RED"); return e ? atoi(e) : 0; }();
            if (s_hc_fused_red) {
                // V5.6 sm_121a: 100% Bit-Exact Fused SPLIT_K=8 Reduce + SiLU + W_up + Had-64 (DELETES all 80 silu_reduce launches!)
                if (M <= 8) {
                    eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_fused_red8_had64_nvfp4_k<1>,
                        hc_down_part, pinj_p, hc.has_combine ? hc_inj : nullptr,
                        hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf,
                        x_buf, xh2_p, xsc_p, had_p, hadsc_p, tap_p, tap_idx, M);
                } else if (M <= 16) {
                    eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_fused_red8_had64_nvfp4_k<2>,
                        hc_down_part, pinj_p, hc.has_combine ? hc_inj : nullptr,
                        hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf,
                        x_buf, xh2_p, xsc_p, had_p, hadsc_p, tap_p, tap_idx, M);
                } else {
                    eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_fused_red8_had64_nvfp4_k<3>,
                        hc_down_part, pinj_p, hc.has_combine ? hc_inj : nullptr,
                        hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf,
                        x_buf, xh2_p, xsc_p, had_p, hadsc_p, tap_p, tap_idx, M);
                }
                return;
            }
            eng_launch_pdl(dim3(M), 256, 0, stream, q4_hc_down_silu_reduce_k,
                hc_down_part, pinj_p, hc_low_h2, hc_low_sc, hc.has_combine ? hc_inj : nullptr, M, false);

            if (M <= 8) {
                eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_sigmoid_mean_had64_nvfp4_k<1>,
                    hc_low_h2, hc_low_sc, hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf,
                    x_buf, xh2_p, xsc_p, had_p, hadsc_p, tap_p, tap_idx, M);
            } else if (M <= 16) {
                eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_sigmoid_mean_had64_nvfp4_k<2>,
                    hc_low_h2, hc_low_sc, hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf,
                    x_buf, xh2_p, xsc_p, had_p, hadsc_p, tap_p, tap_idx, M);
            } else {
                eng_launch_pdl(dim3(32), 256, 0, stream, q4_hc_up_sigmoid_mean_had64_nvfp4_k<3>,
                    hc_low_h2, hc_low_sc, hc.w_up_q, hc.w_up_s, hc.ws2_up, hn_buf,
                    x_buf, xh2_p, xsc_p, had_p, hadsc_p, tap_p, tap_idx, M);
            }
            return;
        }

        static const int s_v58_fp8_hc = []() { const char* e = getenv("Q4_V58_FP8_DEC"); return e ? atoi(e) : 1; }();
        if (s_v58_fp8_hc && M <= 24 && use_fp8 && enable_hc_fusion && hc.w_down_fp8 != nullptr && hc.w_up_fp8 != nullptr) {
            if (!already_normed) {
                eng_launch_pdl(dim3(M, 4), 256, 0, stream, q4_hc_group_norm_k,
                    h_buf, hc.hc_norm_w, hn_buf, hn_fp8, M, Q4Plan::RMS_NORM_EPS, 1.0f,
                    static_cast<__half2*>(nullptr), static_cast<float*>(nullptr), false);
            }
            const dim3 g_down(hc.has_combine ? 17 : 16, 16);
            const __nv_bfloat16* winj_p = hc.has_combine ? hc.w_inj : nullptr;
            float* pinj_p = hc.has_combine ? hc_inj_part : nullptr;
            if (M <= 8)       eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_fp8_k<1, 16>, hn_fp8, hn_buf, hc.w_down_fp8, hc.ws_down, winj_p, hc_down_part, pinj_p, M);
            else if (M <= 16) eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_fp8_k<2, 16>, hn_fp8, hn_buf, hc.w_down_fp8, hc.ws_down, winj_p, hc_down_part, pinj_p, M);
            else              eng_launch_pdl(g_down, 128, 0, stream, q4_hc_down_inj_splitk_fp8_k<3, 16>, hn_fp8, hn_buf, hc.w_down_fp8, hc.ws_down, winj_p, hc_down_part, pinj_p, M);

            eng_launch_pdl(dim3(M), 256, 0, stream, q4_hc_down_silu_reduce_sk16_fp8_k,
                hc_down_part, pinj_p, hc_low_fp8, hc.has_combine ? hc_inj : nullptr, M);

            __nv_fp8_e4m3* xfp8_p = need_x_fp8 ? x_fp8 : nullptr;
            __nv_bfloat16* tap_p  = (capture_taps && tap_idx >= 0) ? tap_feats : nullptr;
            if (M <= 8)       eng_launch_pdl(dim3(128), 256, 0, stream, q4_hc_up_128cta_fp8_k<1>, hc_low_fp8, hc.w_up_fp8, hc.ws_up, hn_buf, x_buf, xfp8_p, tap_p, tap_idx, M);
            else if (M <= 16) eng_launch_pdl(dim3(128), 256, 0, stream, q4_hc_up_128cta_fp8_k<2>, hc_low_fp8, hc.w_up_fp8, hc.ws_up, hn_buf, x_buf, xfp8_p, tap_p, tap_idx, M);
            else              eng_launch_pdl(dim3(128), 256, 0, stream, q4_hc_up_128cta_fp8_k<3>, hc_low_fp8, hc.w_up_fp8, hc.ws_up, hn_buf, x_buf, xfp8_p, tap_p, tap_idx, M);

            if (need_x_h2) {
                prescale_bf16_to_h2_k<<<M, 256, 0, stream>>>(x_buf, x_h2, x_sc, M, 2048);
            }
            if (need_x_had64) {
                eng_launch_pdl(dim3(M), 256, 0, stream, had64_prerot_k2048_scaled_k, x_buf, x_had_h2, x_had_sc, M);
            }
            return;
        }

        const bool fp8_only_hn = (M > 24 && use_fp8 && hc.w_down_fp8 != nullptr && hc.w_up_fp8 != nullptr);
        static const int s_hc_l2_ring   = []() { const char* e = getenv("Q4_HC_L2_RING");   return e ? atoi(e) : 1; }();
        static const int s_hc_ring_tile = []() { const char* e = getenv("Q4_HC_RING_TILE"); return e ? std::max(256, atoi(e)) : 2048; }();
        static const int s_hc_wdown_tc  = []() { const char* e = getenv("Q4_HC_WDOWN_TC");  return e ? atoi(e) : 0; }();
        if (fp8_only_hn && !already_normed && !need_x_h2 && s_hc_l2_ring > 0 && M > s_hc_ring_tile) {
            const int tap_min_row = (capture_taps && M > ENG_DR_RING_CAP) ? (M - ENG_DR_RING_CAP) : 0;
            const __nv_bfloat16* winj = hc.has_combine ? hc.w_inj : nullptr;
            static const int s_hc_wup_pf64_mix_ring = []() { const char* e = getenv("Q4_HC_WUP_PF64"); return e ? atoi(e) : 1; }();
            set_l2_persist_window(hn_fp8, std::min<size_t>(16ull * 1024 * 1024, static_cast<size_t>(s_hc_ring_tile) * 8192), stream);
            for (int m0 = 0; m0 < M; m0 += s_hc_ring_tile) {
                const int ms = std::min(s_hc_ring_tile, M - m0);
                q4_hc_combine_norm_winj_pf_k<<<ms, 256, 0, stream>>>(
                    h_buf + static_cast<size_t>(m0) * 8192,
                    nullptr,
                    hc_inj + static_cast<size_t>(m0) * 4,
                    hc.hc_norm_w, hn_fp8, winj, ms, Q4Plan::RMS_NORM_EPS, M);
                const bool fuse_silu_mix = (s_hc_wup_pf64_mix_ring > 0 && !need_x_had64 && ms >= 64 && s_hc_wdown_tc <= 0);
                if (s_hc_wdown_tc > 0) {
                    q4_hc_wdown_silu_fp8_tc_k<<<dim3(8, (ms + 31) / 32), 128, 0, stream>>>(
                        hc.w_down_fp8, hn_fp8, hc_low_fp8, hc.ws_down, ms);
                } else {
                    lt.run(hc.w_down_fp8, hn_fp8, hc_low, ms, 256, 8192, hc.ws_down, stream);
                    if (!fuse_silu_mix) {
                        q4_hc_down_silu_k<<<ms, 256, 0, stream>>>(hc_low, nullptr, hc_low_fp8, nullptr, nullptr, ms, 1.0f);
                    }
                }
                __nv_bfloat16* tap_sub = (capture_taps && tap_idx >= 0)
                    ? (tap_feats + static_cast<size_t>(m0) * Q4Plan::DRAFT_FC_IN_DIM) : nullptr;
                static bool s_hc_wup_pf64_mix_carve = false;
                if (s_hc_wup_pf64_mix_ring > 0 && !need_x_had64 && ms >= 64) {
                    if (!s_hc_wup_pf64_mix_carve) {
                        cudaFuncSetAttribute(q4_hc_wup_pf64_128ch_fp8_tc_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                        s_hc_wup_pf64_mix_carve = true;
                    }
                    q4_hc_wup_pf64_128ch_fp8_tc_k<<<dim3(16, (ms + 63) / 64), 256, 0, stream>>>(
                        hc.w_up_fp8, fuse_silu_mix ? nullptr : hc_low_fp8, hn_fp8,
                        x_buf + static_cast<size_t>(m0) * 2048,
                        need_x_fp8 ? (x_fp8 + static_cast<size_t>(m0) * 2048) : nullptr,
                        tap_sub, tap_idx, hc.ws_up, ms, std::max(0, tap_min_row - m0),
                        fuse_silu_mix ? hc_low : nullptr);
                } else {
                    q4_hc_wup_sigmoid_mean_had64_fp8_tc_k<<<dim3(32, (ms + 31) / 32), 128, 0, stream>>>(
                        hc.w_up_fp8, hc_low_fp8, hn_fp8,
                        x_buf + static_cast<size_t>(m0) * 2048,
                        need_x_fp8   ? (x_fp8    + static_cast<size_t>(m0) * 2048) : nullptr,
                        need_x_had64 ? (x_had_h2 + static_cast<size_t>(m0) * 1024) : nullptr,
                        need_x_had64 ? (x_had_sc + m0) : nullptr,
                        tap_sub, tap_idx, hc.ws_up, ms, std::max(0, tap_min_row - m0));
                }
            }
            set_l2_persist_window(nullptr, 0, stream);
            return;
        }
        if (!already_normed) {
            q4_hc_group_norm_k<<<dim3(M, 4), 256, 0, stream>>>(
                h_buf, hc.hc_norm_w, fp8_only_hn ? nullptr : hn_buf, use_fp8 ? hn_fp8 : nullptr, M, Q4Plan::RMS_NORM_EPS, 1.0f);
        }
        if (fp8_only_hn) {
            // Increment C2+E2 Large-M HC: L2-Warm W_inj + FP8 TC W_down + Fused FP8 TC W_up/Sigmoid/Mean/Had-64!
            if (hc.has_combine && !winj_already_computed) {
                q4_hc_winj_fp8_act_k<<<M, 128, 0, stream>>>(hn_fp8, hc.w_inj, hc_inj, M);
            }
            static const int s_hc_wup_pf64_top = []() { const char* e = getenv("Q4_HC_WUP_PF64"); return e ? atoi(e) : 1; }();
            const bool fuse_silu_wup = (!need_x_h2 && s_hc_wup_pf64_top > 0 && !need_x_had64 && M >= 2048 && s_hc_wdown_tc <= 0);
            if (s_hc_wdown_tc > 0) {
                q4_hc_wdown_silu_fp8_tc_k<<<dim3(8, (M + 31) / 32), 128, 0, stream>>>(
                    hc.w_down_fp8, hn_fp8, hc_low_fp8, hc.ws_down, M);
            } else {
                lt.run(hc.w_down_fp8, hn_fp8, hc_low, M, 256, 8192, hc.ws_down, stream);
                if (!fuse_silu_wup) {
                    q4_hc_down_silu_k<<<M, 256, 0, stream>>>(hc_low, nullptr, hc_low_fp8, nullptr, nullptr, M, 1.0f);
                }
            }
            if (!need_x_h2) {
                const int tap_min_row = (capture_taps && M > ENG_DR_RING_CAP) ? (M - ENG_DR_RING_CAP) : 0;
                static bool s_hc_wup_pf64_carve = false;
                if (s_hc_wup_pf64_top > 0 && !need_x_had64 && M >= 2048) {
                    if (!s_hc_wup_pf64_carve) {
                        cudaFuncSetAttribute(q4_hc_wup_pf64_128ch_fp8_tc_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                        s_hc_wup_pf64_carve = true;
                    }
                    q4_hc_wup_pf64_128ch_fp8_tc_k<<<dim3(16, (M + 63) / 64), 256, 0, stream>>>(
                        hc.w_up_fp8, fuse_silu_wup ? nullptr : hc_low_fp8, hn_fp8, x_buf,
                        need_x_fp8 ? x_fp8 : nullptr,
                        (capture_taps && tap_idx >= 0) ? tap_feats : nullptr,
                        tap_idx, hc.ws_up, M, tap_min_row,
                        fuse_silu_wup ? hc_low : nullptr);
                } else {
                    q4_hc_wup_sigmoid_mean_had64_fp8_tc_k<<<dim3(32, (M + 31) / 32), 128, 0, stream>>>(
                        hc.w_up_fp8, hc_low_fp8, hn_fp8, x_buf,
                        need_x_fp8 ? x_fp8 : nullptr,
                        need_x_had64 ? x_had_h2 : nullptr,
                        need_x_had64 ? x_had_sc : nullptr,
                        (capture_taps && tap_idx >= 0) ? tap_feats : nullptr,
                        tap_idx, hc.ws_up, M, tap_min_row);
                }
            } else {
                lt.run(hc.w_up_fp8, hc_low_fp8, hc_up, M, 8192, 256, hc.ws_up, stream);
                q4_hc_sigmoid_mean_had64_fp8in_k<<<M, 256, 0, stream>>>(
                    hc_up, hn_fp8, x_buf,
                    need_x_fp8 ? x_fp8 : nullptr,
                    need_x_h2 ? x_h2 : nullptr,
                    need_x_h2 ? x_sc : nullptr,
                    need_x_had64 ? x_had_h2 : nullptr,
                    need_x_had64 ? x_had_sc : nullptr,
                    (capture_taps && tap_idx >= 0) ? tap_feats : nullptr,
                    tap_idx, M);
            }
            return;
        }
        if (use_nvfp4) {
            q4_prescale_k8192_to_h2_k<<<M, 256, 0, stream>>>(hn_buf, hn_h2, hn_sc, M);
            launch_dense_nvfp4_u4_bf16(hn_buf, hc.w_down_q, hc.w_down_s, hc_low, M, 256, 8192, 256, 256,
                                       hc.ws2_down, hc.ws2_down, hc.ws2_down, stream, hn_h2, hn_sc);
        } else if (use_fp8) {
            lt.run(hc.w_down_fp8, hn_fp8, hc_low, M, 256, 8192, hc.ws_down, stream);
        } else {
            lt.run_bf16(hc.w_down, hn_buf, hc_low, M, 256, 8192, stream);
        }

        q4_hc_down_silu_k<<<M, 256, 0, stream>>>(
            hc_low, hc_low, use_fp8 ? hc_low_fp8 : nullptr,
            use_nvfp4 ? hc_low_h2 : nullptr, use_nvfp4 ? hc_low_sc : nullptr, M, 1.0f);

        if (use_nvfp4) {
            launch_dense_nvfp4_u4_bf16(hc_low, hc.w_up_q, hc.w_up_s, hc_up, M, 8192, 256, 8192, 8192,
                                       hc.ws2_up, hc.ws2_up, hc.ws2_up, stream, hc_low_h2, hc_low_sc);
        } else if (use_fp8) {
            lt.run(hc.w_up_fp8, hc_low_fp8, hc_up, M, 8192, 256, hc.ws_up, stream);
        } else {
            lt.run_bf16(hc.w_up, hc_low, hc_up, M, 8192, 256, stream);
        }

        if (hc.has_combine) {
            if (M <= ENG_MAX_TREEWY_M) {
                q4_hc_winj_smallm_k<<<4, 256, 0, stream>>>(hn_buf, hc.w_inj, hc_inj, M);
            } else {
                lt.run_bf16(hc.w_inj, hn_buf, hc_inj, M, 4, 8192, stream);
                q4_hc_inj_act_k<<<(M * 4 + 255) / 256, 256, 0, stream>>>(hc_inj, M * 4);
            }
        }

        q4_hc_sigmoid_mean_k<<<M, 256, 0, stream>>>(
            hc_up, hn_buf, x_buf,
            need_x_fp8 ? x_fp8 : nullptr,
            need_x_h2  ? x_h2  : nullptr,
            need_x_h2  ? x_sc  : nullptr,
            (capture_taps && tap_idx >= 0) ? tap_feats : nullptr,
            tap_idx, M, 1.0f);
        if (need_x_had64) {
            launch_had64_prerot(x_buf, x_had_h2, x_had_sc, M, stream);
        }
    }

    // V5.9-SMB / Wave A2: 2048-Token L2-Pinned hn_fp8[0..16MiB] Ring Combine + cuBLASLt W_down + Fused W_up TC!
    void enqueue_combine_and_hc_l2_pf(
        const HyperConnWeights& next_hc,
        int M, int tap_idx, bool capture_taps,
        bool need_x_fp8, bool need_x_had64
    ) {
        static const int s_hc_ring_tile = []() { const char* e = getenv("Q4_HC_RING_TILE"); return e ? std::max(256, atoi(e)) : 2048; }();
        static const int s_hc_wdown_tc  = []() { const char* e = getenv("Q4_HC_WDOWN_TC");  return e ? atoi(e) : 0; }();
        const int tap_min_row = (capture_taps && M > ENG_DR_RING_CAP) ? (M - ENG_DR_RING_CAP) : 0;
        const __nv_bfloat16* winj = next_hc.has_combine ? next_hc.w_inj : nullptr;
        set_l2_persist_window(hn_fp8, std::min<size_t>(16ull * 1024 * 1024, static_cast<size_t>(s_hc_ring_tile) * 8192), stream);
        for (int m0 = 0; m0 < M; m0 += s_hc_ring_tile) {
            const int ms = std::min(s_hc_ring_tile, M - m0);
            q4_hc_combine_norm_winj_pf_k<<<ms, 256, 0, stream>>>(
                h_buf  + static_cast<size_t>(m0) * 8192,
                y_buf  + static_cast<size_t>(m0) * 2048,
                hc_inj + static_cast<size_t>(m0) * 4,
                next_hc.hc_norm_w, hn_fp8, winj, ms, Q4Plan::RMS_NORM_EPS, M);
            static const int s_hc_wup_pf64_ring = []() { const char* e = getenv("Q4_HC_WUP_PF64"); return e ? atoi(e) : 1; }();
            const bool fuse_silu_ring = (s_hc_wup_pf64_ring > 0 && !need_x_had64 && ms >= 64 && s_hc_wdown_tc <= 0);
            if (s_hc_wdown_tc > 0) {
                q4_hc_wdown_silu_fp8_tc_k<<<dim3(8, (ms + 31) / 32), 128, 0, stream>>>(
                    next_hc.w_down_fp8, hn_fp8, hc_low_fp8, next_hc.ws_down, ms);
            } else {
                lt.run(next_hc.w_down_fp8, hn_fp8, hc_low, ms, 256, 8192, next_hc.ws_down, stream);
                if (!fuse_silu_ring) {
                    q4_hc_down_silu_k<<<ms, 256, 0, stream>>>(hc_low, nullptr, hc_low_fp8, nullptr, nullptr, ms, 1.0f);
                }
            }
            __nv_bfloat16* tap_sub = (capture_taps && tap_idx >= 0)
                ? (tap_feats + static_cast<size_t>(m0) * Q4Plan::DRAFT_FC_IN_DIM) : nullptr;
            static bool s_hc_wup_pf64_ring_carve = false;
            if (s_hc_wup_pf64_ring > 0 && !need_x_had64 && ms >= 64) {
                if (!s_hc_wup_pf64_ring_carve) {
                    cudaFuncSetAttribute(q4_hc_wup_pf64_128ch_fp8_tc_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_hc_wup_pf64_ring_carve = true;
                }
                q4_hc_wup_pf64_128ch_fp8_tc_k<<<dim3(16, (ms + 63) / 64), 256, 0, stream>>>(
                    next_hc.w_up_fp8, fuse_silu_ring ? nullptr : hc_low_fp8, hn_fp8,
                    x_buf + static_cast<size_t>(m0) * 2048,
                    need_x_fp8 ? (x_fp8 + static_cast<size_t>(m0) * 2048) : nullptr,
                    tap_sub, tap_idx, next_hc.ws_up, ms, std::max(0, tap_min_row - m0),
                    fuse_silu_ring ? hc_low : nullptr);
            } else {
                q4_hc_wup_sigmoid_mean_had64_fp8_tc_k<<<dim3(32, (ms + 31) / 32), 128, 0, stream>>>(
                    next_hc.w_up_fp8, hc_low_fp8, hn_fp8,
                    x_buf + static_cast<size_t>(m0) * 2048,
                    need_x_fp8   ? (x_fp8    + static_cast<size_t>(m0) * 2048) : nullptr,
                    need_x_had64 ? (x_had_h2 + static_cast<size_t>(m0) * 1024) : nullptr,
                    need_x_had64 ? (x_had_sc + m0) : nullptr,
                    tap_sub, tap_idx, next_hc.ws_up, ms, std::max(0, tap_min_row - m0));
            }
        }
        set_l2_persist_window(nullptr, 0, stream);
    }

    // ---- lm_head Helper (Exact BF16 / 1-bit Hot-Vocab Pass-1 + BF16 Refine / NVFP4 Pass-1 + BF16 Refine; Symmetric TP=1 & TP=2!) ----
    void enqueue_lm_head(
        const __nv_bfloat16* x_in, int M, LmHeadMode mode, bool need_top32, bool need_full_logits
    ) {
        const Q4RankDims d = dims();
        const int V_loc = d.vocab_local;
        const int V_off = d.vocab_off;

        if (!need_full_logits && M >= 96 && target.lm_head_fp8 != nullptr) {
            // Fast Large-M (M >= 96) 1-Pass Blackwell FP8 TC -> Top-32 -> 100% Exact BF16 Refinement! (M<=64 stays on 80MB lm_head_1bit!)
            const int64_t n_x = static_cast<int64_t>(M) * 2048;
            q4_bf16_to_fp8_e4m3_k<<<static_cast<int>((n_x / 8 + 255) / 256), 256, 0, stream>>>(x_in, x_fp8, n_x);
            __nv_bfloat16* lm_bf16_buf = reinterpret_cast<__nv_bfloat16*>(d_lm_full_logits);
            lt.run(target.lm_head_fp8, x_fp8, lm_bf16_buf, M, V_loc, 2048, target.lm_head_fp8_s, stream);
            const int R_ref = 32;
            q4_lm_bf16_extract_top_cands_k<<<M, 512, 0, stream>>>(lm_bf16_buf, d_lm_cand_vals, d_lm_cand_ids, V_loc, R_ref, V_off);
            reset_top1_k<<<(M + 31) / 32, 32, 0, stream>>>(d_top1_packed, M);
            lm_head_bf16_refine_cands_k<<<dim3(R_ref, M), 32, 0, stream>>>(
                x_in, target.lm_head_bf16, d_lm_cand_ids, d_lm_cand_vals, d_top1_packed, V_off, R_ref);
            if (need_top32) {
                lm_head_pack_top32_u64_k<<<M, 128, 0, stream>>>(d_lm_cand_vals, d_lm_cand_ids, d_lm_top32_u64, 0, R_ref);
            }
        } else if (need_full_logits || mode == LmHeadMode::FULL_BF16 || M > ENG_MAX_SPEC_M || (!use_lm_1bit && !use_lm_nvfp4)) {
            lt.run_bf16_f32(target.lm_head_bf16, x_in, d_lm_full_logits, M, V_loc, 2048, stream);
            q4_logits_argmax_f32_k<<<M, 256, 0, stream>>>(d_lm_full_logits, d_top1_packed, M, V_loc, V_off);
            if (need_top32) {
                lm_head_extract_top_cands_k<<<M, 512, 0, stream>>>(
                    d_lm_full_logits, d_top1_packed, d_lm_cand_vals, d_lm_cand_ids, V_loc, V_off, 32);
                lm_head_pack_top32_u64_k<<<M, 128, 0, stream>>>(d_lm_cand_vals, d_lm_cand_ids, d_lm_top32_u64, 0, 32);
            }
        } else if (use_lm_1bit && target.lm_head_q1 != nullptr) {
            // Ultra-Fast Tiered 3-bit Hot + 1-bit Cold Had-32 Pass-1 + Exact BF16 Top-128 Refinement (~0.42 ms on TP=1, ~0.22 ms on TP=2!)
            launch_had32_prerot(x_in, x_had_h2, M, 2048, stream, x_had_sc);
            if (M <= 8) {
                lm_head_1bit_had32_tc_top32_k<1><<<ENG_LM_CTA_GRID, 128, 0, stream>>>(
                    x_had_h2, x_had_sc, target.lm_head_q3_hot, target.lm_head_s3_hot, target.lm_head_hot_ids,
                    target.lm_head_hot_rows, target.lm_head_ws2_3b_hot,
                    target.lm_head_q1, target.lm_head_rs1, target.lm_head_cold_ids,
                    d_lm_cta_top32, M, V_loc);
            } else if (M <= 16) {
                lm_head_1bit_had32_tc_top32_k<2><<<ENG_LM_CTA_GRID, 128, 0, stream>>>(
                    x_had_h2, x_had_sc, target.lm_head_q3_hot, target.lm_head_s3_hot, target.lm_head_hot_ids,
                    target.lm_head_hot_rows, target.lm_head_ws2_3b_hot,
                    target.lm_head_q1, target.lm_head_rs1, target.lm_head_cold_ids,
                    d_lm_cta_top32, M, V_loc);
            } else if (M <= 24) {
                lm_head_1bit_had32_tc_top32_k<3><<<ENG_LM_CTA_GRID, 128, 0, stream>>>(
                    x_had_h2, x_had_sc, target.lm_head_q3_hot, target.lm_head_s3_hot, target.lm_head_hot_ids,
                    target.lm_head_hot_rows, target.lm_head_ws2_3b_hot,
                    target.lm_head_q1, target.lm_head_rs1, target.lm_head_cold_ids,
                    d_lm_cta_top32, M, V_loc);
            } else {
                for (int m0 = 0; m0 < M; m0 += 16) {
                    const int mc = std::min(16, M - m0);
                    lm_head_1bit_had32_tc_top32_k<2><<<ENG_LM_CTA_GRID, 128, 0, stream>>>(
                        x_had_h2 + static_cast<int64_t>(m0) * 1024, x_had_sc + m0,
                        target.lm_head_q3_hot, target.lm_head_s3_hot, target.lm_head_hot_ids,
                        target.lm_head_hot_rows, target.lm_head_ws2_3b_hot,
                        target.lm_head_q1, target.lm_head_rs1, target.lm_head_cold_ids,
                        d_lm_cta_top32 + static_cast<int64_t>(m0) * ENG_LM_CTA_GRID * 32,
                        mc, V_loc);
                }
            }
            const int R_ref = 128;
            lm_head_merge_cta_top128_k<<<M, 256, 0, stream>>>(
                d_lm_cta_top32, d_lm_cand_vals, d_lm_cand_ids, d_top1_packed, nullptr, R_ref);
            reset_top1_k<<<(M + 31) / 32, 32, 0, stream>>>(d_top1_packed, M);
            lm_head_bf16_refine_cands_k<<<dim3(R_ref, M), 32, 0, stream>>>(
                x_in, target.lm_head_bf16, d_lm_cand_ids, d_lm_cand_vals, d_top1_packed, V_off, R_ref);
            if (need_top32) {
                lm_head_pack_top32_u64_k<<<M, 128, 0, stream>>>(d_lm_cand_vals, d_lm_cand_ids, d_lm_top32_u64, 0, R_ref);
            }
        } else {
            // NVFP4 Pass-1 + Exact BF16 Top-128 Refinement
            prescale_bf16_to_h2_k<<<M, 256, 0, stream>>>(x_in, x_h2, x_sc, M, 2048);
            launch_dense_nvfp4_u4_w4n_f32(x_in, target.lm_head_q, target.lm_head_s, d_lm_full_logits,
                                          M, V_loc, target.lm_head_ws2, stream, x_h2, x_sc);
            q4_logits_argmax_f32_k<<<M, 256, 0, stream>>>(d_lm_full_logits, d_top1_packed, M, V_loc, V_off);
            if (mode == LmHeadMode::EXACT || need_top32) {
                const int R_ref = 128;
                lm_head_extract_top_cands_k<<<M, 512, 0, stream>>>(
                    d_lm_full_logits, d_top1_packed, d_lm_cand_vals, d_lm_cand_ids, V_loc, V_off, R_ref);
                if (mode == LmHeadMode::EXACT) {
                    reset_top1_k<<<(M + 31) / 32, 32, 0, stream>>>(d_top1_packed, M);
                    lm_head_bf16_refine_cands_k<<<dim3(R_ref, M), 32, 0, stream>>>(
                        x_in, target.lm_head_bf16, d_lm_cand_ids, d_lm_cand_vals, d_top1_packed, V_off, R_ref);
                }
                if (need_top32) {
                    lm_head_pack_top32_u64_k<<<M, 128, 0, stream>>>(d_lm_cand_vals, d_lm_cand_ids, d_lm_top32_u64, 0, R_ref);
                }
            }
        }

        if (tp_size == 2) {
            if (need_top32) {
                spark_rdma_tp3_allgather_u64(d_lm_top32_u64, d_lm_gathered_top32_u64, M * 32, stream);
                q4_tp2_reduce_top1_u64_k<<<(M + 31) / 32, 32, 0, stream>>>(d_lm_gathered_top32_u64, d_top1_packed, M, 32);
            } else {
                spark_rdma_tp3_allgather_u64(d_top1_packed, d_lm_gathered_top32_u64, M, stream);
                q4_tp2_reduce_top1_u64_k<<<(M + 31) / 32, 32, 0, stream>>>(d_lm_gathered_top32_u64, d_top1_packed, M, 1);
            }
        }
    }

    // ---- QTIP L=16 HYB-2048 + Had-64 MoE & Shared Expert TC Dispatchers (supports MIP-0 Hero, Tail QTIP, & TP=1/TP=2!) ----
    void launch_moe_qtip_s1_tc(const TargetLayerWeights& ly, dim3 g1, int m_tile_sel, float* inter_amax_ptr, bool out_bf16 = false, const uint8_t* hero_mask = nullptr,
                               const int32_t* act_exps = nullptr, const int32_t* act_offs = nullptr, const int32_t* num_act = nullptr,
                               bool use_tail_qtip = false, cudaStream_t st = nullptr) {
        const Q4RankDims d = dims();
        const cudaStream_t s_use = st ? st : stream;
        const int32_t* ae = act_exps ? act_exps : moe_active_exps;
        const int32_t* ao = act_offs ? act_offs : moe_active_offs;
        const int32_t* na = num_act  ? num_act  : moe_num_active;
        const uint4*  w_q  = use_tail_qtip ? ly.moe_w13_tail_qtip_q  : ly.moe_w13_qtip_q;
        const __half* w_rs = use_tail_qtip ? ly.moe_w13_tail_qtip_rs : ly.moe_w13_qtip_rs;
        const int     kbx2 = use_tail_qtip ? ly.qtip_tail_w13_bits_x2 : ly.qtip_w13_bits_x2;
        auto disp = [&](auto kb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            const int mpdl = eng_pdl_enabled() ? 1 : 0;
            if (out_bf16) {
                if (m_tile_sel <= 16) {
                    eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 16, true>,
                        x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                        ae, ao, na, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
                } else if (m_tile_sel <= 24) {
                    eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 24, true>,
                        x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                        ae, ao, na, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
                } else if (m_tile_sel <= 32) {
                    eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 32, true>,
                        x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                        ae, ao, na, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
                } else if (m_tile_sel <= 48) {
                    eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 48, true>,
                        x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                        ae, ao, na, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
                } else {
                    eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 64, true>,
                        x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                        ae, ao, na, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
                }
            } else if (m_tile_sel <= 8) {
                eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 8, false>,
                    x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
            } else if (m_tile_sel <= 16) {
                eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 16, false>,
                    x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
            } else if (m_tile_sel <= 24) {
                eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 24, false>,
                    x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
            } else if (m_tile_sel <= 32) {
                eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 32, false>,
                    x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
            } else if (m_tile_sel <= 48) {
                eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 48, false>,
                    x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
            } else {
                eng_launch_pdl(g1, 128, 0, s_use, moe_qtip_stage1_tc_k<KB, 64, false>,
                    x_had_h2, x_had_sc, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, mpdl, inter_amax_ptr, hero_mask);
            }
        };
        switch (kbx2) {
            case 3: disp(EngIntTag<3>{}); break;
            case 4: disp(EngIntTag<4>{}); break;
            case 5: disp(EngIntTag<5>{}); break;
            case 6: disp(EngIntTag<6>{}); break;
            case 7: disp(EngIntTag<7>{}); break;
        }
    }

    void launch_moe_qtip_s2_tc(const TargetLayerWeights& ly, dim3 g2, int m_tile_sel, const float* inter_amax_ptr,
                               const __half2* inter_had_h2_ptr = nullptr, const uint8_t* hero_mask = nullptr,
                               const int32_t* act_exps = nullptr, const int32_t* act_offs = nullptr, const int32_t* num_act = nullptr,
                               bool use_tail_qtip = false, cudaStream_t st = nullptr) {
        const Q4RankDims d = dims();
        const cudaStream_t s_use = st ? st : stream;
        const int32_t* ae = act_exps ? act_exps : moe_active_exps;
        const int32_t* ao = act_offs ? act_offs : moe_active_offs;
        const int32_t* na = num_act  ? num_act  : moe_num_active;
        const uint4*  w_q  = use_tail_qtip ? ly.moe_w2_tail_qtip_q  : ly.moe_w2_qtip_q;
        const __half* w_rs = use_tail_qtip ? ly.moe_w2_tail_qtip_rs : ly.moe_w2_qtip_rs;
        const int     kbx2 = use_tail_qtip ? ly.qtip_tail_w2_bits_x2 : ly.qtip_w2_bits_x2;
        auto disp = [&](auto kb_tag, auto nb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            constexpr int NB = decltype(nb_tag)::value;
            const int mpdl = eng_pdl_enabled() ? 1 : 0;
            if (m_tile_sel <= 8) {
                eng_launch_pdl(g2, 128, 0, s_use, moe_qtip_stage2_tc_k<KB, NB, 8>,
                    moe_inter, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, mpdl, inter_amax_ptr, inter_had_h2_ptr, hero_mask);
            } else if (m_tile_sel <= 16) {
                eng_launch_pdl(g2, 128, 0, s_use, moe_qtip_stage2_tc_k<KB, NB, 16>,
                    moe_inter, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, mpdl, inter_amax_ptr, inter_had_h2_ptr, hero_mask);
            } else if (m_tile_sel <= 24) {
                eng_launch_pdl(g2, 128, 0, s_use, moe_qtip_stage2_tc_k<KB, NB, 24>,
                    moe_inter, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, mpdl, inter_amax_ptr, inter_had_h2_ptr, hero_mask);
            } else if (m_tile_sel <= 32) {
                eng_launch_pdl(g2, 128, 0, s_use, moe_qtip_stage2_tc_k<KB, NB, 32>,
                    moe_inter, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, mpdl, inter_amax_ptr, inter_had_h2_ptr, hero_mask);
            } else if (m_tile_sel <= 48) {
                eng_launch_pdl(g2, 128, 0, s_use, moe_qtip_stage2_tc_k<KB, NB, 48>,
                    moe_inter, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, mpdl, inter_amax_ptr, inter_had_h2_ptr, hero_mask);
            } else {
                eng_launch_pdl(g2, 128, 0, s_use, moe_qtip_stage2_tc_k<KB, NB, 64>,
                    moe_inter, w_q, w_rs, target.qtip_lut_hyb2048,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, mpdl, inter_amax_ptr, inter_had_h2_ptr, hero_mask);
            }
        };
        auto disp_kb = [&](auto nb_tag) {
            switch (kbx2) {
                case 3: disp(EngIntTag<3>{}, nb_tag); break;
                case 4: disp(EngIntTag<4>{}, nb_tag); break;
                case 5: disp(EngIntTag<5>{}, nb_tag); break;
                case 6: disp(EngIntTag<6>{}, nb_tag); break;
                case 7: disp(EngIntTag<7>{}, nb_tag); break;
            }
        };
        if (d.moe_n_blks == 16) disp_kb(EngIntTag<16>{});
        else                    disp_kb(EngIntTag<32>{});
    }

    void launch_moe_qtip_s1_pf128_tc(const TargetLayerWeights& ly, int n_tile_slots, bool out_bf16, __half2* inter_had_out = nullptr) {
        const Q4RankDims d = dims();
        const dim3 g1((d.moe_n_blks + 3) / 4, n_tile_slots);
        auto disp = [&](auto kb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            static bool s_carve = false;
            if (!s_carve) {
                cudaFuncSetAttribute(moe_qtip_stage1_pf128_tc_k<KB, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_qtip_stage1_pf128_tc_k<KB, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_carve = true;
            }
            if (out_bf16) {
                moe_qtip_stage1_pf128_tc_k<KB, true><<<g1, 128, 0, stream>>>(
                    x_had_h2, x_had_sc, ly.moe_w13_qtip_q, ly.moe_w13_qtip_rs, target.qtip_lut_hyb2048,
                    d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, inter_had_out);
            } else {
                moe_qtip_stage1_pf128_tc_k<KB, false><<<g1, 128, 0, stream>>>(
                    x_had_h2, x_had_sc, ly.moe_w13_qtip_q, ly.moe_w13_qtip_rs, target.qtip_lut_hyb2048,
                    d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, inter_had_out);
            }
        };
        switch (ly.qtip_w13_bits_x2) {
            case 3: disp(EngIntTag<3>{}); break;
            case 4: disp(EngIntTag<4>{}); break;
            case 5: disp(EngIntTag<5>{}); break;
            case 6: disp(EngIntTag<6>{}); break;
            case 7: disp(EngIntTag<7>{}); break;
        }
    }

    void launch_moe_qtip_s2_pf128_tc(const TargetLayerWeights& ly, int n_tile_slots, bool direct_atomic_y = false, bool fused_had64_s1 = false) {
        const Q4RankDims d = dims();
        const dim3 g2(16, n_tile_slots);
        const float* amax_arg = fused_had64_s1 ? nullptr : moe_inter_amax;
        auto disp = [&](auto kb_tag, auto nb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            constexpr int NB = decltype(nb_tag)::value;
            static bool s_carve2 = false;
            if (!s_carve2) {
                cudaFuncSetAttribute(moe_qtip_stage2_pf128_tc_k<KB, NB, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_qtip_stage2_pf128_tc_k<KB, NB, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_carve2 = true;
            }
            if (direct_atomic_y) {
                moe_qtip_stage2_pf128_tc_k<KB, NB, true><<<g2, 128, 0, stream>>>(
                    moe_inter_had_h2, amax_arg, ly.moe_w2_qtip_q, ly.moe_w2_qtip_rs, target.qtip_lut_hyb2048,
                    d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, y_buf, d.moe_inter);
            } else {
                moe_qtip_stage2_pf128_tc_k<KB, NB, false><<<g2, 128, 0, stream>>>(
                    moe_inter_had_h2, amax_arg, ly.moe_w2_qtip_q, ly.moe_w2_qtip_rs, target.qtip_lut_hyb2048,
                    d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter);
            }
        };
        auto disp_kb = [&](auto nb_tag) {
            switch (ly.qtip_w2_bits_x2) {
                case 3: disp(EngIntTag<3>{}, nb_tag); break;
                case 4: disp(EngIntTag<4>{}, nb_tag); break;
                case 5: disp(EngIntTag<5>{}, nb_tag); break;
                case 6: disp(EngIntTag<6>{}, nb_tag); break;
                case 7: disp(EngIntTag<7>{}, nb_tag); break;
            }
        };
        if (d.moe_n_blks == 16) disp_kb(EngIntTag<16>{});
        else                    disp_kb(EngIntTag<32>{});
    }

    static void set_l2_persist_window(const void* ptr, size_t bytes, cudaStream_t st) {
        static const int s_pin = []() { const char* e = getenv("Q4_L2_PIN_MOE"); return e ? atoi(e) : 0; }();
        if (s_pin <= 0) return;
        static int s_max_l2 = -1;
        if (s_max_l2 < 0) {
            int max_l2 = 0;
            if (cudaDeviceGetAttribute(&max_l2, cudaDevAttrMaxPersistingL2CacheSize, 0) == cudaSuccess && max_l2 > 0) {
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(max_l2));
                s_max_l2 = max_l2;
            } else {
                s_max_l2 = 0;
            }
        }
        if (s_max_l2 <= 0) return;
        cudaStreamAttrValue attr = {};
        if (ptr != nullptr && bytes > 0) {
            const size_t win = std::min<size_t>(bytes, static_cast<size_t>(s_max_l2));
            attr.accessPolicyWindow.base_ptr  = const_cast<void*>(ptr);
            attr.accessPolicyWindow.num_bytes = win;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        } else {
            attr.accessPolicyWindow.base_ptr  = nullptr;
            attr.accessPolicyWindow.num_bytes = 0;
            attr.accessPolicyWindow.hitRatio  = 0.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
        }
        cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
    }

    void launch_moe_qtip_s1_pf64_tc(const TargetLayerWeights& ly, int n_tile_slots, bool out_bf16, __half2* inter_had_out = nullptr) {
        const Q4RankDims d = dims();
        static const int s_pf64_8w = []() { const char* e = getenv("Q4_PF64_8W"); return e ? atoi(e) : 1; }();
        if (s_pf64_8w > 0 && inter_had_out != nullptr) {
            const dim3 g1_8w((d.moe_n_blks + 7) / 8, n_tile_slots);
            auto disp8 = [&](auto kb_tag) {
                constexpr int KB = decltype(kb_tag)::value;
                static bool s_carve8 = false;
                if (!s_carve8) {
                    cudaFuncSetAttribute(moe_qtip_stage1_pf64_8w_tc_k<KB>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_carve8 = true;
                }
                moe_qtip_stage1_pf64_8w_tc_k<KB><<<g1_8w, 256, 0, stream>>>(
                    x_had_h2, x_had_sc, ly.moe_w13_qtip_q, ly.moe_w13_qtip_rs, target.qtip_lut_hyb2048,
                    d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                    inter_had_out, d.moe_inter, d.moe_n_blks);
            };
            switch (ly.qtip_w13_bits_x2) {
                case 3: disp8(EngIntTag<3>{}); break;
                case 4: disp8(EngIntTag<4>{}); break;
                case 5: disp8(EngIntTag<5>{}); break;
                case 6: disp8(EngIntTag<6>{}); break;
                case 7: disp8(EngIntTag<7>{}); break;
            }
            return;
        }
        const dim3 g1((d.moe_n_blks + 3) / 4, n_tile_slots);
        auto disp = [&](auto kb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            static bool s_carve = false;
            if (!s_carve) {
                cudaFuncSetAttribute(moe_qtip_stage1_pf64_tc_k<KB, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_qtip_stage1_pf64_tc_k<KB, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_carve = true;
            }
            if (out_bf16) {
                moe_qtip_stage1_pf64_tc_k<KB, true><<<g1, 128, 0, stream>>>(
                    x_had_h2, x_had_sc, ly.moe_w13_qtip_q, ly.moe_w13_qtip_rs, target.qtip_lut_hyb2048,
                    d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, inter_had_out);
            } else {
                moe_qtip_stage1_pf64_tc_k<KB, false><<<g1, 128, 0, stream>>>(
                    x_had_h2, x_had_sc, ly.moe_w13_qtip_q, ly.moe_w13_qtip_rs, target.qtip_lut_hyb2048,
                    d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, inter_had_out);
            }
        };
        switch (ly.qtip_w13_bits_x2) {
            case 3: disp(EngIntTag<3>{}); break;
            case 4: disp(EngIntTag<4>{}); break;
            case 5: disp(EngIntTag<5>{}); break;
            case 6: disp(EngIntTag<6>{}); break;
            case 7: disp(EngIntTag<7>{}); break;
        }
    }

    void launch_moe_qtip_s2_pf64_tc(const TargetLayerWeights& ly, int n_tile_slots, bool direct_atomic_y = false, bool fused_had64_s1 = false) {
        const Q4RankDims d = dims();
        const float* amax_arg = fused_had64_s1 ? nullptr : moe_inter_amax;
        static const int s_pf64_8w2 = []() { const char* e = getenv("Q4_PF64_8W"); return e ? atoi(e) : 1; }();
        if (s_pf64_8w2 > 0) {
            const dim3 g2_8w(8, n_tile_slots);
            auto disp8 = [&](auto kb_tag, auto nb_tag) {
                constexpr int KB = decltype(kb_tag)::value;
                constexpr int NB = decltype(nb_tag)::value;
                static bool s_carve2_8w = false;
                if (!s_carve2_8w) {
                    cudaFuncSetAttribute(moe_qtip_stage2_pf64_8w_tc_k<KB, NB, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    cudaFuncSetAttribute(moe_qtip_stage2_pf64_8w_tc_k<KB, NB, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_carve2_8w = true;
                }
                if (direct_atomic_y) {
                    moe_qtip_stage2_pf64_8w_tc_k<KB, NB, true><<<g2_8w, 256, 0, stream>>>(
                        moe_inter_had_h2, amax_arg, ly.moe_w2_qtip_q, ly.moe_w2_qtip_rs, target.qtip_lut_hyb2048,
                        d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                        moe_exp_slots, moe_exp_wts, y_buf, d.moe_inter);
                } else {
                    moe_qtip_stage2_pf64_8w_tc_k<KB, NB, false><<<g2_8w, 256, 0, stream>>>(
                        moe_inter_had_h2, amax_arg, ly.moe_w2_qtip_q, ly.moe_w2_qtip_rs, target.qtip_lut_hyb2048,
                        d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                        moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter);
                }
            };
            auto disp_kb8 = [&](auto nb_tag) {
                switch (ly.qtip_w2_bits_x2) {
                    case 3: disp8(EngIntTag<3>{}, nb_tag); break;
                    case 4: disp8(EngIntTag<4>{}, nb_tag); break;
                    case 5: disp8(EngIntTag<5>{}, nb_tag); break;
                    case 6: disp8(EngIntTag<6>{}, nb_tag); break;
                    case 7: disp8(EngIntTag<7>{}, nb_tag); break;
                }
            };
            if (d.moe_n_blks == 16) disp_kb8(EngIntTag<16>{});
            else                    disp_kb8(EngIntTag<32>{});
            return;
        }
        const dim3 g2(16, n_tile_slots);
        auto disp = [&](auto kb_tag, auto nb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            constexpr int NB = decltype(nb_tag)::value;
            static bool s_carve2 = false;
            if (!s_carve2) {
                cudaFuncSetAttribute(moe_qtip_stage2_pf64_tc_k<KB, NB, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_qtip_stage2_pf64_tc_k<KB, NB, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_carve2 = true;
            }
            if (direct_atomic_y) {
                moe_qtip_stage2_pf64_tc_k<KB, NB, true><<<g2, 128, 0, stream>>>(
                    moe_inter_had_h2, amax_arg, ly.moe_w2_qtip_q, ly.moe_w2_qtip_rs, target.qtip_lut_hyb2048,
                    d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, y_buf, d.moe_inter);
            } else {
                moe_qtip_stage2_pf64_tc_k<KB, NB, false><<<g2, 128, 0, stream>>>(
                    moe_inter_had_h2, amax_arg, ly.moe_w2_qtip_q, ly.moe_w2_qtip_rs, target.qtip_lut_hyb2048,
                    d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter);
            }
        };
        auto disp_kb = [&](auto nb_tag) {
            switch (ly.qtip_w2_bits_x2) {
                case 3: disp(EngIntTag<3>{}, nb_tag); break;
                case 4: disp(EngIntTag<4>{}, nb_tag); break;
                case 5: disp(EngIntTag<5>{}, nb_tag); break;
                case 6: disp(EngIntTag<6>{}, nb_tag); break;
                case 7: disp(EngIntTag<7>{}, nb_tag); break;
            }
        };
        if (d.moe_n_blks == 16) disp_kb(EngIntTag<16>{});
        else                    disp_kb(EngIntTag<32>{});
    }

    // ---- ALDRISE-LOD Bit-LOD: Packed 2.0-Bit Lloyd-Max Had-64 MoE TC Dispatchers ----
    void launch_moe_2bit_s1_tc(const TargetLayerWeights& ly, dim3 g1, int m_tile_sel, float* inter_amax_ptr, bool out_fp16 = false, const uint8_t* hero_mask = nullptr,
                               const int32_t* act_exps = nullptr, const int32_t* act_offs = nullptr, const int32_t* num_act = nullptr, cudaStream_t st = nullptr) {
        const Q4RankDims d = dims();
        const cudaStream_t s_use = st ? st : stream;
        const int32_t* ae = act_exps ? act_exps : moe_active_exps;
        const int32_t* ao = act_offs ? act_offs : moe_active_offs;
        const int32_t* na = num_act  ? num_act  : moe_num_active;
        auto disp = [&](auto g64_tag) {
            constexpr bool G64 = decltype(g64_tag)::value;
            if (out_fp16) {
                if (m_tile_sel <= 16) {
                    moe_2bit_stage1_tc_k<G64, 16, true><<<g1, 128, 0, s_use>>>(
                        x_had_h2, x_had_sc, ly.moe_w13_2bit_q, ly.moe_w13_2bit_s, target.moe_2bit_lut16,
                        ae, ao, na, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, 0, inter_amax_ptr, hero_mask);
                } else if (m_tile_sel <= 24) {
                    moe_2bit_stage1_tc_k<G64, 24, true><<<g1, 128, 0, s_use>>>(
                        x_had_h2, x_had_sc, ly.moe_w13_2bit_q, ly.moe_w13_2bit_s, target.moe_2bit_lut16,
                        ae, ao, na, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, 0, inter_amax_ptr, hero_mask);
                } else {
                    moe_2bit_stage1_tc_k<G64, 32, true><<<g1, 128, 0, s_use>>>(
                        x_had_h2, x_had_sc, ly.moe_w13_2bit_q, ly.moe_w13_2bit_s, target.moe_2bit_lut16,
                        ae, ao, na, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, 0, inter_amax_ptr, hero_mask);
                }
            } else if (m_tile_sel <= 8) {
                moe_2bit_stage1_tc_k<G64, 8, false><<<g1, 128, 0, s_use>>>(
                    x_had_h2, x_had_sc, ly.moe_w13_2bit_q, ly.moe_w13_2bit_s, target.moe_2bit_lut16,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, 0, inter_amax_ptr, hero_mask);
            } else if (m_tile_sel <= 16) {
                moe_2bit_stage1_tc_k<G64, 16, false><<<g1, 128, 0, s_use>>>(
                    x_had_h2, x_had_sc, ly.moe_w13_2bit_q, ly.moe_w13_2bit_s, target.moe_2bit_lut16,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, 0, inter_amax_ptr, hero_mask);
            } else if (m_tile_sel <= 24) {
                moe_2bit_stage1_tc_k<G64, 24, false><<<g1, 128, 0, s_use>>>(
                    x_had_h2, x_had_sc, ly.moe_w13_2bit_q, ly.moe_w13_2bit_s, target.moe_2bit_lut16,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, 0, inter_amax_ptr, hero_mask);
            } else {
                moe_2bit_stage1_tc_k<G64, 32, false><<<g1, 128, 0, s_use>>>(
                    x_had_h2, x_had_sc, ly.moe_w13_2bit_q, ly.moe_w13_2bit_s, target.moe_2bit_lut16,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, 0, inter_amax_ptr, hero_mask);
            }
        };
        if (ly.moe_2bit_g64) disp(std::true_type{});
        else                 disp(std::false_type{});
    }

    void launch_moe_2bit_s2_tc(const TargetLayerWeights& ly, dim3 g2, int m_tile_sel, const float* inter_amax_ptr,
                               const __half2* inter_had_h2_ptr = nullptr, const uint8_t* hero_mask = nullptr,
                               const int32_t* act_exps = nullptr, const int32_t* act_offs = nullptr, const int32_t* num_act = nullptr, cudaStream_t st = nullptr) {
        const Q4RankDims d = dims();
        const cudaStream_t s_use = st ? st : stream;
        const int32_t* ae = act_exps ? act_exps : moe_active_exps;
        const int32_t* ao = act_offs ? act_offs : moe_active_offs;
        const int32_t* na = num_act  ? num_act  : moe_num_active;
        auto disp = [&](auto g64_tag, auto nkt_tag) {
            constexpr bool G64 = decltype(g64_tag)::value;
            constexpr int  NKT = decltype(nkt_tag)::value;
            if (m_tile_sel <= 8) {
                moe_2bit_stage2_tc_k<G64, 8, NKT><<<g2, 128, 0, s_use>>>(
                    moe_inter, ly.moe_w2_2bit_q, ly.moe_w2_2bit_s, target.moe_2bit_lut16,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0, inter_amax_ptr, inter_had_h2_ptr, ly.moe_out_scale, hero_mask);
            } else if (m_tile_sel <= 16) {
                moe_2bit_stage2_tc_k<G64, 16, NKT><<<g2, 128, 0, s_use>>>(
                    moe_inter, ly.moe_w2_2bit_q, ly.moe_w2_2bit_s, target.moe_2bit_lut16,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0, inter_amax_ptr, inter_had_h2_ptr, ly.moe_out_scale, hero_mask);
            } else if (m_tile_sel <= 24) {
                moe_2bit_stage2_tc_k<G64, 24, NKT><<<g2, 128, 0, s_use>>>(
                    moe_inter, ly.moe_w2_2bit_q, ly.moe_w2_2bit_s, target.moe_2bit_lut16,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0, inter_amax_ptr, inter_had_h2_ptr, ly.moe_out_scale, hero_mask);
            } else {
                moe_2bit_stage2_tc_k<G64, 32, NKT><<<g2, 128, 0, s_use>>>(
                    moe_inter, ly.moe_w2_2bit_q, ly.moe_w2_2bit_s, target.moe_2bit_lut16,
                    ae, ao, na, moe_exp_counts, moe_exp_toks,
                    moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0, inter_amax_ptr, inter_had_h2_ptr, ly.moe_out_scale, hero_mask);
            }
        };
        auto disp_nkt = [&](auto nkt_tag) {
            if (ly.moe_2bit_g64) disp(std::true_type{}, nkt_tag);
            else                 disp(std::false_type{}, nkt_tag);
        };
        if (d.moe_n_blks == 16) disp_nkt(EngIntTag<2>{});
        else                    disp_nkt(EngIntTag<4>{});
    }

    void launch_shared_qtip_s1_tc(const TargetLayerWeights& ly, int M, float* sh_inter_dst, float* sh_blk_amax_dst) {
        const Q4RankDims d = dims();
        const int mt = (M <= 8) ? 8 : ((M <= 16 || M > 24) ? 16 : 24);
        auto disp = [&](auto kb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            if (mt <= 8)       shared_qtip_stage1_tc_k<KB, 8> <<<d.moe_n_blks, 128, 0, stream>>>(x_had_h2, x_had_sc, ly.sh_w13_qtip_q, ly.sh_w13_qtip_rs, target.qtip_lut_hyb2048, sh_inter_dst, sh_blk_amax_dst, M, d.shared_inter);
            else if (mt <= 16) shared_qtip_stage1_tc_k<KB, 16><<<d.moe_n_blks, 128, 0, stream>>>(x_had_h2, x_had_sc, ly.sh_w13_qtip_q, ly.sh_w13_qtip_rs, target.qtip_lut_hyb2048, sh_inter_dst, sh_blk_amax_dst, M, d.shared_inter);
            else               shared_qtip_stage1_tc_k<KB, 24><<<d.moe_n_blks, 128, 0, stream>>>(x_had_h2, x_had_sc, ly.sh_w13_qtip_q, ly.sh_w13_qtip_rs, target.qtip_lut_hyb2048, sh_inter_dst, sh_blk_amax_dst, M, d.shared_inter);
        };
        switch (ly.qtip_w13_bits_x2) {
            case 4: disp(EngIntTag<4>{}); break;
            case 5: disp(EngIntTag<5>{}); break;
            case 6: disp(EngIntTag<6>{}); break;
            case 7: disp(EngIntTag<7>{}); break;
        }
    }

    void launch_shared_qtip_s2_combine_tc(const TargetLayerWeights& ly, int M, const float* sh_inter_src, const float* sh_blk_amax_src) {
        const Q4RankDims d = dims();
        const int mt = (M <= 8) ? 8 : ((M <= 16 || M > 24) ? 16 : 24);
        auto disp = [&](auto kb_tag, auto nb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            constexpr int NB = decltype(nb_tag)::value;
            if (mt <= 8)       shared_qtip_down_combine_tc_k<KB, NB, 8> <<<64, 128, 0, stream>>>(sh_inter_src, sh_blk_amax_src, ly.sh_w2_qtip_q, ly.sh_w2_qtip_rs, target.qtip_lut_hyb2048, sh_gate_sig, topk_ids, moe_slot_out, y_buf, M, d.shared_inter);
            else if (mt <= 16) shared_qtip_down_combine_tc_k<KB, NB, 16><<<64, 128, 0, stream>>>(sh_inter_src, sh_blk_amax_src, ly.sh_w2_qtip_q, ly.sh_w2_qtip_rs, target.qtip_lut_hyb2048, sh_gate_sig, topk_ids, moe_slot_out, y_buf, M, d.shared_inter);
            else               shared_qtip_down_combine_tc_k<KB, NB, 24><<<64, 128, 0, stream>>>(sh_inter_src, sh_blk_amax_src, ly.sh_w2_qtip_q, ly.sh_w2_qtip_rs, target.qtip_lut_hyb2048, sh_gate_sig, topk_ids, moe_slot_out, y_buf, M, d.shared_inter);
        };
        auto disp_kb = [&](auto nb_tag) {
            switch (ly.qtip_w2_bits_x2) {
                case 4: disp(EngIntTag<4>{}, nb_tag); break;
                case 5: disp(EngIntTag<5>{}, nb_tag); break;
                case 6: disp(EngIntTag<6>{}, nb_tag); break;
                case 7: disp(EngIntTag<7>{}, nb_tag); break;
            }
        };
        if (d.moe_n_blks == 16) disp_kb(EngIntTag<16>{});
        else                    disp_kb(EngIntTag<32>{});
    }


    // Stage 3A/V3: Fast Split-K=4 + Single-Pass Had-64 + Pre-Rotated Shared Expert QTIP TC (M <= 32, split S1/S2 for Async Overlap!)
    void launch_shared_qtip_fast_s1_tc(const TargetLayerWeights& ly, int M, cudaStream_t st = nullptr) {
        const Q4RankDims d = dims();
        const cudaStream_t s_use = st ? st : stream;
        const int mt = (M <= 8) ? 8 : ((M <= 16) ? 16 : ((M <= 24) ? 24 : 32));
        auto disp1 = [&](auto kb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            if (mt <= 8)       eng_launch_pdl(dim3(d.moe_n_blks, 4), 128, 0, s_use, shared_qtip_stage1_splitk_tc_k<KB, 8, 4>,  x_had_h2, ly.sh_w13_qtip_q, target.qtip_lut_hyb2048, sh_s1_part, M);
            else if (mt <= 16) eng_launch_pdl(dim3(d.moe_n_blks, 4), 128, 0, s_use, shared_qtip_stage1_splitk_tc_k<KB, 16, 4>, x_had_h2, ly.sh_w13_qtip_q, target.qtip_lut_hyb2048, sh_s1_part, M);
            else if (mt <= 24) eng_launch_pdl(dim3(d.moe_n_blks, 4), 128, 0, s_use, shared_qtip_stage1_splitk_tc_k<KB, 24, 4>, x_had_h2, ly.sh_w13_qtip_q, target.qtip_lut_hyb2048, sh_s1_part, M);
            else               eng_launch_pdl(dim3(d.moe_n_blks, 4), 128, 0, s_use, shared_qtip_stage1_splitk_tc_k<KB, 32, 4>, x_had_h2, ly.sh_w13_qtip_q, target.qtip_lut_hyb2048, sh_s1_part, M);
        };
        switch (ly.qtip_w13_bits_x2) {
            case 4: disp1(EngIntTag<4>{}); break;
            case 5: disp1(EngIntTag<5>{}); break;
            case 6: disp1(EngIntTag<6>{}); break;
            case 7: disp1(EngIntTag<7>{}); break;
        }
        eng_launch_pdl(dim3(M), 256, 0, s_use, shared_qtip_s1_reduce_swiglu_had64_k,
            sh_s1_part, ly.sh_w13_qtip_rs, x_had_sc, sh_had_h2, sh_had_sc, M, d.shared_inter);
    }
    void launch_shared_qtip_fast_s2_tc(const TargetLayerWeights& ly, int M, cudaStream_t st = nullptr, float* sh_down_out = nullptr) {
        const Q4RankDims d = dims();
        const cudaStream_t s_use = st ? st : stream;
        const int mt = (M <= 8) ? 8 : ((M <= 16) ? 16 : ((M <= 24) ? 24 : 32));
        auto disp2 = [&](auto kb_tag, auto nb_tag) {
            constexpr int KB = decltype(kb_tag)::value;
            constexpr int NB = decltype(nb_tag)::value;
            if (mt <= 8)       eng_launch_pdl(dim3(64), 128, 0, s_use, shared_qtip_down_combine_prerot_tc_k<KB, NB, 8>,  sh_had_h2, sh_had_sc, ly.sh_w2_qtip_q, ly.sh_w2_qtip_rs, target.qtip_lut_hyb2048, sh_gate_sig, topk_ids, moe_slot_out, y_buf, M, sh_down_out);
            else if (mt <= 16) eng_launch_pdl(dim3(64), 128, 0, s_use, shared_qtip_down_combine_prerot_tc_k<KB, NB, 16>, sh_had_h2, sh_had_sc, ly.sh_w2_qtip_q, ly.sh_w2_qtip_rs, target.qtip_lut_hyb2048, sh_gate_sig, topk_ids, moe_slot_out, y_buf, M, sh_down_out);
            else if (mt <= 24) eng_launch_pdl(dim3(64), 128, 0, s_use, shared_qtip_down_combine_prerot_tc_k<KB, NB, 24>, sh_had_h2, sh_had_sc, ly.sh_w2_qtip_q, ly.sh_w2_qtip_rs, target.qtip_lut_hyb2048, sh_gate_sig, topk_ids, moe_slot_out, y_buf, M, sh_down_out);
            else               eng_launch_pdl(dim3(64), 128, 0, s_use, shared_qtip_down_combine_prerot_tc_k<KB, NB, 32>, sh_had_h2, sh_had_sc, ly.sh_w2_qtip_q, ly.sh_w2_qtip_rs, target.qtip_lut_hyb2048, sh_gate_sig, topk_ids, moe_slot_out, y_buf, M, sh_down_out);
        };
        auto disp_kb = [&](auto nb_tag) {
            switch (ly.qtip_w2_bits_x2) {
                case 4: disp2(EngIntTag<4>{}, nb_tag); break;
                case 5: disp2(EngIntTag<5>{}, nb_tag); break;
                case 6: disp2(EngIntTag<6>{}, nb_tag); break;
                case 7: disp2(EngIntTag<7>{}, nb_tag); break;
            }
        };
        if (d.moe_n_blks == 16) disp_kb(EngIntTag<16>{});
        else                    disp_kb(EngIntTag<32>{});
    }

    void launch_shared_qtip_fast_tc(const TargetLayerWeights& ly, int M) {
        launch_shared_qtip_fast_s1_tc(ly, M, stream);
        launch_shared_qtip_fast_s2_tc(ly, M);
    }

    // ---- Target 40-Layer Forward Pass ----
    // Works for Prefill (M<=1024, commit_direct=1), M=1 AR (commit_direct=1),
    // Linear Speculative (M<=24, commit_direct=0, is_tree=false), and UBTree (M<=24, commit_direct=0, is_tree=true)!
    struct SubProf {
        float ple_ms = 0, hc_ms = 0, gdn_gemm_ms = 0, gdn_rec_ms = 0, attn_gemm_ms = 0, attn_core_ms = 0;
        float moe_route_ms = 0, moe_s1_ms = 0, moe_s2_ms = 0, shared_ms = 0, lm_ms = 0, rdma_ms = 0;
    };
    void enqueue_target_forward(
        int M, bool commit_direct, bool is_qsa_active, bool is_tree,
        bool capture_taps, bool run_lm_head, bool need_top32, LmHeadMode lm_mode,
        bool do_debug_dump = false, int moe_prof = 0,
        int slot_id = 0, const BatchPackMeta* bmeta_dev = nullptr, int batch_B = 1, int batch_Mb = 0,
        int slot_cur_pos = -1, SubProf* sp_out = nullptr
    ) {
        const Q4RankDims d = dims();
        cudaEvent_t pe0 = nullptr, pe1 = nullptr;
        if (sp_out) {
            cudaEventCreate(&pe0); cudaEventCreate(&pe1);
        }
        auto p_start = [&]() { if (sp_out) cudaEventRecord(pe0, stream); };
        auto p_end = [&](float& dst) {
            if (sp_out) {
                cudaEventRecord(pe1, stream); cudaEventSynchronize(pe1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, pe0, pe1); dst += ms;
            }
        };
        const DenseMode dm = target.dense_mode;
        const bool use_fp8 = (dm == DenseMode::FP8) || (dm == DenseMode::NVFP4 && M > 24);
        const bool use_nvfp4 = (dm == DenseMode::NVFP4 && M <= 24);
        static const int s_v58_fp8_dec = []() { const char* e = getenv("Q4_V58_FP8_DEC"); return e ? atoi(e) : 1; }();
        static const int s_fp8_legacy_sh_ple = []() { const char* e = getenv("Q4_FP8_LEGACY_SH_PLE"); return e ? atoi(e) : 0; }();
        const int32_t* t_par = (!bmeta_dev && is_tree) ? d_tree_parent : nullptr;
        const int32_t* t_dep = (!bmeta_dev && is_tree) ? d_tree_depth  : nullptr;
        const uint64_t* t_msk = (!bmeta_dev && is_tree) ? d_tree_anc_mask : nullptr;
        const int32_t* t_fsl = (!bmeta_dev && is_tree) ? d_tree_fork_slot : nullptr;
        const int32_t* t_isb = (!bmeta_dev && is_tree) ? d_tree_is_branch : nullptr;

        // 0. Embed widen [M, 2048] -> [M, 8192]
        q4_embed_widen_k<<<dim3(M, 4), 256, 0, stream>>>(target.embed_tokens, d_tok_ids, h_buf, M);

        int gdn_idx = 0;
        int attn_idx = 0;
        bool next_already_normed = false;
        bool next_winj_done = false;
        bool next_hc_mixed = false;
        const int T_loop = eff_loop_passes();
        const int total_exec_steps = Q4Plan::NUM_LAYERS + 16 * (T_loop - 1);
        auto decode_exec_step = [T_loop](int st, int& out_layer, int& out_pass) {
            if (T_loop <= 1) {
                out_layer = st;
                out_pass  = 0;
            } else if (st < LoopedQwen4Adapter::CORE_END) {
                out_layer = st;
                out_pass  = 0;
            } else if (st < LoopedQwen4Adapter::CORE_END + 16 * (T_loop - 1)) {
                const int rel = st - LoopedQwen4Adapter::CORE_END;
                out_pass  = 1 + (rel / 16);
                out_layer = LoopedQwen4Adapter::CORE_START + (rel % 16);
            } else {
                out_pass  = T_loop - 1;
                out_layer = LoopedQwen4Adapter::CORE_END + (st - (LoopedQwen4Adapter::CORE_END + 16 * (T_loop - 1)));
            }
        };

        for (int exec_step = 0; exec_step < total_exec_steps; ++exec_step) {
            int layer = 0, cur_pass = 0;
            decode_exec_step(exec_step, layer, cur_pass);
            if (T_loop > 1 && cur_pass >= 1 && layer == LoopedQwen4Adapter::CORE_START) {
                p_start();
                if (!loop_adapter.loop_cd_ref_first && cur_pass == T_loop - 1 && std::fabs(loop_adapter.loop_cd_omega) > 1e-7f) {
                    LoopedQwen4Adapter::copy_h_bf16(h_buf, loop_adapter.d_m_ref, M, stream);
                }
                LoopedQwen4Adapter::copy_h_bf16(h_buf, loop_adapter.d_m_prev, M, stream);
                loop_adapter.run_workspace_entry(cur_pass - 1, h_buf, M, stream);
                next_already_normed = false;
                next_winj_done = false;
                p_end(sp_out->hc_ms);
            }
            if (T_loop > 1 && cur_pass >= 1 && loop_adapter.has_mixer(layer)) {
                p_start();
                loop_adapter.run_cross_pass_mixer(cur_pass - 1, layer, h_buf, M, stream);
                next_already_normed = false;
                next_winj_done = false;
                p_end(sp_out->hc_ms);
            }
            const auto& ly = target.layers[layer];

            // ---- Layer-1 PLE N-gram Embedding (BEFORE attn_hyper_connection!) ----
            if (layer == Q4Plan::PLE_LAYER_IDX && cur_pass == 0 && target.ple.loaded) {
                p_start();
                const auto& ple = target.ple;
                if (bmeta_dev) {
                    q4_ple_ngram_gather_batched_k<<<dim3(M, 16), 128, 0, stream>>>(
                        d_tok_ids, ple_prev_toks, bmeta_dev,
                        ple.d_layer_multipliers, ple.d_head_vocab_sizes, ple.d_head_offsets,
                        ple.ngram_fp8, ple.ngram_bf16, ple.ngram_scale, ple.total_rows,
                        ple_emb, ple_stash_toks,
                        ple.ngram_q4, ple.ngram_q4_rs, ple.d_ngram_lut16, ple.ngram_q4_scale_mult);
                } else {
                    int32_t* p_prev = ple_prev_toks + static_cast<size_t>(slot_id) * 2;
                    int32_t* p_st_t = ple_stash_toks + static_cast<size_t>(slot_id) * ENG_MAX_SPEC_M;
                    q4_ple_ngram_gather_k<<<dim3(M, 16), 128, 0, stream>>>(
                        d_tok_ids, p_prev, t_par,
                        ple.d_layer_multipliers, ple.d_head_vocab_sizes, ple.d_head_offsets,
                        ple.ngram_fp8, ple.ngram_bf16, ple.ngram_scale, ple.total_rows,
                        ple_emb, commit_direct ? nullptr : p_st_t, M,
                        ple.ngram_q4, ple.ngram_q4_rs, ple.d_ngram_lut16, ple.ngram_q4_scale_mult);
                }
                if (M <= 24 && ple.kv_proj_fp8 != nullptr && s_v58_fp8_dec && !s_fp8_legacy_sh_ple) {
                    eng_launch_pdl(dim3(M), 256, 0, stream, q4_prescale_bf16_to_fp8_k, ple_emb, x_fp8, x_sc, M, 2048);
                    launch_dense_fp8_tc_bf16(
                        x_fp8, ple.kv_proj_fp8, ple_kv_out,
                        M, 10240, 2048, 8192, 10240,
                        ple.kv_proj_fp8_ws[0], ple.kv_proj_fp8_ws[1], ple.kv_proj_fp8_ws[1],
                        stream, x_sc);
                    q4_ple_gate_norm_k<<<dim3(M, 4), 256, 0, stream>>>(
                        h_buf, ple_kv_out, ple_kv_out, ple.norm_key, ple.norm_query, ple.norm_conv,
                        ple_gv, ple_gv_norm, M, Q4Plan::RMS_NORM_EPS, 10240);
                } else if (M <= 24 && ple.kv_proj_q != nullptr && (dm != DenseMode::FP8 || s_fp8_legacy_sh_ple)) {
                    prescale_bf16_to_h2_k<<<M, 256, 0, stream>>>(ple_emb, x_h2, x_sc, M, 2048);
                    launch_dense_nvfp4_u4_bf16(
                        ple_emb, ple.kv_proj_q, ple.kv_proj_s, ple_kv_out,
                        M, 10240, 2048, 8192, 10240,
                        ple.kv_proj_ws2[0], ple.kv_proj_ws2[1], ple.kv_proj_ws2[1],
                        stream, x_h2, x_sc);
                    q4_ple_gate_norm_k<<<dim3(M, 4), 256, 0, stream>>>(
                        h_buf, ple_kv_out, ple_kv_out, ple.norm_key, ple.norm_query, ple.norm_conv,
                        ple_gv, ple_gv_norm, M, Q4Plan::RMS_NORM_EPS, 10240);
                } else {
                    lt.run_bf16(ple.key_proj,   ple_emb, ple_key, M, 8192, 2048, stream);
                    lt.run_bf16(ple.value_proj, ple_emb, ple_val, M, 2048, 2048, stream);
                    q4_ple_gate_norm_k<<<dim3(M, 4), 256, 0, stream>>>(
                        h_buf, ple_key, ple_val, ple.norm_key, ple.norm_query, ple.norm_conv,
                        ple_gv, ple_gv_norm, M, Q4Plan::RMS_NORM_EPS);
                }
                if (bmeta_dev) {
                    q4_ple_dilated_conv_add_batched_k<<<dim3(32, M), 256, 0, stream>>>(
                        h_buf, ple_gv, ple_gv_norm, ple.conv_w, ple_conv_state, ple_stash_gv_norm, bmeta_dev);
                } else {
                    int32_t* p_prev = ple_prev_toks + static_cast<size_t>(slot_id) * 2;
                    __nv_bfloat16* p_conv = ple_conv_state + static_cast<size_t>(slot_id) * slot_ple_conv_elems();
                    __nv_bfloat16* p_st_g = ple_stash_gv_norm + static_cast<size_t>(slot_id) * slot_ple_st_gv_elems();
                    if (M >= 2048 && t_par == nullptr && commit_direct) {
                        q4_ple_dilated_conv_add_pf_vec8_k<<<dim3(4, (M + 32) / 33), 256, 0, stream>>>(
                            h_buf, ple_gv, ple_gv_norm, ple.conv_w, p_conv, M);
                    } else {
                        q4_ple_dilated_conv_add_k<<<dim3(32, M), 256, 0, stream>>>(
                            h_buf, ple_gv, ple_gv_norm, ple.conv_w, p_conv, t_par,
                            commit_direct ? nullptr : p_st_g, M);
                    }
                    if (commit_direct) {
                        q4_ple_commit_k<<<32, 256, 0, stream>>>(
                            p_prev, p_conv, d_tok_ids, ple_gv_norm, nullptr, M);
                    }
                }
                next_already_normed = false; // h_buf just changed!
                next_winj_done = false;
                p_end(sp_out->ple_ms);
                if (do_debug_dump && !debug_dump_dir.empty()) {
                    dump_bf16_last_row(debug_dump_dir + "/layer1_ple_h.bin", h_buf, M - 1, 8192);
                }
            }

            // ---- Attention / GDN Hyper-Connection Mix (+ DFlash2 5-Tap Capture on layers 20,24,28,32,36 on final pass!) ----
            p_start();
            const int tap_idx = (cur_pass == T_loop - 1) ? Q4Plan::capture_tap_idx_for_layer(layer) : -1;
            // Engine V5.4.3 Zero-Cost Dual-Copy Dense Dispatch:
            // Prefill (commit_direct=true) keeps Hessian-LDLQ Dense-QTIP for M<=192 (100% bit-exact V5.3 CODE108 intelligence!),
            // while SAM Hyper-Warp (!commit_direct && M>48) switches to resident cuBLASLt FP8 TC (-5.92 ms/step FREE!).
            const bool sam_fp8_dense = (!commit_direct && M > 48);
            const bool fp8_large_m_in = sam_fp8_dense && (ly.is_full_attn ? (ly.attn_w_qkv_fp8 != nullptr) : (ly.gdn_w_qkvz_fp8 != nullptr));
            const bool use_qtip_in = (!fp8_large_m_in) && (M <= ENG_MAX_SPEC_M) && (ly.is_full_attn ? ly.has_attn_qkv_qtip() : ly.has_gdn_qkvz_qtip());
            if (!next_hc_mixed) {
                enqueue_hc_mix(ly.attn_hc, M, next_already_normed, tap_idx, capture_taps,
                               (use_fp8 || fp8_large_m_in) && !use_qtip_in, use_nvfp4 && !use_qtip_in && !fp8_large_m_in, use_qtip_in, next_winj_done);
            }
            next_hc_mixed = false;
            p_end(sp_out->hc_ms);

            bool attn_gdn_used_sk3 = false;
            const __half* attn_gdn_sk2_rs = nullptr;
            int attn_gdn_sk_ways = 0;
            if (!ly.is_full_attn) {
                p_start();
                // ---- GDN (linear_attn) with Qwen4 sigmoid output gate (Symmetric TP=1 & TP=2!) ----
                const int64_t gdn_conv_stride = static_cast<int64_t>(num_gdn_slots()) * ENG_MAX_SPEC_M * d.gdn_qkv_dim;
                const bool use_fp8_gdn_qkvz = (sam_fp8_dense && ly.gdn_w_qkvz_fp8 != nullptr);
                const bool use_fp8_gdn_out  = (sam_fp8_dense && ly.gdn_w_out_fp8  != nullptr);
                const bool use_qtip_qkvz = (!use_fp8_gdn_qkvz && M <= ENG_MAX_SPEC_M && ly.has_gdn_qkvz_qtip());
                const bool use_qtip_out  = (!use_fp8_gdn_out  && M <= ENG_MAX_SPEC_M && ly.has_gdn_out_qtip());
                const bool async_gdn_ba = (!sp_out && M <= ENG_MAX_TREE_M);
                if (async_gdn_ba) {
                    ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                    ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                    launch_bf16_gemm_k2048_smalln(x_buf, ly.gdn_w_ba, gdn_ba, M, d.gdn_ba_stride, d.gdn_ba_stride, aux_stream);
                }
                if (use_qtip_qkvz) {
                    if (ly.gdn_qtip_fused_qkvz) {
                        launch_dense_qtip_bf16(
                            x_had_h2, x_had_sc, ly.gdn_w_qkvz_qtip_q, ly.gdn_w_qkvz_qtip_rs, target.qtip_lut_hyb2048,
                            gdn_qkvz, M, d.gdn_qkvz_dim, 2048, ly.gdn_qkvz_qtip_bits, stream);
                    } else {
                        launch_dense_qtip_bf16(
                            x_had_h2, x_had_sc, ly.gdn_w_qkv_qtip_q, ly.gdn_w_qkv_qtip_rs, target.qtip_lut_hyb2048,
                            gdn_qkvz, M, d.gdn_qkv_dim, 2048, ly.gdn_qkv_qtip_bits, stream, d.gdn_qkvz_dim, 0);
                        launch_dense_qtip_bf16(
                            x_had_h2, x_had_sc, ly.gdn_w_z_qtip_q, ly.gdn_w_z_qtip_rs, target.qtip_lut_hyb2048,
                            gdn_qkvz, M, d.gdn_z_dim, 2048, ly.gdn_z_qtip_bits, stream, d.gdn_qkvz_dim, d.gdn_qkv_dim);
                    }
                } else if (use_nvfp4 && !use_fp8_gdn_qkvz) {
                    launch_dense_nvfp4_u4_bf16(
                        x_buf, ly.gdn_w_qkvz_q, ly.gdn_w_qkvz_s, gdn_qkvz,
                        M, d.gdn_qkvz_dim, 2048, d.gdn_qkv_dim, d.gdn_qkvz_dim,
                        ly.gdn_qkvz_ws2[0], ly.gdn_qkvz_ws2[1], ly.gdn_qkvz_ws2[1],
                        stream, x_h2, x_sc);
                } else if (use_fp8 || use_fp8_gdn_qkvz) {
                    if (M <= 24 && s_v58_fp8_dec) {
                        launch_dense_fp8_tc_bf16(
                            x_fp8, ly.gdn_w_qkvz_fp8, gdn_qkvz,
                            M, d.gdn_qkvz_dim, 2048, d.gdn_qkv_dim, d.gdn_qkvz_dim,
                            ly.gdn_ws_qkv, ly.gdn_ws_qkv, ly.gdn_ws_qkv, stream);
                    } else {
                        lt.run(ly.gdn_w_qkvz_fp8, x_fp8, gdn_qkvz, M, d.gdn_qkvz_dim, 2048, ly.gdn_ws_qkv, stream);
                    }
                } else {
                    lt.run_bf16(ly.gdn_w_qkvz_bf16, x_buf, gdn_qkvz, M, d.gdn_qkvz_dim, 2048, stream);
                }

                // W_ba [gdn_ba_stride, 2048] BF16 -> gdn_ba [M, gdn_ba_stride] FP32 (overlapped on aux_stream when async_gdn_ba!)
                if (!async_gdn_ba) {
                    if (M <= ENG_MAX_TREE_M) {
                        launch_bf16_gemm_k2048_smalln(x_buf, ly.gdn_w_ba, gdn_ba, M, d.gdn_ba_stride, d.gdn_ba_stride, stream);
                    } else {
                        lt.run_bf16_f32(ly.gdn_w_ba, x_buf, gdn_ba, M, d.gdn_ba_stride, 2048, stream);
                    }
                }

                // Causal Depthwise Conv1D + SiLU & Delta-Rule Recurrence (TreeWY TC / Exact, FP32 or FP16, Single or Batched!)
                p_end(sp_out->gdn_gemm_ms);
                p_start();
                bool gdn_wy_ring_norm_done = false;
                if (bmeta_dev) {
                    eng_launch_pdl(dim3((d.gdn_qkv_dim / 8 + 127) / 128, batch_B), 128, 0, stream, gdn_conv1d_silu_batched_k,
                        gdn_qkvz, ly.gdn_conv_w, gdn_conv_state, gdn_conv_out,
                        gdn_conv_stash, gdn_conv_stride, gdn_idx, bmeta_dev, d.gdn_qkv_dim, d.gdn_qkvz_dim);
                    if (async_gdn_ba) {
                        ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                        ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
                    }
                    if (enable_gdn_treewy && batch_Mb >= 2) {
                        if (gdn_state_int8) {
                            eng_launch_pdl(dim3(d.gdn_hk, batch_B), 256, 0, stream, gdn_treewy_prep_gram_batched_hk_k,
                                gdn_conv_out, gdn_ba, ly.gdn_neg_A, ly.gdn_dt_bias,
                                gdn_stash_k_bf16, gdn_stash_dec,
                                tw_kq_hi, tw_gkk, tw_gkq, tw_ell, tw_beta,
                                gdn_idx, bmeta_dev, d.gdn_hk, d.gdn_hv, d.gdn_ba_stride);
                            eng_launch_pdl(dim3(4, d.gdn_hv, batch_B), 128, 0, stream, gdn_treewy_hkq_solve_batched_i8_k,
                                gdn_ssm_state_i8, gdn_ssm_scales_f16,
                                tw_kq_hi, gdn_conv_out, tw_gkk, tw_gkq, tw_ell, tw_beta,
                                gdn_out, gdn_sum_sq,
                                gdn_stash_k_bf16, gdn_stash_vt_bf16, gdn_stash_dec,
                                gdn_idx, bmeta_dev, d.gdn_hk, d.gdn_hv);
                        } else {
                            auto launch_tw_b = [&](auto f16_tag) {
                                constexpr bool F16 = decltype(f16_tag)::value;
                                gdn_treewy_prep_gram_batched_k<F16><<<dim3(d.gdn_hv, batch_B), 256, 0, stream>>>(
                                    gdn_conv_out, gdn_ba, ly.gdn_neg_A, ly.gdn_dt_bias,
                                    F16 ? nullptr : gdn_stash_k, F16 ? gdn_stash_k_bf16 : nullptr, gdn_stash_dec,
                                    tw_kq_hi, tw_kq_lo, tw_gkk, tw_gkq, tw_ell, tw_beta,
                                    gdn_idx, bmeta_dev, d.gdn_hk, d.gdn_hv, d.gdn_ba_stride);
                                gdn_treewy_hkq_tc_batched_k<F16><<<dim3(4, d.gdn_hv, batch_B), 128, 0, stream>>>(
                                    F16 ? nullptr : gdn_ssm_state, F16 ? gdn_ssm_state_f16 : nullptr, F16 ? gdn_ssm_scales_f16 : nullptr,
                                    tw_kq_hi, tw_kq_lo, tw_ab,
                                    F16 ? nullptr : gdn_stash_k, F16 ? nullptr : gdn_stash_vt,
                                    F16 ? gdn_stash_k_bf16 : nullptr, F16 ? gdn_stash_vt_bf16 : nullptr,
                                    gdn_stash_dec, gdn_idx, bmeta_dev, d.gdn_hk, d.gdn_hv);
                                gdn_treewy_solve_batched_k<F16><<<dim3(2, d.gdn_hv, batch_B), 64, 0, stream>>>(
                                    gdn_conv_out, tw_gkk, tw_gkq, tw_ab, tw_ell, tw_beta,
                                    gdn_out, gdn_sum_sq,
                                    F16 ? nullptr : gdn_stash_vt, F16 ? gdn_stash_vt_bf16 : nullptr,
                                    gdn_idx, bmeta_dev, d.gdn_hk, d.gdn_hv);
                            };
                            if (gdn_state_fp16) launch_tw_b(std::true_type{});
                            else                launch_tw_b(std::false_type{});
                        }
                    } else {
                        dim3 gg_b(ENG_GDN_NV, d.gdn_hv, batch_B);
                        if (gdn_state_int8 || gdn_state_fp16) {
                            gdn_forward_exact_batched_k<true><<<gg_b, 256, 0, stream>>>(
                                gdn_conv_out, gdn_ba, ly.gdn_neg_A, ly.gdn_dt_bias, nullptr,
                                gdn_out, gdn_sum_sq, nullptr, nullptr, gdn_stash_dec,
                                gdn_idx, bmeta_dev, d.gdn_hk, d.gdn_hv, d.gdn_ba_stride,
                                gdn_state_fp16 ? gdn_ssm_state_f16 : nullptr, gdn_ssm_scales_f16,
                                gdn_stash_k_bf16, gdn_stash_vt_bf16,
                                gdn_state_int8 ? gdn_ssm_state_i8 : nullptr);
                        } else {
                            gdn_forward_exact_batched_k<false><<<gg_b, 256, 0, stream>>>(
                                gdn_conv_out, gdn_ba, ly.gdn_neg_A, ly.gdn_dt_bias, gdn_ssm_state,
                                gdn_out, gdn_sum_sq, gdn_stash_k, gdn_stash_vt, gdn_stash_dec,
                                gdn_idx, bmeta_dev, d.gdn_hk, d.gdn_hv, d.gdn_ba_stride);
                        }
                    }
                } else {
                    __nv_bfloat16* c_st   = gdn_conv_state + static_cast<size_t>(slot_id) * slot_gdn_conv_elems() + static_cast<int64_t>(gdn_idx) * 3 * d.gdn_qkv_dim;
                    __nv_bfloat16* c_sh   = gdn_conv_stash + static_cast<size_t>(slot_id) * slot_gdn_cstash_elems();
                    float*         s_st   = gdn_ssm_state      ? (gdn_ssm_state      + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems() + static_cast<int64_t>(gdn_idx) * d.gdn_hv * 128 * 128) : nullptr;
                    __half*        s_st16 = gdn_ssm_state_f16  ? (gdn_ssm_state_f16  + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems() + static_cast<int64_t>(gdn_idx) * d.gdn_hv * 128 * 128) : nullptr;
                    int8_t*        s_sti8 = gdn_ssm_state_i8   ? (gdn_ssm_state_i8   + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems() + static_cast<int64_t>(gdn_idx) * d.gdn_hv * 128 * 128) : nullptr;
                    float*         s_sc16 = gdn_ssm_scales_f16 ? (gdn_ssm_scales_f16 + static_cast<size_t>(slot_id) * slot_gdn_sc_elems()  + static_cast<int64_t>(gdn_idx) * d.gdn_hv * 128) : nullptr;
                    float*         sk     = gdn_stash_k        ? (gdn_stash_k        + static_cast<size_t>(slot_id) * slot_gdn_k_elems())   : nullptr;
                    float*         svt    = gdn_stash_vt       ? (gdn_stash_vt       + static_cast<size_t>(slot_id) * slot_gdn_vt_elems())  : nullptr;
                    __nv_bfloat16* sk16   = gdn_stash_k_bf16   ? (gdn_stash_k_bf16   + static_cast<size_t>(slot_id) * slot_gdn_k_elems())   : nullptr;
                    __nv_bfloat16* svt16  = gdn_stash_vt_bf16  ? (gdn_stash_vt_bf16  + static_cast<size_t>(slot_id) * slot_gdn_vt_elems())  : nullptr;
                    float*         sdec   = gdn_stash_dec      + static_cast<size_t>(slot_id) * slot_gdn_dec_elems();

                    const PendingGdnCommit* p_gdn  = (!commit_direct && slot_id == 0 && enable_c1_lazy_gdn) ? d_pending_gdn  : nullptr;
                    const int32_t*          p_path = (!commit_direct && slot_id == 0 && enable_c1_lazy_gdn) ? d_pending_path : nullptr;
                    static const int s_wy_prefill    = []() { const char* e = getenv("Q4_WY_PREFILL");    return e ? atoi(e) : 1; }();
                    static const int s_wy_fused_conv = []() { const char* e = getenv("Q4_WY_FUSED_CONV"); return e ? atoi(e) : 1; }();
                    const bool can_wy64_pf = (s_wy_prefill >= 1 && commit_direct && !p_gdn && !t_par && !is_tree && !gdn_state_fp16 && !gdn_state_int8 && M >= 64 && s_st != nullptr);
                    const bool use_wy_fused_conv = (can_wy64_pf && s_wy_fused_conv > 0);
                    if (commit_direct && !p_gdn && !t_par && M >= 32) {
                        const int qkv_dim4 = d.gdn_qkv_dim >> 2;
                        if (!use_wy_fused_conv) {
                            gdn_conv1d_silu_prefill_k<<<dim3((qkv_dim4 + 127) / 128, (M + 15) / 16), 128, 0, stream>>>(
                                gdn_qkvz, ly.gdn_conv_w, c_st, gdn_conv_out, M, d.gdn_qkv_dim, d.gdn_qkvz_dim);
                            gdn_conv1d_commit_state_k<<<(qkv_dim4 + 127) / 128, 128, 0, stream>>>(
                                gdn_qkvz, c_st, M, d.gdn_qkv_dim, d.gdn_qkvz_dim);
                        }
                    } else {
                        eng_launch_pdl(dim3((d.gdn_qkv_dim / 4 + 31) / 32), 32, 0, stream, gdn_conv1d_silu_rollback_k,
                            gdn_qkvz, ly.gdn_conv_w, c_st, gdn_conv_out, c_sh, gdn_conv_stride, gdn_idx,
                            p_gdn, p_path, t_par, M, d.gdn_qkv_dim, d.gdn_qkvz_dim, commit_direct ? 1 : 0);
                    }
                    if (async_gdn_ba) {
                        ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                        ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
                    }

                    if (enable_gdn_treewy && !commit_direct && !gdn_state_int8 && M >= 2 && M <= ENG_MAX_TREEWY_M) {
                        auto launch_tw = [&](auto f16_tag) {
                            constexpr bool F16 = decltype(f16_tag)::value;
                            eng_launch_pdl(dim3(d.gdn_hv), 256, 0, stream, gdn_treewy_prep_gram_k<F16>,
                                gdn_conv_out, gdn_ba, ly.gdn_neg_A, ly.gdn_dt_bias,
                                F16 ? nullptr : sk, F16 ? sk16 : nullptr, sdec,
                                tw_kq_hi, tw_kq_lo, tw_gkk, tw_gkq, tw_ell, tw_beta, tw_anc,
                                gdn_idx, p_gdn, M, d.gdn_hk, d.gdn_hv, 0, d.gdn_ba_stride, t_par, 0);
                            if (M <= 8) {
                                eng_launch_pdl(dim3(8, d.gdn_hv), 128, 0, stream, gdn_treewy_hkq_solve_sm120_k<F16>,
                                    F16 ? nullptr : s_st, F16 ? s_st16 : nullptr, F16 ? s_sc16 : nullptr,
                                    tw_kq_hi, tw_kq_lo, gdn_conv_out, tw_gkk, tw_gkq, tw_ell, tw_beta, tw_anc,
                                    gdn_out, gdn_sum_sq,
                                    F16 ? nullptr : sk, F16 ? nullptr : svt,
                                    F16 ? sk16 : nullptr, F16 ? svt16 : nullptr,
                                    sdec, gdn_idx, p_gdn, p_path, M, d.gdn_hk, d.gdn_hv);
                            } else {
                                gdn_treewy_hkq_tc_k<F16><<<dim3(4, d.gdn_hv), 128, 0, stream>>>(
                                    F16 ? nullptr : s_st, F16 ? s_st16 : nullptr, F16 ? s_sc16 : nullptr,
                                    tw_kq_hi, tw_kq_lo, tw_ab,
                                    F16 ? nullptr : sk, F16 ? nullptr : svt,
                                    F16 ? sk16 : nullptr, F16 ? svt16 : nullptr,
                                    sdec, gdn_idx, p_gdn, p_path, M, d.gdn_hk, d.gdn_hv);
                                gdn_treewy_solve_k<F16><<<dim3(2, d.gdn_hv), 64, 0, stream>>>(
                                    gdn_conv_out, tw_gkk, tw_gkq, tw_ab, tw_ell, tw_beta, tw_anc,
                                    gdn_out, gdn_sum_sq,
                                    F16 ? nullptr : svt, F16 ? svt16 : nullptr,
                                    gdn_idx, p_gdn, M, d.gdn_hk, d.gdn_hv, 0);
                            }
                        };
                        if (gdn_state_fp16) launch_tw(std::true_type{});
                        else                launch_tw(std::false_type{});
                    } else if (false && enable_gdn_treewy && !commit_direct && !is_tree && !gdn_state_int8 && !gdn_state_fp16 && M > ENG_MAX_TREEWY_M && M <= ENG_MAX_SPEC_M) {
                        for (int c_off = 0; c_off < M; c_off += ENG_MAX_TREEWY_M) {
                            const int c_M = std::min(ENG_MAX_TREEWY_M, M - c_off);
                            const bool has_next = (c_off + c_M < M);
                            float* chunk_st_f32 = reinterpret_cast<float*>(gdn_tree_snap);
                            float* src_st = (c_off == 0) ? s_st : chunk_st_f32;
                            float* dst_st = has_next ? chunk_st_f32 : nullptr;
                            const int prev_off = (c_off == 0) ? -1 : (c_off - ENG_MAX_TREEWY_M);
                            const int prev_L   = (c_off == 0) ? 0  : ENG_MAX_TREEWY_M;
                            gdn_treewy_prep_gram_k<false><<<d.gdn_hv, 256, 0, stream>>>(
                                gdn_conv_out, gdn_ba, ly.gdn_neg_A, ly.gdn_dt_bias,
                                sk, nullptr, sdec,
                                tw_kq_hi, tw_kq_lo, tw_gkk, tw_gkq, tw_ell, tw_beta, tw_anc,
                                gdn_idx, p_gdn, c_M, d.gdn_hk, d.gdn_hv, 0, d.gdn_ba_stride, nullptr, c_off);
                            gdn_treewy_hkq_tc_k<false><<<dim3(4, d.gdn_hv), 128, 0, stream>>>(
                                src_st, nullptr, nullptr,
                                tw_kq_hi, tw_kq_lo, tw_ab,
                                sk, svt, nullptr, nullptr,
                                sdec, gdn_idx, p_gdn, (c_off == 0) ? p_path : nullptr, c_M, d.gdn_hk, d.gdn_hv,
                                dst_st, prev_off, prev_L);
                            gdn_treewy_solve_k<false><<<dim3(2, d.gdn_hv), 64, 0, stream>>>(
                                gdn_conv_out, tw_gkk, tw_gkq, tw_ab, tw_ell, tw_beta, tw_anc,
                                gdn_out, gdn_sum_sq,
                                svt, nullptr,
                                gdn_idx, p_gdn, c_M, d.gdn_hk, d.gdn_hv, 0, c_off);
                        }
                    } else {
                        if (can_wy64_pf) {
                            const float z_ratio_pf = ((use_fp8 || use_fp8_gdn_qkvz) && !use_qtip_qkvz) ? (ly.gdn_ws_z / ly.gdn_ws_qkv) : 1.0f;
                            static const int s_wy_ring_norm = []() { const char* e = getenv("Q4_WY_RING_NORM"); return e ? atoi(e) : 1; }();
                            const bool can_wy_ring_norm = (s_wy_ring_norm > 0 && (use_fp8 || use_fp8_gdn_out) && !use_qtip_out && !(use_nvfp4 && !use_fp8_gdn_out));
                            launch_gdn_wy64_prefill_tc(
                                gdn_conv_out, gdn_ba, ly.gdn_neg_A, ly.gdn_dt_bias,
                                s_st, gdn_out, gdn_sum_sq, wy64_scr,
                                M, d.gdn_hk, d.gdn_hv, d.gdn_ba_stride, stream,
                                use_wy_fused_conv ? gdn_qkvz : nullptr,
                                use_wy_fused_conv ? ly.gdn_conv_w : nullptr,
                                use_wy_fused_conv ? c_st : nullptr,
                                d.gdn_qkvz_dim,
                                can_wy_ring_norm ? gdn_qkvz : nullptr,
                                can_wy_ring_norm ? ly.gdn_norm_w : nullptr,
                                can_wy_ring_norm ? gdn_norm_fp8 : nullptr,
                                d.gdn_qkv_dim, z_ratio_pf, Q4Plan::RMS_NORM_EPS);
                            gdn_wy_ring_norm_done = can_wy_ring_norm;
                            if (use_wy_fused_conv) {
                                const int qkv_dim4 = d.gdn_qkv_dim >> 2;
                                gdn_conv1d_commit_state_k<<<(qkv_dim4 + 127) / 128, 128, 0, stream>>>(
                                    gdn_qkvz, c_st, M, d.gdn_qkv_dim, d.gdn_qkvz_dim);
                            }
                        } else {
                            dim3 gg(ENG_GDN_NV, d.gdn_hv);
                            auto launch_exact = [&](auto tc_tag, auto m_tag) {
                                constexpr bool TC = decltype(tc_tag)::value;
                                constexpr int  MM = decltype(m_tag)::value;
                                const int cd_flag = commit_direct ? (M > ENG_MAX_SPEC_M ? 2 : 1) : 0;
                                if (gdn_state_int8 || gdn_state_fp16) {
                                    gdn_forward_exact_t_k<TC, MM, true><<<gg, 256, 0, stream>>>(
                                        gdn_conv_out, gdn_ba, ly.gdn_neg_A, ly.gdn_dt_bias, nullptr,
                                        gdn_out, gdn_sum_sq, nullptr, nullptr, sdec,
                                        gdn_idx, p_gdn, p_path, TC ? gdn_tree_snap : nullptr,
                                        TC ? t_par : nullptr, TC ? t_fsl : nullptr,
                                        M, d.gdn_hk, d.gdn_hv, cd_flag, d.gdn_ba_stride,
                                        gdn_state_fp16 ? s_st16 : nullptr, s_sc16, sk16, svt16,
                                        TC ? gdn_tree_snap_s : nullptr,
                                        gdn_state_int8 ? s_sti8 : nullptr);
                                } else {
                                    gdn_forward_exact_t_k<TC, MM, false><<<gg, 256, 0, stream>>>(
                                        gdn_conv_out, gdn_ba, ly.gdn_neg_A, ly.gdn_dt_bias, s_st,
                                        gdn_out, gdn_sum_sq, sk, svt, sdec,
                                        gdn_idx, p_gdn, p_path, TC ? gdn_tree_snap : nullptr,
                                        TC ? t_par : nullptr, TC ? t_fsl : nullptr,
                                        M, d.gdn_hk, d.gdn_hv, cd_flag, d.gdn_ba_stride,
                                        nullptr, nullptr, nullptr, nullptr, TC ? gdn_tree_snap_s : nullptr);
                                }
                            };
                            if (is_tree)      launch_exact(std::true_type{},  EngIntTag<ENG_MAX_TREEWY_M>{});
                            else if (M <= 8)  launch_exact(std::false_type{}, EngIntTag<8>{});
                            else              launch_exact(std::false_type{}, EngIntTag<ENG_MAX_TREEWY_M>{});
                        }
                    }
                }

                // Gated RMSNorm with Qwen4 SIGMOID output gate!
                p_end(sp_out->gdn_rec_ms);
                p_start();
                const float z_ratio = ((use_fp8 || use_fp8_gdn_qkvz) && !use_qtip_qkvz) ? (ly.gdn_ws_z / ly.gdn_ws_qkv) : 1.0f;
                if (use_qtip_out) {
                    static const int s_qtip_sk = []() { const char* e = getenv("Q4_QTIP_SK"); return e ? atoi(e) : 2; }();
                    const bool can_sk = (tp_size == 1 && M >= 2 && M <= 24 && !do_debug_dump);
                    const bool use_sk3_gdn_qtip = (s_qtip_sk == 3 && can_sk);
                    const int  gdn_sk_ways = (!use_sk3_gdn_qtip && can_sk && (s_qtip_sk == 2 || s_qtip_sk == 4)) ? s_qtip_sk : 0;
                    eng_launch_pdl(dim3(d.gdn_hv, M), 128, 0, stream, gdn_gated_rmsnorm_fused_z_fp8_k,
                        gdn_out, gdn_sum_sq, gdn_qkvz, ly.gdn_norm_w,
                        static_cast<__nv_fp8_e4m3*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                        M, d.gdn_hv, d.gdn_qkv_dim, d.gdn_qkvz_dim, z_ratio, 1.0f, Q4Plan::RMS_NORM_EPS,
                        gdn_norm_h2, 2);
                    launch_dense_qtip_bf16(
                        gdn_norm_h2, nullptr, ly.gdn_w_out_qtip_q, ly.gdn_w_out_qtip_rs, target.qtip_lut_hyb2048,
                        y_buf, M, 2048, d.gdn_z_dim, ly.gdn_out_qtip_bits, stream, 0, 0,
                        use_sk3_gdn_qtip ? dense_sk3_part : nullptr,
                        (gdn_sk_ways > 0) ? dense_sk3_part : nullptr, gdn_sk_ways);
                    attn_gdn_used_sk3 = (use_sk3_gdn_qtip || gdn_sk_ways > 0);
                    attn_gdn_sk2_rs   = (gdn_sk_ways > 0) ? ly.gdn_w_out_qtip_rs : nullptr;
                    attn_gdn_sk_ways  = gdn_sk_ways;
                } else if (use_nvfp4 && !use_fp8_gdn_out) {
                    if (M >= 2) {
                        eng_launch_pdl(dim3(d.gdn_hv, M), 128, 0, stream, gdn_gated_rmsnorm_h2_k,
                            gdn_out, gdn_sum_sq, gdn_qkvz, ly.gdn_norm_w, gdn_norm_h2,
                            d.gdn_hv, d.gdn_qkv_dim, d.gdn_qkvz_dim, z_ratio, Q4Plan::RMS_NORM_EPS);
                    } else {
                        gdn_gated_rmsnorm_fused_z_fp8_k<<<dim3(d.gdn_hv, M), 128, 0, stream>>>(
                            gdn_out, gdn_sum_sq, gdn_qkvz, ly.gdn_norm_w, nullptr, gdn_out,
                            M, d.gdn_hv, d.gdn_qkv_dim, d.gdn_qkvz_dim, z_ratio, 1.0f, Q4Plan::RMS_NORM_EPS);
                    }
                    const bool use_sk3_gdn = (tp_size == 1 && M >= 2 && M <= 24 && !do_debug_dump);
                    launch_dense_nvfp4_u4_bf16(
                        gdn_out, ly.gdn_w_out_q, ly.gdn_w_out_s, y_buf,
                        M, 2048, d.gdn_z_dim, 2048, 2048, ly.gdn_out_ws2, ly.gdn_out_ws2, ly.gdn_out_ws2,
                        stream, (M >= 2) ? gdn_norm_h2 : nullptr, nullptr, use_sk3_gdn ? dense_sk3_part : nullptr);
                    attn_gdn_used_sk3 = use_sk3_gdn;
                } else if (use_fp8 || use_fp8_gdn_out) {
                    if (!gdn_wy_ring_norm_done) {
                        eng_launch_pdl(dim3(d.gdn_hv, M), 128, 0, stream, gdn_gated_rmsnorm_fused_z_fp8_k,
                            gdn_out, gdn_sum_sq, gdn_qkvz, ly.gdn_norm_w, gdn_norm_fp8,
                            static_cast<__nv_bfloat16*>(nullptr),
                            M, d.gdn_hv, d.gdn_qkv_dim, d.gdn_qkvz_dim, z_ratio, 1.0f, Q4Plan::RMS_NORM_EPS,
                            static_cast<__half2*>(nullptr), 1);
                    }
                    if (M <= 24 && s_v58_fp8_dec) {
                        const bool use_sk3_gdn_fp8 = (tp_size == 1 && !do_debug_dump);
                        launch_dense_fp8_tc_bf16(
                            gdn_norm_fp8, ly.gdn_w_out_fp8, y_buf,
                            M, 2048, d.gdn_z_dim, 2048, 2048,
                            ly.gdn_ws_out, ly.gdn_ws_out, ly.gdn_ws_out,
                            stream, nullptr, use_sk3_gdn_fp8 ? dense_sk3_part : nullptr);
                        attn_gdn_used_sk3 = use_sk3_gdn_fp8;
                    } else {
                        lt.run(ly.gdn_w_out_fp8, gdn_norm_fp8, y_buf, M, 2048, d.gdn_z_dim, ly.gdn_ws_out, stream);
                    }
                } else {
                    gdn_gated_rmsnorm_fused_z_fp8_k<<<dim3(d.gdn_hv, M), 128, 0, stream>>>(
                        gdn_out, gdn_sum_sq, gdn_qkvz, ly.gdn_norm_w, nullptr, gdn_out,
                        M, d.gdn_hv, d.gdn_qkv_dim, d.gdn_qkvz_dim, z_ratio, 1.0f, Q4Plan::RMS_NORM_EPS);
                    lt.run_bf16(ly.gdn_w_out_bf16, gdn_out, y_buf, M, 2048, d.gdn_z_dim, stream);
                }
                gdn_idx++;
                p_end(sp_out->gdn_gemm_ms);
            } else {
                p_start();
                // ---- Full Attention + Replicated QSA Indexer (Symmetric TP=1 & TP=2: 1 KV head/Spark on TP=2!) ----
                const bool use_fp8_attn_qkv = (sam_fp8_dense && ly.attn_w_qkv_fp8 != nullptr);
                const bool use_fp8_attn_o   = (sam_fp8_dense && ly.attn_w_o_fp8   != nullptr);
                const bool use_qtip_qkv = (!use_fp8_attn_qkv && M <= ENG_MAX_SPEC_M && ly.has_attn_qkv_qtip());
                const bool use_qtip_o   = (!use_fp8_attn_o   && M <= ENG_MAX_SPEC_M && ly.has_attn_o_qtip());
                static const int s_qtip_aux_qsa = []() { const char* e = getenv("Q4_QTIP_AUX_QSA"); return e ? atoi(e) : 1; }();
                const bool qtip_qsa_aux = (use_qtip_qkv && s_qtip_aux_qsa && !sp_out && !bmeta_dev && !(do_debug_dump && layer == 3));
                const bool qtip_qsa_defer_join = (qtip_qsa_aux && !is_qsa_active);
                const bool fp8_small_m_qkv = (s_v58_fp8_dec && (use_fp8 || use_fp8_attn_qkv) && !use_qtip_qkv && !(use_nvfp4 && !use_fp8_attn_qkv) && M <= 24);
                const bool fp8_qsa_aux = (fp8_small_m_qkv && s_qtip_aux_qsa && !sp_out && !bmeta_dev && !(do_debug_dump && layer == 3));
                const bool fp8_qsa_defer_join = (fp8_qsa_aux && !is_qsa_active);
                if (use_qtip_qkv) {
                    if (qtip_qsa_aux) {
                        ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                        ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                        lt.run_bf16(ly.qsa_w_qk, x_buf, qsa_qk_raw, M, 640, 2048, aux_stream);
                    }
                    if (ly.attn_qtip_fused_qkv) {
                        launch_dense_qtip_bf16(
                            x_had_h2, x_had_sc, ly.attn_w_qkv_qtip_q, ly.attn_w_qkv_qtip_rs, target.qtip_lut_hyb2048,
                            attn_qkv, M, d.attn_qkv_dim, 2048, ly.attn_qkv_qtip_bits, stream);
                    } else if (ly.attn_qtip_fused_kv) {
                        launch_dense_qtip_bf16(
                            x_had_h2, x_had_sc, ly.attn_w_q_qtip_q, ly.attn_w_q_qtip_rs, target.qtip_lut_hyb2048,
                            attn_qkv, M, d.attn_qgate_dim, 2048, ly.attn_q_qtip_bits, stream, d.attn_qkv_dim, 0);
                        launch_dense_qtip_bf16(
                            x_had_h2, x_had_sc, ly.attn_w_kv_qtip_q, ly.attn_w_kv_qtip_rs, target.qtip_lut_hyb2048,
                            attn_qkv, M, 2 * d.attn_kv_dim, 2048, ly.attn_kv_qtip_bits, stream, d.attn_qkv_dim, d.attn_qgate_dim);
                    } else {
                        launch_dense_qtip_bf16(
                            x_had_h2, x_had_sc, ly.attn_w_q_qtip_q, ly.attn_w_q_qtip_rs, target.qtip_lut_hyb2048,
                            attn_qkv, M, d.attn_qgate_dim, 2048, ly.attn_q_qtip_bits, stream, d.attn_qkv_dim, 0);
                        launch_dense_qtip_bf16(
                            x_had_h2, x_had_sc, ly.attn_w_k_qtip_q, ly.attn_w_k_qtip_rs, target.qtip_lut_hyb2048,
                            attn_qkv, M, d.attn_kv_dim, 2048, ly.attn_k_qtip_bits, stream, d.attn_qkv_dim, d.attn_qgate_dim);
                        launch_dense_qtip_bf16(
                            x_had_h2, x_had_sc, ly.attn_w_v_qtip_q, ly.attn_w_v_qtip_rs, target.qtip_lut_hyb2048,
                            attn_qkv, M, d.attn_kv_dim, 2048, ly.attn_v_qtip_bits, stream, d.attn_qkv_dim, d.attn_qgate_dim + d.attn_kv_dim);
                    }
                    if (qtip_qsa_aux && !qtip_qsa_defer_join) {
                        ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                        ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
                    } else if (!qtip_qsa_aux) {
                        lt.run_bf16(ly.qsa_w_qk, x_buf, qsa_qk_raw, M, 640, 2048, stream);
                    }
                } else if (use_nvfp4 && !use_fp8_attn_qkv) {
                    const bool qsa_defer_join = (!sp_out && !bmeta_dev && !is_qsa_active && !(do_debug_dump && layer == 3));
                    if (!sp_out) {
                        ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                        ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                        lt.run_bf16(ly.qsa_w_qk, x_buf, qsa_qk_raw, M, 640, 2048, aux_stream);
                    }
                    launch_dense_nvfp4_u4_bf16(
                        x_buf, ly.attn_w_qkv_q, ly.attn_w_qkv_s, attn_qkv,
                        M, d.attn_qkv_dim, 2048, d.attn_qgate_dim, d.attn_qgate_dim + d.attn_kv_dim,
                        ly.attn_qkv_ws2[0], ly.attn_qkv_ws2[1], ly.attn_qkv_ws2[2],
                        stream, x_h2, x_sc);
                    if (!sp_out && !qsa_defer_join) {
                        ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                        ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
                    } else if (sp_out) {
                        lt.run_bf16(ly.qsa_w_qk, x_buf, qsa_qk_raw, M, 640, 2048, stream);
                    }
                } else if (use_fp8 || use_fp8_attn_qkv) {
                    if (M <= 24 && s_v58_fp8_dec) {
                        if (fp8_qsa_aux) {
                            ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                            ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                            launch_qsa_bf16_gemm_tc(x_buf, ly.qsa_w_qk, qsa_qk_raw, M, 640, aux_stream);
                        }
                        launch_dense_fp8_tc_bf16(
                            x_fp8, ly.attn_w_qkv_fp8, attn_qkv,
                            M, d.attn_qkv_dim, 2048, d.attn_qgate_dim, d.attn_qgate_dim + d.attn_kv_dim,
                            ly.attn_ws_q, ly.attn_ws_q, ly.attn_ws_q, stream);
                        if (fp8_qsa_aux && !fp8_qsa_defer_join) {
                            ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                            ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
                        } else if (!fp8_qsa_aux) {
                            launch_qsa_bf16_gemm_tc(x_buf, ly.qsa_w_qk, qsa_qk_raw, M, 640, stream);
                        }
                    } else {
                        lt.run(ly.attn_w_qkv_fp8, x_fp8, attn_qkv, M, d.attn_qkv_dim, 2048, ly.attn_ws_q, stream);
                        lt.run_bf16(ly.qsa_w_qk, x_buf, qsa_qk_raw, M, 640, 2048, stream);
                    }
                } else {
                    lt.run_bf16(ly.attn_w_qkv_bf16, x_buf, attn_qkv, M, d.attn_qkv_dim, 2048, stream);
                    lt.run_bf16(ly.qsa_w_qk, x_buf, qsa_qk_raw, M, 640, 2048, stream);
                }
                const float k_ratio = ((use_fp8 || use_fp8_attn_qkv) && !use_qtip_qkv) ? (ly.attn_ws_k / ly.attn_ws_q) : 1.0f;
                const float v_ratio = ((use_fp8 || use_fp8_attn_qkv) && !use_qtip_qkv) ? (ly.attn_ws_v / ly.attn_ws_q) : 1.0f;

                if (bmeta_dev) {
                    p_end(sp_out->attn_gemm_ms);
                    p_start();
                    // Continuous-Batched QSA + Full-Attn (handles mixed <=2K & >2K streams seamlessly!)
                    q4_qsa_prep_qk_batched_k<<<dim3(M, 5), 128, 0, stream>>>(
                        qsa_qk_raw, ly.qsa_q_norm_w, ly.qsa_k_norm_w,
                        qsa_q, qsa_k_tail, qsa_k_cache, qsa_stash_k,
                        attn_idx, bmeta_dev, max_groups, Q4Plan::RMS_NORM_EPS,
                        qsa_k_q4, qsa_k_s8);
                    if (is_qsa_active) {
                        const int n_g_blocks = std::min(64, std::max(1, (max_groups + 63) / 64));
                        q4_qsa_score_batched_k<<<dim3(M, n_g_blocks), 256, 0, stream>>>(
                            qsa_q, qsa_k_cache, qsa_scores, attn_idx, bmeta_dev, max_groups,
                            qsa_k_q4, qsa_k_s8);
                        q4_qsa_radix_topk512_batched_k<<<M, 256, 0, stream>>>(
                            qsa_scores, qsa_sel_groups, qsa_n_sel, bmeta_dev, max_groups);
                    }
                    attn_prep_qkv_rope_batched_fp8_k<<<dim3(M, d.attn_hq + d.attn_hkv), 256, 0, stream>>>(
                        attn_qkv, ly.attn_q_norm_w, ly.attn_k_norm_w, attn_q, attn_gate,
                        attn_k_fp8, attn_v_fp8, attn_idx, bmeta_dev,
                        d.attn_hq, d.attn_hkv, max_ctx, k_ratio, v_ratio, Q4Plan::RMS_NORM_EPS);
                    int b_ns = 4 * d.tp_size;
                    if (is_qsa_active) {
                        if (!kv_is_bf16 && batch_Mb <= 8) {
                            b_ns = std::min(64, std::max(4, (24 * d.tp_size) / std::max(1, batch_B)));
                            q4_qsa_union_merge_batched_k<<<batch_B, 256, 0, stream>>>(
                                qsa_sel_groups, qsa_n_sel, bmeta_dev,
                                d_pf_ugroups, d_pf_umasks, d_pf_ulen, d_pf_loc_mask);
                            q4_attn_qsa_union_splitk_batched_fp8_tc_k<<<dim3(b_ns, d.attn_hkv, batch_B), 256, 0, stream>>>(
                                attn_q, attn_k_fp8, attn_v_fp8,
                                d_pf_ugroups, d_pf_umasks, d_pf_ulen, d_pf_loc_mask,
                                attn_part_o, attn_part_m, attn_part_l, attn_idx, bmeta_dev, max_ctx, b_ns, d.attn_hq, d.attn_hkv);
                        } else {
                            b_ns = 4 * d.tp_size;
                            q4_attn_qsa_sparse_splitk_batched_k<false><<<dim3(b_ns, d.attn_hkv, M), 256, 0, stream>>>(
                                attn_q, attn_k_fp8, attn_v_fp8, qsa_sel_groups, qsa_n_sel,
                                attn_part_o, attn_part_m, attn_part_l, attn_idx, bmeta_dev, max_ctx, b_ns, d.attn_hq, d.attn_hkv);
                        }
                    } else {
                        b_ns = std::min(64, std::max(1, (24 * d.tp_size) / batch_B));
                        launch_attn_causal_fp8_gqa_splitk_batched_tc(
                            attn_q, attn_k_fp8, attn_v_fp8, attn_part_o, attn_part_m, attn_part_l,
                            attn_idx, bmeta_dev, batch_B, batch_Mb, d.attn_hq, d.attn_hq_off, d.attn_hkv, d.attn_hkv_off,
                            max_ctx, b_ns, d.attn_hkv, 8, stream);
                    }
                    if (use_qtip_o) {
                        attn_causal_merge_gated_fp8_k<<<dim3(M, d.attn_hq), 128, 0, stream>>>(
                            attn_part_o, attn_part_m, attn_part_l, attn_gate, nullptr, nullptr, d.attn_hq, 1.0f, attn_out_h2, b_ns, 2);
                    } else if (use_nvfp4 && M >= 2) {
                        attn_causal_merge_gated_h2_k<<<dim3(M, d.attn_hq), 128, 0, stream>>>(
                            attn_part_o, attn_part_m, attn_part_l, attn_gate, attn_out_h2, d.attn_hq, b_ns);
                    } else if (use_fp8) {
                        attn_causal_merge_gated_fp8_k<<<dim3(M, d.attn_hq), 128, 0, stream>>>(
                            attn_part_o, attn_part_m, attn_part_l, attn_gate, attn_out_fp8, nullptr, d.attn_hq, 1.0f, nullptr, b_ns);
                    } else {
                        attn_causal_merge_gated_fp8_k<<<dim3(M, d.attn_hq), 128, 0, stream>>>(
                            attn_part_o, attn_part_m, attn_part_l, attn_gate, nullptr, attn_out_bf16, d.attn_hq, 1.0f, nullptr, b_ns);
                    }
                } else {
                __nv_bfloat16* qk_c  = qsa_k_cache ? (qsa_k_cache + static_cast<size_t>(slot_id) * slot_qsa_k_elems()    + static_cast<int64_t>(attn_idx) * max_groups * 128) : nullptr;
                uint4*         qk_q4 = qsa_k_q4    ? (qsa_k_q4    + static_cast<size_t>(slot_id) * slot_qsa_kq4_elems()  + static_cast<int64_t>(attn_idx) * max_groups * 4)   : nullptr;
                uint32_t*      qk_s8 = qsa_k_s8    ? (qsa_k_s8    + static_cast<size_t>(slot_id) * slot_qsa_ks8_elems()  + static_cast<int64_t>(attn_idx) * max_groups * 2)   : nullptr;
                __nv_bfloat16* qk_t  = qsa_k_tail  + static_cast<size_t>(slot_id) * slot_qsa_tail_elems()  + static_cast<int64_t>(attn_idx) * 4 * 128;
                __nv_bfloat16* qk_s  = qsa_stash_k + static_cast<size_t>(slot_id) * slot_qsa_stash_elems() + static_cast<int64_t>(attn_idx) * ENG_MAX_SPEC_M * 128;

                const bool qsa_on_aux = (qtip_qsa_defer_join) || (fp8_qsa_defer_join) || (use_nvfp4 && !use_fp8_attn_qkv && !use_qtip_qkv && !sp_out && !bmeta_dev && !is_qsa_active && !(do_debug_dump && layer == 3));
                cudaStream_t qsa_st = qsa_on_aux ? aux_stream : stream;
                if (M >= 2048 && commit_direct && !is_tree && t_dep == nullptr && t_par == nullptr) {
                    q4_qsa_prep_qk_pf_k<<<M, 160, 0, qsa_st>>>(
                        qsa_qk_raw, ly.qsa_q_norm_w, ly.qsa_k_norm_w,
                        qsa_q, qk_t, qk_c, d_pos_base, M, max_groups, Q4Plan::RMS_NORM_EPS,
                        qk_q4, qk_s8);
                } else {
                    q4_qsa_prep_qk_k<<<dim3(M, 5), 128, 0, qsa_st>>>(
                        qsa_qk_raw, ly.qsa_q_norm_w, ly.qsa_k_norm_w,
                        qsa_q, qk_t, qk_c, commit_direct ? nullptr : qk_s,
                        is_tree ? qsa_tree_extra_k : nullptr,
                        d_pos_base, t_dep, t_par, M, max_groups, Q4Plan::RMS_NORM_EPS,
                        qk_q4, qk_s8);
                }
                if (commit_direct) {
                    q4_qsa_update_tail_direct_k<<<1, 128, 0, qsa_st>>>(qk_t, qsa_qk_raw, d_pos_base, M);
                }

                static const int s_qsa_blk8_pool  = []() { const char* e = getenv("Q4_QSA_BLK8_POOL");  return e ? atoi(e) : 1; }();
                static const int s_qsa_blk16_pool = []() { const char* e = getenv("Q4_QSA_BLK16_POOL"); return e ? atoi(e) : 1; }();
                const bool use_qsa_blk8_pool  = (s_qsa_blk8_pool > 0 && is_qsa_active && M > ENG_MAX_TREE_M && M >= 64 && !kv_is_bf16 && !is_tree && !t_dep && !(do_debug_dump && layer == 3));
                const bool use_qsa_blk16_pool = (use_qsa_blk8_pool && s_qsa_blk16_pool > 0 && M >= 2048);
                const bool run_qsa_select = is_qsa_active || (do_debug_dump && layer == 3);
                if (run_qsa_select) {
                    if (use_qsa_blk16_pool) {
                        const int n_pf_blk16 = (M + 15) / 16;
                        for (int b0 = 0; b0 < n_pf_blk16; b0 += ENG_QSA_SCORE_BATCH) {
                            const int nb = std::min(ENG_QSA_SCORE_BATCH, n_pf_blk16 - b0);
                            q4_qsa_zero_hist_k<<<nb, 256, 0, stream>>>(d_qsa_hist256, nb, (b0 == 0) ? d_qsa_ulen : nullptr);
                            const int n_gx_sc = (nb >= 128) ? 4 : ((nb >= 32) ? 8 : 48);
                            const dim3 g_sc(n_gx_sc, nb);
                            if (!qsa_k_bf16) {
                                q4_qsa_score_blk8_tc_k<true, true><<<g_sc, 128, 0, stream>>>(
                                    qsa_q, qk_q4, qk_s8, nullptr,
                                    qsa_scores, d_qsa_hist256, d_pos_base,
                                    b0, nb, M, max_groups);
                            } else {
                                q4_qsa_score_blk8_tc_k<false, true><<<g_sc, 128, 0, stream>>>(
                                    qsa_q, nullptr, nullptr, qk_c,
                                    qsa_scores, d_qsa_hist256, d_pos_base,
                                    b0, nb, M, max_groups);
                            }
                            q4_qsa_radix_find_b0_k<<<nb, 256, 0, stream>>>(
                                d_qsa_hist256, d_qsa_b0, d_qsa_cnts, d_pos_base, nullptr, b0, nb, max_groups, 16);
                            const int n_sp_r = std::max(1, 48 / nb);
                            q4_qsa_radix_collect_k<<<dim3(n_sp_r, nb), 256, 0, stream>>>(
                                qsa_scores, d_qsa_b0, d_qsa_cnts, d_qsa_cand_gt, d_qsa_cand_eq,
                                d_pos_base, nullptr, b0, nb, max_groups, n_sp_r, 16);
                            q4_qsa_radix_finalize_k<<<nb, 256, 0, stream>>>(
                                qsa_scores, d_qsa_b0, d_qsa_cnts, d_qsa_cand_gt, d_qsa_cand_eq,
                                qsa_sel_groups, qsa_n_sel, d_pos_base, nullptr, b0, nb, max_groups, 16);
                        }
                    } else if (use_qsa_blk8_pool) {
                        const int n_pf_blk = (M + 7) / 8;
                        for (int b0 = 0; b0 < n_pf_blk; b0 += ENG_QSA_SCORE_BATCH) {
                            const int nb = std::min(ENG_QSA_SCORE_BATCH, n_pf_blk - b0);
                            q4_qsa_zero_hist_k<<<nb, 256, 0, stream>>>(d_qsa_hist256, nb, (b0 == 0) ? d_qsa_ulen : nullptr);
                            const int n_gx_sc = (nb >= 256) ? 4 : ((nb >= 64) ? 8 : 48);
                            const dim3 g_sc(n_gx_sc, (nb + 1) / 2);
                            if (!qsa_k_bf16) {
                                q4_qsa_score_blk8_tc_k<true><<<g_sc, 128, 0, stream>>>(
                                    qsa_q, qk_q4, qk_s8, nullptr,
                                    qsa_scores, d_qsa_hist256, d_pos_base,
                                    b0, nb, M, max_groups);
                            } else {
                                q4_qsa_score_blk8_tc_k<false><<<g_sc, 128, 0, stream>>>(
                                    qsa_q, nullptr, nullptr, qk_c,
                                    qsa_scores, d_qsa_hist256, d_pos_base,
                                    b0, nb, M, max_groups);
                            }
                            q4_qsa_radix_find_b0_k<<<nb, 256, 0, stream>>>(
                                d_qsa_hist256, d_qsa_b0, d_qsa_cnts, d_pos_base, nullptr, b0, nb, max_groups, 8);
                            const int n_sp_r = std::max(1, 48 / nb);
                            q4_qsa_radix_collect_k<<<dim3(n_sp_r, nb), 256, 0, stream>>>(
                                qsa_scores, d_qsa_b0, d_qsa_cnts, d_qsa_cand_gt, d_qsa_cand_eq,
                                d_pos_base, nullptr, b0, nb, max_groups, n_sp_r, 8);
                            q4_qsa_radix_finalize_k<<<nb, 256, 0, stream>>>(
                                qsa_scores, d_qsa_b0, d_qsa_cnts, d_qsa_cand_gt, d_qsa_cand_eq,
                                qsa_sel_groups, qsa_n_sel, d_pos_base, nullptr, b0, nb, max_groups, 8);
                        }
                    } else {
                        for (int t0 = 0; t0 < M; t0 += ENG_QSA_SCORE_BATCH) {
                            const int mb = std::min(ENG_QSA_SCORE_BATCH, M - t0);
                            q4_qsa_zero_hist_k<<<mb, 256, 0, stream>>>(d_qsa_hist256, mb, (t0 == 0) ? d_qsa_ulen : nullptr);
                            const dim3 g_sc(48, (mb + 11) / 12);
                            if (!qsa_k_bf16) {
                                q4_qsa_score_tc_k<true><<<g_sc, 128, 0, stream>>>(
                                    qsa_q, qk_q4, qk_s8, nullptr,
                                    qsa_scores, d_qsa_hist256, d_pos_base, t_dep,
                                    t0, mb, max_groups, is_tree && (t0 == 0));
                            } else {
                                q4_qsa_score_tc_k<false><<<g_sc, 128, 0, stream>>>(
                                    qsa_q, nullptr, nullptr, qk_c,
                                    qsa_scores, d_qsa_hist256, d_pos_base, t_dep,
                                    t0, mb, max_groups, is_tree && (t0 == 0));
                            }
                            if (is_tree && t0 == 0) {
                                q4_qsa_score_extra_k<<<mb, 128, 0, stream>>>(
                                    qsa_q, qsa_tree_extra_k, qsa_scores, d_qsa_hist256,
                                    d_pos_base, t_dep, mb, max_groups);
                            }
                            q4_qsa_radix_find_b0_k<<<mb, 256, 0, stream>>>(
                                d_qsa_hist256, d_qsa_b0, d_qsa_cnts, d_pos_base, t_dep, t0, mb, max_groups);
                            const int n_sp_r = std::max(1, 48 / mb);
                            q4_qsa_radix_collect_k<<<dim3(n_sp_r, mb), 256, 0, stream>>>(
                                qsa_scores, d_qsa_b0, d_qsa_cnts, d_qsa_cand_gt, d_qsa_cand_eq,
                                d_pos_base, t_dep, t0, mb, max_groups, n_sp_r);
                            q4_qsa_radix_finalize_k<<<mb, 256, 0, stream>>>(
                                qsa_scores, d_qsa_b0, d_qsa_cnts, d_qsa_cand_gt, d_qsa_cand_eq,
                                qsa_sel_groups, qsa_n_sel, d_pos_base, t_dep, t0, mb, max_groups);
                        }
                    }
                    if (do_debug_dump && layer == 3 && !debug_dump_dir.empty()) {
                        dump_i32_row(debug_dump_dir + "/layer3_qsa_sel.bin", qsa_sel_groups, M - 1, Q4Plan::QSA_GROUP_BUDGET);
                    }
                }

                // QKV Norm + Partial RoPE-64 + KV Store
                const int64_t kv_off = static_cast<int64_t>(slot_id) * static_cast<int64_t>(slot_attn_kv_elems())
                                     + static_cast<int64_t>(attn_idx) * max_ctx * d.attn_kv_dim;
                if (kv_is_bf16) {
                    q4_attn_prep_qkv_rope_bf16_k<<<dim3(M, d.attn_hq + d.attn_hkv), 256, 0, stream>>>(
                        attn_qkv, ly.attn_q_norm_w, ly.attn_k_norm_w, attn_q, attn_gate,
                        attn_k_bf16 + kv_off, attn_v_bf16 + kv_off,
                        d_pos_base, t_dep, M, d.attn_hq, d.attn_hkv, max_ctx, Q4Plan::RMS_NORM_EPS,
                        k_ratio, v_ratio);
                } else if (M >= 2048 && t_dep == nullptr) {
                    attn_prep_qkv_rope_pf_fp8_k<<<M, 256, 0, stream>>>(
                        attn_qkv, ly.attn_q_norm_w, ly.attn_k_norm_w, attn_q, attn_gate,
                        attn_k_fp8 + kv_off, attn_v_fp8 + kv_off,
                        d_pos_base, M, d.attn_hq, d.attn_hkv, max_ctx,
                        k_ratio, v_ratio, Q4Plan::RMS_NORM_EPS);
                } else {
                    eng_launch_pdl(dim3(M, d.attn_hq + d.attn_hkv), 256, 0, stream, attn_prep_qkv_rope_dynpos_fp8_k,
                        attn_qkv, ly.attn_q_norm_w, ly.attn_k_norm_w, attn_q, attn_gate,
                        attn_k_fp8 + kv_off, attn_v_fp8 + kv_off,
                        d_pos_base, t_dep, M, d.attn_hq, d.attn_hkv, max_ctx,
                        k_ratio, v_ratio, Q4Plan::RMS_NORM_EPS);
                }

                // Attention Core: Exact Dense when <= 2050 tokens, Exact QSA Top-512 + Tail when > 2050 tokens!
                const void* kc_ptr = kv_is_bf16 ? static_cast<const void*>(attn_k_bf16 + kv_off) : static_cast<const void*>(attn_k_fp8 + kv_off);
                const void* vc_ptr = kv_is_bf16 ? static_cast<const void*>(attn_v_bf16 + kv_off) : static_cast<const void*>(attn_v_fp8 + kv_off);

                if (is_qsa_active) {
                    if (M <= ENG_MAX_TREE_M) {
                        int n_sp = 24 * d.tp_size; // 24 on TP=1, 48 on TP=2 (48 * 1 = 48 CTAs -> full GB10 occupancy!)
                        if (kv_is_bf16) {
                            n_sp = ((M == 1) ? 24 : ((M <= 8) ? 6 : 4)) * d.tp_size;
                            q4_attn_qsa_sparse_splitk_k<true><<<dim3(n_sp, d.attn_hkv, M), 256, 0, stream>>>(
                                attn_q, kc_ptr, vc_ptr, qsa_sel_groups, qsa_n_sel,
                                attn_part_o, attn_part_m, attn_part_l, d_pos_base, t_dep, t_par, M, n_sp, d.attn_hq, d.attn_hkv);
                        } else {
                            // Stage 3B: Parallel M-CTA SMEM Union Deduplication + 48-CTA Blackwell FP16 TC Sparse Attention!
                            const size_t u_smem = (M <= 48) ? (static_cast<size_t>(M) * Q4Plan::QSA_GROUP_BUDGET * sizeof(int32_t)) : 0;
                            static bool s_qsa_um_attr_set = false;
                            if (u_smem > 49152 && !s_qsa_um_attr_set) {
                                ENG_CUDA_CHECK(cudaFuncSetAttribute(
                                    q4_qsa_union_merge_k,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(48 * Q4Plan::QSA_GROUP_BUDGET * sizeof(int32_t))));
                                s_qsa_um_attr_set = true;
                            }
                            q4_qsa_union_merge_k<<<M, 256, u_smem, stream>>>(
                                qsa_sel_groups, qsa_n_sel, d_pos_base,
                                d_qsa_ugroups, d_qsa_umasks, d_qsa_ulen, d_qsa_loc_sel, M);
                            if (M <= 8) {
                                q4_attn_qsa_union_fp8_tc_splitk_k<1><<<dim3(n_sp, d.attn_hkv, 1), 256, 0, stream>>>(
                                    attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off,
                                    d_qsa_ugroups, d_qsa_umasks, d_qsa_ulen, d_qsa_loc_sel,
                                    attn_part_o, attn_part_m, attn_part_l, d_pos_base, t_dep, t_msk, M, n_sp, max_ctx, d.attn_hq, d.attn_hkv);
                            } else if (M <= 16) {
                                q4_attn_qsa_union_fp8_tc_splitk_k<2><<<dim3(n_sp, d.attn_hkv, 1), 256, 0, stream>>>(
                                    attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off,
                                    d_qsa_ugroups, d_qsa_umasks, d_qsa_ulen, d_qsa_loc_sel,
                                    attn_part_o, attn_part_m, attn_part_l, d_pos_base, t_dep, t_msk, M, n_sp, max_ctx, d.attn_hq, d.attn_hkv);
                            } else if (M <= 24) {
                                q4_attn_qsa_union_fp8_tc_splitk_k<3><<<dim3(n_sp, d.attn_hkv, 1), 256, ENG_MP3_DYN_SMEM_BYTES, stream>>>(
                                    attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off,
                                    d_qsa_ugroups, d_qsa_umasks, d_qsa_ulen, d_qsa_loc_sel,
                                    attn_part_o, attn_part_m, attn_part_l, d_pos_base, t_dep, t_msk, M, n_sp, max_ctx, d.attn_hq, d.attn_hkv);
                            } else {
                                n_sp = 16 * d.tp_size;
                                q4_attn_qsa_union_fp8_tc_splitk_k<2><<<dim3(n_sp, d.attn_hkv, (M + 15) / 16), 256, 0, stream>>>(
                                    attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off,
                                    d_qsa_ugroups, d_qsa_umasks, d_qsa_ulen, d_qsa_loc_sel,
                                    attn_part_o, attn_part_m, attn_part_l, d_pos_base, t_dep, t_msk, M, n_sp, max_ctx, d.attn_hq, d.attn_hkv);
                            }
                        }
                        if (use_qtip_o) {
                            eng_launch_pdl(dim3(M, d.attn_hq), 128, 0, stream, attn_causal_merge_gated_fp8_k,
                                attn_part_o, attn_part_m, attn_part_l, attn_gate,
                                static_cast<__nv_fp8_e4m3*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                                d.attn_hq, 1.0f, attn_out_h2, n_sp, 2);
                        } else if (use_nvfp4 && M >= 2) {
                            eng_launch_pdl(dim3(M, d.attn_hq), 128, 0, stream, attn_causal_merge_gated_h2_k,
                                attn_part_o, attn_part_m, attn_part_l, attn_gate, attn_out_h2, d.attn_hq, n_sp);
                        } else if (use_fp8) {
                            attn_causal_merge_gated_fp8_k<<<dim3(M, d.attn_hq), 128, 0, stream>>>(
                                attn_part_o, attn_part_m, attn_part_l, attn_gate, attn_out_fp8, nullptr, d.attn_hq, 1.0f, nullptr, n_sp);
                        } else {
                            attn_causal_merge_gated_fp8_k<<<dim3(M, d.attn_hq), 128, 0, stream>>>(
                                attn_part_o, attn_part_m, attn_part_l, attn_gate, nullptr, attn_out_bf16, d.attn_hq, 1.0f, nullptr, n_sp);
                        }
                    } else {
                        // Prefill & Hyper-Warp M>24 with QSA Sparse Attention (>2050 tokens!): Block-8 Union Blackwell FP16 TC!
                        const bool out_fp8_qsa = (use_fp8 || use_fp8_attn_o) && !use_qtip_o;
                        if (kv_is_bf16) {
                            q4_attn_qsa_sparse_prefill_k<true><<<dim3(M, d.attn_hkv), 256, 0, stream>>>(
                                attn_q, kc_ptr, vc_ptr, attn_gate, qsa_sel_groups, qsa_n_sel,
                                out_fp8_qsa ? attn_out_fp8 : nullptr, out_fp8_qsa ? nullptr : attn_out_bf16,
                                d_pos_base, M, 1.0f, d.attn_hq, d.attn_hkv);
                        } else {
                            static const int s_qsa_u16 = []() { const char* e = getenv("Q4_QSA_U16"); return e ? atoi(e) : 0; }();
                            static const int s_qsa_blk8x2_u16 = []() { const char* e = getenv("Q4_QSA_BLK8X2_U16"); return e ? atoi(e) : 0; }();
                            if (use_qsa_blk16_pool) {
                                const int n_pf_blk16 = (M + 15) / 16;
                                q4_qsa_blk16_to_union16_k<<<n_pf_blk16, 256, 0, stream>>>(
                                    qsa_sel_groups, qsa_n_sel,
                                    d_pf_ugroups, reinterpret_cast<uint16_t*>(d_pf_umasks), d_pf_ulen, d_pf_loc_mask, M);
                                q4_attn_qsa_prefill_union16_fp8_tc_k<<<dim3(n_pf_blk16, d.attn_hkv), 512, ENG_U16_DYN_SMEM_BYTES, stream>>>(
                                    attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off, attn_gate,
                                    d_pf_ugroups, reinterpret_cast<const uint16_t*>(d_pf_umasks), d_pf_ulen, d_pf_loc_mask,
                                    out_fp8_qsa ? attn_out_fp8 : nullptr, out_fp8_qsa ? nullptr : attn_out_bf16,
                                    d_pos_base, M, 1.0f, d.attn_hq, d.attn_hkv);
                            } else if (use_qsa_blk8_pool) {
                                const int n_pf_blk = (M + 7) / 8;
                                if (s_qsa_blk8x2_u16 > 0 && M >= 32) {
                                    const int n_pf_blk16 = (M + 15) / 16;
                                    q4_qsa_blk8x2_to_union16_k<<<n_pf_blk16, 256, 0, stream>>>(
                                        qsa_sel_groups, qsa_n_sel, d_pos_base,
                                        d_pf_ugroups, reinterpret_cast<uint16_t*>(d_pf_umasks), d_pf_ulen, d_pf_loc_mask, M, n_pf_blk);
                                    q4_attn_qsa_prefill_union16_fp8_tc_k<<<dim3(n_pf_blk16, d.attn_hkv), 512, ENG_U16_DYN_SMEM_BYTES, stream>>>(
                                        attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off, attn_gate,
                                        d_pf_ugroups, reinterpret_cast<const uint16_t*>(d_pf_umasks), d_pf_ulen, d_pf_loc_mask,
                                        out_fp8_qsa ? attn_out_fp8 : nullptr, out_fp8_qsa ? nullptr : attn_out_bf16,
                                        d_pos_base, M, 1.0f, d.attn_hq, d.attn_hkv);
                                } else {
                                    q4_qsa_blk8_to_union_k<<<n_pf_blk, 256, 0, stream>>>(
                                        qsa_sel_groups, qsa_n_sel,
                                        d_pf_ugroups, d_pf_umasks, d_pf_ulen, d_pf_loc_mask, M);
                                    q4_attn_qsa_prefill_union_fp8_tc_k<<<dim3(n_pf_blk, d.attn_hkv), 256, 0, stream>>>(
                                        attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off, attn_gate,
                                        d_pf_ugroups, d_pf_umasks, d_pf_ulen, d_pf_loc_mask,
                                        out_fp8_qsa ? attn_out_fp8 : nullptr, out_fp8_qsa ? nullptr : attn_out_bf16,
                                        d_pos_base, M, 1.0f, d.attn_hq, d.attn_hkv);
                                }
                            } else if (s_qsa_u16 > 0 && M >= 32) {
                                const int n_pf_blk16 = (M + 15) / 16;
                                q4_qsa_union_merge_prefill16_k<<<n_pf_blk16, 512, 0, stream>>>(
                                    qsa_sel_groups, qsa_n_sel, d_pos_base,
                                    d_pf_ugroups, reinterpret_cast<uint16_t*>(d_pf_umasks), d_pf_ulen, d_pf_loc_mask, M);
                                q4_attn_qsa_prefill_union16_fp8_tc_k<<<dim3(n_pf_blk16, d.attn_hkv), 512, ENG_U16_DYN_SMEM_BYTES, stream>>>(
                                    attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off, attn_gate,
                                    d_pf_ugroups, reinterpret_cast<const uint16_t*>(d_pf_umasks), d_pf_ulen, d_pf_loc_mask,
                                    out_fp8_qsa ? attn_out_fp8 : nullptr, out_fp8_qsa ? nullptr : attn_out_bf16,
                                    d_pos_base, M, 1.0f, d.attn_hq, d.attn_hkv);
                            } else {
                                const int n_pf_blk = (M + 7) / 8;
                                q4_qsa_union_merge_prefill_k<<<n_pf_blk, 256, 0, stream>>>(
                                    qsa_sel_groups, qsa_n_sel, d_pos_base,
                                    d_pf_ugroups, d_pf_umasks, d_pf_ulen, d_pf_loc_mask, M);
                                q4_attn_qsa_prefill_union_fp8_tc_k<<<dim3(n_pf_blk, d.attn_hkv), 256, 0, stream>>>(
                                    attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off, attn_gate,
                                    d_pf_ugroups, d_pf_umasks, d_pf_ulen, d_pf_loc_mask,
                                    out_fp8_qsa ? attn_out_fp8 : nullptr, out_fp8_qsa ? nullptr : attn_out_bf16,
                                    d_pos_base, M, 1.0f, d.attn_hq, d.attn_hkv);
                            }
                        }
                        if (use_qtip_o) {
                            had64_prerot_k4096_k<<<M, 256, 0, stream>>>(attn_out_bf16, attn_out_h2, M, d.attn_o_in_dim);
                        }
                    }
                } else {
                    // Exact Dense Causal Attention (<= 2050 tokens!)
                    if (kv_is_bf16) {
                        const bool out_fp8_bf = (use_fp8 || use_fp8_attn_o) && !use_qtip_o;
                        q4_attn_dense_bf16_k<<<dim3(M, d.attn_hkv), 256, 0, stream>>>(
                            attn_q, attn_k_bf16 + kv_off, attn_v_bf16 + kv_off, attn_gate,
                            out_fp8_bf ? nullptr : attn_out_bf16, out_fp8_bf ? attn_out_fp8 : nullptr,
                            d_pos_base, t_msk, M, 1.0f, d.attn_hq, d.attn_hkv);
                        if (use_qtip_o) had64_prerot_k4096_k<<<M, 256, 0, stream>>>(attn_out_bf16, attn_out_h2, M, d.attn_o_in_dim);
                        else if (use_nvfp4 && !use_fp8_attn_o) prescale_bf16_to_h2_k<<<M, 256, 0, stream>>>(attn_out_bf16, attn_out_h2, nullptr, M, d.attn_o_in_dim);
                    } else if (M <= ENG_MAX_TREE_M) {
                        const int n_sp = ((M == 1) ? 24 : 16) * d.tp_size;
                        launch_attn_causal_fp8_gqa_splitk_tc(
                            attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off,
                            attn_part_o, attn_part_m, attn_part_l, d_pos_base, t_msk,
                            M, d.attn_hq, d.attn_hq_off, d.attn_hkv, d.attn_hkv_off, n_sp, d.attn_hkv, 8, nullptr, nullptr, true, stream);
                        if (use_qtip_o) {
                            eng_launch_pdl(dim3(M, d.attn_hq), 128, 0, stream, attn_causal_merge_gated_fp8_k,
                                attn_part_o, attn_part_m, attn_part_l, attn_gate,
                                static_cast<__nv_fp8_e4m3*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
                                d.attn_hq, 1.0f, attn_out_h2, n_sp, 2);
                        } else if (use_nvfp4 && M >= 2) {
                            eng_launch_pdl(dim3(M, d.attn_hq), 128, 0, stream, attn_causal_merge_gated_h2_k,
                                attn_part_o, attn_part_m, attn_part_l, attn_gate, attn_out_h2, d.attn_hq, n_sp);
                        } else if (use_fp8) {
                            attn_causal_merge_gated_fp8_k<<<dim3(M, d.attn_hq), 128, 0, stream>>>(
                                attn_part_o, attn_part_m, attn_part_l, attn_gate, attn_out_fp8, nullptr, d.attn_hq, 1.0f, nullptr, n_sp);
                        } else {
                            attn_causal_merge_gated_fp8_k<<<dim3(M, d.attn_hq), 128, 0, stream>>>(
                                attn_part_o, attn_part_m, attn_part_l, attn_gate, nullptr, attn_out_bf16, d.attn_hq, 1.0f, nullptr, n_sp);
                        }
                    } else {
                        const bool out_fp8_d = (use_fp8 || use_fp8_attn_o) && !use_qtip_o;
                        attn_prefill_fp8_gqa_tc_k<false><<<dim3((M + 7) / 8, d.attn_hkv), 256, 0, stream>>>(
                            attn_q, attn_k_fp8 + kv_off, attn_v_fp8 + kv_off, attn_gate,
                            out_fp8_d ? attn_out_fp8 : nullptr, d_pos_base,
                            M, d.attn_hq, d.attn_hq_off, d.attn_hkv, d.attn_hkv_off, 1.0f, nullptr, nullptr, 0, 0,
                            out_fp8_d ? nullptr : attn_out_bf16);
                        if (use_qtip_o) had64_prerot_k4096_k<<<M, 256, 0, stream>>>(attn_out_bf16, attn_out_h2, M, d.attn_o_in_dim);
                        else if (use_nvfp4 && !use_fp8_attn_o) prescale_bf16_to_h2_k<<<M, 256, 0, stream>>>(attn_out_bf16, attn_out_h2, nullptr, M, d.attn_o_in_dim);
                    }
                }
                }

                if ((qtip_qsa_defer_join) || (fp8_qsa_defer_join) || (use_nvfp4 && !use_fp8_attn_qkv && !use_qtip_qkv && !sp_out && !bmeta_dev && !is_qsa_active && !(do_debug_dump && layer == 3))) {
                    ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                    ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
                }
                // O-projection -> y_buf [M, 2048]
                p_end(sp_out->attn_core_ms);
                p_start();
                if (use_qtip_o) {
                    static const int s_qtip_sk = []() { const char* e = getenv("Q4_QTIP_SK"); return e ? atoi(e) : 2; }();
                    const bool can_sk = (tp_size == 1 && M >= 2 && M <= 24 && !do_debug_dump);
                    const bool use_sk3_attn_qtip = (s_qtip_sk == 3 && can_sk);
                    const int  attn_sk_ways = (!use_sk3_attn_qtip && can_sk && (s_qtip_sk == 2 || s_qtip_sk == 4)) ? s_qtip_sk : 0;
                    launch_dense_qtip_bf16(
                        attn_out_h2, nullptr, ly.attn_w_o_qtip_q, ly.attn_w_o_qtip_rs, target.qtip_lut_hyb2048,
                        y_buf, M, 2048, d.attn_o_in_dim, ly.attn_o_qtip_bits, stream, 0, 0,
                        use_sk3_attn_qtip ? dense_sk3_part : nullptr,
                        (attn_sk_ways > 0) ? dense_sk3_part : nullptr, attn_sk_ways);
                    attn_gdn_used_sk3 = (use_sk3_attn_qtip || attn_sk_ways > 0);
                    attn_gdn_sk2_rs   = (attn_sk_ways > 0) ? ly.attn_w_o_qtip_rs : nullptr;
                    attn_gdn_sk_ways  = attn_sk_ways;
                } else if (use_nvfp4 && !use_fp8_attn_o) {
                    const bool use_sk3_attn = (tp_size == 1 && M >= 2 && M <= 24 && !do_debug_dump);
                    launch_dense_nvfp4_u4_bf16(
                        attn_out_bf16, ly.attn_w_o_q, ly.attn_w_o_s, y_buf,
                        M, 2048, d.attn_o_in_dim, 2048, 2048, ly.attn_o_ws2, ly.attn_o_ws2, ly.attn_o_ws2,
                        stream, (M >= 2) ? attn_out_h2 : nullptr, nullptr, use_sk3_attn ? dense_sk3_part : nullptr);
                    attn_gdn_used_sk3 = use_sk3_attn;
                } else if (use_fp8 || use_fp8_attn_o) {
                    if (M <= 24 && s_v58_fp8_dec) {
                        const bool use_sk3_attn_fp8 = (tp_size == 1 && !do_debug_dump);
                        launch_dense_fp8_tc_bf16(
                            attn_out_fp8, ly.attn_w_o_fp8, y_buf,
                            M, 2048, d.attn_o_in_dim, 2048, 2048,
                            ly.attn_ws_o, ly.attn_ws_o, ly.attn_ws_o,
                            stream, nullptr, use_sk3_attn_fp8 ? dense_sk3_part : nullptr);
                        attn_gdn_used_sk3 = use_sk3_attn_fp8;
                    } else {
                        lt.run(ly.attn_w_o_fp8, attn_out_fp8, y_buf, M, 2048, d.attn_o_in_dim, ly.attn_ws_o, stream);
                    }
                } else {
                    lt.run_bf16(ly.attn_w_o_bf16, attn_out_bf16, y_buf, M, 2048, d.attn_o_in_dim, stream);
                }
                attn_idx++;
                p_end(sp_out->attn_gemm_ms);
            }

            // ---- TP=2 Dual-Rail 200G ConnectX-7 RoCE v2 AllReduce #1 (GDN / Full-Attn y_buf [M, 2048] BF16!) ----
            if (tp_size == 2) {
                p_start();
                spark_rdma_tp3_allreduce_bf16_oop(y_buf, y_buf, M * Q4Plan::HIDDEN_SIZE, stream);
                p_end(sp_out->rdma_ms);
            }

            // ---- HC Combine (Attn/GDN -> h_buf) + Fused Group-RMSNorm (+ Fusion C h2 / Had-64!) for mlp_hyper_connection! ----
            p_start();
            const bool use_hc_qtip_step = (M <= 24 && target.has_hc_qtip);
            const bool use_hc_fus_c = (use_nvfp4 && enable_hc_fusion) || use_hc_qtip_step;
            const bool fp8_only_hn_step = (M > 24 && use_fp8 && ly.mlp_hc.w_down_fp8 != nullptr && ly.mlp_hc.w_up_fp8 != nullptr);
            const bool is_dec = (M <= ENG_MAX_SPEC_M);
            const bool sh_use_q13 = (ly.sh_w13_qtip_q != nullptr);
            const bool sh_use_q2  = (ly.sh_w2_qtip_q  != nullptr);
            const bool use_sh_fp8_fast = ((!is_dec || M > 24) || (!s_v58_fp8_dec && !s_fp8_legacy_sh_ple && use_fp8 && !sh_use_q13 && !sh_use_q2)) && (ly.sh_w13_fp8 != nullptr) && (ly.sh_w2_fp8 != nullptr);
            const bool use_sh_fp8_dec  = s_v58_fp8_dec && !s_fp8_legacy_sh_ple && (M <= 24) && use_fp8 && !sh_use_q13 && !sh_use_q2 && (ly.sh_w13_fp8 != nullptr) && (ly.sh_w2_fp8 != nullptr);
            static const int s_disagg_mxf4_pf    = []() { const char* e = getenv("Q4_DISAGG_NVFP4_PF");   return e ? atoi(e) : 1; }();
            static const int s_disagg_min_m      = []() { const char* e = getenv("Q4_DISAGG_MIN_M");      return e ? std::max(64, atoi(e)) : 3072; }();
            static const int s_disagg_outer_qtip = []() { const char* e = getenv("Q4_DISAGG_OUTER_QTIP"); return e ? atoi(e) : 0; }();
            const bool is_disagg_outer_qtip = (s_disagg_outer_qtip > 0 && ly.use_w13_qtip && ly.use_w2_qtip &&
                                               (layer < s_disagg_outer_qtip || layer >= Q4Plan::NUM_LAYERS - s_disagg_outer_qtip));
            const bool use_disagg_mxf4_pf = (s_disagg_mxf4_pf > 0 && !is_dec && batch_B <= 1 && M >= s_disagg_min_m &&
                                             !ly.skip_routed_moe && ly.moe_w13_q != nullptr && ly.moe_w2_q4 != nullptr &&
                                             use_sh_fp8_fast && !is_disagg_outer_qtip);
            const bool use_had64_s1 = (!ly.skip_routed_moe) && !use_disagg_mxf4_pf && (ly.use_w13_qtip || ly.use_moe_2bit);
            const bool use_had64_s2 = (!ly.skip_routed_moe) && !use_disagg_mxf4_pf && (ly.use_w2_qtip  || ly.use_moe_2bit);
            const bool use_nvfp4_moe_pf_tc = (M > 24) && (!ly.skip_routed_moe) && !use_had64_s1 && !use_disagg_mxf4_pf;
            const bool sh_needs_h2 = (!use_sh_fp8_fast && !use_sh_fp8_dec) && (!sh_use_q13) && ((is_dec && M >= 2) || dm != DenseMode::BF16 || sh_use_q2);
            const bool moe_need_h2 = ((!ly.skip_routed_moe) && !use_had64_s1 && !use_disagg_mxf4_pf && ((is_dec && M >= 2) || use_nvfp4_moe_pf_tc)) || sh_needs_h2;
            static const int s_hc_l2_ring_pf   = []() { const char* e = getenv("Q4_HC_L2_RING");   return e ? atoi(e) : 1; }();
            static const int s_hc_ring_tile_pf = []() { const char* e = getenv("Q4_HC_RING_TILE"); return e ? std::max(256, atoi(e)) : 2048; }();
            bool mlp_winj_done = false;
            if (fp8_only_hn_step && !use_hc_fus_c && !attn_gdn_used_sk3 && !moe_need_h2 && s_hc_l2_ring_pf > 0 && M > s_hc_ring_tile_pf) {
                enqueue_combine_and_hc_l2_pf(ly.mlp_hc, M, -1, false, (use_sh_fp8_fast || use_sh_fp8_dec), use_had64_s1);
            } else {
                if (fp8_only_hn_step && !use_hc_fus_c && !attn_gdn_used_sk3) {
                    const __nv_bfloat16* mlp_winj = ly.mlp_hc.has_combine ? ly.mlp_hc.w_inj : nullptr;
                    q4_hc_combine_norm_winj_pf_k<<<M, 256, 0, stream>>>(
                        h_buf, y_buf, hc_inj, ly.mlp_hc.hc_norm_w, hn_fp8, mlp_winj, M, Q4Plan::RMS_NORM_EPS);
                    mlp_winj_done = (mlp_winj != nullptr);
                } else {
                    eng_launch_pdl(dim3(4, M), 256, 0, stream, q4_hc_combine_norm_k,
                        h_buf, y_buf, hc_inj, ly.mlp_hc.hc_norm_w, fp8_only_hn_step ? nullptr : hn_buf, use_fp8 ? hn_fp8 : nullptr,
                        M, Q4Plan::RMS_NORM_EPS, 1.0f,
                        use_hc_fus_c ? hn_h2 : nullptr, use_hc_fus_c ? hn_sc4 : nullptr,
                        use_hc_qtip_step, attn_gdn_used_sk3 ? dense_sk3_part : nullptr,
                        static_cast<const __nv_bfloat16*>(nullptr), static_cast<const int32_t*>(nullptr),
                        static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                        attn_gdn_sk2_rs, attn_gdn_sk_ways);
                }
                enqueue_hc_mix(ly.mlp_hc, M, true, -1, false, (use_sh_fp8_fast || use_sh_fp8_dec), moe_need_h2, use_had64_s1, mlp_winj_done);
            }

            // ---- Router + Routed 256E MoE (SKIPPED completely when ly.skip_routed_moe == true for Depth-LOD Half-MoE!) ----
            p_end(sp_out->hc_ms);
            p_start();
            bool async_sh_s1_done = false;
            bool async_qtip_sh_full = false;
            bool pf_atomic_done = false;
            static const int s_async_sh_qtip_top = []() { const char* e = getenv("Q4_ASYNC_SH_QTIP"); return e ? atoi(e) : 2; }();
            static const int s_async_sh_fp8 = []() { const char* e = getenv("Q4_ASYNC_SH_FP8"); return e ? atoi(e) : 1; }();
            const bool async_fp8_shared = (tp_size == 1 && s_async_sh_fp8 >= 1 && !sp_out && !do_debug_dump && !ly.skip_routed_moe &&
                use_sh_fp8_dec && !moe_async && !(moe_hero_mipmap > 0 || (moe_prof == 3 && moe_sam_hero_mipmap > 0)));
            const bool async_fp8_s1_tp2 = (tp_size == 2 && s_async_sh_fp8 >= 1 && !sp_out && !do_debug_dump && !ly.skip_routed_moe &&
                use_sh_fp8_dec && !moe_async && !(moe_hero_mipmap > 0 || (moe_prof == 3 && moe_sam_hero_mipmap > 0)));
            const bool async_nvfp4_shared = (tp_size == 1 && !async_fp8_shared && !sp_out && !do_debug_dump && !ly.skip_routed_moe &&
                M >= 2 && M <= 24 && !use_sh_fp8_fast && !use_sh_fp8_dec && !sh_use_q13 && !sh_use_q2 && dm == DenseMode::NVFP4 &&
                !moe_async);
            if (async_fp8_shared) {
                ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                launch_shared_fp8_fast_tc(
                    x_fp8, ly.sh_w13_fp8, ly.sh_w13_fp8_s, ly.sh_w2_fp8, ly.sh_w2_fp8_s,
                    sh_s1_part, sh_act_fp8, sh_act_sc, M, aux_stream, sh_down_f32,
                    nullptr, nullptr, nullptr, nullptr, d.shared_inter);
            } else if (async_fp8_s1_tp2) {
                ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                launch_shared_fp8_s1_tc(
                    x_fp8, ly.sh_w13_fp8, ly.sh_w13_fp8_s,
                    sh_s1_part, sh_act_fp8, sh_act_sc, M, aux_stream, d.shared_inter);
            } else if (async_nvfp4_shared) {
                ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                launch_shared_stage1_nvfp4(
                    x_buf, ly.sh_w13_q, ly.sh_w13_s, ly.sh_w13_ws2[0], ly.sh_w13_ws2[1],
                    sh_part, M, d.shared_inter, aux_stream,
                    x_h2, x_sc, sh_inter, sh_blk_amax);
                launch_shared_stage2_combine_nvfp4<Q4Plan::MOE_N_BLKS>(
                    sh_part, sh_inter, sh_blk_amax,
                    nullptr, nullptr, ly.sh_w2_q4, ly.sh_w2_s4, ly.sh_w2_ws2,
                    nullptr, nullptr, nullptr, nullptr, M, d.shared_inter, aux_stream,
                    sh_down_f32);
            } else if (tp_size == 1 && s_async_sh_qtip_top >= 2 && !sp_out && !do_debug_dump && !ly.skip_routed_moe &&
                       is_dec && M <= 24 && sh_use_q13 && sh_use_q2 && !use_sh_fp8_fast && !moe_async &&
                       !(moe_hero_mipmap > 0 || (moe_prof == 3 && moe_sam_hero_mipmap > 0))) {
                // V5.6 sm_121a: Full Async QTIP Shared S1 + S2 on aux_stream (overlapped with Router + MoE S1 + MoE S2!)
                // + Fused tree-sum combine inside q4_hc_combine_norm_k (zero y_buf round-trip, 100% bit-exact!)
                async_qtip_sh_full = true;
                async_sh_s1_done = true;
                ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                launch_shared_qtip_fast_s1_tc(ly, M, aux_stream);
                launch_shared_qtip_fast_s2_tc(ly, M, aux_stream, sh_down_f32);
            }
            if (ly.skip_routed_moe) {
                q4_sh_gate_skip_moe_k<<<M, 256, 0, stream>>>(
                    x_buf, ly.w_router_shg + 256ull * 2048, sh_gate_sig, topk_ids, M);
                p_end(sp_out->moe_route_ms);
                p_start();
                p_end(sp_out->moe_s1_ms);
                p_start();
            } else {
            if (M <= ENG_MAX_TREE_M) {
                launch_bf16_gemm_k2048_smalln(x_buf, ly.w_router_shg, router_out, M, 272, 272, stream);
            } else {
                lt.run_bf16_f32(ly.w_router_shg, x_buf, router_out, M, 272, 2048, stream);
            }
            if (vl1_step_active && !commit_direct && M >= 2 && d_vl1_src_row != nullptr) {
                q4_vl1_copy_router_rows_k<<<M, 64, 0, stream>>>(router_out, d_vl1_src_row, M);
            }

            // ---- MoE Top-8 + Buckets (+ Context-Aware Code-Exact MoE + v32 B>=2 Batch-Scale & B=4 Outer-Layer Fixes!) ----
            // V5.4.4 Fix: Prefill chunks (commit_direct && M >= 2) always use parallel exact Top-8 routing regardless of M <= ENG_MAX_SPEC_M!
            int eff_ecap = 0;
            bool router_zeroed_amax = false;
            if (is_dec && (!commit_direct || M == 1)) {
                const bool is_outer_l = (moe_ecap_outer > 0) &&
                    (layer < moe_ecap_outer || layer >= Q4Plan::NUM_LAYERS - moe_ecap_outer);
                const int r_bmb = (bmeta_dev && batch_B >= 2) ? batch_Mb : 0;
                if (bmeta_dev && batch_B >= 2) {
                    if (moe_ecap > 0) {
                        int b_ecap = (batch_B == 2) ? std::max(16, moe_batch_ecap_b2)
                                   : ((batch_B == 3) ? std::max(24, moe_batch_ecap_b3)
                                                     : std::max(32, moe_batch_ecap_b4));
                        b_ecap = std::max(b_ecap, batch_B * Q4Plan::TOP_K);
                        if (moe_prof == 2 && moe_code_ecap >= 0) {
                            // v32 B>=2 --moe-code-ecap batch-scale fix: B * moe_code_ecap > 64 -> 100% exact Top-8!
                            if (moe_code_ecap == 0 || batch_B * moe_code_ecap > 64) {
                                eff_ecap = 0;
                            } else {
                                eff_ecap = std::max(b_ecap, std::min(64, batch_B * moe_code_ecap));
                            }
                        } else if (is_outer_l) {
                            // v32 B=4 outer-layer clamp fix (<= 64 or 0 exact!)
                            eff_ecap = (moe_ecap_outer_cap == 0) ? 0 : std::min(64, b_ecap + moe_batch_outer_add);
                        } else {
                            eff_ecap = std::min(64, b_ecap);
                        }
                    } else {
                        eff_ecap = 0;
                    }
                } else {
                    int base_ecap = moe_ecap;
                    if (moe_prof == 3 && moe_sam_ecap >= 0) base_ecap = moe_sam_ecap;
                    else if (moe_prof == 2 && moe_code_ecap >= 0) base_ecap = moe_code_ecap;
                    else if (moe_prof == 1 && moe_think_ecap >= 0) base_ecap = moe_think_ecap;
                    eff_ecap = (M >= 2) ? base_ecap : 0;
                    if (moe_ecap_q4_sched && eff_ecap > 0 && moe_prof != 2 && moe_prof != 3) {
                        // Stage 3A: Depth-Scheduled Qwen4 ecap (live routing telemetry: L09-15 tight, L02-08/16-20 mid, L00-01/21-39 deep!)
                        if (layer <= 1 || layer >= 21)      eff_ecap = std::max(eff_ecap, moe_ecap_deep);
                        else if (layer <= 8 || layer >= 16) eff_ecap = std::max(eff_ecap, moe_ecap_mid);
                    } else if (is_outer_l && eff_ecap > 0 && moe_prof != 2 && moe_prof != 3) {
                        eff_ecap = (moe_ecap_outer_cap == 0) ? 0 : std::max(eff_ecap, moe_ecap_outer_cap);
                    }
                }
                const int eff_coal = (eff_ecap > 0) ? moe_ecap_coalesce : 0;
                const int eff_oed  = (eff_ecap > 0 && is_outer_l && !bmeta_dev) ? moe_outer_exact_depth : 0;
                const bool is_front_prot = (moe_front_protect > 0) &&
                    (layer < moe_front_protect || layer == Q4Plan::NUM_LAYERS - 1);
                const bool is_h_outer = (moe_front_protect > 0) ? is_front_prot
                    : ((moe_hero_outer > 0) && (layer < moe_hero_outer || layer >= Q4Plan::NUM_LAYERS - moe_hero_outer));
                const int req_hero_k = (moe_prof == 3 && moe_sam_hero_mipmap >= 0) ? moe_sam_hero_mipmap : moe_hero_mipmap;
                const bool has_tail_mip = (ly.use_tail_w13_qtip || ly.use_tail_w2_qtip || ly.use_moe_2bit);
                const int eff_hero_k = (!is_h_outer && req_hero_k > 0 && ly.use_w13_qtip && ly.use_w2_qtip && has_tail_mip && !((moe_sam_2bit || moe_sam_tail_qtip) && moe_prof == 3))
                    ? req_hero_k : 0;
                const float eff_topp = (moe_topp < 0.9999f && moe_topp > 0.0f && !is_h_outer) ? moe_topp : 1.0f;
                const bool is_wmin_outer = (moe_weight_min_outer > 0) &&
                    (layer < moe_weight_min_outer || layer >= Q4Plan::NUM_LAYERS - moe_weight_min_outer);
                const float eff_wmin = (moe_weight_min > 0.0f && !is_wmin_outer) ? moe_weight_min : 0.0f;
                const bool is_s_outer = (moe_sticky_outer > 0) &&
                    (layer < moe_sticky_outer || layer >= Q4Plan::NUM_LAYERS - moe_sticky_outer);
                const float req_sticky = (moe_prof == 2 && moe_code_sticky_eps >= 0.0f) ? moe_code_sticky_eps : moe_sticky_eps;
                const float eff_sticky = (req_sticky > 0.0f && !is_s_outer && !bmeta_dev) ? req_sticky : 0.0f;
                const bool is_odd_outer = (moe_odd_outer > 0) &&
                    (layer < moe_odd_outer || layer >= Q4Plan::NUM_LAYERS - moe_odd_outer);
                int eff_topk = Q4Plan::TOP_K;
                if (moe_front_protect > 0 && moe_deep_topk >= 2 && moe_deep_topk < Q4Plan::TOP_K && !is_front_prot) {
                    eff_topk = moe_deep_topk;
                } else if (moe_all_topk >= 2 && moe_all_topk < Q4Plan::TOP_K && !is_odd_outer) {
                    eff_topk = moe_all_topk;
                } else if (moe_odd_topk >= 2 && moe_odd_topk < Q4Plan::TOP_K && (layer & 1) == 1 && !is_odd_outer) {
                    eff_topk = moe_odd_topk;
                }
                const bool is_d_outer = (moe_depth_outer > 0) &&
                    (layer < moe_depth_outer || layer >= Q4Plan::NUM_LAYERS - moe_depth_outer);
                const int eff_d_start = (!is_d_outer && moe_depth_start > 0 && !bmeta_dev && moe_prof != 3) ? moe_depth_start : 0;
                const int eff_d_topk  = (eff_d_start > 0) ? moe_depth_topk : 0;
                const float eff_d_sticky = (eff_d_start > 0) ? moe_depth_sticky : 0.0f;
                const bool use_fast_sam_rt = (M >= 64 && !is_tree && !bmeta_dev && eff_ecap > 0 && eff_ecap <= 64
                    && eff_coal && eff_hero_k == 0 && eff_sticky <= 0.0f && eff_d_start == 0
                    && eff_topp >= 0.9999f && eff_wmin <= 0.0f && eff_topk == Q4Plan::TOP_K);
                const bool use_fast_par_rt = (!use_fast_sam_rt && M >= 32 && eff_ecap <= 0 && eff_sticky == 0.0f
                    && eff_d_start == 0 && eff_hero_k == 0 && eff_topk == Q4Plan::TOP_K && eff_topp >= 0.99999f
                    && eff_wmin == 0.0f && !is_tree);
                if (use_fast_sam_rt) {
                    // Engine V5.4 Multi-CTA Parallel SAM Router (48-SM parallel, -3.6 ms/step @ M=160, 100% bit-exact!)
                    router_zeroed_amax = true;
                    moe_sam_route_pass1_k<<<M, 32, 0, stream>>>(
                        router_out, topk_ids, topk_wts, sh_gate_sig, d_tok_reach,
                        d_sam_rt_escore, d_sam_rt_ecnt, moe_inter_amax, M, moe_hero_ecap_prot);
                    moe_sam_route_select_k<<<1, 256, 0, stream>>>(
                        d_sam_rt_escore, d_sam_rt_ecnt, d_sam_rt_keep, d_sam_rt_kept_list, d_sam_rt_nkept, eff_ecap);
                    moe_sam_route_coalesce_k<<<M, 32, 0, stream>>>(
                        router_out, d_sam_rt_keep, d_sam_rt_kept_list, d_sam_rt_nkept, topk_ids, topk_wts, M);
                    moe_build_buckets_dyn_k<<<1, 256, 0, stream>>>(
                        topk_ids, topk_wts, moe_active_exps, moe_active_offs, moe_num_active,
                        moe_exp_counts, moe_exp_toks, moe_exp_slots, moe_exp_wts, M);
                } else if (use_fast_par_rt) {
                    // Wave C GB10 48-SM Parallel Batched Router (M=32..192 -> -1.8 to -2.2 ms/step at C=8, 16, 32!)
                    // Zero tiny [M*8] FP32 moe_inter_amax (2-4 KB, <1 us) so QTIP Stage 2 skips double-reading moe_inter!
                    ENG_CUDA_CHECK(cudaMemsetAsync(moe_inter_amax, 0, static_cast<size_t>(M) * Q4Plan::TOP_K * sizeof(float), stream));
                    router_zeroed_amax = true;
                    moe_router_topk_warp_k<<<M, 32, 0, stream>>>(router_out, topk_ids, topk_wts, sh_gate_sig, M, Q4Plan::TOP_K, 1.0f);
                    moe_build_buckets_dyn_k<<<1, 256, 0, stream>>>(
                        topk_ids, topk_wts, moe_active_exps, moe_active_offs, moe_num_active,
                        moe_exp_counts, moe_exp_toks, moe_exp_slots, moe_exp_wts, M);
                } else {
                    router_zeroed_amax = true;
                    const bool use_fast_m8_rt = (M <= 8 && eff_ecap <= 0 && eff_sticky == 0.0f && eff_d_start == 0
                        && eff_hero_k == 0 && eff_topk == 8 && eff_topp >= 0.99999f && eff_wmin == 0.0f && !bmeta_dev);
                    if (use_fast_m8_rt) {
                        eng_launch_pdl(dim3(1), 256, 0, stream, moe_router_topk_fast_m8_k,
                            router_out, topk_ids, topk_wts, sh_gate_sig,
                            moe_active_exps, moe_active_offs, moe_num_active,
                            moe_exp_counts, moe_exp_toks, moe_exp_slots, moe_exp_wts,
                            moe_inter_amax, M);
                    } else {
                    const size_t r_smem = (M <= 128 && ((eff_coal && eff_ecap > 0) || eff_sticky > 0.0f || (eff_d_start > 0 && eff_d_sticky > 0.0f)))
                        ? (static_cast<size_t>(M) * 256 * sizeof(__half)) : 0;
                    const int rt_pdl = (M <= 24 && eng_pdl_enabled()) ? 1 : 0;
                    eng_launch_pdl(dim3(1), 256, r_smem, stream, moe_router_topk_and_buckets_fused_k,
                        router_out, topk_ids, topk_wts, sh_gate_sig,
                        moe_active_exps, moe_active_offs, moe_num_active,
                        moe_exp_counts, moe_exp_toks, moe_exp_slots, moe_exp_wts,
                        t_dep, t_isb, M, eff_topk, eff_topp, eff_ecap,
                        (eff_ecap > 0 || is_tree || bmeta_dev) ? d_tok_reach : nullptr, static_cast<const float*>(nullptr), moe_inter_amax,
                        eff_oed, rt_pdl, 0, rt_pdl, eff_coal, r_bmb,
                        (eff_hero_k > 0) ? moe_exp_hero_mask : nullptr, eff_hero_k, moe_hero_ecap_prot, eff_sticky,
                        (eff_hero_k > 0) ? moe_hero_exps : nullptr, (eff_hero_k > 0) ? moe_hero_offs : nullptr, (eff_hero_k > 0) ? moe_hero_num : nullptr,
                        (eff_hero_k > 0) ? moe_tail_exps : nullptr, (eff_hero_k > 0) ? moe_tail_offs : nullptr, (eff_hero_k > 0) ? moe_tail_num : nullptr,
                        eff_d_start, eff_d_topk, eff_d_sticky, eff_wmin);
                    }
                }
            } else {
                const bool is_b_outer = (batch_ecap_outer > 0) &&
                    (layer < batch_ecap_outer || layer >= Q4Plan::NUM_LAYERS - batch_ecap_outer);
                const int eff_becap = (bmeta_dev && batch_B >= 2 && batch_ecap >= 8 && batch_ecap < 256 && !is_b_outer) ? batch_ecap : 0;
                if (eff_becap > 0) {
                    moe_batch_ecap_mass_k<<<M, 32, 0, stream>>>(router_out, sh_gate_sig, d_batch_exp_mass, M);
                    moe_batch_ecap_select_k<<<1, 256, 0, stream>>>(d_batch_exp_mass, d_batch_exp_keep, eff_becap);
                    moe_router_topk_warp_masked_k<<<M, 32, 0, stream>>>(router_out, d_batch_exp_keep, topk_ids, topk_wts, M, Q4Plan::TOP_K);
                    eff_ecap = eff_becap;
                } else if (M >= 64) {
                    moe_router_topk_warp_k<<<(M + 7) / 8, 256, 0, stream>>>(router_out, topk_ids, topk_wts, sh_gate_sig, M, Q4Plan::TOP_K, 1.0f);
                } else {
                    moe_router_topk_warp_k<<<M, 32, 0, stream>>>(router_out, topk_ids, topk_wts, sh_gate_sig, M, Q4Plan::TOP_K, 1.0f);
                }
                moe_build_buckets_dyn_k<<<1, 256, 0, stream>>>(
                    topk_ids, topk_wts, moe_active_exps, moe_active_offs, moe_num_active,
                    moe_exp_counts, moe_exp_toks, moe_exp_slots, moe_exp_wts, M);
            }

            // ---- Routed 256E MoE Stage 1 + Stage 2 (QTIP L=16 HYB-2048 TC OR Native NVFP4 TC; Symmetric TP=1 & TP=2!) ----
            p_end(sp_out->moe_route_ms);
            p_start();
            const int max_e = is_dec ? std::min(256, (eff_ecap > 0 && M >= 2) ? eff_ecap : (M * 8)) : (eff_ecap > 0 ? eff_ecap : 256);
            const dim3 g1_moe(max_e, d.moe_n_blks);
            const dim3 g2_moe(max_e, 16);
            static int env_qtip_mt = -1;
            if (env_qtip_mt < 0) {
                const char* ev = getenv("Q4_QTIP_MT");
                env_qtip_mt = (ev && atoi(ev) > 0) ? atoi(ev) : 0;
            }
            // Engine V5.3: Q4_QTIP_MT env override (default 32 -> 4 CTAs/SM) + V5.8.7 PF64 Flattened 4-Warp N-Split Prefill!
            static const int s_qtip_pf_split = []() { const char* e = getenv("Q4_QTIP_PF_SPLIT"); return e ? std::max(1, std::min(64, atoi(e))) : 1; }();
            static const int s_pf64_moe      = []() { const char* e = getenv("Q4_PF64_MOE"); return e ? atoi(e) : 1; }();
            static const int s_pf128_moe     = []() { const char* e = getenv("Q4_PF128_MOE"); return e ? atoi(e) : 0; }();
            const int large_mt = (env_qtip_mt > 0) ? env_qtip_mt : 32;
            const int batch_def_mt = (batch_B > 1 && M <= 384) ? 16 : 32;
            const int qtip_mt_s1 = is_dec ? ((M <= 8) ? 8 : ((M <= 16) ? 16 : ((M <= 24) ? 24 : large_mt))) : (env_qtip_mt > 0 ? env_qtip_mt : batch_def_mt);
            const int qtip_mt_s2 = is_dec ? ((M <= 8) ? 8 : ((M <= 16) ? 16 : ((M <= 24) ? 24 : large_mt))) : (env_qtip_mt > 0 ? env_qtip_mt : batch_def_mt);
            const int qtip_pf_z  = (!is_dec && batch_B <= 1 && M >= 256) ? ((M >= 1024) ? s_qtip_pf_split : std::max(1, s_qtip_pf_split / 2)) : 1;
            const bool use_pf128 = (s_pf128_moe > 0 && s_pf64_moe > 0 && !is_dec && batch_B <= 1 && M >= 512);
            const bool use_pf64  = (!use_pf128 && s_pf64_moe > 0 && !is_dec && batch_B <= 1 && M >= 512 && ly.use_w13_qtip && ly.use_w2_qtip);
            const int n_pf64_slots  = (M * Q4Plan::TOP_K) / 64 + 256;
            const int n_pf128_slots = (M * Q4Plan::TOP_K) / 128 + 256;
            const int n_pf256_slots = (M * Q4Plan::TOP_K) / 256 + 256;
            const bool moe_inter_bf16 = (!is_dec && use_had64_s1 && use_had64_s2);
            bool s1_wrote_amax = false;

            const bool is_h_outer_s = (moe_front_protect > 0)
                ? (layer < moe_front_protect || layer == Q4Plan::NUM_LAYERS - 1)
                : ((moe_hero_outer > 0) && (layer < moe_hero_outer || layer >= Q4Plan::NUM_LAYERS - moe_hero_outer));
            const int req_hero_k_s = (moe_prof == 3 && moe_sam_hero_mipmap >= 0) ? moe_sam_hero_mipmap : moe_hero_mipmap;
            const bool has_tail_qtip_s = (ly.use_tail_w13_qtip || ly.use_tail_w2_qtip);
            const bool has_tail_any_s = (has_tail_qtip_s || ly.use_moe_2bit);
            const bool use_sam_tail_qtip_step = (is_dec && moe_sam_tail_qtip && moe_prof == 3 && has_tail_qtip_s);
            const bool use_hero_mip = (is_dec && !is_h_outer_s && req_hero_k_s > 0 && ly.use_w13_qtip && ly.use_w2_qtip && has_tail_any_s && !((moe_sam_2bit || moe_sam_tail_qtip) && moe_prof == 3));
            // V5 Safety Guard: --moe-2bit NEVER accidentally overrides MIP-0 QTIP unless --moe-sam-2bit on SAM steps!
            const bool use_2bit_step = !use_hero_mip && !use_sam_tail_qtip_step && ly.use_moe_2bit && (!ly.use_w13_qtip || (is_dec && moe_sam_2bit && moe_prof == 3));
            static const int s_async_sh_qtip = []() { const char* e = getenv("Q4_ASYNC_SH_QTIP"); return e ? atoi(e) : 1; }();
            const bool can_fast_sh_qtip = (is_dec && M <= 32 && sh_use_q13 && sh_use_q2 && !use_sh_fp8_fast);
            const bool do_async_moe = (!async_qtip_sh_full && !async_fp8_shared && !async_fp8_s1_tp2) && ((moe_async || s_async_sh_qtip) && is_dec && !sp_out && (use_hero_mip || can_fast_sh_qtip));
            // router_zeroed_amax is set strictly by the exact router branch taken above!
            if (do_async_moe) {
                ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                if (!use_hero_mip && can_fast_sh_qtip) {
                    launch_shared_qtip_fast_s1_tc(ly, M, aux_stream);
                    async_sh_s1_done = true;
                }
            }
            if (use_hero_mip) {
                // ALDRISE Bindless Compact Anisotropic Per-Expert Mipmapping ("Nanite for MoE"):
                //   Compacted Hero list (Top-H per token) -> MIP-0 (QTIP 3.11b/3.53b), ZERO early-exit CTAs!
                //   Compacted Tail list (#H+1..8)         -> Multi-Copy Viterbi Tail QTIP (MIP-1 2.66b or MIP-2 2.01b) OR 2.0b scalar!
                const int max_he = std::min(max_e, M * req_hero_k_s);
                if (ly.use_tail_w13_qtip) {
                    launch_moe_qtip_s1_tc(ly, dim3(d.moe_n_blks, max_he), qtip_mt_s1, router_zeroed_amax ? moe_inter_amax : nullptr, false, nullptr,
                                          moe_hero_exps, moe_hero_offs, moe_hero_num, false, stream);
                    launch_moe_qtip_s1_tc(ly, dim3(d.moe_n_blks, max_e),  qtip_mt_s1, router_zeroed_amax ? moe_inter_amax : nullptr, false, nullptr,
                                          moe_tail_exps, moe_tail_offs, moe_tail_num, true, do_async_moe ? aux_stream : stream);
                } else if (ly.use_moe_2bit) {
                    launch_moe_qtip_s1_tc(ly, dim3(d.moe_n_blks, max_he), qtip_mt_s1, router_zeroed_amax ? moe_inter_amax : nullptr, false, nullptr,
                                          moe_hero_exps, moe_hero_offs, moe_hero_num, false, stream);
                    launch_moe_2bit_s1_tc(ly, dim3(d.moe_n_blks, max_e),  qtip_mt_s1, router_zeroed_amax ? moe_inter_amax : nullptr, false, nullptr,
                                          moe_tail_exps, moe_tail_offs, moe_tail_num, do_async_moe ? aux_stream : nullptr);
                } else {
                    launch_moe_qtip_s1_tc(ly, dim3(d.moe_n_blks, max_e), qtip_mt_s1, router_zeroed_amax ? moe_inter_amax : nullptr, false, nullptr,
                                          nullptr, nullptr, nullptr, false, stream);
                }
                s1_wrote_amax = router_zeroed_amax;
            } else if (use_sam_tail_qtip_step && ly.use_tail_w13_qtip) {
                launch_moe_qtip_s1_tc(ly, dim3(d.moe_n_blks, max_e), qtip_mt_s1, router_zeroed_amax ? moe_inter_amax : nullptr, false, nullptr,
                                      nullptr, nullptr, nullptr, true, stream);
                s1_wrote_amax = router_zeroed_amax;
            } else if (use_2bit_step) {
                launch_moe_2bit_s1_tc(ly, dim3(d.moe_n_blks, max_e), qtip_mt_s1, router_zeroed_amax ? moe_inter_amax : nullptr, moe_inter_bf16);
                s1_wrote_amax = router_zeroed_amax;
            } else if (use_disagg_mxf4_pf) {
                static const int s_mxf4_persist = []() { const char* e = getenv("Q4_MXF4_PERSIST"); return e ? atoi(e) : 0; }();
                static const int s_mxf4_pf_tile = []() { const char* e = getenv("Q4_MXF4_PF_TILE"); return e ? atoi(e) : 128; }();
                static const int s_async_pf_sh  = []() { const char* e = getenv("Q4_ASYNC_PF_SH");  return e ? atoi(e) : 0; }();
                const bool do_async_pf_sh = (s_async_pf_sh > 0 && !sp_out);
                if (do_async_pf_sh) {
                    ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                    ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                    lt.run(ly.sh_w13_fp8, x_fp8, sh_gu_bf16, M, 2 * d.shared_inter, 2048, ly.sh_w13_fp8_s, aux_stream);
                    q4_shared_bf16_swiglu_to_fp8_k<<<(M * d.shared_inter + 255) / 256, 256, 0, aux_stream>>>(sh_gu_bf16, sh_act_fp8, M, d.shared_inter);
                    lt.run(ly.sh_w2_fp8, sh_act_fp8, sh_down_bf16, M, 2048, d.shared_inter, ly.sh_w2_fp8_s, aux_stream);
                    q4_shared_bf16_scale_only_k<<<M, 256, 0, aux_stream>>>(sh_down_bf16, sh_gate_sig, y_buf, M);
                }
                q4_quant_bf16_to_mxf4_k<<<M, 256, 0, stream>>>(x_buf, x_mxf4_q, x_mxf4_s, x_mxf4_sc, M);
                set_l2_persist_window(x_mxf4_q, std::min<size_t>(16ull * 1024 * 1024, static_cast<size_t>(M) * 1024), stream);
                if (s_mxf4_persist > 0) {
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage1_persist_mxf4_k<16><<<dim3(16, 256), 128, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    } else {
                        moe_nvfp4_stage1_persist_mxf4_k<32><<<dim3(32, 256), 128, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    }
                } else if (s_mxf4_pf_tile >= 256) {
                    moe_build_pf_tiles_k<256><<<1, 256, 0, stream>>>(
                        moe_num_active, moe_active_exps, moe_exp_counts, d_moe_pf_tiles, n_pf256_slots);
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage1_pf256_mxf4_k<16><<<dim3(8, n_pf256_slots), 256, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    } else {
                        moe_nvfp4_stage1_pf256_mxf4_k<32><<<dim3(16, n_pf256_slots), 256, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    }
                } else if (s_mxf4_pf_tile <= 64) {
                    moe_build_pf_tiles_k<64><<<1, 256, 0, stream>>>(
                        moe_num_active, moe_active_exps, moe_exp_counts, d_moe_pf_tiles, n_pf64_slots);
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage1_pf64_8n_mxf4_k<16><<<dim3(2, n_pf64_slots), 256, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    } else {
                        moe_nvfp4_stage1_pf64_8n_mxf4_k<32><<<dim3(4, n_pf64_slots), 256, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    }
                } else {
                    moe_build_pf_tiles_k<128><<<1, 256, 0, stream>>>(
                        moe_num_active, moe_active_exps, moe_exp_counts, d_moe_pf_tiles, n_pf128_slots);
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage1_pf128_mxf4_k<16><<<dim3(n_pf128_slots, 4), 256, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    } else {
                        moe_nvfp4_stage1_pf128_mxf4_k<32><<<dim3(n_pf128_slots, 8), 256, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    }
                }
                set_l2_persist_window(nullptr, 0, stream);
            } else if (ly.use_w13_qtip) {
                static const int s_fuse_moe_had64 = []() { const char* e = getenv("Q4_FUSE_MOE_HAD64"); return e ? atoi(e) : 1; }();
                if (use_pf128 && ly.use_w2_qtip) {
                    moe_build_pf_tiles_k<128><<<1, 256, 0, stream>>>(
                        moe_num_active, moe_active_exps, moe_exp_counts, d_moe_pf_tiles, n_pf128_slots);
                    launch_moe_qtip_s1_pf128_tc(ly, n_pf128_slots, moe_inter_bf16, (s_fuse_moe_had64 > 0) ? moe_inter_had_h2 : nullptr);
                } else if (use_pf64) {
                    moe_build_pf_tiles_k<64><<<1, 256, 0, stream>>>(
                        moe_num_active, moe_active_exps, moe_exp_counts, d_moe_pf_tiles, n_pf64_slots);
                    set_l2_persist_window(x_had_h2, static_cast<size_t>(M) * 2048, stream);
                    launch_moe_qtip_s1_pf64_tc(ly, n_pf64_slots, moe_inter_bf16, (s_fuse_moe_had64 > 0) ? moe_inter_had_h2 : nullptr);
                    set_l2_persist_window(nullptr, 0, stream);
                } else {
                    launch_moe_qtip_s1_tc(ly, dim3(d.moe_n_blks, max_e, qtip_pf_z), qtip_mt_s1, router_zeroed_amax ? moe_inter_amax : nullptr, moe_inter_bf16);
                    s1_wrote_amax = router_zeroed_amax;
                }
            } else if (M >= 2 && M <= 24) {
                if (M <= 8) {
                    const int mpdl = eng_pdl_enabled() ? 1 : 0;
                    eng_launch_pdl(g1_moe, 128, 0, stream, moe_nvfp4_stage1_tc_k<1, false>,
                        x_h2, x_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                        moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, mpdl, moe_inter_amax);
                } else if (M <= 16) {
                    moe_nvfp4_stage1_tc_k<2><<<g1_moe, 128, 0, stream>>>(
                        x_h2, x_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                        moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, 0, moe_inter_amax);
                } else {
                    moe_nvfp4_stage1_tc_k<3><<<g1_moe, 128, 0, stream>>>(
                        x_h2, x_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                        moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, 0, moe_inter_amax);
                }
                s1_wrote_amax = true;
            } else if (M > 24) {
                static const int s_mxf4_moe = []() { const char* e = getenv("Q4_MXF4_MOE"); return e ? atoi(e) : 1; }();
                if (s_mxf4_moe && M >= 128 && !ly.use_w2_qtip) {
                    q4_quant_bf16_to_mxf4_k<<<M, 256, 0, stream>>>(x_buf, x_mxf4_q, x_mxf4_s, x_mxf4_sc, M);
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage1_mxf4_k<4, 16><<<g1_moe, 128, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    } else {
                        moe_nvfp4_stage1_mxf4_k<4, 32><<<g1_moe, 128, 0, stream>>>(
                            x_mxf4_q, x_mxf4_s, x_mxf4_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_inter_mxf4_q, moe_inter_mxf4_s, d.moe_n_blks);
                    }
                } else {
                    moe_nvfp4_stage1_tc_k<3, true><<<g1_moe, 128, 0, stream>>>(
                        x_h2, x_sc, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                        moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                        moe_inter, d.moe_inter, d.moe_n_blks, 0, nullptr);
                }
            } else {
                moe_nvfp4_stage1_fused_swiglu_k<<<g1_moe, 128, 0, stream>>>(
                    x_buf, ly.moe_w13_q, ly.moe_w13_s, ly.moe_w13_ws2,
                    moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                    moe_inter, d.moe_inter, d.moe_n_blks, 0);
            }

            p_end(sp_out->moe_s1_ms);
            p_start();
            if (use_hero_mip) {
                const int max_he = std::min(max_e, M * req_hero_k_s);
                if (ly.use_tail_w2_qtip) {
                    launch_moe_qtip_s2_tc(ly, dim3(16, max_he), qtip_mt_s2, s1_wrote_amax ? moe_inter_amax : nullptr, nullptr, nullptr,
                                          moe_hero_exps, moe_hero_offs, moe_hero_num, false, stream);
                    launch_moe_qtip_s2_tc(ly, dim3(16, max_e),  qtip_mt_s2, s1_wrote_amax ? moe_inter_amax : nullptr, nullptr, nullptr,
                                          moe_tail_exps, moe_tail_offs, moe_tail_num, true, do_async_moe ? aux_stream : stream);
                } else if (ly.use_tail_w13_qtip) {
                    // Asymmetric Mipmap: W13 is Anisotropic Hero/Tail, W2 stays 100% MIP-0 (3.53b) in ONE fused launch!
                    launch_moe_qtip_s2_tc(ly, dim3(16, max_e), qtip_mt_s2, s1_wrote_amax ? moe_inter_amax : nullptr, nullptr, nullptr,
                                          nullptr, nullptr, nullptr, false, stream);
                } else {
                    launch_moe_qtip_s2_tc(ly, dim3(16, max_he), qtip_mt_s2, s1_wrote_amax ? moe_inter_amax : nullptr, nullptr, nullptr,
                                          moe_hero_exps, moe_hero_offs, moe_hero_num, false, stream);
                    launch_moe_2bit_s2_tc(ly, dim3(16, max_e),  qtip_mt_s2, s1_wrote_amax ? moe_inter_amax : nullptr, nullptr, nullptr,
                                          moe_tail_exps, moe_tail_offs, moe_tail_num, do_async_moe ? aux_stream : nullptr);
                }
            } else if (use_sam_tail_qtip_step && ly.use_tail_w2_qtip) {
                launch_moe_qtip_s2_tc(ly, dim3(16, max_e), qtip_mt_s2, s1_wrote_amax ? moe_inter_amax : nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr, true, stream);
            } else if (use_2bit_step) {
                if (!is_dec) {
                    if (moe_inter_bf16) {
                        q4_moe_inter_had64_prerot_bf16_k<<<std::min(4096, M * Q4Plan::TOP_K), 256, 0, stream>>>(
                            reinterpret_cast<const __nv_bfloat16*>(moe_inter), moe_inter_had_h2, moe_inter_amax, M * Q4Plan::TOP_K, d.moe_inter);
                    } else {
                        q4_moe_inter_had64_prerot_k<<<M * Q4Plan::TOP_K, 256, 0, stream>>>(
                            moe_inter, moe_inter_had_h2, moe_inter_amax, M * Q4Plan::TOP_K, d.moe_inter);
                    }
                    launch_moe_2bit_s2_tc(ly, dim3(16, max_e), qtip_mt_s2, moe_inter_amax, moe_inter_had_h2);
                } else {
                    launch_moe_2bit_s2_tc(ly, dim3(16, max_e), qtip_mt_s2, s1_wrote_amax ? moe_inter_amax : nullptr);
                }
            } else if (use_disagg_mxf4_pf) {
                static const int s_mxf4_persist_s2 = []() { const char* e = getenv("Q4_MXF4_PERSIST"); return e ? atoi(e) : 0; }();
                static const int s_mxf4_pf_tile_s2 = []() { const char* e = getenv("Q4_MXF4_PF_TILE"); return e ? atoi(e) : 128; }();
                static const int s_async_pf_sh_s2  = []() { const char* e = getenv("Q4_ASYNC_PF_SH");  return e ? atoi(e) : 0; }();
                const bool do_async_pf_sh_s2 = (s_async_pf_sh_s2 > 0 && !sp_out);
                if (do_async_pf_sh_s2) {
                    ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                    ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
                    set_l2_persist_window(y_buf, std::min<size_t>(16ull * 1024 * 1024, static_cast<size_t>(M) * 4096), stream);
                } else {
                    lt.run(ly.sh_w13_fp8, x_fp8, sh_gu_bf16, M, 2 * d.shared_inter, 2048, ly.sh_w13_fp8_s, stream);
                    if ((d.shared_inter & 7) == 0) {
                        const int n_vec8 = M * (d.shared_inter >> 3);
                        q4_shared_bf16_swiglu_to_fp8_vec8_k<<<(n_vec8 + 255) / 256, 256, 0, stream>>>(sh_gu_bf16, sh_act_fp8, M, d.shared_inter);
                    } else {
                        q4_shared_bf16_swiglu_to_fp8_k<<<(M * d.shared_inter + 255) / 256, 256, 0, stream>>>(sh_gu_bf16, sh_act_fp8, M, d.shared_inter);
                    }
                    lt.run(ly.sh_w2_fp8, sh_act_fp8, sh_down_bf16, M, 2048, d.shared_inter, ly.sh_w2_fp8_s, stream);
                    set_l2_persist_window(y_buf, std::min<size_t>(16ull * 1024 * 1024, static_cast<size_t>(M) * 4096), stream);
                    q4_shared_bf16_scale_only_k<<<M, 256, 0, stream>>>(sh_down_bf16, sh_gate_sig, y_buf, M);
                }
                if (s_mxf4_persist_s2 > 0) {
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage2_persist_mxf4_k<16><<<dim3(16, 256), 256, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_exp_wts, y_buf);
                    } else {
                        moe_nvfp4_stage2_persist_mxf4_k<32><<<dim3(16, 256), 256, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_exp_wts, y_buf);
                    }
                } else if (s_mxf4_pf_tile_s2 >= 256) {
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage2_pf256_mxf4_k<16, true><<<dim3(32, n_pf256_slots), 256, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_exp_slots, moe_exp_wts, y_buf);
                    } else {
                        moe_nvfp4_stage2_pf256_mxf4_k<32, true><<<dim3(32, n_pf256_slots), 256, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_exp_slots, moe_exp_wts, y_buf);
                    }
                } else if (s_mxf4_pf_tile_s2 <= 64) {
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage2_pf64_8n_mxf4_k<16><<<dim3(8, n_pf64_slots), 256, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_exp_wts, y_buf);
                    } else {
                        moe_nvfp4_stage2_pf64_8n_mxf4_k<32><<<dim3(8, n_pf64_slots), 256, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_exp_wts, y_buf);
                    }
                } else {
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage2_pf128_mxf4_k<16, true><<<dim3(n_pf128_slots, 16), 256, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_exp_slots, moe_exp_wts, y_buf);
                    } else {
                        moe_nvfp4_stage2_pf128_mxf4_k<32, true><<<dim3(n_pf128_slots, 16), 256, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            d_moe_pf_tiles, moe_active_exps, moe_active_offs, moe_exp_counts, moe_exp_toks,
                            moe_exp_slots, moe_exp_wts, y_buf);
                    }
                }
                set_l2_persist_window(nullptr, 0, stream);
                pf_atomic_done = true;
            } else if (ly.use_w2_qtip) {
                if (!is_dec) {
                    static const int s_fuse_moe_had64_s2 = []() { const char* e = getenv("Q4_FUSE_MOE_HAD64"); return e ? atoi(e) : 1; }();
                    const bool pf128_fused_had64 = (s_fuse_moe_had64_s2 > 0 && use_pf128 && ly.use_w13_qtip);
                    const bool pf64_fused_had64  = (s_fuse_moe_had64_s2 > 0 && use_pf64);
                    if (!pf128_fused_had64 && !pf64_fused_had64) {
                        if (moe_inter_bf16) {
                            eng_launch_pdl(dim3(std::min(4096, M * Q4Plan::TOP_K)), 256, 0, stream, q4_moe_inter_had64_prerot_bf16_k,
                                reinterpret_cast<const __nv_bfloat16*>(moe_inter), moe_inter_had_h2, moe_inter_amax, M * Q4Plan::TOP_K, d.moe_inter);
                        } else {
                            q4_moe_inter_had64_prerot_k<<<M * Q4Plan::TOP_K, 256, 0, stream>>>(
                                moe_inter, moe_inter_had_h2, moe_inter_amax, M * Q4Plan::TOP_K, d.moe_inter);
                        }
                    }
                    if (use_pf128 && ly.use_w13_qtip) {
                        if (use_sh_fp8_fast) {
                            lt.run(ly.sh_w13_fp8, x_fp8, sh_gu_bf16, M, 2 * d.shared_inter, 2048, ly.sh_w13_fp8_s, stream);
                            q4_shared_bf16_swiglu_to_fp8_k<<<(M * d.shared_inter + 255) / 256, 256, 0, stream>>>(sh_gu_bf16, sh_act_fp8, M, d.shared_inter);
                            lt.run(ly.sh_w2_fp8, sh_act_fp8, sh_down_bf16, M, 2048, d.shared_inter, ly.sh_w2_fp8_s, stream);
                            q4_shared_bf16_scale_only_k<<<M, 256, 0, stream>>>(sh_down_bf16, sh_gate_sig, y_buf, M);
                            launch_moe_qtip_s2_pf128_tc(ly, n_pf128_slots, true, pf128_fused_had64);
                            pf_atomic_done = true;
                        } else {
                            launch_moe_qtip_s2_pf128_tc(ly, n_pf128_slots, false, pf128_fused_had64);
                        }
                    } else if (use_pf64) {
                        if (use_sh_fp8_fast) {
                            lt.run(ly.sh_w13_fp8, x_fp8, sh_gu_bf16, M, 2 * d.shared_inter, 2048, ly.sh_w13_fp8_s, stream);
                            q4_shared_bf16_swiglu_to_fp8_k<<<(M * d.shared_inter + 255) / 256, 256, 0, stream>>>(sh_gu_bf16, sh_act_fp8, M, d.shared_inter);
                            lt.run(ly.sh_w2_fp8, sh_act_fp8, sh_down_bf16, M, 2048, d.shared_inter, ly.sh_w2_fp8_s, stream);
                            set_l2_persist_window(y_buf, static_cast<size_t>(M) * 4096, stream);
                            q4_shared_bf16_scale_only_k<<<M, 256, 0, stream>>>(sh_down_bf16, sh_gate_sig, y_buf, M);
                            launch_moe_qtip_s2_pf64_tc(ly, n_pf64_slots, true, pf64_fused_had64);
                            set_l2_persist_window(nullptr, 0, stream);
                            pf_atomic_done = true;
                        } else {
                            launch_moe_qtip_s2_pf64_tc(ly, n_pf64_slots, false, pf64_fused_had64);
                        }
                    } else {
                        launch_moe_qtip_s2_tc(ly, dim3(16, max_e, qtip_pf_z), qtip_mt_s2, moe_inter_amax, moe_inter_had_h2);
                    }
                } else {
                    launch_moe_qtip_s2_tc(ly, dim3(16, max_e), qtip_mt_s2, s1_wrote_amax ? moe_inter_amax : nullptr);
                }
            } else if (M >= 2 && M <= 24) {
                auto disp_s2_tc = [&](auto nb_tag) {
                    constexpr int NB = decltype(nb_tag)::value;
                    if (M <= 8) {
                        const int mpdl = eng_pdl_enabled() ? 1 : 0;
                        eng_launch_pdl(g2_moe, 128, 0, stream, moe_nvfp4_stage2_tc_u4_k<NB, 1, false>,
                            moe_inter, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, mpdl, s1_wrote_amax ? moe_inter_amax : nullptr);
                    } else if (M <= 16) {
                        moe_nvfp4_stage2_tc_u4_k<NB, 2><<<g2_moe, 128, 0, stream>>>(
                            moe_inter, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0, s1_wrote_amax ? moe_inter_amax : nullptr);
                    } else {
                        moe_nvfp4_stage2_tc_u4_k<NB, 3><<<g2_moe, 128, 0, stream>>>(
                            moe_inter, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0, s1_wrote_amax ? moe_inter_amax : nullptr);
                    }
                };
                if (d.moe_n_blks == 16) disp_s2_tc(EngIntTag<16>{});
                else                    disp_s2_tc(EngIntTag<32>{});
            } else if (M > 24) {
                static const int s_mxf4_moe = []() { const char* e = getenv("Q4_MXF4_MOE"); return e ? atoi(e) : 1; }();
                if (s_mxf4_moe && M >= 128 && !ly.use_w13_qtip) {
                    if (d.moe_n_blks == 16) {
                        moe_nvfp4_stage2_mxf4_k<4, 16><<<g2_moe, 128, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_exp_slots, moe_exp_wts, moe_slot_out);
                    } else {
                        moe_nvfp4_stage2_mxf4_k<4, 32><<<g2_moe, 128, 0, stream>>>(
                            moe_inter_mxf4_q, moe_inter_mxf4_s, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                            moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                            moe_exp_slots, moe_exp_wts, moe_slot_out);
                    }
                } else if (d.moe_n_blks == 16) {
                    moe_nvfp4_stage2_tc_u4_k<16, 3, true><<<g2_moe, 128, 0, stream>>>(
                        moe_inter, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                        moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                        moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0, nullptr);
                } else {
                    moe_nvfp4_stage2_tc_u4_k<32, 3, true><<<g2_moe, 128, 0, stream>>>(
                        moe_inter, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                        moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                        moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0, nullptr);
                }
            } else {
                if (d.moe_n_blks == 16) {
                    moe_nvfp4_stage2_det_u4_k<16><<<g2_moe, 128, 0, stream>>>(
                        moe_inter, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                        moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                        moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0);
                } else {
                    moe_nvfp4_stage2_det_u4_k<32><<<g2_moe, 128, 0, stream>>>(
                        moe_inter, ly.moe_w2_q4, ly.moe_w2_s4, ly.moe_w2_ws2,
                        moe_active_exps, moe_active_offs, moe_num_active, moe_exp_counts, moe_exp_toks,
                        moe_exp_slots, moe_exp_wts, moe_slot_out, d.moe_inter, 0);
                }
            }
            if (do_async_moe) {
                if (can_fast_sh_qtip && !async_sh_s1_done) {
                    launch_shared_qtip_fast_s1_tc(ly, M, aux_stream);
                    async_sh_s1_done = true;
                }
                ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
            }
            } // end !ly.skip_routed_moe

            // ---- Shared Expert + Slot Combine -> y_buf [M, 2048] (Symmetric TP=1 & TP=2!) ----
            p_end(sp_out->moe_s2_ms);
            p_start();
            if (async_nvfp4_shared || async_qtip_sh_full || async_fp8_shared) {
                ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
            } else if (use_sh_fp8_dec) {
                if (async_fp8_s1_tp2) {
                    ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                    ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));
                } else {
                    launch_shared_fp8_s1_tc(
                        x_fp8, ly.sh_w13_fp8, ly.sh_w13_fp8_s,
                        sh_s1_part, sh_act_fp8, sh_act_sc, M, stream, d.shared_inter);
                }
                launch_shared_fp8_s2_tc(
                    sh_act_fp8, sh_act_sc, ly.sh_w2_fp8, ly.sh_w2_fp8_s,
                    M, stream, nullptr,
                    sh_gate_sig, topk_ids, moe_slot_out, y_buf, d.shared_inter);
            } else if (use_sh_fp8_fast) {
                if (!pf_atomic_done) {
                    lt.run(ly.sh_w13_fp8, x_fp8, sh_gu_bf16, M, 2 * d.shared_inter, 2048, ly.sh_w13_fp8_s, stream);
                    q4_shared_bf16_swiglu_to_fp8_k<<<(M * d.shared_inter + 255) / 256, 256, 0, stream>>>(sh_gu_bf16, sh_act_fp8, M, d.shared_inter);
                    lt.run(ly.sh_w2_fp8, sh_act_fp8, sh_down_bf16, M, 2048, d.shared_inter, ly.sh_w2_fp8_s, stream);
                    q4_shared_bf16_combine_k<<<M, 256, 0, stream>>>(sh_down_bf16, sh_gate_sig, topk_ids, moe_slot_out, y_buf, M);
                }
            } else if (is_dec && M <= 32 && sh_use_q13 && sh_use_q2) {
                if (!async_sh_s1_done) launch_shared_qtip_fast_s1_tc(ly, M, stream);
                launch_shared_qtip_fast_s2_tc(ly, M);
            } else if (!sh_use_q13 && !sh_use_q2 && dm == DenseMode::BF16 && ly.sh_w13_bf16 != nullptr) {
                lt.run_bf16(ly.sh_w13_bf16, x_buf, sh_gu_bf16, M, 2 * d.shared_inter, 2048, stream);
                q4_shared_bf16_swiglu_k<<<(M * d.shared_inter + 255) / 256, 256, 0, stream>>>(sh_gu_bf16, sh_act_bf16, M, d.shared_inter);
                lt.run_bf16(ly.sh_w2_bf16, sh_act_bf16, sh_down_bf16, M, 2048, d.shared_inter, stream);
                q4_shared_bf16_combine_k<<<M, 256, 0, stream>>>(sh_down_bf16, sh_gate_sig, topk_ids, moe_slot_out, y_buf, M);
            } else {
                const bool use_sh_tc_inter = sh_use_q13 || sh_use_q2 || (M >= 2 && is_dec) || (dm != DenseMode::BF16);
                if (sh_use_q13) {
                    launch_shared_qtip_s1_tc(ly, M, sh_inter, is_dec ? sh_blk_amax : nullptr);
                } else {
                    launch_shared_stage1_nvfp4(
                        x_buf, ly.sh_w13_q, ly.sh_w13_s, ly.sh_w13_ws2[0], ly.sh_w13_ws2[1],
                        sh_part, M, d.shared_inter, stream,
                        use_sh_tc_inter ? x_h2 : nullptr, use_sh_tc_inter ? x_sc : nullptr,
                        use_sh_tc_inter ? sh_inter : nullptr, use_sh_tc_inter ? sh_blk_amax : nullptr);
                }
                if (sh_use_q2) {
                    launch_shared_qtip_s2_combine_tc(ly, M, sh_inter, (is_dec || !sh_use_q13) ? sh_blk_amax : nullptr);
                } else if (d.moe_n_blks == 16) {
                    launch_shared_stage2_combine_nvfp4<16>(
                        sh_part, use_sh_tc_inter ? sh_inter : nullptr, use_sh_tc_inter ? sh_blk_amax : nullptr,
                        nullptr, nullptr, ly.sh_w2_q4, ly.sh_w2_s4, ly.sh_w2_ws2,
                        sh_gate_sig, topk_ids, moe_slot_out, y_buf, M, d.shared_inter, stream);
                } else {
                    launch_shared_stage2_combine_nvfp4<32>(
                        sh_part, use_sh_tc_inter ? sh_inter : nullptr, use_sh_tc_inter ? sh_blk_amax : nullptr,
                        nullptr, nullptr, ly.sh_w2_q4, ly.sh_w2_s4, ly.sh_w2_ws2,
                        sh_gate_sig, topk_ids, moe_slot_out, y_buf, M, d.shared_inter, stream);
                }
            }
            p_end(sp_out->shared_ms);

            // ---- TP=2 Dual-Rail 200G ConnectX-7 RoCE v2 AllReduce #2 (Routed MoE + Shared Expert y_buf [M, 2048] BF16!) ----
            if (tp_size == 2) {
                p_start();
                spark_rdma_tp3_allreduce_bf16_oop(y_buf, y_buf, M * Q4Plan::HIDDEN_SIZE, stream);
                p_end(sp_out->rdma_ms);
            }

            // ---- HC Combine (MoE -> h_buf) + Fused Next Norm (+ Fusion C h2!) (except before PLE / Loop WorkspaceEntry / Loop CrossPassMixer / LoopCD!) ----
            p_start();
            int next_layer = Q4Plan::NUM_LAYERS, next_pass = cur_pass;
            if (exec_step + 1 < total_exec_steps) {
                decode_exec_step(exec_step + 1, next_layer, next_pass);
            }
            const bool has_next_ple = (next_layer == Q4Plan::PLE_LAYER_IDX && next_pass == 0 && target.ple.loaded);
            const bool has_next_ws_entry = (T_loop > 1 && next_pass >= 1 && next_layer == LoopedQwen4Adapter::CORE_START && next_pass != cur_pass);
            const bool has_next_mixer = (T_loop > 1 && next_pass >= 1 && loop_adapter.has_mixer(next_layer) && next_layer < LoopedQwen4Adapter::CORE_END);
            const bool has_next_loop_cd = (T_loop > 1 && layer == LoopedQwen4Adapter::CORE_END - 1 && cur_pass == T_loop - 1 && std::fabs(loop_adapter.loop_cd_omega) > 1e-7f);
            const __nv_bfloat16* next_nw = nullptr;
            if (!has_next_ple && !has_next_ws_entry && !has_next_mixer && !has_next_loop_cd) {
                next_nw = (exec_step + 1 < total_exec_steps)
                    ? target.layers[next_layer].attn_hc.hc_norm_w
                    : target.final_hc.hc_norm_w;
            }
            const bool need_final_hn_bf16 = capture_taps && (exec_step + 1 == total_exec_steps) &&
                (drafter.loaded && drafter.is_dspark16 && drafter.fc_hc4_w != nullptr);
            next_winj_done = false;
            const bool can_fuse_next_hc_ring = (fp8_only_hn_step && !need_final_hn_bf16 && !use_hc_fus_c &&
                !(async_nvfp4_shared || async_qtip_sh_full || async_fp8_shared) &&
                next_nw != nullptr && T_loop == 1 && !do_debug_dump && s_hc_l2_ring_pf > 0 && M > s_hc_ring_tile_pf);
            if (can_fuse_next_hc_ring) {
                if (exec_step + 1 < total_exec_steps) {
                    const auto& nly = target.layers[next_layer];
                    const int n_tap_idx = Q4Plan::capture_tap_idx_for_layer(next_layer);
                    const bool n_sam_fp8 = (!commit_direct && M > 48);
                    const bool n_fp8_in  = n_sam_fp8 && (nly.is_full_attn ? (nly.attn_w_qkv_fp8 != nullptr) : (nly.gdn_w_qkvz_fp8 != nullptr));
                    const bool n_qtip_in = (!n_fp8_in) && (M <= ENG_MAX_SPEC_M) && (nly.is_full_attn ? nly.has_attn_qkv_qtip() : nly.has_gdn_qkvz_qtip());
                    const bool n_need_h2 = use_nvfp4 && !n_qtip_in && !n_fp8_in;
                    if (!n_need_h2 && nly.attn_hc.w_down_fp8 != nullptr && nly.attn_hc.w_up_fp8 != nullptr) {
                        enqueue_combine_and_hc_l2_pf(
                            nly.attn_hc, M, n_tap_idx, capture_taps,
                            (use_fp8 || n_fp8_in) && !n_qtip_in, n_qtip_in);
                        next_hc_mixed = true;
                    }
                } else if (target.final_hc.w_down_fp8 != nullptr && target.final_hc.w_up_fp8 != nullptr) {
                    enqueue_combine_and_hc_l2_pf(target.final_hc, M, -1, false, false, false);
                    next_hc_mixed = true;
                }
            }
            if (!next_hc_mixed) {
                if (fp8_only_hn_step && !need_final_hn_bf16 && !use_hc_fus_c &&
                    !(async_nvfp4_shared || async_qtip_sh_full || async_fp8_shared)) {
                    const __nv_bfloat16* next_winj = (next_nw != nullptr && exec_step + 1 < total_exec_steps && target.layers[next_layer].attn_hc.has_combine)
                        ? target.layers[next_layer].attn_hc.w_inj : nullptr;
                    q4_hc_combine_norm_winj_pf_k<<<M, 256, 0, stream>>>(
                        h_buf, y_buf, hc_inj, next_nw, (next_nw != nullptr) ? hn_fp8 : nullptr, next_winj, M, Q4Plan::RMS_NORM_EPS);
                    next_winj_done = (next_winj != nullptr);
                } else {
                    eng_launch_pdl(dim3(4, M), 256, 0, stream, q4_hc_combine_norm_k,
                        h_buf, y_buf, hc_inj, next_nw,
                        (next_nw && (!fp8_only_hn_step || need_final_hn_bf16)) ? hn_buf : nullptr,
                        (next_nw && use_fp8) ? hn_fp8 : nullptr, M, Q4Plan::RMS_NORM_EPS, 1.0f,
                        (next_nw && use_hc_fus_c) ? hn_h2 : nullptr, (next_nw && use_hc_fus_c) ? hn_sc4 : nullptr,
                        use_hc_qtip_step, static_cast<const float*>(nullptr),
                        (async_nvfp4_shared || async_qtip_sh_full || async_fp8_shared) ? moe_slot_out : nullptr,
                        (async_nvfp4_shared || async_qtip_sh_full || async_fp8_shared) ? topk_ids : nullptr,
                        (async_nvfp4_shared || async_qtip_sh_full || async_fp8_shared) ? sh_down_f32 : nullptr,
                        (async_nvfp4_shared || async_qtip_sh_full || async_fp8_shared) ? sh_gate_sig : nullptr,
                        static_cast<const __half*>(nullptr), 0);
                }
            }
            next_already_normed = (next_nw != nullptr);
            if (T_loop > 1) {
                if (layer == LoopedQwen4Adapter::CORE_START - 1 && cur_pass == 0) {
                    LoopedQwen4Adapter::copy_h_bf16(h_buf, loop_adapter.d_anchor, M, stream);
                } else if (layer == LoopedQwen4Adapter::CORE_END - 1 && cur_pass == 0 &&
                           loop_adapter.loop_cd_ref_first && std::fabs(loop_adapter.loop_cd_omega) > 1e-7f) {
                    LoopedQwen4Adapter::copy_h_bf16(h_buf, loop_adapter.d_m_ref, M, stream);
                } else if (has_next_loop_cd) {
                    loop_adapter.run_loop_cd_hidden(h_buf, M, stream);
                    next_already_normed = false;
                    next_winj_done = false;
                }
            }
            p_end(sp_out->hc_ms);

            if (do_debug_dump && !debug_dump_dir.empty()) {
                dump_bf16_last_row(debug_dump_dir + "/layer" + std::to_string(layer) + "_h.bin", h_buf, M - 1, 8192);
            }
        }

        // ---- Final Hyper-Connection Mixer (use_combine=False) -> x_buf [M, 2048] ----
        p_start();
        if (!next_hc_mixed) {
            enqueue_hc_mix(target.final_hc, M, next_already_normed, -1, false, false, false);
        }
        next_hc_mixed = false;
        p_end(sp_out->hc_ms);

        if (do_debug_dump && !debug_dump_dir.empty()) {
            dump_bf16_last_row(debug_dump_dir + "/final_x.bin", x_buf, M - 1, 2048);
        }

        // ---- lm_head ----
        if (run_lm_head) {
            p_start();
            // V5.4.4 Fix: Prefill (commit_direct) ALWAYS computes lm_head ONLY for the final token (M - 1),
            // even when M <= ENG_MAX_SPEC_M (192)! Previously M <= 192 wrote token-0 logits (':') into d_top1_packed[0]
            // on batched slots 1..N (and short prompts P <= 32 at C=1)!
            const bool single_last_lm = (!bmeta_dev && (commit_direct || M > ENG_MAX_SPEC_M));
            const __nv_bfloat16* lm_in = single_last_lm ? (x_buf + static_cast<size_t>(M - 1) * 2048) : x_buf;
            const int lm_M = single_last_lm ? 1 : M;
            enqueue_lm_head(lm_in, lm_M, lm_mode, need_top32, do_debug_dump);
            p_end(sp_out->lm_ms);
            if (do_debug_dump && !debug_dump_dir.empty()) {
                dump_f32_row(debug_dump_dir + "/final_logits.bin", d_lm_full_logits, lm_M - 1, d.vocab_local);
            }
        }
        if (sp_out) { cudaEventDestroy(pe0); cudaEventDestroy(pe1); }
    }

    // ---- Commit ALL 4 Stateful Subsystems after Speculative Verify (Per-Slot + Optional Lazy GDN + Graph-Safe!) ----
    void enqueue_commit_spec(
        int pos_base, int L_commit, bool is_tree,
        int slot_id = 0, bool commit_gdn = true, int gdn_buf_parity = 0,
        bool do_compact = true, const int32_t* dev_pos_ptr = nullptr
    ) {
        const Q4RankDims d = dims();
        const int32_t* cpath = is_tree ? d_commit_path : nullptr;
        // 1. 30L GDN Conv1D + SSM (skipped when caller uses lazy next-step commit!)
        if (commit_gdn) {
            const size_t csh_half = slot_gdn_cstash_elems() / 2;
            const size_t k_half   = slot_gdn_k_elems() / 2;
            const size_t vt_half  = slot_gdn_vt_elems() / 2;
            const size_t dec_half = slot_gdn_dec_elems() / 2;

            __nv_bfloat16* c_st = gdn_conv_state + static_cast<size_t>(slot_id) * slot_gdn_conv_elems();
            const __nv_bfloat16* c_sh = gdn_conv_stash + static_cast<size_t>(slot_id) * slot_gdn_cstash_elems()
                                      + static_cast<size_t>(gdn_buf_parity) * csh_half;
            gdn_conv1d_commit_all30_k<<<dim3(d.gdn_qkv_dim / 256, num_gdn_slots()), 256, 0, stream>>>(
                c_st, c_sh, cpath, d.gdn_qkv_dim, L_commit);

            const float* sdec = gdn_stash_dec + static_cast<size_t>(slot_id) * slot_gdn_dec_elems()
                              + static_cast<size_t>(gdn_buf_parity) * dec_half;
            if (gdn_state_int8 || gdn_state_fp16) {
                __half* s_st16 = gdn_state_fp16 ? (gdn_ssm_state_f16 + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems()) : nullptr;
                int8_t* s_sti8 = gdn_state_int8 ? (gdn_ssm_state_i8  + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems()) : nullptr;
                float*  s_sc16 = gdn_ssm_scales_f16 + static_cast<size_t>(slot_id) * slot_gdn_sc_elems();
                const __nv_bfloat16* sk16  = gdn_stash_k_bf16  + static_cast<size_t>(slot_id) * slot_gdn_k_elems()  + static_cast<size_t>(gdn_buf_parity) * k_half;
                const __nv_bfloat16* svt16 = gdn_stash_vt_bf16 + static_cast<size_t>(slot_id) * slot_gdn_vt_elems() + static_cast<size_t>(gdn_buf_parity) * vt_half;
                gdn_ssm_commit_all30_k<true><<<dim3(ENG_GDN_NV, num_gdn_slots() * d.gdn_hv), 256, 0, stream>>>(
                    nullptr, nullptr, nullptr, sdec, cpath,
                    d.gdn_hk, d.gdn_hv, L_commit, s_st16, s_sc16, sk16, svt16, s_sti8);
            } else {
                float* s_st = gdn_ssm_state + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems();
                const float* sk  = gdn_stash_k  + static_cast<size_t>(slot_id) * slot_gdn_k_elems()  + static_cast<size_t>(gdn_buf_parity) * k_half;
                const float* svt = gdn_stash_vt + static_cast<size_t>(slot_id) * slot_gdn_vt_elems() + static_cast<size_t>(gdn_buf_parity) * vt_half;
                gdn_ssm_commit_all30_k<false><<<dim3(ENG_GDN_NV, num_gdn_slots() * d.gdn_hv), 256, 0, stream>>>(
                    s_st, sk, svt, sdec, cpath, d.gdn_hk, d.gdn_hv, L_commit);
            }
        }
        // 2. Layer-1 PLE
        if (target.ple.loaded) {
            int32_t* p_prev       = ple_prev_toks     + static_cast<size_t>(slot_id) * 2;
            __nv_bfloat16* p_conv = ple_conv_state    + static_cast<size_t>(slot_id) * slot_ple_conv_elems();
            const int32_t* p_st_t = ple_stash_toks    + static_cast<size_t>(slot_id) * ENG_MAX_SPEC_M;
            const __nv_bfloat16* p_st_g = ple_stash_gv_norm + static_cast<size_t>(slot_id) * slot_ple_st_gv_elems();
            q4_ple_commit_k<<<32, 256, 0, stream>>>(
                p_prev, p_conv, p_st_t, p_st_g, cpath, L_commit);
        }
        // 3. 10L QSA Indexer (reads dev_pos_ptr when graphed!)
        {
            __nv_bfloat16* qk_t  = qsa_k_tail  + static_cast<size_t>(slot_id) * slot_qsa_tail_elems();
            __nv_bfloat16* qk_c  = qsa_k_cache ? (qsa_k_cache + static_cast<size_t>(slot_id) * slot_qsa_k_elems()) : nullptr;
            uint4*         qk_q4 = qsa_k_q4    ? (qsa_k_q4    + static_cast<size_t>(slot_id) * slot_qsa_kq4_elems()) : nullptr;
            uint32_t*      qk_s8 = qsa_k_s8    ? (qsa_k_s8    + static_cast<size_t>(slot_id) * slot_qsa_ks8_elems()) : nullptr;
            const __nv_bfloat16* qk_s = qsa_stash_k + static_cast<size_t>(slot_id) * slot_qsa_stash_elems();
            q4_qsa_commit_all10_k<<<num_attn_slots(), 128, 0, stream>>>(
                qk_t, qk_c, qk_s, d_qsa_k_nw_ptrs, cpath,
                pos_base, L_commit, max_groups, Q4Plan::RMS_NORM_EPS, is_tree, dev_pos_ptr, qk_q4, qk_s8);
        }
        // 4. Tree KV & Tap Compaction (ONLY needed when a non-identity branch won in tree mode!)
        if (is_tree && do_compact && L_commit > 1) {
            const size_t kv_slot_off = static_cast<size_t>(slot_id) * slot_attn_kv_elems();
            if (kv_is_bf16) {
                q4_attn_compact_kv_path_bf16_k<<<num_attn_slots(), 64, 0, stream>>>(
                    attn_k_bf16 + kv_slot_off, attn_v_bf16 + kv_slot_off, d_commit_path, pos_base, L_commit, max_ctx, d.attn_hkv);
            } else {
                attn_compact_kv_path_k<<<num_attn_slots(), 32, 0, stream>>>(
                    attn_k_fp8 + kv_slot_off, attn_v_fp8 + kv_slot_off, d_commit_path, pos_base, L_commit, max_ctx, d.attn_hkv);
            }
            if (drafter.loaded) {
                q4_tap_compact_path_k<<<(Q4Plan::DRAFT_FC_IN_DIM / 8 + 255) / 256, 256, 0, stream>>>(
                    tap_feats, d_commit_path, L_commit);
                if (drafter.is_dspark16 && drafter.fc_hc4_w) {
                    q4_tap_hc4_compact_path_k<<<(8192 / 8 + 255) / 256, 256, 0, stream>>>(
                        hn_buf, d_commit_path, L_commit);
                }
            }
        }
    }

    // Flush any lazy-pending GDN Conv1D + SSM commit for a slot (used on finish / B>=2 -> B=1 / snapshot!)
    void flush_pending_gdn_slot(int slot_id, int& pend_L, int& pend_parity) {
        if (pend_L <= 0) return;
        const Q4RankDims d = dims();
        const int prev_par = pend_parity ^ 1;
        const size_t csh_half = slot_gdn_cstash_elems() / 2;
        const size_t k_half   = slot_gdn_k_elems() / 2;
        const size_t vt_half  = slot_gdn_vt_elems() / 2;
        const size_t dec_half = slot_gdn_dec_elems() / 2;

        __nv_bfloat16* c_st = gdn_conv_state + static_cast<size_t>(slot_id) * slot_gdn_conv_elems();
        const __nv_bfloat16* c_sh = gdn_conv_stash + static_cast<size_t>(slot_id) * slot_gdn_cstash_elems()
                                  + static_cast<size_t>(prev_par) * csh_half;
        gdn_conv1d_commit_all30_k<<<dim3(d.gdn_qkv_dim / 256, num_gdn_slots()), 256, 0, stream>>>(
            c_st, c_sh, nullptr, d.gdn_qkv_dim, pend_L);

        const float* sdec = gdn_stash_dec + static_cast<size_t>(slot_id) * slot_gdn_dec_elems()
                          + static_cast<size_t>(prev_par) * dec_half;
        if (gdn_state_int8 || gdn_state_fp16) {
            __half* s_st16 = gdn_state_fp16 ? (gdn_ssm_state_f16 + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems()) : nullptr;
            int8_t* s_sti8 = gdn_state_int8 ? (gdn_ssm_state_i8  + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems()) : nullptr;
            float*  s_sc16 = gdn_ssm_scales_f16 + static_cast<size_t>(slot_id) * slot_gdn_sc_elems();
            const __nv_bfloat16* sk16  = gdn_stash_k_bf16  + static_cast<size_t>(slot_id) * slot_gdn_k_elems()  + static_cast<size_t>(prev_par) * k_half;
            const __nv_bfloat16* svt16 = gdn_stash_vt_bf16 + static_cast<size_t>(slot_id) * slot_gdn_vt_elems() + static_cast<size_t>(prev_par) * vt_half;
            gdn_ssm_commit_all30_k<true><<<dim3(ENG_GDN_NV, num_gdn_slots() * d.gdn_hv), 256, 0, stream>>>(
                nullptr, nullptr, nullptr, sdec, nullptr,
                d.gdn_hk, d.gdn_hv, pend_L, s_st16, s_sc16, sk16, svt16, s_sti8);
        } else {
            float* s_st = gdn_ssm_state + static_cast<size_t>(slot_id) * slot_gdn_ssm_elems();
            const float* sk  = gdn_stash_k  + static_cast<size_t>(slot_id) * slot_gdn_k_elems()  + static_cast<size_t>(prev_par) * k_half;
            const float* svt = gdn_stash_vt + static_cast<size_t>(slot_id) * slot_gdn_vt_elems() + static_cast<size_t>(prev_par) * vt_half;
            gdn_ssm_commit_all30_k<false><<<dim3(ENG_GDN_NV, num_gdn_slots() * d.gdn_hv), 256, 0, stream>>>(
                s_st, sk, svt, sdec, nullptr, d.gdn_hk, d.gdn_hv, pend_L);
        }
        pend_L = 0;
        pend_parity = 0;
    }

    // ---- 5L GQA-8 DFlash2 Drafter: Store Context KV (Stage 3A: 3-bit fc_w_q3 + w_qkv_q3 + BF16 SWA=2048 Ring!) ----
    void enqueue_drafter_store_ctx_kv(
        int M, int ctx_pos_base, int slot_id = 0, int tap_row_off = 0,
        const int32_t* dev_pos_ptr = nullptr
    ) {
        if (!drafter.loaded || M <= 0) return;
        if (M > ENG_DR_RING_CAP && dev_pos_ptr == nullptr) {
            const int skip = M - ENG_DR_RING_CAP;
            M = ENG_DR_RING_CAP;
            ctx_pos_base += skip;
            tap_row_off  += skip;
        }
        const int32_t* d_pos_p = dev_pos_ptr;
        if (!d_pos_p) {
            int32_t* dp = d_dr_ctx_pos_b + slot_id;
            q4_set_i32_k<<<1, 1, 0, stream>>>(dp, ctx_pos_base);
            d_pos_p = dp;
        }

        const __nv_bfloat16* tap_src = tap_feats + static_cast<size_t>(tap_row_off) * Q4Plan::DRAFT_FC_IN_DIM;
        const bool use_3bit_ctx = drafter.weights_3bit && (M <= 24) && (drafter.fc_w_q3 != nullptr);
        if (use_3bit_ctx) {
            launch_had32_prerot(tap_src, tap_had_h2, M, Q4Plan::DRAFT_FC_IN_DIM, stream, nullptr);
            launch_dense_3bit_had32_bf16(
                tap_had_h2, drafter.fc_w_q3, drafter.fc_w_s3, dr_fc_out,
                M, 2048, Q4Plan::DRAFT_FC_IN_DIM, 2048, 2048,
                drafter.fc_w_ws2_3b, drafter.fc_w_ws2_3b, drafter.fc_w_ws2_3b, stream, nullptr);
        } else {
            lt.run_bf16(drafter.fc_w, tap_src, dr_fc_out, M, 2048, Q4Plan::DRAFT_FC_IN_DIM, stream);
        }
        // Stage 3C: Q4-DSpark-16 tap5_hc4 conditioning — add fc_hc4(hn_buf) BEFORE hidden_norm!
        if (drafter.is_dspark16 && drafter.fc_hc4_w != nullptr) {
            const __nv_bfloat16* hc4_src = hn_buf + static_cast<size_t>(tap_row_off) * Q4Plan::HC_HIDDEN;
            if (use_3bit_ctx && drafter.fc_hc4_q3 != nullptr) {
                launch_had32_prerot(hc4_src, tap_hc4_had_h2, M, Q4Plan::HC_HIDDEN, stream, nullptr);
                launch_dense_3bit_had32_bf16(
                    tap_hc4_had_h2, drafter.fc_hc4_q3, drafter.fc_hc4_s3, dr_hc4_out,
                    M, 2048, Q4Plan::HC_HIDDEN, 2048, 2048,
                    drafter.fc_hc4_ws2_3b, drafter.fc_hc4_ws2_3b, drafter.fc_hc4_ws2_3b, stream, nullptr);
            } else {
                lt.run_bf16(drafter.fc_hc4_w, hc4_src, dr_hc4_out, M, 2048, Q4Plan::HC_HIDDEN, stream);
            }
            const int64_t n_e = static_cast<int64_t>(M) * 2048;
            q4_dspark_add_bf16_k<<<static_cast<int>((n_e / 8 + 255) / 256), 256, 0, stream>>>(dr_fc_out, dr_hc4_out, n_e);
        }
        rmsnorm_h2048_k<<<M, 256, 0, stream>>>(
            dr_fc_out, drafter.hidden_norm_w, dr_fc_out, nullptr, M, Q4Plan::RMS_NORM_EPS, 0.0f, 1.0f);
        if (use_3bit_ctx) {
            launch_had32_prerot(dr_fc_out, dr_fc_had_h2, M, 2048, stream, nullptr);
        }

        const int kv_rows = 2 * Q4Plan::DRAFT_HKV * 128; // 512
        const int64_t slot_dr_off = static_cast<int64_t>(slot_id) * static_cast<int64_t>(slot_dr_kv_elems());
        for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
            const auto& dly = drafter.layers[dl];
            if (use_3bit_ctx && dly.w_qkv_q3 != nullptr) {
                // KV-only slice of 3-bit w_qkv_q3: rows [2048..2559] = n_blk 64..79 (512 rows, 16 blocks x 16 supergroups!)
                launch_dense_3bit_had32_bf16(
                    dr_fc_had_h2,
                    dly.w_qkv_q3 + 64ull * 16 * 3 * 32,
                    dly.w_qkv_s3 + 64ull * 16 * 32,
                    dr_qkv, M, kv_rows, 2048, kv_rows, kv_rows,
                    dly.w_qkv_ws2_3b, dly.w_qkv_ws2_3b, dly.w_qkv_ws2_3b, stream, nullptr);
            } else {
                lt.run_bf16(dly.w_qkv + 2048ull * 2048, dr_fc_out, dr_qkv, M, kv_rows, 2048, stream);
            }
            const int64_t l_off = slot_dr_off + static_cast<int64_t>(dl) * ENG_DR_RING_CAP * Q4Plan::DRAFT_HKV * 128;
            q4_draft_prep_qkv_rope_bf16_ring_k<<<dim3(M, Q4Plan::DRAFT_HKV), 128, 0, stream>>>(
                dr_qkv, dly.q_norm_w, dly.k_norm_w, nullptr,
                dr_k_ctx + l_off, dr_v_ctx + l_off,
                d_pos_p, M, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV, ENG_DR_RING_CAP, 1, 0);
        }
    }

    // Batched Drafter Context KV Store (Zero-Loop Batched Ring + Stage 3C Q4-DSpark-16 fc_hc4!)
    void enqueue_drafter_store_ctx_kv_batched(int B, int M_b, const int* slot_ids, const int* pos_bases, const int* L_commits) {
        if (!drafter.loaded || B <= 0) return;
        const int M_tot = B * M_b;
        int max_L = 0;
        for (int b = 0; b < B; ++b) {
            h_pin->slot_ids_b[b]   = slot_ids[b];
            h_pin->dr_ctx_pos_b[b] = pos_bases[b];
            h_pin->commit_L_b[b]   = L_commits[b];
            if (L_commits[b] > max_L) max_L = L_commits[b];
        }
        if (max_L <= 0) return;
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids,   h_pin->slot_ids_b,   B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_ctx_pos_b, h_pin->dr_ctx_pos_b, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_b_commit_L,   h_pin->commit_L_b,   B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        lt.run_bf16(drafter.fc_w, tap_feats, dr_fc_out, M_tot, 2048, Q4Plan::DRAFT_FC_IN_DIM, stream);
        if (drafter.is_dspark16 && drafter.fc_hc4_w != nullptr) {
            lt.run_bf16(drafter.fc_hc4_w, hn_buf, dr_hc4_out, M_tot, 2048, Q4Plan::HC_HIDDEN, stream);
            const int64_t n_e = static_cast<int64_t>(M_tot) * 2048;
            q4_dspark_add_bf16_k<<<static_cast<int>((n_e / 8 + 255) / 256), 256, 0, stream>>>(dr_fc_out, dr_hc4_out, n_e);
        }
        rmsnorm_h2048_k<<<M_tot, 256, 0, stream>>>(
            dr_fc_out, drafter.hidden_norm_w, dr_fc_out, nullptr, M_tot, Q4Plan::RMS_NORM_EPS, 0.0f, 1.0f);

        const int kv_rows = 2 * Q4Plan::DRAFT_HKV * 128; // 512
        const int64_t s_dr_kv = static_cast<int64_t>(slot_dr_kv_elems());
        for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
            const auto& dly = drafter.layers[dl];
            lt.run_bf16(dly.w_qkv + 2048ull * 2048, dr_fc_out, dr_qkv, M_tot, kv_rows, 2048, stream);
            q4_draft_prep_qkv_rope_batched_ring_k<<<dim3(max_L, Q4Plan::DRAFT_HKV, B), 128, 0, stream>>>(
                dr_qkv, dly.q_norm_w, dly.k_norm_w, nullptr,
                dr_k_ctx, dr_v_ctx, d_b_slot_ids, d_dr_ctx_pos_b, d_b_commit_L,
                M_b, dl, s_dr_kv, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV, 1);
        }
    }

    // ---- 5L GQA-8 DFlash2 Drafter: Draft Block + CandidateSelector (Linear / UBTree / DT-Fork, BF16 Ring KV!) ----
    void enqueue_drafter_step(
        int bs, float temperature, uint64_t seed, int tree_kind, int ubtree_m,
        int slot_id = 0, const int32_t* dr_pos_ptr = nullptr,
        const int32_t* dr_tok_ptr = nullptr, const DrHeadMeta* hm_ptr = nullptr,
        bool allow_tage = true, int top_k = 20, float top_p = 0.95f, int step_2pass = -1
    ) {
        const int32_t* pos_p = dr_pos_ptr ? dr_pos_ptr : d_dr_pos_base;
        const int32_t* tok_p = dr_tok_ptr ? dr_tok_ptr : d_dr_tok_ids;
        const DrHeadMeta* hm_p = hm_ptr ? hm_ptr : d_hm;
        const int K_depth = bs - 1;
        const bool dr_fp8   = drafter.weights_fp8;
        const bool dr_nvfp4 = drafter.weights_nvfp4;
        const bool dr_3bit  = drafter.weights_3bit;
        const int conv_post = dr_3bit ? 2 : (dr_nvfp4 ? 1 : 0);
        const int64_t slot_dr_off = static_cast<int64_t>(slot_id) * static_cast<int64_t>(slot_dr_kv_elems());

        auto run_backbone = [&](const int32_t* t_ptr, int b_len) {
            embed_lookup_k<<<b_len, 256, 0, stream>>>(target.embed_tokens, t_ptr, dr_x, b_len);
            rmsnorm_h2048_k<<<b_len, 256, 0, stream>>>(
                dr_x, drafter.layers[0].input_ln_w, dr_norm, nullptr, b_len, Q4Plan::RMS_NORM_EPS, 0.0f, 1.0f);

            for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
                const auto& dly = drafter.layers[dl];
                // 1. Attention GroupedDynamicCausalConv prepare (sm_121a: tunable 512x128 vs 64x256 PDL!)
                static const int s_dr_cp = []() { const char* e = getenv("Q4_DR_CP_CTA"); return e ? atoi(e) : 512; }();
                eng_launch_pdl(dim3(s_dr_cp == 64 ? 64 : 512), s_dr_cp == 64 ? 256 : 128, 0, stream, dflash2_conv_proj_k, dr_norm, dly.attn_conv_proj, dr_conv_dyn, b_len);
                eng_launch_pdl(dim3(b_len), 256, 0, stream, dflash2_conv_prepare_k,
                    dr_norm, dly.attn_conv_base, dr_conv_dyn, dr_conv_out,
                    dr_fp8 ? dr_conv_fp8 : nullptr,
                    (dr_nvfp4 || dr_3bit) ? dr_conv_h2 : nullptr,
                    (dr_nvfp4 || dr_3bit) ? dr_conv_sc : nullptr,
                    b_len, conv_post);

                // 2. QKV proj [2560, 2048]
                if (dr_3bit) {
                    launch_dense_3bit_had32_bf16(dr_conv_h2, dly.w_qkv_q3, dly.w_qkv_s3, dr_qkv,
                                                 b_len, Q4Plan::DRAFT_QKV_DIM, 2048, Q4Plan::DRAFT_QKV_DIM, Q4Plan::DRAFT_QKV_DIM,
                                                 dly.w_qkv_ws2_3b, dly.w_qkv_ws2_3b, dly.w_qkv_ws2_3b, stream, dr_conv_sc);
                } else if (dr_nvfp4) {
                    launch_dense_nvfp4_u4_bf16(dr_conv_out, dly.w_qkv_q, dly.w_qkv_s, dr_qkv,
                                               b_len, Q4Plan::DRAFT_QKV_DIM, 2048, Q4Plan::DRAFT_QKV_DIM, Q4Plan::DRAFT_QKV_DIM,
                                               dly.w_qkv_ws2, dly.w_qkv_ws2, dly.w_qkv_ws2, stream, dr_conv_h2, dr_conv_sc);
                } else if (dr_fp8) {
                    lt.run(dly.w_qkv_fp8, dr_conv_fp8, dr_qkv, b_len, Q4Plan::DRAFT_QKV_DIM, 2048, dly.w_qkv_fp8_s, stream);
                } else {
                    lt.run_bf16(dly.w_qkv, dr_conv_out, dr_qkv, b_len, Q4Plan::DRAFT_QKV_DIM, 2048, stream);
                }

                // 3. QKV RMSNorm + Full NeoX RoPE (D=128, theta=1e7) + BF16 SWA=2048 Ring GQA-8 Split-K Flash-Decoding (PDL!)
                eng_launch_pdl(dim3(b_len, Q4Plan::DRAFT_HQ + Q4Plan::DRAFT_HKV), 128, 0, stream, q4_draft_prep_qkv_rope_bf16_ring_k,
                    dr_qkv, dly.q_norm_w, dly.k_norm_w, dr_q, dr_k_blk, dr_v_blk,
                    pos_p, b_len, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV, ENG_MAX_SPEC_M, 0, 0);

                const int64_t l_off = slot_dr_off + static_cast<int64_t>(dl) * ENG_DR_RING_CAP * Q4Plan::DRAFT_HKV * 128;
                const int dr_ns = ENG_DR_ATTN_SPLIT_K; // 16 * 2 = 32 CTAs
                eng_launch_pdl(dim3(dr_ns, Q4Plan::DRAFT_HKV, (b_len + 7) / 8), 256, 0, stream, q4_draft_attn_bf16_splitk_gqa8_ring_k,
                    dr_q, dr_k_ctx + l_off, dr_v_ctx + l_off, dr_k_blk, dr_v_blk,
                    dr_part_o, dr_part_m, dr_part_l, pos_p,
                    b_len, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV,
                    drafter.layer_sliding_window[dl], drafter.layer_causal[dl] ? 1 : 0, dr_ns);

                eng_launch_pdl(dim3(b_len, Q4Plan::DRAFT_HQ), 32, 0, stream, draft_attn_fp8_merge_k,
                    dr_part_o, dr_part_m, dr_part_l,
                    (!dr_fp8 && !dr_3bit) ? dr_attn_out : nullptr,
                    dr_fp8 ? dr_attn_fp8 : nullptr,
                    Q4Plan::DRAFT_HQ, dr_3bit ? dr_attn_h2 : nullptr, dr_ns);

                // 4. O-proj [2048, 2048] (sm_120a: 192-CTA Split-K=3 fused into dflash2_conv_finish_res_norm_k!)
                const bool dr_o_sk3 = (dr_3bit && b_len >= 2 && b_len <= 24);
                if (dr_3bit) {
                    launch_dense_3bit_had32_bf16(dr_attn_h2, dly.w_o_q3, dly.w_o_s3, dr_sub_out,
                                                 b_len, 2048, 2048, 2048, 2048,
                                                 dly.w_o_ws2_3b, dly.w_o_ws2_3b, dly.w_o_ws2_3b, stream, nullptr,
                                                 dr_o_sk3 ? dense_sk3_part : nullptr);
                } else if (dr_nvfp4) {
                    prescale_bf16_to_h2_k<<<b_len, 256, 0, stream>>>(dr_attn_out, dr_attn_h2, dr_attn_sc, b_len, 2048);
                    launch_dense_nvfp4_u4_bf16(dr_attn_out, dly.w_o_q, dly.w_o_s, dr_sub_out,
                                               b_len, 2048, 2048, 2048, 2048,
                                               dly.w_o_ws2, dly.w_o_ws2, dly.w_o_ws2, stream, dr_attn_h2, dr_attn_sc);
                } else if (dr_fp8) {
                    lt.run(dly.w_o_fp8, dr_attn_fp8, dr_sub_out, b_len, 2048, 2048, dly.w_o_fp8_s, stream);
                } else {
                    lt.run_bf16(dly.w_o, dr_attn_out, dr_sub_out, b_len, 2048, 2048, stream);
                }

                // 5. Attention Conv finish + Residual + post_attn_ln
                eng_launch_pdl(dim3(b_len), 256, 0, stream, dflash2_conv_finish_res_norm_k,
                    dr_sub_out, dr_o_sk3 ? dense_sk3_part : nullptr, dly.attn_conv_base, dr_conv_dyn, dr_x,
                    dly.post_attn_ln_w, dr_norm, b_len, Q4Plan::RMS_NORM_EPS);

                // 6. MLP GroupedDynamicCausalConv prepare (sm_121a: tunable 512x128 vs 64x256 PDL!)
                static const int s_dr_cp_mlp = []() { const char* e = getenv("Q4_DR_CP_CTA"); return e ? atoi(e) : 512; }();
                eng_launch_pdl(dim3(s_dr_cp_mlp == 64 ? 64 : 512), s_dr_cp_mlp == 64 ? 256 : 128, 0, stream, dflash2_conv_proj_k, dr_norm, dly.mlp_conv_proj, dr_conv_dyn, b_len);
                eng_launch_pdl(dim3(b_len), 256, 0, stream, dflash2_conv_prepare_k,
                    dr_norm, dly.mlp_conv_base, dr_conv_dyn, dr_conv_out,
                    dr_fp8 ? dr_conv_fp8 : nullptr,
                    (dr_nvfp4 || dr_3bit) ? dr_conv_h2 : nullptr,
                    (dr_nvfp4 || dr_3bit) ? dr_conv_sc : nullptr,
                    b_len, conv_post);

                // 7. MLP Gate+Up [12288, 2048] + SwiGLU + Down [2048, 6144] (sm_120a: 192-CTA Split-K=3!)
                const bool dr_dn_sk3 = (dr_3bit && b_len >= 2 && b_len <= 24);
                if (dr_3bit) {
                    launch_dense_3bit_had32_bf16(dr_conv_h2, dly.w_gu_q3, dly.w_gu_s3, dr_gu,
                                                 b_len, 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048,
                                                 Q4Plan::DRAFT_INTERMEDIATE, 2 * Q4Plan::DRAFT_INTERMEDIATE,
                                                 dly.w_gu_ws2_3b[0], dly.w_gu_ws2_3b[1], dly.w_gu_ws2_3b[1], stream, dr_conv_sc);
                    eng_launch_pdl(dim3((b_len * Q4Plan::DRAFT_INTERMEDIATE + 255) / 256), 256, 0, stream, draft_swiglu_bf16_k,
                        dr_gu, nullptr, nullptr, b_len, Q4Plan::DRAFT_INTERMEDIATE, dr_act_h2);
                    launch_dense_3bit_had32_bf16(dr_act_h2, dly.w_dn_q3, dly.w_dn_s3, dr_sub_out,
                                                 b_len, 2048, Q4Plan::DRAFT_INTERMEDIATE, 2048, 2048,
                                                 dly.w_dn_ws2_3b, dly.w_dn_ws2_3b, dly.w_dn_ws2_3b, stream, nullptr,
                                                 dr_dn_sk3 ? dense_sk3_part : nullptr);
                } else if (dr_nvfp4) {
                    launch_dense_nvfp4_u4_bf16(dr_conv_out, dly.w_gu_q, dly.w_gu_s, dr_gu,
                                               b_len, 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048,
                                               Q4Plan::DRAFT_INTERMEDIATE, 2 * Q4Plan::DRAFT_INTERMEDIATE,
                                               dly.w_gu_ws2[0], dly.w_gu_ws2[1], dly.w_gu_ws2[1], stream, dr_conv_h2, dr_conv_sc);
                    draft_swiglu_bf16_k<<<(b_len * Q4Plan::DRAFT_INTERMEDIATE + 255) / 256, 256, 0, stream>>>(
                        dr_gu, dr_act, nullptr, b_len, Q4Plan::DRAFT_INTERMEDIATE);
                    prescale_bf16_to_h2_k<<<b_len, 256, 0, stream>>>(dr_act, dr_act_h2, dr_act_sc, b_len, Q4Plan::DRAFT_INTERMEDIATE);
                    launch_dense_nvfp4_u4_bf16(dr_act, dly.w_dn_q, dly.w_dn_s, dr_sub_out,
                                               b_len, 2048, Q4Plan::DRAFT_INTERMEDIATE, 2048, 2048,
                                               dly.w_dn_ws2, dly.w_dn_ws2, dly.w_dn_ws2, stream, dr_act_h2, dr_act_sc);
                } else if (dr_fp8) {
                    lt.run(dly.w_gu_fp8, dr_conv_fp8, dr_gu, b_len, 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048, dly.w_gu_fp8_s, stream);
                    draft_swiglu_bf16_k<<<(b_len * Q4Plan::DRAFT_INTERMEDIATE + 255) / 256, 256, 0, stream>>>(
                        dr_gu, nullptr, dr_act_fp8, b_len, Q4Plan::DRAFT_INTERMEDIATE);
                    lt.run(dly.w_dn_fp8, dr_act_fp8, dr_sub_out, b_len, 2048, Q4Plan::DRAFT_INTERMEDIATE, dly.w_dn_fp8_s, stream);
                } else {
                    lt.run_bf16(dly.w_gate_up, dr_conv_out, dr_gu, b_len, 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048, stream);
                    draft_swiglu_bf16_k<<<(b_len * Q4Plan::DRAFT_INTERMEDIATE + 255) / 256, 256, 0, stream>>>(
                        dr_gu, dr_act, nullptr, b_len, Q4Plan::DRAFT_INTERMEDIATE);
                    lt.run_bf16(dly.w_down, dr_act, dr_sub_out, b_len, 2048, Q4Plan::DRAFT_INTERMEDIATE, stream);
                }

                // 8. MLP Conv finish + Residual + Next Norm (next layer input_ln OR final drafter.norm_w!)
                const __nv_bfloat16* next_nw = (dl + 1 < Q4Plan::DRAFT_NUM_LAYERS)
                    ? drafter.layers[dl + 1].input_ln_w : drafter.norm_w;
                eng_launch_pdl(dim3(b_len), 256, 0, stream, dflash2_conv_finish_res_norm_k,
                    dr_sub_out, dr_dn_sk3 ? dense_sk3_part : nullptr, dly.mlp_conv_base, dr_conv_dyn, dr_x,
                    next_nw, dr_norm, b_len, Q4Plan::RMS_NORM_EPS);
            }
        };

        const int eff_2p = (step_2pass >= 0) ? step_2pass : dspark_2pass;
        const bool do_2pass = drafter.is_dspark16 && (eff_2p > 0) && (K_depth > eff_2p)
                           && (dr_tok_ptr == nullptr) && (slot_id == 0) && drafter.layer_causal[0];
        const int u_2p  = do_2pass ? std::min(eff_2p, std::min(3, K_depth - 1)) : 0;
        const int bs_p1 = do_2pass ? (u_2p + 1) : bs;
        run_backbone(tok_p, bs_p1);

        // 9. Draft Head: ALDRISE Q4-DSpark-16 (NVFP4 32K lm_head + WideEngram-56 + INT8 DP4A Markov) OR RadixArk DFlash2!
        const __nv_bfloat16* pred_h = dr_norm + 2048;
        const SessionTageSlot* tage_ptr = (allow_tage && slot_id == 0 && enable_session_tage && d_tage_tbl && session_tage_scale > 0.0f) ? d_tage_tbl : nullptr;

        if (drafter.is_dspark16) {
            const int V_sub  = drafter.draft_vocab_size;  // 32768 (or 98304 w/ dynamic BPE prose extension!)
            const int V_mk   = drafter.markov_vocab_size; // 32768 trained INT8 Markov rows
            const int n_ds_blks   = std::min(512, (V_sub + 255) / 256);
            const int red_threads = ((n_ds_blks + 31) / 32) * 32;
            static const float s_ds_ext_bias = []() {
                const char* e = getenv("Q4_DSPARK_EXT_BIAS");
                return e ? static_cast<float>(atof(e)) : -0.65f;
            }();
            const int K_cand = 16;
            const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
            const SessionTageSlot* spine_tage_ptr = (tree_kind == 0) ? tage_ptr : nullptr;

            auto run_dspark_head = [&](int j_start, int j_end) {
                const int k_cnt = j_end - j_start;
                const __nv_bfloat16* ph_sub = pred_h + static_cast<size_t>(j_start) * 2048;
                if (k_cnt >= 2) {
                    prescale_bf16_to_h2_k<<<k_cnt, 256, 0, stream>>>(ph_sub, dr_conv_h2, dr_conv_sc, k_cnt, 2048);
                }
                ENG_CUDA_CHECK(cudaEventRecord(ev_moe_fork, stream));
                ENG_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_moe_fork, 0));
                q4_dspark_prep_slot_projs_k<<<dim3(k_cnt, drafter.has_engram56 ? 384 : 256), 128, 0, aux_stream>>>(
                    ph_sub, drafter.sel_hidden_proj,
                    drafter.has_engram56 ? drafter.eng_q_proj : nullptr,
                    drafter.has_engram56 ? drafter.eng_q_proj_56 : nullptr,
                    d_ds_hp + static_cast<size_t>(j_start) * 256,
                    drafter.has_engram56 ? (d_ds_q34 + static_cast<size_t>(j_start) * 64) : nullptr,
                    drafter.has_engram56 ? (d_ds_q56 + static_cast<size_t>(j_start) * 64) : nullptr,
                    k_cnt);
                launch_dense_nvfp4_u4_bf16(
                    ph_sub, drafter.lm32k_q, drafter.lm32k_s, d_ds_base_bf16 + static_cast<size_t>(j_start) * V_sub,
                    k_cnt, V_sub, 2048, V_sub, V_sub,
                    drafter.lm32k_ws2, drafter.lm32k_ws2, drafter.lm32k_ws2, stream,
                    (k_cnt >= 2) ? dr_conv_h2 : nullptr, (k_cnt >= 2) ? dr_conv_sc : nullptr);
                ENG_CUDA_CHECK(cudaEventRecord(ev_moe_join, aux_stream));
                ENG_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_moe_join, 0));

                for (int j = j_start; j < j_end; ++j) {
                    eng_launch_pdl(dim3(1), 256, 0, stream, q4_dspark_engram56_markov_vec_k,
                        d_ds_hp,
                        drafter.has_engram56 ? d_ds_q34 : nullptr,
                        drafter.has_engram56 ? d_ds_q56 : nullptr,
                        drafter.sel_pred_cb,
                        drafter.has_engram56 ? drafter.eng_tables[0] : nullptr,
                        drafter.has_engram56 ? drafter.eng_tables[1] : nullptr,
                        drafter.has_engram56 ? drafter.eng_tables[2] : nullptr,
                        drafter.has_engram56 ? drafter.eng_tables[3] : nullptr,
                        drafter.has_engram56 ? drafter.eng_tables[4] : nullptr,
                        drafter.has_engram56 ? drafter.eng_tables[5] : nullptr,
                        drafter.has_engram56 ? drafter.eng_tables[6] : nullptr,
                        drafter.has_engram56 ? drafter.eng_tables[7] : nullptr,
                        drafter.has_engram56 ? drafter.eng_k_proj : nullptr,
                        drafter.has_engram56 ? drafter.eng_k_proj_56 : nullptr,
                        drafter.eng_gate_scale, drafter.eng_gate_bias,
                        drafter.eng_gate_scale_56, drafter.eng_gate_bias_56,
                        drafter.engram_slots_34, drafter.engram_slots_56,
                        d_ds_hist_init, d_ds_hist_cur, d_ds_ei8, d_ds_esc, j);

                    eng_launch_pdl(dim3(n_ds_blks), 256, 0, stream, q4_dspark_dp4a_score_topk_k,
                        d_ds_base_bf16, drafter.sel_succ_i8, drafter.sel_succ_sc,
                        d_ds_ei8, d_ds_esc,
                        d_ds_blk_ids, d_ds_blk_vals, d_ds_blk_max, d_ds_blk_sum,
                        j, V_sub, inv_t, V_mk, s_ds_ext_bias);

                    eng_launch_pdl(dim3(1), red_threads, 0, stream, q4_dspark_topk_reduce_k,
                        hm_p, d_ds_blk_ids, d_ds_blk_vals, d_ds_blk_max, d_ds_blk_sum,
                        drafter.d_sub_ids, d_ds_hist_cur,
                        dr_cand_ids, d_ds_cand_sub_ids, d_ds_cand_lprobs, d_ds_spine_pick,
                        d_draft_toks, d_q_ids, d_q_probs, d_q_lens, d_dr_top1_probs,
                        j, K_cand, temperature, top_k, top_p, seed,
                        spine_tage_ptr, session_tage_scale, session_tage_min_l, d_dr_conf_probs, n_ds_blks,
                        (slot_id == 0) ? d_dr_res_gain : nullptr);
                }
            };

            if (do_2pass) {
                // Pass 1 (u_2p tokens only, ~0.65 ms!) -> Unmask [0..u_2p-1] -> Pass 2 full 5L conditioned denoising!
                run_dspark_head(0, u_2p);
                q4_dspark_prep_pass2_k<<<1, 32, 0, stream>>>(
                    d_dr_tok_ids, d_draft_toks, d_ds_hist_init, d_ds_hist_cur, drafter.mask_token_id, bs, u_2p);
                run_backbone(d_dr_tok_ids, bs);
                run_dspark_head(u_2p, K_depth);
            } else {
                run_dspark_head(0, K_depth);
            }

            if (tree_kind == 2 || tree_kind == 1) {
                q4_dspark_dtfork_build_k<<<1, 256, 0, stream>>>(
                    hm_p, dr_cand_ids, d_ds_cand_sub_ids, d_ds_cand_lprobs, d_ds_spine_pick,
                    d_ds_base_bf16, drafter.sel_succ_i8, drafter.sel_succ_sc,
                    d_ds_hp,
                    drafter.has_engram56 ? d_ds_q34 : nullptr,
                    drafter.has_engram56 ? d_ds_q56 : nullptr,
                    drafter.sel_pred_cb,
                    drafter.has_engram56 ? drafter.eng_tables[0] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[1] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[2] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[3] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[4] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[5] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[6] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[7] : nullptr,
                    drafter.has_engram56 ? drafter.eng_k_proj : nullptr,
                    drafter.has_engram56 ? drafter.eng_k_proj_56 : nullptr,
                    drafter.eng_gate_scale, drafter.eng_gate_bias,
                    drafter.eng_gate_scale_56, drafter.eng_gate_bias_56,
                    drafter.engram_slots_34, drafter.engram_slots_56,
                    d_ds_hist_init, K_depth, K_cand, V_sub, ubtree_m, inv_t,
                    d_draft_toks, d_tree_parent, d_tree_depth, d_tree_anc_mask, d_tree_fork_slot,
                    d_tree_is_branch, d_tok_reach, d_dr_top1_probs, d_q_ids, d_q_probs, d_q_lens,
                    tage_ptr, session_tage_scale, session_tage_min_l, V_mk);
            }
            return;
        }

        enqueue_lm_head(pred_h, K_depth, LmHeadMode::EXACT, true, false);

        // 10. DFlash2 CP-Factorized Bigram CandidateSelector (Linear or UBTree!)
        const int K_cand = drafter.selector_top_k; // 16
        const int sel_rank = drafter.selector_rank; // 256
        dflash2_extract_top16_k<<<K_depth, 128, 0, stream>>>(
            lm_top32_dist_ptr(), K_depth, K_cand, tp_size, dr_cand_ids, dr_cand_unary);
        dflash2_sel_hproj_k<<<(sel_rank + 7) / 8, 256, 0, stream>>>(
            pred_h, drafter.sel_hidden_proj, dr_hproj, K_depth, sel_rank);
        dflash2_bigram_score_k<<<1 + (K_depth - 1) * K_cand, 256, 0, stream>>>(
            hm_p, dr_hproj, drafter.sel_pred_cb, drafter.sel_succ_cb,
            dr_cand_ids, dr_cand_unary, dr_edge_lprobs, K_depth, K_cand, sel_rank, temperature);

        if (tree_kind == 2) {
            // Stage 3A: Stochastic-Primary DT-Fork (pure neural stochastic spine S_0 + lossless secondary forks!)
            dflash2_dtfork_build_k<<<1, 32, 0, stream>>>(
                hm_p, dr_cand_ids, dr_edge_lprobs, K_depth, K_cand, ubtree_m, temperature, seed,
                d_draft_toks, d_tree_parent, d_tree_depth, d_tree_anc_mask, d_tree_fork_slot,
                d_tree_is_branch, d_tok_reach, d_dr_top1_probs, d_q_ids, d_q_probs, d_q_lens,
                tage_ptr, session_tage_scale, session_tage_min_l);
        } else if (tree_kind == 1) {
            ubtree_build_tree_k<<<1, 32, 0, stream>>>(
                hm_p, dr_cand_ids, dr_edge_lprobs, K_depth, K_cand, ubtree_m, ubtree_depth_bonus,
                d_draft_toks, d_tree_parent, d_tree_depth, d_tree_anc_mask, d_tree_fork_slot,
                d_tree_is_branch, d_tok_reach, d_dr_top1_probs, d_q_ids, d_q_probs, d_q_lens,
                tage_ptr, session_tage_scale, session_tage_min_l);
        } else {
            dflash2_linear_select_k<<<1, 32, 0, stream>>>(
                hm_p, dr_cand_ids, dr_edge_lprobs, K_depth, K_cand, temperature, seed,
                d_draft_toks, d_q_ids, d_q_probs, d_q_lens, d_dr_top1_probs,
                tage_ptr, session_tage_scale, session_tage_min_l);
        }
    }

    // ---- CUDA Graph Dispatchers (100% Position-Invariant & Slot-Invariant!) ----
    void run_target_step_graphed(
        int M, bool commit_direct, bool is_qsa, bool is_tree,
        bool capture_taps, const SamplingParams& sp, bool need_top32, int moe_prof = 0,
        bool run_lm_head = true
    ) {
        if (!use_cuda_graph) {
            enqueue_target_forward(M, commit_direct, is_qsa, is_tree, capture_taps, run_lm_head, need_top32, sp.lm_mode, false, moe_prof);
            return;
        }
        uint64_t key = (static_cast<uint64_t>(run_lm_head ? 0 : 1) << 48)
                     | (static_cast<uint64_t>(vl1_step_active ? 1 : 0) << 44)
                     | (static_cast<uint64_t>(moe_prof) << 24)
                     | (static_cast<uint64_t>(M) << 16)
                     | (static_cast<uint64_t>(commit_direct ? 1 : 0) << 12)
                     | (static_cast<uint64_t>(is_qsa ? 1 : 0) << 8)
                     | (static_cast<uint64_t>(is_tree ? 1 : 0) << 4)
                     | (static_cast<uint64_t>(capture_taps ? 1 : 0) << 3)
                     | (static_cast<uint64_t>(need_top32 ? 1 : 0) << 2)
                     | static_cast<uint64_t>(sp.lm_mode);
        auto it = target_graphs.find(key);
        if (it == target_graphs.end()) {
            enqueue_target_forward(M, commit_direct, is_qsa, is_tree, capture_taps, run_lm_head, need_top32, sp.lm_mode, false, moe_prof);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            target_graphs.emplace(key, CapturedGraph{});
            return;
        }
        if (it->second.exec == nullptr) {
            CapturedGraph cg{};
            ENG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue_target_forward(M, commit_direct, is_qsa, is_tree, capture_taps, run_lm_head, need_top32, sp.lm_mode, false, moe_prof);
            ENG_CUDA_CHECK(cudaStreamEndCapture(stream, &cg.graph));
            ENG_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
            it->second = cg;
        }
        ENG_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
    }

    void run_target_batch_graphed(
        int B, int M_b, bool is_qsa, bool need_top32, LmHeadMode lm_mode, int moe_prof
    ) {
        const int M_tot = B * M_b;
        const bool cap_taps = drafter.loaded;
        if (!use_cuda_graph) {
            enqueue_target_forward(M_tot, false, is_qsa, false, cap_taps, true, need_top32, lm_mode,
                                   false, moe_prof, 0, d_bmeta, B, M_b);
            return;
        }
        uint64_t key = (1ull << 40)
                     | (static_cast<uint64_t>(vl1_step_active ? 1 : 0) << 44)
                     | (static_cast<uint64_t>(B) << 32)
                     | (static_cast<uint64_t>(moe_prof) << 24)
                     | (static_cast<uint64_t>(M_b) << 16)
                     | (static_cast<uint64_t>(is_qsa ? 1 : 0) << 8)
                     | (static_cast<uint64_t>(cap_taps ? 1 : 0) << 3)
                     | (static_cast<uint64_t>(need_top32 ? 1 : 0) << 2)
                     | static_cast<uint64_t>(lm_mode);
        auto it = target_graphs.find(key);
        if (it == target_graphs.end()) {
            enqueue_target_forward(M_tot, false, is_qsa, false, cap_taps, true, need_top32, lm_mode,
                                   false, moe_prof, 0, d_bmeta, B, M_b);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            target_graphs.emplace(key, CapturedGraph{});
            return;
        }
        if (it->second.exec == nullptr) {
            CapturedGraph cg{};
            ENG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue_target_forward(M_tot, false, is_qsa, false, cap_taps, true, need_top32, lm_mode,
                                   false, moe_prof, 0, d_bmeta, B, M_b);
            ENG_CUDA_CHECK(cudaStreamEndCapture(stream, &cg.graph));
            ENG_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
            it->second = cg;
        }
        ENG_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
    }

    void launch_conf_dtfork_build(
        int step_bs, int M_tree, int L_spine, float dr_temp, bool allow_tage
    ) {
        if (!drafter.is_dspark16) return;
        const int K_depth = step_bs - 1;
        const int V_sub   = drafter.draft_vocab_size;
        const int V_mk    = drafter.markov_vocab_size;
        const int K_cand  = 16;
        const float inv_t = (dr_temp > 0.0f) ? (1.0f / dr_temp) : 1.0f;
        const SessionTageSlot* tage_ptr = (allow_tage && enable_session_tage && d_tage_tbl && session_tage_scale > 0.0f) ? d_tage_tbl : nullptr;
        q4_dspark_dtfork_build_k<<<1, 256, 0, stream>>>(
            d_hm, dr_cand_ids, d_ds_cand_sub_ids, d_ds_cand_lprobs, d_ds_spine_pick,
            d_ds_base_bf16, drafter.sel_succ_i8, drafter.sel_succ_sc,
            d_ds_hp,
            drafter.has_engram56 ? d_ds_q34 : nullptr,
            drafter.has_engram56 ? d_ds_q56 : nullptr,
            drafter.sel_pred_cb,
            drafter.has_engram56 ? drafter.eng_tables[0] : nullptr,
            drafter.has_engram56 ? drafter.eng_tables[1] : nullptr,
            drafter.has_engram56 ? drafter.eng_tables[2] : nullptr,
            drafter.has_engram56 ? drafter.eng_tables[3] : nullptr,
            drafter.has_engram56 ? drafter.eng_tables[4] : nullptr,
            drafter.has_engram56 ? drafter.eng_tables[5] : nullptr,
            drafter.has_engram56 ? drafter.eng_tables[6] : nullptr,
            drafter.has_engram56 ? drafter.eng_tables[7] : nullptr,
            drafter.has_engram56 ? drafter.eng_k_proj : nullptr,
            drafter.has_engram56 ? drafter.eng_k_proj_56 : nullptr,
            drafter.eng_gate_scale, drafter.eng_gate_bias,
            drafter.eng_gate_scale_56, drafter.eng_gate_bias_56,
            drafter.engram_slots_34, drafter.engram_slots_56,
            d_ds_hist_init, K_depth, K_cand, V_sub, M_tree, inv_t,
            d_draft_toks, d_tree_parent, d_tree_depth, d_tree_anc_mask, d_tree_fork_slot,
            d_tree_is_branch, d_tok_reach, d_dr_top1_probs, d_q_ids, d_q_probs, d_q_lens,
            tage_ptr, session_tage_scale, session_tage_min_l, V_mk,
            L_spine);
    }

    void run_drafter_step_graphed(
        int bs, float temperature, uint64_t seed, int tree_kind, int ubtree_m,
        int slot_id = 0, bool use_batch_ptrs = false, bool allow_tage = true,
        int top_k = 20, float top_p = 0.95f, int step_2pass = -1
    ) {
        const int eff_2p = (step_2pass >= 0) ? step_2pass : dspark_2pass;
        const int32_t* pos_p = use_batch_ptrs ? (d_dr_pos_base_b + slot_id) : nullptr;
        const int32_t* tok_p = use_batch_ptrs ? (d_dr_tok_ids_b + slot_id * ENG_MAX_SPEC_M) : nullptr;
        const DrHeadMeta* hm_p = use_batch_ptrs ? (d_hm_b + slot_id) : nullptr;
        if (!use_cuda_graph) {
            enqueue_drafter_step(bs, temperature, seed, tree_kind, ubtree_m, slot_id, pos_p, tok_p, hm_p, allow_tage, top_k, top_p, eff_2p);
            return;
        }
        uint32_t tbits = 0, pbits = 0;
        memcpy(&tbits, &temperature, 4);
        memcpy(&pbits, &top_p, 4);
        const uint64_t h36 = (static_cast<uint64_t>(tbits)
                            ^ (static_cast<uint64_t>(pbits) * 2654435761ull)
                            ^ (static_cast<uint64_t>(eff_2p & 0xF) * 0x9E3779B9ull)
                            ^ (static_cast<uint64_t>(top_k & 0xFF) << 28)) & 0xFFFFFFFFFull;
        uint64_t key = (static_cast<uint64_t>(eff_2p > 0 ? 1 : 0) << 63)
                     | (static_cast<uint64_t>(slot_id & 0x7F) << 56)
                     | (static_cast<uint64_t>(use_batch_ptrs ? 1 : 0) << 55)
                     | (static_cast<uint64_t>(allow_tage ? 1 : 0) << 54)
                     | (static_cast<uint64_t>(bs & 0x3F) << 48)
                     | (static_cast<uint64_t>(tree_kind & 0xF) << 44)
                     | (static_cast<uint64_t>(ubtree_m & 0xFF) << 36)
                     | h36;
        auto it = drafter_graphs.find(key);
        if (it == drafter_graphs.end()) {
            enqueue_drafter_step(bs, temperature, seed, tree_kind, ubtree_m, slot_id, pos_p, tok_p, hm_p, allow_tage, top_k, top_p, eff_2p);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            drafter_graphs.emplace(key, CapturedGraph{});
            return;
        }
        if (it->second.exec == nullptr) {
            CapturedGraph cg{};
            ENG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue_drafter_step(bs, temperature, seed, tree_kind, ubtree_m, slot_id, pos_p, tok_p, hm_p, allow_tage, top_k, top_p, eff_2p);
            ENG_CUDA_CHECK(cudaStreamEndCapture(stream, &cg.graph));
            ENG_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
            it->second = cg;
        }
        static const int s_l2_pin_dr = []() { const char* e = getenv("Q4_L2_PIN"); return e ? atoi(e) : 0; }();
        if (s_l2_pin_dr == 1 && drafter.loaded && drafter.is_dspark16 && drafter.sel_succ_i8 != nullptr) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = const_cast<int8_t*>(drafter.sel_succ_i8);
            attr.accessPolicyWindow.num_bytes = std::min<size_t>(16ull * 1024 * 1024, static_cast<size_t>(drafter.markov_vocab_size) * 256ull);
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
            cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        ENG_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
    }

    // ---- Stage 3A: CUDA-Graphed Verify Step (d_vm + d_recent_hist -> 1 graph launch!) ----
    void enqueue_verify_c1(int M_step, bool use_tree, bool is_stoch, bool j_need_sig, const SamplingParams& sp) {
        const int K_step = M_step - 1;
        if (!is_stoch) {
            if (use_tree) {
                gpu_verify_greedy_tree_k<<<1, 32, 0, stream>>>(
                    d_top1_packed, d_draft_toks, d_tree_parent, M_step, d_vout, d_commit_path);
            } else {
                gpu_verify_greedy_lin_k<<<1, 32, 0, stream>>>(
                    d_top1_packed, d_draft_toks, K_step, d_vout, vl1_step_active ? d_vl1_k_cap : nullptr);
            }
        } else {
            gpu_build_dist_top96_k<<<M_step, 128, 0, stream>>>(
                lm_top32_dist_ptr(), M_step, sp.temperature, sp.top_k, sp.top_p,
                d_p_ids, d_p_probs, d_p_lens, d_p_logits, d_p_ent,
                0, 0ull, 0ull, 1, nullptr, nullptr, nullptr, nullptr, tp_size,
                sp.presence_penalty, (sp.presence_penalty != 0.0f) ? d_gen_seen : nullptr,
                d_draft_toks, use_tree ? d_tree_parent : nullptr);
            if (j_need_sig) {
                judge_compute_signals_k<<<M_step, 32, 0, stream>>>(
                    target.embed_tokens, x_buf, d_draft_toks, use_tree ? d_tree_parent : nullptr, d_p_ids,
                    d_judge_emb_cos, d_judge_h_cos, M_step, use_tree ? 1 : 0);
            }
            if (use_tree) {
                gpu_verify_ubtree_k<<<1, 32, 0, stream>>>(
                    d_draft_toks, d_tree_parent, d_q_ids, d_q_probs, d_q_lens,
                    d_p_ids, d_p_probs, d_p_lens, d_p_logits, d_p_ent,
                    M_step, 1, sp.fly_tau, sp.soft_beta, sp.soft_hmin, sp.soft_dz, sp.soft_pmin,
                    0ull, 0ull, d_vout, d_commit_path,
                    sp.safefly_w1 ? 1 : 0, sp.safefly_max_bridges,
                    d_tok_safety_lut,
                    j_need_sig ? d_judge_emb_cos : nullptr,
                    j_need_sig ? d_judge_h_cos : nullptr,
                    1, judge_code_strict, judge_max_bridges, judge_min_cont,
                    judge_hmin, judge_dz, judge_pmin, judge_cos_min, judge_soft_beta,
                    judge_direct_p, judge_direct_dz, judge_think_mult, judge_lut_ver,
                    d_recent_hist, 0,
                    tree_car2_primary_only, d_tree_is_branch, d_vm,
                    (sp.rsm == RsmMode::BLOCK) ? 1 : 0);
            } else {
                gpu_verify_block_or_std_k<<<1, 32, 0, stream>>>(
                    d_draft_toks, d_q_ids, d_q_probs, d_q_lens,
                    d_p_ids, d_p_probs, d_p_lens, d_p_logits, d_p_ent,
                    K_step, (sp.rsm == RsmMode::STANDARD) ? 1 : 0, sp.fly_tau,
                    sp.soft_beta, sp.soft_hmin, sp.soft_dz, sp.soft_pmin,
                    0ull, 0ull, d_vout, 0,
                    sp.safefly_w1 ? 1 : 0, sp.safefly_max_bridges,
                    d_tok_safety_lut,
                    j_need_sig ? d_judge_emb_cos : nullptr,
                    j_need_sig ? d_judge_h_cos : nullptr,
                    1, judge_code_strict, judge_max_bridges, judge_min_cont,
                    judge_hmin, judge_dz, judge_pmin, judge_cos_min, judge_soft_beta,
                    judge_direct_p, judge_direct_dz, judge_think_mult, judge_lut_ver,
                    d_recent_hist, 0, d_vm, vl1_step_active ? d_vl1_k_cap : nullptr);
            }
        }
        if (enable_session_tage && d_tage_tbl) {
            session_tage_step_update_and_probe_k<<<1, 4, 0, stream>>>(
                d_tage_tbl, d_vm, d_vout, d_pos_base, session_tage_scale, session_tage_min_l);
        }
        if (sp.presence_penalty != 0.0f) {
            q4_mark_seen_vout_k<<<1, 32, 0, stream>>>(d_gen_seen, d_vout);
        }
    }

    void run_verify_c1_graphed(int M_step, bool use_tree, bool is_stoch, bool j_need_sig, const SamplingParams& sp) {
        if (!use_cuda_graph) {
            enqueue_verify_c1(M_step, use_tree, is_stoch, j_need_sig, sp);
            return;
        }
        uint32_t tbits = 0, pbits = 0, ppbits = 0;
        memcpy(&tbits, &sp.temperature, 4);
        memcpy(&pbits, &sp.top_p, 4);
        memcpy(&ppbits, &sp.presence_penalty, 4);
        uint64_t key = (static_cast<uint64_t>(M_step & 255) << 56)
                     | (static_cast<uint64_t>(use_tree ? 1 : 0) << 55)
                     | (static_cast<uint64_t>(is_stoch ? 1 : 0) << 54)
                     | (static_cast<uint64_t>(j_need_sig ? 1 : 0) << 53)
                     | (static_cast<uint64_t>(sp.rsm == RsmMode::STANDARD ? 1 : 0) << 52)
                     | (static_cast<uint64_t>(vl1_step_active ? 1 : 0) << 51)
                     | (static_cast<uint64_t>(sp.top_k & 0x7FF) << 40)
                     | ((static_cast<uint64_t>(tbits) ^ (static_cast<uint64_t>(pbits) << 8) ^ (static_cast<uint64_t>(ppbits) * 2246822519ull)) & 0xFFFFFFFFFFull);
        auto it = verify_graphs.find(key);
        if (it == verify_graphs.end()) {
            enqueue_verify_c1(M_step, use_tree, is_stoch, j_need_sig, sp);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            verify_graphs.emplace(key, CapturedGraph{});
            return;
        }
        if (it->second.exec == nullptr) {
            CapturedGraph cg{};
            ENG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue_verify_c1(M_step, use_tree, is_stoch, j_need_sig, sp);
            ENG_CUDA_CHECK(cudaStreamEndCapture(stream, &cg.graph));
            ENG_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
            it->second = cg;
        }
        ENG_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
    }

    // ---- Stage 3A: CUDA-Graphed Post-Commit (PLE + QSA + 3-bit Drafter StoreCtxKV, reads d_pos_base!) ----
    void enqueue_post_commit_c1_core(int L_commit, bool is_tree, bool commit_gdn) {
        enqueue_commit_spec(0, L_commit, is_tree, 0, commit_gdn, 0, false, d_pos_base);
        enqueue_drafter_store_ctx_kv(L_commit, 0, 0, 0, d_pos_base);
    }

    void run_post_commit_c1_graphed(int pos_base, int L_commit, bool is_tree, bool do_compact, bool commit_gdn) {
        // Rare (~15%) branch-win KV + Tap compaction runs BEFORE graphed PLE+QSA+StoreCtxKV!
        if (is_tree && do_compact && L_commit > 1) {
            if (kv_is_bf16) {
                q4_attn_compact_kv_path_bf16_k<<<num_attn_slots(), 64, 0, stream>>>(
                    attn_k_bf16, attn_v_bf16, d_commit_path, pos_base, L_commit, max_ctx, dims().attn_hkv);
            } else {
                attn_compact_kv_path_k<<<num_attn_slots(), 32, 0, stream>>>(
                    attn_k_fp8, attn_v_fp8, d_commit_path, pos_base, L_commit, max_ctx, dims().attn_hkv);
            }
            if (drafter.loaded) {
                q4_tap_compact_path_k<<<(Q4Plan::DRAFT_FC_IN_DIM / 8 + 255) / 256, 256, 0, stream>>>(
                    tap_feats, d_commit_path, L_commit);
                if (drafter.is_dspark16 && drafter.fc_hc4_w) {
                    q4_tap_hc4_compact_path_k<<<(8192 / 8 + 255) / 256, 256, 0, stream>>>(
                        hn_buf, d_commit_path, L_commit);
                }
            }
        }
        if (!use_cuda_graph || L_commit > 16) {
            enqueue_post_commit_c1_core(L_commit, is_tree, commit_gdn);
            return;
        }
        uint64_t key = (static_cast<uint64_t>(L_commit) << 8)
                     | (static_cast<uint64_t>(is_tree ? 1 : 0) << 1)
                     | static_cast<uint64_t>(commit_gdn ? 1 : 0);
        auto it = post_commit_graphs.find(key);
        if (it == post_commit_graphs.end()) {
            enqueue_post_commit_c1_core(L_commit, is_tree, commit_gdn);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            post_commit_graphs.emplace(key, CapturedGraph{});
            return;
        }
        if (it->second.exec == nullptr) {
            CapturedGraph cg{};
            ENG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue_post_commit_c1_core(L_commit, is_tree, commit_gdn);
            ENG_CUDA_CHECK(cudaStreamEndCapture(stream, &cg.graph));
            ENG_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
            it->second = cg;
        }
        ENG_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
    }

    // ---- Batched Packed 5L GQA-8 DFlash2 Drafter (Reads 5L Weights + lm_head ONCE across ALL B Streams! -3.8 ms/step at B=4!) ----
    // Because all 5 Qwen4 DFlash2 layers + GroupedDynamicCausalConv are 100% causal, running M_b=6 (B=4 -> 24) or
    // M_b=8 (B=2 -> 16, B=3 -> 24) is bit-exact to prefix [0..M_b-1] of bs=8 AND packs into ONE M<=24 CUDA Graph!
    void enqueue_drafter_batch(
        int B, int M_b, const int* slot_ids, const float* temps, const uint64_t* seeds, const int* copy_qs
    ) {
        const int M_tot = B * M_b;
        const int K_b   = M_b - 1;
        const bool dr_3bit  = drafter.weights_3bit  && (M_tot <= 24);
        const bool dr_nvfp4 = drafter.weights_nvfp4 && (M_tot <= 24) && !dr_3bit;
        const bool dr_fp8   = (drafter.weights_fp8 || (drafter.is_dspark16 && drafter.layers[0].w_qkv_fp8 != nullptr))
                              && !dr_3bit && !dr_nvfp4;
        const int conv_post = dr_3bit ? 2 : (dr_nvfp4 ? 1 : 0);
        const bool use_zero_loop = (M_tot > 24) || drafter.is_dspark16;

        embed_lookup_k<<<M_tot, 256, 0, stream>>>(target.embed_tokens, d_dr_tok_ids, dr_x, M_tot);
        rmsnorm_h2048_k<<<M_tot, 256, 0, stream>>>(
            dr_x, drafter.layers[0].input_ln_w, dr_norm, nullptr, M_tot, Q4Plan::RMS_NORM_EPS, 0.0f, 1.0f);

        const int64_t s_dr_kv = static_cast<int64_t>(slot_dr_kv_elems());
        const int n_t8 = (M_b <= 4) ? 1 : ((M_b + 7) / 8);
        const int dr_ns = use_zero_loop
            ? ((B >= 32) ? 4 : std::max(2, std::min(ENG_DR_ATTN_SPLIT_K, 32 / std::max(1, B / 2))))
            : ENG_DR_ATTN_SPLIT_K;

        for (int dl = 0; dl < Q4Plan::DRAFT_NUM_LAYERS; ++dl) {
            const auto& dly = drafter.layers[dl];
            // 1. Attention Conv prepare (cuBLASLt BF16 TC at M_tot > 24, zero-loop batched conv!)
            if (M_tot > 24) {
                lt.run_bf16(dly.attn_conv_proj, dr_norm, dr_conv_dyn, M_tot, 512, 2048, stream);
            } else {
                dflash2_conv_proj_k<<<64, 256, 0, stream>>>(dr_norm, dly.attn_conv_proj, dr_conv_dyn, M_tot);
            }
            if (use_zero_loop && !dr_3bit && !dr_nvfp4) {
                q4_dflash2_conv_prepare_batched_k<<<dim3(M_b, B), 256, 0, stream>>>(
                    dr_norm, dly.attn_conv_base, dr_conv_dyn, dr_conv_out,
                    dr_fp8 ? dr_conv_fp8 : nullptr, M_b);
            } else {
                for (int b = 0; b < B; ++b) {
                    const size_t t_off = static_cast<size_t>(b * M_b);
                    dflash2_conv_prepare_k<<<M_b, 256, 0, stream>>>(
                        dr_norm + t_off * 2048, dly.attn_conv_base, dr_conv_dyn + t_off * 512,
                        dr_conv_out + t_off * 2048,
                        dr_fp8 ? (dr_conv_fp8 + t_off * 2048) : nullptr,
                        (dr_nvfp4 || dr_3bit) ? (dr_conv_h2 + t_off * 1024) : nullptr,
                        (dr_nvfp4 || dr_3bit) ? (dr_conv_sc + t_off) : nullptr,
                        M_b, conv_post);
                }
            }

            // 2. QKV proj [2560, 2048] ONCE for all M_tot rows!
            if (dr_3bit) {
                launch_dense_3bit_had32_bf16(dr_conv_h2, dly.w_qkv_q3, dly.w_qkv_s3, dr_qkv,
                                             M_tot, Q4Plan::DRAFT_QKV_DIM, 2048, Q4Plan::DRAFT_QKV_DIM, Q4Plan::DRAFT_QKV_DIM,
                                             dly.w_qkv_ws2_3b, dly.w_qkv_ws2_3b, dly.w_qkv_ws2_3b, stream, dr_conv_sc);
            } else if (dr_nvfp4) {
                launch_dense_nvfp4_u4_bf16(dr_conv_out, dly.w_qkv_q, dly.w_qkv_s, dr_qkv,
                                           M_tot, Q4Plan::DRAFT_QKV_DIM, 2048, Q4Plan::DRAFT_QKV_DIM, Q4Plan::DRAFT_QKV_DIM,
                                           dly.w_qkv_ws2, dly.w_qkv_ws2, dly.w_qkv_ws2, stream, dr_conv_h2, dr_conv_sc);
            } else if (dr_fp8) {
                lt.run(dly.w_qkv_fp8, dr_conv_fp8, dr_qkv, M_tot, Q4Plan::DRAFT_QKV_DIM, 2048, dly.w_qkv_fp8_s, stream);
            } else {
                lt.run_bf16(dly.w_qkv, dr_conv_out, dr_qkv, M_tot, Q4Plan::DRAFT_QKV_DIM, 2048, stream);
            }

            // 3. Zero-loop Batched RoPE + SWA-2048 GQA-8 Split-K Attention, then ONE merge for all M_tot!
            if (use_zero_loop) {
                q4_draft_prep_qkv_rope_batched_ring_k<<<dim3(M_b, Q4Plan::DRAFT_HQ + Q4Plan::DRAFT_HKV, B), 128, 0, stream>>>(
                    dr_qkv, dly.q_norm_w, dly.k_norm_w, dr_q, dr_k_blk, dr_v_blk,
                    d_b_slot_ids, d_dr_pos_base_b, nullptr,
                    M_b, dl, s_dr_kv, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV, 0);
                if (M_b <= 4) {
                    q4_draft_attn_bf16_splitk_gqa8_batched_ring_k<4><<<dim3(dr_ns, Q4Plan::DRAFT_HKV, B * n_t8), 256, 0, stream>>>(
                        dr_q, dr_k_ctx, dr_v_ctx, dr_k_blk, dr_v_blk,
                        dr_part_o, dr_part_m, dr_part_l,
                        d_b_slot_ids, d_dr_pos_base_b,
                        M_b, n_t8, dl, s_dr_kv, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV,
                        drafter.layer_sliding_window[dl], drafter.layer_causal[dl] ? 1 : 0, dr_ns);
                } else if (M_b <= 6) {
                    q4_draft_attn_bf16_splitk_gqa8_batched_ring_k<6><<<dim3(dr_ns, Q4Plan::DRAFT_HKV, B * n_t8), 256, 0, stream>>>(
                        dr_q, dr_k_ctx, dr_v_ctx, dr_k_blk, dr_v_blk,
                        dr_part_o, dr_part_m, dr_part_l,
                        d_b_slot_ids, d_dr_pos_base_b,
                        M_b, n_t8, dl, s_dr_kv, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV,
                        drafter.layer_sliding_window[dl], drafter.layer_causal[dl] ? 1 : 0, dr_ns);
                } else {
                    q4_draft_attn_bf16_splitk_gqa8_batched_ring_k<8><<<dim3(dr_ns, Q4Plan::DRAFT_HKV, B * n_t8), 256, 0, stream>>>(
                        dr_q, dr_k_ctx, dr_v_ctx, dr_k_blk, dr_v_blk,
                        dr_part_o, dr_part_m, dr_part_l,
                        d_b_slot_ids, d_dr_pos_base_b,
                        M_b, n_t8, dl, s_dr_kv, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV,
                        drafter.layer_sliding_window[dl], drafter.layer_causal[dl] ? 1 : 0, dr_ns);
                }
            } else {
                for (int b = 0; b < B; ++b) {
                    const size_t t_off = static_cast<size_t>(b * M_b);
                    const int64_t slot_dr_off = static_cast<int64_t>(slot_ids[b]) * s_dr_kv;
                    const int64_t l_off = slot_dr_off + static_cast<int64_t>(dl) * ENG_DR_RING_CAP * Q4Plan::DRAFT_HKV * 128;
                    q4_draft_prep_qkv_rope_bf16_ring_k<<<dim3(M_b, Q4Plan::DRAFT_HQ + Q4Plan::DRAFT_HKV), 128, 0, stream>>>(
                        dr_qkv + t_off * Q4Plan::DRAFT_QKV_DIM, dly.q_norm_w, dly.k_norm_w,
                        dr_q + t_off * Q4Plan::DRAFT_O_IN_DIM,
                        dr_k_blk + t_off * Q4Plan::DRAFT_HKV * 128, dr_v_blk + t_off * Q4Plan::DRAFT_HKV * 128,
                        d_dr_pos_base_b + b, M_b, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV, ENG_MAX_SPEC_M, 0, 0);
                    q4_draft_attn_bf16_splitk_gqa8_ring_k<<<dim3(dr_ns, Q4Plan::DRAFT_HKV, 1), 256, 0, stream>>>(
                        dr_q + t_off * Q4Plan::DRAFT_O_IN_DIM,
                        dr_k_ctx + l_off, dr_v_ctx + l_off,
                        dr_k_blk + t_off * Q4Plan::DRAFT_HKV * 128, dr_v_blk + t_off * Q4Plan::DRAFT_HKV * 128,
                        dr_part_o + t_off * Q4Plan::DRAFT_HQ * dr_ns * 128,
                        dr_part_m + t_off * Q4Plan::DRAFT_HQ * dr_ns,
                        dr_part_l + t_off * Q4Plan::DRAFT_HQ * dr_ns,
                        d_dr_pos_base_b + b, M_b, Q4Plan::DRAFT_HQ, Q4Plan::DRAFT_HKV,
                        drafter.layer_sliding_window[dl], drafter.layer_causal[dl] ? 1 : 0, dr_ns);
                }
            }
            draft_attn_fp8_merge_k<<<dim3(M_tot, Q4Plan::DRAFT_HQ), 32, 0, stream>>>(
                dr_part_o, dr_part_m, dr_part_l,
                (!dr_fp8 && !dr_3bit) ? dr_attn_out : nullptr,
                dr_fp8 ? dr_attn_fp8 : nullptr,
                Q4Plan::DRAFT_HQ, dr_3bit ? dr_attn_h2 : nullptr, dr_ns);

            // 4. O-proj [2048, 2048] ONCE for all M_tot!
            if (dr_3bit) {
                launch_dense_3bit_had32_bf16(dr_attn_h2, dly.w_o_q3, dly.w_o_s3, dr_sub_out,
                                             M_tot, 2048, 2048, 2048, 2048,
                                             dly.w_o_ws2_3b, dly.w_o_ws2_3b, dly.w_o_ws2_3b, stream, nullptr);
            } else if (dr_nvfp4) {
                prescale_bf16_to_h2_k<<<M_tot, 256, 0, stream>>>(dr_attn_out, dr_attn_h2, dr_attn_sc, M_tot, 2048);
                launch_dense_nvfp4_u4_bf16(dr_attn_out, dly.w_o_q, dly.w_o_s, dr_sub_out,
                                           M_tot, 2048, 2048, 2048, 2048,
                                           dly.w_o_ws2, dly.w_o_ws2, dly.w_o_ws2, stream, dr_attn_h2, dr_attn_sc);
            } else if (dr_fp8) {
                lt.run(dly.w_o_fp8, dr_attn_fp8, dr_sub_out, M_tot, 2048, 2048, dly.w_o_fp8_s, stream);
            } else {
                lt.run_bf16(dly.w_o, dr_attn_out, dr_sub_out, M_tot, 2048, 2048, stream);
            }

            // 5. Attention Conv finish + Residual + post_attn_ln (zero-loop!)
            if (use_zero_loop) {
                q4_dflash2_conv_finish_res_norm_batched_k<<<dim3(M_b, B), 256, 0, stream>>>(
                    dr_sub_out, dly.attn_conv_base, dr_conv_dyn, dr_x, dly.post_attn_ln_w, dr_norm, M_b, Q4Plan::RMS_NORM_EPS);
            } else {
                for (int b = 0; b < B; ++b) {
                    const size_t t_off = static_cast<size_t>(b * M_b);
                    dflash2_conv_finish_res_norm_k<<<M_b, 256, 0, stream>>>(
                        dr_sub_out + t_off * 2048, nullptr, dly.attn_conv_base, dr_conv_dyn + t_off * 512,
                        dr_x + t_off * 2048, dly.post_attn_ln_w, dr_norm + t_off * 2048, M_b, Q4Plan::RMS_NORM_EPS);
                }
            }

            // 6. MLP Conv prepare (cuBLASLt BF16 TC at M_tot > 24, zero-loop batched conv!)
            if (M_tot > 24) {
                lt.run_bf16(dly.mlp_conv_proj, dr_norm, dr_conv_dyn, M_tot, 512, 2048, stream);
            } else {
                dflash2_conv_proj_k<<<64, 256, 0, stream>>>(dr_norm, dly.mlp_conv_proj, dr_conv_dyn, M_tot);
            }
            if (use_zero_loop && !dr_3bit && !dr_nvfp4) {
                q4_dflash2_conv_prepare_batched_k<<<dim3(M_b, B), 256, 0, stream>>>(
                    dr_norm, dly.mlp_conv_base, dr_conv_dyn, dr_conv_out,
                    dr_fp8 ? dr_conv_fp8 : nullptr, M_b);
            } else {
                for (int b = 0; b < B; ++b) {
                    const size_t t_off = static_cast<size_t>(b * M_b);
                    dflash2_conv_prepare_k<<<M_b, 256, 0, stream>>>(
                        dr_norm + t_off * 2048, dly.mlp_conv_base, dr_conv_dyn + t_off * 512,
                        dr_conv_out + t_off * 2048,
                        dr_fp8 ? (dr_conv_fp8 + t_off * 2048) : nullptr,
                        (dr_nvfp4 || dr_3bit) ? (dr_conv_h2 + t_off * 1024) : nullptr,
                        (dr_nvfp4 || dr_3bit) ? (dr_conv_sc + t_off) : nullptr,
                        M_b, conv_post);
                }
            }

            // 7. MLP Gate+Up + SwiGLU + Down ONCE for all M_tot!
            if (dr_3bit) {
                launch_dense_3bit_had32_bf16(dr_conv_h2, dly.w_gu_q3, dly.w_gu_s3, dr_gu,
                                             M_tot, 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048,
                                             Q4Plan::DRAFT_INTERMEDIATE, 2 * Q4Plan::DRAFT_INTERMEDIATE,
                                             dly.w_gu_ws2_3b[0], dly.w_gu_ws2_3b[1], dly.w_gu_ws2_3b[1], stream, dr_conv_sc);
                draft_swiglu_bf16_k<<<(M_tot * Q4Plan::DRAFT_INTERMEDIATE + 255) / 256, 256, 0, stream>>>(
                    dr_gu, nullptr, nullptr, M_tot, Q4Plan::DRAFT_INTERMEDIATE, dr_act_h2);
                launch_dense_3bit_had32_bf16(dr_act_h2, dly.w_dn_q3, dly.w_dn_s3, dr_sub_out,
                                             M_tot, 2048, Q4Plan::DRAFT_INTERMEDIATE, 2048, 2048,
                                             dly.w_dn_ws2_3b, dly.w_dn_ws2_3b, dly.w_dn_ws2_3b, stream, nullptr);
            } else if (dr_nvfp4) {
                launch_dense_nvfp4_u4_bf16(dr_conv_out, dly.w_gu_q, dly.w_gu_s, dr_gu,
                                           M_tot, 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048,
                                           Q4Plan::DRAFT_INTERMEDIATE, 2 * Q4Plan::DRAFT_INTERMEDIATE,
                                           dly.w_gu_ws2[0], dly.w_gu_ws2[1], dly.w_gu_ws2[1], stream, dr_conv_h2, dr_conv_sc);
                draft_swiglu_bf16_k<<<(M_tot * Q4Plan::DRAFT_INTERMEDIATE + 255) / 256, 256, 0, stream>>>(
                    dr_gu, dr_act, nullptr, M_tot, Q4Plan::DRAFT_INTERMEDIATE);
                prescale_bf16_to_h2_k<<<M_tot, 256, 0, stream>>>(dr_act, dr_act_h2, dr_act_sc, M_tot, Q4Plan::DRAFT_INTERMEDIATE);
                launch_dense_nvfp4_u4_bf16(dr_act, dly.w_dn_q, dly.w_dn_s, dr_sub_out,
                                           M_tot, 2048, Q4Plan::DRAFT_INTERMEDIATE, 2048, 2048,
                                           dly.w_dn_ws2, dly.w_dn_ws2, dly.w_dn_ws2, stream, dr_act_h2, dr_act_sc);
            } else if (dr_fp8) {
                lt.run(dly.w_gu_fp8, dr_conv_fp8, dr_gu, M_tot, 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048, dly.w_gu_fp8_s, stream);
                draft_swiglu_bf16_k<<<(M_tot * Q4Plan::DRAFT_INTERMEDIATE + 255) / 256, 256, 0, stream>>>(
                    dr_gu, nullptr, dr_act_fp8, M_tot, Q4Plan::DRAFT_INTERMEDIATE);
                lt.run(dly.w_dn_fp8, dr_act_fp8, dr_sub_out, M_tot, 2048, Q4Plan::DRAFT_INTERMEDIATE, dly.w_dn_fp8_s, stream);
            } else {
                lt.run_bf16(dly.w_gate_up, dr_conv_out, dr_gu, M_tot, 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048, stream);
                draft_swiglu_bf16_k<<<(M_tot * Q4Plan::DRAFT_INTERMEDIATE + 255) / 256, 256, 0, stream>>>(
                    dr_gu, dr_act, nullptr, M_tot, Q4Plan::DRAFT_INTERMEDIATE);
                lt.run_bf16(dly.w_down, dr_act, dr_sub_out, M_tot, 2048, Q4Plan::DRAFT_INTERMEDIATE, stream);
            }

            // 8. MLP Conv finish + Residual + Next Norm (zero-loop!)
            const __nv_bfloat16* next_nw = (dl + 1 < Q4Plan::DRAFT_NUM_LAYERS)
                ? drafter.layers[dl + 1].input_ln_w : drafter.norm_w;
            if (use_zero_loop) {
                q4_dflash2_conv_finish_res_norm_batched_k<<<dim3(M_b, B), 256, 0, stream>>>(
                    dr_sub_out, dly.mlp_conv_base, dr_conv_dyn, dr_x, next_nw, dr_norm, M_b, Q4Plan::RMS_NORM_EPS);
            } else {
                for (int b = 0; b < B; ++b) {
                    const size_t t_off = static_cast<size_t>(b * M_b);
                    dflash2_conv_finish_res_norm_k<<<M_b, 256, 0, stream>>>(
                        dr_sub_out + t_off * 2048, nullptr, dly.mlp_conv_base, dr_conv_dyn + t_off * 512,
                        dr_x + t_off * 2048, next_nw, dr_norm + t_off * 2048, M_b, Q4Plan::RMS_NORM_EPS);
                }
            }
        }

        // 9. Pack [B, 1..M_b-1] -> dr_x [B * K_b, 2048]
        const int BK = B * K_b;
        q4_batch_gather_pred_h_k<<<BK, 256, 0, stream>>>(dr_norm, dr_x, B, M_b);

        if (drafter.is_dspark16 && drafter.lm32k_fp8 != nullptr) {
            // Ultra-Fast Zero-Loop Batched ALDRISE Q4-DSpark-16 + WideEngram-56 + 8x L2-Broadcast INT8 DP4A Markov!
            const int V_sub = drafter.markov_vocab_size; // 32768 (batched FP8 TC drafter uses trained 32K head)
            const float temp0 = temps[0];
            const float inv_t = (temp0 > 0.0f) ? (1.0f / temp0) : 1.0f;
            const int64_t n_x = static_cast<int64_t>(BK) * 2048;
            q4_bf16_to_fp8_e4m3_k<<<static_cast<int>((n_x / 8 + 255) / 256), 256, 0, stream>>>(dr_x, dr_x_fp8, n_x);
            lt.run(drafter.lm32k_fp8, dr_x_fp8, d_ds_base_bf16, BK, V_sub, 2048, drafter.lm32k_fp8_s, stream);

            if (BK > 16) {
                lt.run_bf16_f32(drafter.sel_hidden_proj, dr_x, d_ds_hp, BK, 256, 2048, stream);
                if (drafter.has_engram56) {
                    lt.run_bf16_f32(drafter.eng_q_proj,    dr_x, d_ds_q34, BK, 64, 2048, stream);
                    lt.run_bf16_f32(drafter.eng_q_proj_56, dr_x, d_ds_q56, BK, 64, 2048, stream);
                }
            } else {
                q4_dspark_prep_slot_projs_k<<<dim3(BK, drafter.has_engram56 ? 384 : 256), 128, 0, stream>>>(
                    dr_x, drafter.sel_hidden_proj,
                    drafter.has_engram56 ? drafter.eng_q_proj : nullptr,
                    drafter.has_engram56 ? drafter.eng_q_proj_56 : nullptr,
                    d_ds_hp,
                    drafter.has_engram56 ? d_ds_q34 : nullptr,
                    drafter.has_engram56 ? d_ds_q56 : nullptr,
                    BK);
            }

            const int b_grps = (B + 7) / 8;
            const bool use_fp8_mk_tc = (B > 8 && drafter.sel_succ_fp8 != nullptr);
            for (int j = 0; j < K_b; ++j) {
                q4_dspark_engram56_markov_vec_batched_k<<<B, 256, 0, stream>>>(
                    d_ds_hp,
                    drafter.has_engram56 ? d_ds_q34 : nullptr,
                    drafter.has_engram56 ? d_ds_q56 : nullptr,
                    drafter.sel_pred_cb,
                    drafter.has_engram56 ? drafter.eng_tables[0] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[1] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[2] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[3] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[4] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[5] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[6] : nullptr,
                    drafter.has_engram56 ? drafter.eng_tables[7] : nullptr,
                    drafter.has_engram56 ? drafter.eng_k_proj : nullptr,
                    drafter.has_engram56 ? drafter.eng_k_proj_56 : nullptr,
                    drafter.eng_gate_scale, drafter.eng_gate_bias,
                    drafter.eng_gate_scale_56, drafter.eng_gate_bias_56,
                    drafter.engram_slots_34, drafter.engram_slots_56,
                    d_ds_hist_init, d_ds_hist_cur, d_ds_ei8,
                    use_fp8_mk_tc ? d_ds_efp8 : nullptr, d_ds_esc, j, K_b);

                if (use_fp8_mk_tc) {
                    lt.run(drafter.sel_succ_fp8, d_ds_efp8, d_ds_mk_bf16, B, V_sub, 256, 1.0f, stream);
                    q4_dspark_add_base_topk_batched_k<<<dim3(128, B), 128, 0, stream>>>(
                        d_ds_base_bf16, d_ds_mk_bf16, drafter.sel_succ_sc, d_ds_esc,
                        d_ds_blk_ids, d_ds_blk_vals, d_ds_blk_max, d_ds_blk_sum,
                        B, j, K_b, V_sub, inv_t, d_hm_b);
                } else {
                    q4_dspark_dp4a_score_topk_batched_k<<<dim3(128, b_grps), 128, 0, stream>>>(
                        d_ds_base_bf16, drafter.sel_succ_i8, drafter.sel_succ_sc,
                        d_ds_ei8, d_ds_esc,
                        d_ds_blk_ids, d_ds_blk_vals, d_ds_blk_max, d_ds_blk_sum,
                        B, j, K_b, V_sub, inv_t, d_hm_b);
                }

                q4_dspark_topk_reduce_batched_k<<<B, 128, 0, stream>>>(
                    d_hm_b, d_ds_blk_ids, d_ds_blk_vals, d_ds_blk_max, d_ds_blk_sum,
                    drafter.d_sub_ids, d_ds_hist_cur,
                    d_tok_ids, d_tok_reach,
                    d_b_draft_toks, d_b_q_ids, d_b_q_probs, d_b_q_lens,
                    j, M_b, 16, temp0, seeds[0]);
            }
            return;
        }

        // Legacy RadixArk DFlash2 head
        enqueue_lm_head(dr_x, BK, LmHeadMode::EXACT, true, false);
        const int K_cand = drafter.selector_top_k; // 16
        const int sel_rank = drafter.selector_rank; // 256
        for (int b = 0; b < B; ++b) {
            const int k_off = b * K_b;
            dflash2_extract_top16_k<<<K_b, 128, 0, stream>>>(
                lm_top32_dist_ptr() + static_cast<size_t>(k_off) * 32, K_b, K_cand, tp_size, dr_cand_ids, dr_cand_unary, BK);
            dflash2_sel_hproj_k<<<(sel_rank + 7) / 8, 256, 0, stream>>>(
                dr_x + static_cast<size_t>(k_off) * 2048, drafter.sel_hidden_proj, dr_hproj, K_b, sel_rank);
            dflash2_bigram_score_k<<<1 + (K_b - 1) * K_cand, 256, 0, stream>>>(
                d_hm_b + b, dr_hproj, drafter.sel_pred_cb, drafter.sel_succ_cb,
                dr_cand_ids, dr_cand_unary, dr_edge_lprobs, K_b, K_cand, sel_rank, temps[b]);
            dflash2_linear_select_k<<<1, 32, 0, stream>>>(
                d_hm_b + b, dr_cand_ids, dr_edge_lprobs, K_b, K_cand, temps[b], seeds[b],
                d_draft_toks, d_q_ids, d_q_probs, d_q_lens, d_dr_top1_probs, nullptr, 0.0f, 3);
            q4_batch_pack_stream_drafts_k<<<1, 32, 0, stream>>>(
                0, d_hm_b, d_draft_toks, d_dr_top1_probs, d_q_ids, d_q_probs, d_q_lens,
                d_tok_ids, d_tok_reach, d_b_draft_toks, d_b_q_ids, d_b_q_probs, d_b_q_lens,
                b, M_b, copy_qs[b]);
        }
    }

    void run_drafter_batch_graphed(
        int B, int M_b, const int* slot_ids, const float* temps, const uint64_t* seeds, const int* copy_qs
    ) {
        if (!use_cuda_graph) {
            enqueue_drafter_batch(B, M_b, slot_ids, temps, seeds, copy_qs);
            return;
        }
        const bool use_zero_loop = (B * M_b > 24) || drafter.is_dspark16;
        const bool is_ds16 = (drafter.is_dspark16 && drafter.lm32k_fp8 != nullptr);
        uint64_t thash = 1469598103934665603ull;
        for (int b = 0; b < B; ++b) {
            uint32_t tb = 0;
            if (!is_ds16) memcpy(&tb, &temps[b], 4);
            thash ^= static_cast<uint64_t>(tb)
                   | (static_cast<uint64_t>(copy_qs[b] & 1) << 32)
                   | (use_zero_loop ? 0ull : (static_cast<uint64_t>(slot_ids[b] & 0xFF) << 40));
            thash *= 1099511628211ull;
        }
        uint64_t key = (1ull << 63)
                     | (static_cast<uint64_t>(B & 0x7F) << 56)
                     | (static_cast<uint64_t>(M_b & 0x1F) << 51)
                     | (thash & 0x0007FFFFFFFFFFFFull);
        auto it = drafter_graphs.find(key);
        if (it == drafter_graphs.end()) {
            enqueue_drafter_batch(B, M_b, slot_ids, temps, seeds, copy_qs);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            drafter_graphs.emplace(key, CapturedGraph{});
            return;
        }
        if (it->second.exec == nullptr) {
            CapturedGraph cg{};
            ENG_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue_drafter_batch(B, M_b, slot_ids, temps, seeds, copy_qs);
            ENG_CUDA_CHECK(cudaStreamEndCapture(stream, &cg.graph));
            ENG_CUDA_CHECK(cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
            it->second = cg;
        }
        static const int s_l2_pin_drb = []() { const char* e = getenv("Q4_L2_PIN"); return e ? atoi(e) : 0; }();
        if (s_l2_pin_drb == 1 && drafter.loaded && drafter.is_dspark16 && drafter.sel_succ_i8 != nullptr) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = drafter.sel_succ_i8;
            attr.accessPolicyWindow.num_bytes = std::min<size_t>(16ull * 1024 * 1024, 16384ull * 512ull);
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
            cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        ENG_CUDA_CHECK(cudaGraphLaunch(it->second.exec, stream));
    }

    // ---- Main Generation Loop (Prefill + M=1 AR OR DFlash2 Linear/UBTree + Dual-SAM!) ----
    using TokenCallback = void(*)(int32_t tok, void* ctx);
    using AbortCallback = bool(*)(void* ctx);

    GenResult generate(
        const std::vector<int32_t>& prompt_ids,
        int max_tokens,
        const SamplingParams& sp,
        int eos_id = Q4Plan::EOS_TOKEN_ID,
        bool reset_state = true,
        TokenCallback cb = nullptr,
        void* cb_ctx = nullptr,
        AbortCallback abort_cb = nullptr
    ) {
        GenResult res{};
        res.prompt_tokens = static_cast<int>(prompt_ids.size());
        if (prompt_ids.empty() || static_cast<int>(prompt_ids.size()) >= max_ctx || max_tokens <= 0) return res;
        max_tokens = std::min(max_tokens, max_ctx - static_cast<int>(prompt_ids.size()));

        auto check_abort_lockstep = [&]() -> bool {
            if (tp_size == 2) {
                int32_t ab = (rank == 0 && abort_cb && abort_cb(cb_ctx)) ? 1 : 0;
                if (!ctrl_bus.bcast_i32(ab)) return true;
                return ab != 0;
            }
            return (abort_cb && abort_cb(cb_ctx));
        };

        const bool is_stoch = (sp.temperature > 0.0f);
        auto t_prefill_start = std::chrono::steady_clock::now();

        const int P = static_cast<int>(prompt_ids.size());
        int off = 0;
        if (reset_state) {
            res.prefix_queries = P;
            int restored_pos = 0;
            if (find_and_restore_prefix(prompt_ids, restored_pos)) {
                off = restored_pos;
                res.prefix_hits = restored_pos;
            }
        }

        // 1. Chunked Prefill (Stage 3B: up to ENG_MAX_PREFILL_CHUNK = 2048 tokens per chunk!)
        //    When prefix caching is enabled for prompts > 32 tok, split cleanly at BOTH:
        //      (a) the last chat turn / system-prompt `<|im_end|>` boundary (`sys_snap_pos`), so subsequent turns
        //          sharing the same system prompt hit ~99.7% of tokens (<40 ms warm TTFT!), AND
        //      (b) P - 1 so exact repeated prompts get a 100% GPU-D2D snapshot hit + graphed M=1 (~12 ms warm TTFT!).
        const bool do_p_minus_1_snap = prefix_cache.enabled && debug_dump_dir.empty() && (P > 32);
        int sys_snap_pos = 0;
        if (do_p_minus_1_snap && P > 64) {
            // Find second-to-last `<|im_end|>` (248046) — end of system prompt or previous assistant turn!
            int seen = 0;
            for (int idx = P - 2; idx >= 64; --idx) {
                if (prompt_ids[idx] == 248046) {
                    if (++seen == 2) {
                        int cut = idx + 1;
                        if (cut < P - 1 && prompt_ids[cut] == 198) cut++;
                        if (cut > off && cut < P - 1) sys_snap_pos = cut;
                        break;
                    }
                }
            }
        }
        const int pf_c_align = std::max(512, std::min(ENG_MAX_PREFILL_CHUNK, prefill_chunk));
        const int base_snap_stride = std::max(prefix_cache.snap_stride, pf_c_align);
        const int eff_snap_stride = (P >= 8192)
            ? std::max(base_snap_stride, ((P + pf_c_align - 1) / pf_c_align) * pf_c_align)
            : prefix_cache.snap_stride;
        int last_snap_pos = prefix_cache.snaps.empty() ? 0 : prefix_cache.snaps.back()->pos;
        int32_t first_tok = 0;
        int pf_chunk_idx = 0;
        bool aborted_early = false;
        while (off < P) {
            if (pf_chunk_idx > 0 && ((tp_size == 1) || (pf_chunk_idx & 3) == 0)) {
                if (check_abort_lockstep()) { aborted_early = true; break; }
            }
            ++pf_chunk_idx;
            const int next_snap_pos = std::min(P - 1, last_snap_pos + eff_snap_stride);
            int chunk = 0;
            if (sys_snap_pos > 0 && off < sys_snap_pos) {
                chunk = std::min(std::min(ENG_MAX_PREFILL_CHUNK, prefill_chunk), sys_snap_pos - off);
            } else if (do_p_minus_1_snap && off < P - 1) {
                int cap_end = (next_snap_pos > cur_pos) ? next_snap_pos : (P - 1);
                chunk = std::min(std::min(ENG_MAX_PREFILL_CHUNK, prefill_chunk), cap_end - off);
            } else {
                chunk = std::min(std::min(ENG_MAX_PREFILL_CHUNK, prefill_chunk), P - off);
            }
            const bool is_last_chunk = (off + chunk == P);
            q4_set_i32_k<<<1, 1, 0, stream>>>(d_pos_base, cur_pos);
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, prompt_ids.data() + off, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

            const int chunk_end = cur_pos + chunk;
            const bool need_dr_ctx = drafter.loaded && (
                (chunk_end > P - ENG_DR_RING_CAP) ||
                (do_p_minus_1_snap && chunk_end > next_snap_pos - ENG_DR_RING_CAP) ||
                (sys_snap_pos > 0 && cur_pos < sys_snap_pos && chunk_end > sys_snap_pos - ENG_DR_RING_CAP));

            const bool is_qsa = ((cur_pos + chunk) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
            const bool do_dump = is_last_chunk && !debug_dump_dir.empty();
            if (((chunk == 1 && is_last_chunk) ||
                 (chunk == pf_c_align && !is_last_chunk && !need_dr_ctx) ||
                 (chunk == pf_c_align - 1 && !is_last_chunk)) &&
                !do_dump && use_cuda_graph) {
                run_target_step_graphed(chunk, true, is_qsa, false, need_dr_ctx, sp, is_last_chunk && is_stoch, 0, is_last_chunk);
            } else {
                enqueue_target_forward(chunk, true, is_qsa, false, need_dr_ctx, is_last_chunk,
                                       is_last_chunk && is_stoch, sp.lm_mode, do_dump);
            }

            if (drafter.loaded) {
                if (need_dr_ctx) enqueue_drafter_store_ctx_kv(chunk, cur_pos);
                dr_ctx_pos = cur_pos + chunk;
            }
            if (prefix_cache.enabled && debug_dump_dir.empty()) {
                prefix_cache.cached_tokens.insert(prefix_cache.cached_tokens.end(),
                                                  prompt_ids.begin() + off, prompt_ids.begin() + off + chunk);
            }
            cur_pos += chunk;
            off += chunk;

            if (do_p_minus_1_snap && !is_last_chunk &&
                (off == P - 1 || (sys_snap_pos > 0 && off == sys_snap_pos) || (cur_pos - last_snap_pos >= eff_snap_stride))) {
                save_prefix_snapshot(cur_pos, false);
                last_snap_pos = cur_pos;
            }

            if (is_last_chunk) {
                if (!is_stoch) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(&h_pin->top1_p[0], d_top1_packed, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    first_tok = static_cast<int32_t>(h_pin->top1_p[0] & 0xFFFFFFFFull);
                } else {
                    bool pf_in_think = false;
                    for (size_t pi = prompt_ids.size(); pi > 0; --pi) {
                        const int32_t ptok = prompt_ids[pi - 1];
                        if (ptok == 248068) { pf_in_think = true; break; }
                        if (ptok == 248069 || ptok == 248045) { pf_in_think = false; break; }
                    }
                    const float pf_temp = resolve_phase_temp(sp.temperature, pf_in_think, false, 0);
                    gpu_build_dist_top96_k<<<1, 128, 0, stream>>>(
                        lm_top32_dist_ptr(), 1, pf_temp, sp.top_k, sp.top_p,
                        d_p_ids, d_p_probs, d_p_lens, d_p_logits, d_p_ent,
                        1, sp.seed, 0ull, 1, d_vout, nullptr, nullptr, nullptr, tp_size);
                    ENG_CUDA_CHECK(cudaMemcpyAsync(&h_pin->vout[0], d_vout, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    first_tok = h_pin->vout[0];
                }
            }
        }

        auto t_prefill_end = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
        if (aborted_early) return res;

        // Feed prompt + first_tok into history & Session-TAGE if enabled
        std::vector<int32_t> history = prompt_ids;
        res.generated_ids.push_back(first_tok);
        history.push_back(first_tok);
        if (cb) cb(first_tok, cb_ctx);

        if (max_tokens <= 1 || first_tok == eos_id || cur_pos >= max_ctx) {
            if (prefix_cache.enabled && debug_dump_dir.empty() && cur_pos >= Q4PrefixCache::ARCHIVE_MIN_POS) {
                save_prefix_snapshot(cur_pos);
            }
            return res;
        }

        // Stage 2C: Ingest prompt + first_tok into Session-TAGE (<0.05 ms on 15K!)
        if (enable_session_tage && d_tage_tbl) {
            ENG_CUDA_CHECK(cudaMemsetAsync(d_tage_tbl, 0, ENG_TAGE_TOTAL_SLOTS * sizeof(SessionTageSlot), stream));
            if (history.size() > tage_ingest_cap) {
                if (d_tage_ingest_buf) cudaFree(d_tage_ingest_buf);
                tage_ingest_cap = std::max<size_t>(history.size(), 32768);
                ENG_CUDA_CHECK(cudaMalloc(&d_tage_ingest_buf, tage_ingest_cap * sizeof(int32_t)));
            }
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_tage_ingest_buf, history.data(), history.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            session_tage_ingest_k<<<64, 128, 0, stream>>>(
                d_tage_tbl, d_tage_ingest_buf, static_cast<int>(history.size()), 1, 0u, 2u);
        }

        // Stage 2C: Exact v32 Live Context Tracker (code fence / raw code / inline backtick / <think> / anti-loop)
        const bool want_code_moe = has_code_moe_cfg();
        const bool want_code_fence_trk = want_code_moe || (temp_code >= 0.0f);
        bool j_in_think = false;
        bool j_in_code_fence = false;
        bool j_in_inline_code = false;
        bool j_in_raw_code = false;
        bool j_at_line_start = true;
        int  j_blank_line_cnt = 0;
        int  j_anti_loop_lock = 0;
        int  j_soft_loop_lock = 0;
        int  j_thermal_kick_rem = 0;
        int  j_thermal_kick_cd  = 0;
        int  think_toks_cur = 0;
        int  think_breaks_cnt = 0;
        int  post_think_toks = 0;
        int  post_cycle_breaks = 0;
        int  j_post_escape_rem = 0;
        int  j_post_escape_cd  = 0;
        for (size_t pi = prompt_ids.size(); pi > 0; --pi) {
            const int32_t ptok = prompt_ids[pi - 1];
            if (ptok == 248068) { j_in_think = true; break; }
            if (ptok == 248069 || ptok == 248045) { j_in_think = false; break; }
        }
        auto j_track_tok = [&](int32_t tk) {
            if (tk == 248068) {
                j_in_think = true; think_toks_cur = 0; post_think_toks = 0;
                j_in_raw_code = false; j_in_inline_code = false;
                j_at_line_start = true; j_blank_line_cnt = 0;
            } else if (tk == 248069) {
                j_in_think = false; think_toks_cur = 0; post_think_toks = 0;
                j_in_code_fence = false; j_in_inline_code = false;
                j_in_raw_code = false; j_at_line_start = true; j_blank_line_cnt = 0;
            } else {
                if (j_in_think) think_toks_cur++;
                else post_think_toks++;
            }
            if (tk == 248068 || tk == 248069) {
                // handled above
            } else if (!h_tok_safety_lut.empty() && tk >= 0 && tk < static_cast<int32_t>(h_tok_safety_lut.size())) {
                const uint8_t fl = h_tok_safety_lut[tk];
                if (fl & 0x80u) {
                    j_in_code_fence = !j_in_code_fence;
                    j_in_inline_code = false;
                    j_in_raw_code = false;
                } else if ((fl & 0x40u) && !j_in_code_fence) {
                    j_in_inline_code = !j_in_inline_code;
                }
                if (fl & 0x20u) j_in_inline_code = false;
                if (judge_lut_ver >= 6 && judge_code_strict) {
                    if (!j_in_think && !j_in_code_fence && j_at_line_start && (fl & 0x10u)) {
                        j_in_raw_code = true;
                    }
                    if (fl & 0x20u) {
                        j_at_line_start = true;
                        if (!(fl & 0x80u) && !(fl & 0x40u)) {
                            const bool is_dbl_nl = (tk == 271 || tk == 845 || tk == 987 || tk == 1358 || tk == 4558);
                            j_blank_line_cnt += is_dbl_nl ? 2 : 1;
                        }
                    } else {
                        j_at_line_start = false;
                        if (j_in_raw_code && j_blank_line_cnt >= 2 && ((fl & 3u) == 2u) && !(fl & 0x10u)) {
                            j_in_raw_code = false;
                        }
                        j_blank_line_cnt = 0;
                    }
                }
            } else if (want_code_fence_trk && (tk == 52451 || tk == 71093)) {
                j_in_code_fence = !j_in_code_fence;
                j_in_inline_code = false;
                j_in_raw_code = false;
            }
        };
        j_track_tok(first_tok);
        bool gen_seen_initialized = false;
        if (sp.presence_penalty != 0.0f) {
            ENG_CUDA_CHECK(cudaMemsetAsync(d_gen_seen, 0, Q4Plan::VOCAB_SIZE, stream));
            q4_mark_seen_tok_k<<<1, 1, 0, stream>>>(d_gen_seen, first_tok);
            gen_seen_initialized = true;
        }

        auto t_decode_start = std::chrono::steady_clock::now();
        int32_t anchor = first_tok;
        uint64_t step_idx = 1;
        float frustum_ema = 2.5f;
        int sam_last_acc = 128;

        // Wave B/C: Zero-Syscall Prompt-Only Host-RAM Structural N-Gram Hybrid Drafter (MM=3..5, env Q4_NGRAM_DRAFT=1)
        static const int s_ngram_draft = []() { const char* e = getenv("Q4_NGRAM_DRAFT"); return e ? atoi(e) : 1; }();
        static const int s_ngram_min_mm = []() { const char* e = getenv("Q4_NGRAM_MIN_MM"); return e ? std::max(3, std::min(5, atoi(e))) : 3; }();
        static const int s_step_prof = []() { const char* e = getenv("Q4_STEP_PROF"); return e ? atoi(e) : 0; }();
        static const int s_conf_m = []() { const char* e = getenv("Q4_CONF_M"); return e ? atoi(e) : 1; }();
        static const float s_conf_scale = []() { const char* e = getenv("Q4_CONF_SCALE"); return e ? static_cast<float>(atof(e)) : 0.92f; }();
        static const float s_conf_gamma = []() { const char* e = getenv("Q4_CONF_GAMMA"); return e ? static_cast<float>(atof(e)) : 0.92f; }();
        static const bool s_conf_custom_sg = []() { return getenv("Q4_CONF_SCALE") != nullptr || getenv("Q4_CONF_GAMMA") != nullptr; }();
        static const int s_conf_min_m = []() { const char* e = getenv("Q4_CONF_MIN_M"); return e ? std::max(2, std::min(16, atoi(e))) : 3; }();
        static const int s_conf_max_m = []() { const char* e = getenv("Q4_CONF_MAX_M"); return e ? std::max(2, std::min(16, atoi(e))) : 16; }();
        static const int s_conf_set = []() { const char* e = getenv("Q4_CONF_SET"); return e ? atoi(e) : 0; }();
        static const bool s_think_loop_break = []() { const char* e = getenv("Q4_THINK_LOOP_BREAK"); return !e || e[0] != '0'; }();
        static const int  s_max_think_toks   = []() { const char* e = getenv("Q4_MAX_THINK_TOKS"); return e ? atoi(e) : 12288; }();
        static const int  s_min_think_break  = []() { const char* e = getenv("Q4_MIN_THINK_BREAK"); return e ? std::max(128, atoi(e)) : 640; }();
        static const bool s_post_loop_break  = []() { const char* e = getenv("Q4_POST_LOOP_BREAK"); return !e || e[0] != '0'; }();
        auto hash_4gram = [](int32_t a, int32_t b, int32_t c, int32_t d) -> uint64_t {
            uint64_t h = 0x9e3779b97f4a7c15ull;
            auto mix = [&](int32_t v) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(v)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                h ^= (h >> 30); h *= 0xbf58476d1ce4e5b9ull;
                h ^= (h >> 27); h *= 0x94d049bb133111ebull;
                h ^= (h >> 31);
            };
            mix(a); mix(b); mix(c); mix(d);
            return h;
        };
        auto detect_think_loop = [&]() -> const char* {
            if (!s_think_loop_break || !j_in_think || think_breaks_cnt >= 2) return nullptr;
            if (s_max_think_toks > 0 && think_toks_cur >= s_max_think_toks) return "max_think_cap";
            if (think_toks_cur < s_min_think_break) return nullptr;
            const int gn = static_cast<int>(res.generated_ids.size());
            const int W = std::min({think_toks_cur, gn, 384});
            if (W < 256) return nullptr;
            const int32_t* w = res.generated_ids.data() + (gn - W);
            uint64_t h4[384];
            int n_g = 0;
            for (int i = 0; i <= W - 4; ++i) {
                const int32_t a = w[i], b = w[i + 1], c = w[i + 2], d = w[i + 3];
                if (a == b && b == c && c == d) continue;
                h4[n_g++] = hash_4gram(a, b, c, d);
            }
            if (n_g < 64) return nullptr;
            std::sort(h4, h4 + n_g);
            int max4 = 1, rep_pos = 0, uniq4 = 0;
            for (int i = 0; i < n_g; ) {
                int j = i + 1;
                while (j < n_g && h4[j] == h4[i]) ++j;
                ++uniq4;
                const int cnt = j - i;
                if (cnt > max4) max4 = cnt;
                if (cnt >= 3) rep_pos += cnt;
                i = j;
            }
            // H1 Fix: Legitimate reasoning mentioning a multi-token filename/symbol 12x has uniq4/n_g > 0.70;
            // real deliberation loops exhibit collapsed 4-gram diversity (< 58% unique across W=384 tokens)!
            if (max4 >= 12 && uniq4 * 100 < n_g * 58) return "tight_4g";
            if (max4 >= 6 && rep_pos * 100 >= W * 50) return "cycle_4g";
            if (W >= 256) {
                uint64_t h2[256];
                const int32_t* w2 = res.generated_ids.data() + (gn - 256);
                for (int i = 0; i <= 256 - 4; ++i) {
                    h2[i] = hash_4gram(w2[i], w2[i + 1], w2[i + 2], w2[i + 3]);
                }
                std::sort(h2, h2 + 253);
                const int uniq256 = static_cast<int>(std::unique(h2, h2 + 253) - h2);
                if (uniq256 < 88) return "low_uniq";
            }
            return nullptr;
        };
        auto detect_post_think_cycle = [&]() -> const char* {
            if (!s_post_loop_break || j_in_think || !is_stoch || post_think_toks < 2048) return nullptr;
            const int gn = static_cast<int>(res.generated_ids.size());
            const int W = std::min({post_think_toks, gn, 1536});
            if (W < 1536) return nullptr;
            const int32_t* w = res.generated_ids.data() + (gn - W);
            // 1) Exact 24-token block repeating >= 16 times across 1,536 consecutive post-think tokens
            //    (allows legitimate 2D game tilemaps / LUTs up to ~1.5K tokens without false triggers!)
            int c24 = 0;
            const int32_t* t24 = w + (W - 24);
            for (int i = 0; i <= W - 48; ++i) {
                if (w[i] == t24[0] && w[i + 23] == t24[23] && memcmp(w + i, t24, 24 * sizeof(int32_t)) == 0) {
                    if (++c24 >= 15) return "exact_24g_x16";
                }
            }
            // 2) Sustained <10% unique 4-grams across 1,536 consecutive post-think tokens (<150 unique out of 1,533)
            uint64_t h15[1536];
            for (int i = 0; i <= 1536 - 4; ++i) {
                h15[i] = hash_4gram(w[i], w[i + 1], w[i + 2], w[i + 3]);
            }
            std::sort(h15, h15 + 1533);
            const int uniq1536 = static_cast<int>(std::unique(h15, h15 + 1533) - h15);
            if (uniq1536 < 150) return "low_uniq_post1536";
            return nullptr;
        };
        if (s_ngram_draft > 0) {
            ngram_dr.reset();
            ngram_dr.ingest(history, prompt_ids.size());
        }
        std::vector<int32_t> pending_emit;
        pending_emit.reserve(ENG_MAX_SPEC_M);
        double prof_prep_ms = 0.0, prof_sync_ms = 0.0, prof_post_ms = 0.0, prof_cb_ms = 0.0;
        int prof_steps = 0, prof_ng_byp = 0, prof_ng_blend = 0;
        int prof_m_hist[17] = {0};
        long long prof_m_sum = 0;

        // 2. Decode Loop: M=1 AR OR 5L GQA-8 DFlash2 (Linear or UBTree + Dual-SAM + N-Gram Hybrid + Zero-Bubble IPC!)
        while (static_cast<int>(res.generated_ids.size()) < max_tokens && cur_pos < max_ctx) {
            if ((tp_size == 1 && abort_cb && abort_cb(cb_ctx)) ||
                (tp_size == 2 && (step_idx & 7ull) == 0ull && check_abort_lockstep())) {
                aborted_early = true;
                break;
            }
            const int rem_ctx_slots = max_ctx - cur_pos;
            if (!drafter.loaded || rem_ctx_slots <= 2) {
                if (drafter.loaded && c1_pend_L > 0) flush_c1_pending_gdn();
                // ---- M=1 Autoregressive Decode (also handles the final <=2 KV slots right up to max_ctx!) ----
                h_pin->pos_base = cur_pos;
                h_pin->tok_ids[0] = anchor;
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_pos_base, &h_pin->pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &h_pin->tok_ids[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));

                const bool is_qsa = ((cur_pos + 1) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
                run_target_step_graphed(1, true, is_qsa, false, false, sp, is_stoch, 0);

                int32_t nxt = 0;
                if (!is_stoch) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(&h_pin->top1_p[0], d_top1_packed, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    nxt = static_cast<int32_t>(h_pin->top1_p[0] & 0xFFFFFFFFull);
                } else {
                    const float ar_temp = resolve_phase_temp(sp.temperature, j_in_think, j_in_code_fence, j_thermal_kick_rem);
                    gpu_build_dist_top96_k<<<1, 128, 0, stream>>>(
                        lm_top32_dist_ptr(), 1, ar_temp, sp.top_k, sp.top_p,
                        d_p_ids, d_p_probs, d_p_lens, d_p_logits, d_p_ent,
                        1, sp.seed, step_idx, 1, d_vout, nullptr, nullptr, nullptr, tp_size,
                        sp.presence_penalty, (sp.presence_penalty != 0.0f) ? d_gen_seen : nullptr);
                    ENG_CUDA_CHECK(cudaMemcpyAsync(&h_pin->vout[0], d_vout, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    nxt = h_pin->vout[0];
                    if (sp.presence_penalty != 0.0f) {
                        q4_mark_seen_tok_k<<<1, 1, 0, stream>>>(d_gen_seen, nxt);
                    }
                }
                if (prefix_cache.enabled && debug_dump_dir.empty()) {
                    prefix_cache.cached_tokens.push_back(anchor);
                }
                cur_pos += 1;
                res.decode_steps++;
                step_idx++;
                res.generated_ids.push_back(nxt);
                history.push_back(nxt);
                j_track_tok(nxt);
                if (cb) cb(nxt, cb_ctx);
                if (nxt == eos_id) break;
                anchor = nxt;
                if (const char* brk_why = detect_think_loop()) {
                    if (static_cast<int>(res.generated_ids.size()) < max_tokens && cur_pos + ENG_MAX_SPEC_M < max_ctx) {
                        const int prev_think_toks = think_toks_cur;
                        h_pin->pos_base = cur_pos;
                        h_pin->tok_ids[0] = anchor;
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_pos_base, &h_pin->pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &h_pin->tok_ids[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        const bool is_qsa_brk = ((cur_pos + 1) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
                        enqueue_target_forward(1, true, is_qsa_brk, false, false, false, false, sp.lm_mode, false, 0);
                        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (prefix_cache.enabled && debug_dump_dir.empty()) {
                            prefix_cache.cached_tokens.push_back(anchor);
                        }
                        cur_pos += 1;
                        constexpr int32_t kThinkEndId = 248069;
                        res.generated_ids.push_back(kThinkEndId);
                        history.push_back(kThinkEndId);
                        j_track_tok(kThinkEndId);
                        think_breaks_cnt++;
                        if (sp.presence_penalty != 0.0f) {
                            q4_mark_seen_tok_k<<<1, 1, 0, stream>>>(d_gen_seen, kThinkEndId);
                        }
                        if (cb) cb(kThinkEndId, cb_ctx);
                        fprintf(stderr, "[q4_think_guard] AR broke deliberation loop after %d think tokens (reason=%s, pos=%d) -> emitted </think>\n",
                                prev_think_toks, brk_why, cur_pos);
                        anchor = kThinkEndId;
                    }
                }
            } else {
                // ---- 5L GQA-8 DFlash2 / ALDRISE Q4-DSpark-16 Speculative Decode ----
                const bool use_tree = is_tree_mode();
                const int t_kind = tree_kind_code();
                int bs = drafter.block_size; // 8 (RadixArk) or 16 (Q4-DSpark-16)
                int dyn_m = spec_m;
                if (drafter.is_dspark16) {
                    if (adaptive_m) {
                        const int want_m = (frustum_ema < adaptive_m_tlo) ? adaptive_m_lo
                                         : ((frustum_ema < adaptive_m_thi) ? adaptive_m_mid : adaptive_m_hi);
                        dyn_m = std::max(3, std::min(16, want_m));
                        bs = use_tree ? std::max(3, dyn_m - ((dyn_m >= 8) ? 2 : 1)) : dyn_m;
                    } else if (dspark_bs > 0) {
                        bs = std::max(2, std::min(16, dspark_bs));
                    } else if (use_tree && spec_m <= bs) {
                        bs = std::max(2, spec_m - 4); // e.g. --tree-m 12 -> bs=8 (4 forks), --tree-m 16 -> bs=12 (4 forks!)
                    }
                }
                bs = std::min(bs, rem_ctx_slots);
                const int M_step = std::min(rem_ctx_slots, use_tree ? std::min(ENG_MAX_TREE_M, std::max(bs, dyn_m)) : bs);
                const int K_step = M_step - 1;

                // Decoupled Multi-N-Gram Anti-Loop Guard (<300 ns CPU):
                //   - Check ONLY generated tokens (res.generated_ids), NEVER prompt tokens (fixes Dual-SAM false lockout on code edits!)
                //   - Hard 12-gram (or 2x 8-gram) lock inside generated output catches genuine loops without firing on C++ keywords!
                bool step_hard_loop_hit = false;
                bool step_soft_loop_hit = false;
                if ((enable_sam || enable_session_tage || d_tok_safety_lut || want_code_moe || sp.soft_beta > 1.0f || thermal_kick_temp > 0.0f) && res.generated_ids.size() >= 16) {
                    const auto& gids = res.generated_ids;
                    const size_t gn = gids.size();
                    bool hard_loop_hit = false;
                    bool soft_loop_hit = false;
                    if (gn >= 24) {
                        const size_t lo12 = (gn > 2048) ? (gn - 2048) : 0;
                        int c8 = 0;
                        for (size_t i = lo12; i + 12 < gn; ++i) {
                            bool eq8 = (gids[i] == gids[gn - 8] && gids[i + 1] == gids[gn - 7] &&
                                        gids[i + 2] == gids[gn - 6] && gids[i + 3] == gids[gn - 5] &&
                                        gids[i + 4] == gids[gn - 4] && gids[i + 5] == gids[gn - 3] &&
                                        gids[i + 6] == gids[gn - 2] && gids[i + 7] == gids[gn - 1]);
                            if (eq8 && ++c8 >= 2) { hard_loop_hit = true; break; }
                            if (gids[i] == gids[gn - 12] && gids[i + 1] == gids[gn - 11] &&
                                gids[i + 2] == gids[gn - 10] && gids[i + 3] == gids[gn - 9] &&
                                gids[i + 4] == gids[gn - 8]  && gids[i + 5] == gids[gn - 7] &&
                                gids[i + 6] == gids[gn - 6]  && gids[i + 7] == gids[gn - 5] &&
                                gids[i + 8] == gids[gn - 4]  && gids[i + 9] == gids[gn - 3] &&
                                gids[i + 10] == gids[gn - 2] && gids[i + 11] == gids[gn - 1]) {
                                hard_loop_hit = true;
                                break;
                            }
                        }
                    }
                    if (!hard_loop_hit) {
                        int c4 = 0, c3 = 0, c2 = 0;
                        const size_t lo4 = (gn > 84) ? (gn - 84) : 0;
                        const size_t lo3 = (gn > 67) ? (gn - 67) : 0;
                        const size_t lo2 = (gn > 50) ? (gn - 50) : 0;
                        for (size_t i = lo4; i + 4 < gn; ++i) {
                            if (gids[i] == gids[gn - 4] && gids[i + 1] == gids[gn - 3] &&
                                gids[i + 2] == gids[gn - 2] && gids[i + 3] == gids[gn - 1]) {
                                if (++c4 >= 3) { soft_loop_hit = true; break; }
                            }
                        }
                        if (!soft_loop_hit) {
                            for (size_t i = lo3; i + 3 < gn; ++i) {
                                if (gids[i] == gids[gn - 3] && gids[i + 1] == gids[gn - 2] &&
                                    gids[i + 2] == gids[gn - 1]) {
                                    if (++c3 >= 5) { soft_loop_hit = true; break; }
                                }
                            }
                        }
                        if (!soft_loop_hit) {
                            bool c2_trivial = false;
                            if (!h_tok_safety_lut.empty()) {
                                auto is_syn = [&](int32_t tk) -> bool {
                                    if (tk < 0 || tk >= static_cast<int32_t>(h_tok_safety_lut.size())) return true;
                                    const uint8_t fl = h_tok_safety_lut[tk];
                                    return ((fl & 0xE0u) != 0u) || ((fl & 3u) == 0u);
                                };
                                c2_trivial = is_syn(gids[gn - 2]) && is_syn(gids[gn - 1]);
                            }
                            if (!c2_trivial) {
                                for (size_t i = lo2; i + 2 < gn; ++i) {
                                    if (gids[i] == gids[gn - 2] && gids[i + 1] == gids[gn - 1]) {
                                        if (++c2 >= 8) { soft_loop_hit = true; break; }
                                    }
                                }
                            }
                        }
                    }
                    if (hard_loop_hit) j_anti_loop_lock = 32;
                    else if (j_anti_loop_lock > 0) j_anti_loop_lock--;
                    if (soft_loop_hit) j_soft_loop_lock = 16;
                    else if (j_soft_loop_lock > 0) j_soft_loop_lock--;
                    step_hard_loop_hit = hard_loop_hit;
                    step_soft_loop_hit = soft_loop_hit;
                }
                if (j_in_think) {
                    j_post_escape_rem = 0;
                    j_post_escape_cd  = 0;
                    if (thermal_kick_temp > 0.0f) {
                        if ((step_hard_loop_hit || step_soft_loop_hit) && j_thermal_kick_rem == 0 && j_thermal_kick_cd == 0) {
                            j_thermal_kick_rem = std::max(1, thermal_kick_steps);
                            j_thermal_kick_cd  = j_thermal_kick_rem + 8;
                        } else {
                            if (j_thermal_kick_rem > 0) j_thermal_kick_rem--;
                            if (j_thermal_kick_cd > 0)  j_thermal_kick_cd--;
                        }
                    }
                } else {
                    if (j_post_escape_rem > 0) {
                        j_post_escape_rem--;
                        if (j_thermal_kick_rem > 0) j_thermal_kick_rem--;
                        if (j_post_escape_cd > 0)   j_post_escape_cd--;
                    } else {
                        j_thermal_kick_rem = 0;
                        j_thermal_kick_cd  = 0;
                        if (j_post_escape_cd > 0) {
                            j_post_escape_cd--;
                        } else if (const char* post_why = detect_post_think_cycle()) {
                            post_cycle_breaks++;
                            const int gn_now = static_cast<int>(res.generated_ids.size());
                            if (post_cycle_breaks >= 8 && gn_now >= 20480) {
                                fprintf(stderr, "[q4_post_loop_guard] hard-stopped persistent post-think cycle after %d breaks (reason=%s, post_toks=%d, pos=%d)\n",
                                        post_cycle_breaks, post_why, post_think_toks, cur_pos);
                                break;
                            }
                            const int n_mark = std::min({post_think_toks, gn_now, ENG_MAX_SPEC_M});
                            if (n_mark > 0 && d_gen_seen != nullptr) {
                                if (!gen_seen_initialized) {
                                    ENG_CUDA_CHECK(cudaMemsetAsync(d_gen_seen, 0, Q4Plan::VOCAB_SIZE, stream));
                                    gen_seen_initialized = true;
                                }
                                memcpy(h_pin->tok_ids, res.generated_ids.data() + (gn_now - n_mark), n_mark * sizeof(int32_t));
                                ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_pin->tok_ids, n_mark * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                                q4_mark_seen_buf_k<<<1, 64, 0, stream>>>(d_gen_seen, d_tok_ids, n_mark);
                            }
                            j_post_escape_rem  = 8;
                            j_post_escape_cd   = 160;
                            j_thermal_kick_rem = 8;
                            j_anti_loop_lock   = std::max(j_anti_loop_lock, 32);
                            fprintf(stderr, "[q4_post_loop_guard] escaped post-think cycle #%d (reason=%s, post_toks=%d, pos=%d)\n",
                                    post_cycle_breaks, post_why, post_think_toks, cur_pos);
                        }
                    }
                }
                SamplingParams step_sp = sp;
                static const int s_auto_0tv_gen = []() { const char* e = getenv("Q4_AUTO_0TV"); return e ? atoi(e) : 1; }();
                const bool use_auto_0tv = auto_0tv_dispatch && (s_auto_0tv_gen > 0);
                if (rsm_force_block || (use_auto_0tv && is_stoch)) step_sp.rsm = RsmMode::BLOCK;
                step_sp.temperature = resolve_phase_temp(sp.temperature, j_in_think, j_in_code_fence, j_thermal_kick_rem);
                if (!j_in_think && j_post_escape_rem > 0 && is_stoch) {
                    step_sp.temperature = std::max(step_sp.temperature, (thermal_kick_temp > 0.0f) ? thermal_kick_temp : 1.05f);
                    step_sp.presence_penalty = std::max(step_sp.presence_penalty, 1.40f);
                    if (step_sp.top_k > 0 && step_sp.top_k < 40) step_sp.top_k = 40;
                }

                // Dual-SAM query (exact libdual_sam_suffix.so ABI: full history incremental index!)
                int sam_graft_len = 0;
                int32_t sam_graft_toks[8] = {0};
                bool sam_bypass = false;
                bool step_use_tree = use_tree;
                int  step_M = M_step;
                int  step_K = K_step;
                static const int s_env_conf_dtfork = []() { const char* e = getenv("Q4_CONF_DTFORK"); return e ? atoi(e) : 0; }();
                static const float s_env_dtfork_margin = []() { const char* e = getenv("Q4_CONF_DTFORK_MARGIN"); return e ? static_cast<float>(atof(e)) : 0.0f; }();
                const int raw_conf_dtfork = (conf_dtfork > 0) ? conf_dtfork : s_env_conf_dtfork;
                const int eff_conf_dtfork = raw_conf_dtfork;
                const float eff_dtfork_margin = (s_env_dtfork_margin > 0.5f) ? s_env_dtfork_margin : conf_dtfork_margin;
                if (enable_sam && sam_query_upd && j_anti_loop_lock == 0) {
                    DualSamQueryResult sqr{};
                    int32_t sam_draft[ENG_MAX_SPEC_M] = {0};
                    float sam_conf[ENG_MAX_SPEC_M] = {0};
                    const int raw_sam_m = std::min(rem_ctx_slots, (sam_bypass_m >= 8) ? std::min(ENG_MAX_SPEC_M, sam_bypass_m) : M_step);
                    int sam_m = raw_sam_m;
                    if (sam_adaptive && sam_bypass_m >= 64) {
                        if (sam_last_acc >= 96)      sam_m = raw_sam_m;
                        else if (sam_last_acc >= 56) sam_m = std::min(raw_sam_m, 128);
                        else if (sam_last_acc >= 32) sam_m = std::min(raw_sam_m, 64);
                        else                         sam_m = std::min(raw_sam_m, 48);
                    }
                    const int sam_k = sam_m - 1;
                    const int req_k = std::max(K_step, sam_k);
                    // V5.4.5 Anti-Loop Guard: pass prompt_ids.size() via flags so SAM only drafts from prompt (never self-repeats!),
                    // and disable SAM Hyper-Warp inside <think> free-form reasoning!
                    const int32_t sam_prompt_lim = std::max<int32_t>(2, static_cast<int32_t>(prompt_ids.size()));
                    int32_t mlen = sam_query_upd(
                        0, history.data(), static_cast<int32_t>(history.size()),
                        std::min(2, sam_graft_min_match), ENG_MAX_SPEC_M, req_k, sam_prompt_lim,
                        sam_draft, sam_conf, &sqr);
                    const bool sam_from_prompt = (sqr.source == 0 && sqr.avail_len > 0);
                    const bool allow_bypass = sam_from_prompt && !j_in_think && (!use_tree || sam_bypass_m >= 8)
                                           && (!is_stoch || step_sp.rsm == RsmMode::STANDARD || step_sp.rsm == RsmMode::BLOCK);
                    int chosen_bypass_m = 0;
                    if (allow_bypass && mlen >= sam_min_match) {
                        if (sqr.avail_len >= sam_k) chosen_bypass_m = sam_m;
                        else if (sam_m > 160 && sqr.avail_len >= 159) chosen_bypass_m = 160;
                        else if (sam_m > 128 && sqr.avail_len >= 127) chosen_bypass_m = 128;
                        else if (sam_m > 96 && sqr.avail_len >= 95) chosen_bypass_m = 96;
                        else if (sam_m > 64 && sqr.avail_len >= 63) chosen_bypass_m = 64;
                        else if (sam_m > 48 && sqr.avail_len >= 47) chosen_bypass_m = 48;
                        else if (sam_m > 32 && sqr.avail_len >= 31) chosen_bypass_m = 32;
                        else if (sam_m > 24 && sqr.avail_len >= 23) chosen_bypass_m = 24;
                        else if (sam_m > 16 && sqr.avail_len >= 15) chosen_bypass_m = 16;
                        else if (sqr.avail_len >= K_step) chosen_bypass_m = M_step;
                    }
                    if (chosen_bypass_m >= 8) {
                        // Direct Dual-SAM Hyper-Warp bypass! Skip 5L drafter completely & verify chosen_bypass_m (up to 192) linear tokens!
                        // When is_stoch, verify_sp forces RsmMode::STANDARD on sam_bypass steps for 0-TV exact point-mass verification!
                        sam_bypass = true;
                        step_use_tree = false;
                        step_M = chosen_bypass_m;
                        step_K = chosen_bypass_m - 1;
                        res.sam_bypass_steps++;
                        h_pin->tok_ids[0] = anchor;
                        for (int i = 0; i < step_K; ++i) h_pin->tok_ids[1 + i] = sam_draft[i];
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_draft_toks, h_pin->tok_ids + 1, step_K * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_pin->tok_ids, step_M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        if (is_stoch) {
                            gpu_prep_sam_pointmass_q_k<<<1, 256, 0, stream>>>(d_draft_toks, d_q_ids, d_q_probs, d_q_lens, step_K);
                        }
                    } else if ((use_tree || eff_conf_dtfork >= 3) && mlen >= sam_graft_min_match && sqr.avail_len >= 1) {
                        sam_graft_len = std::min({8, static_cast<int>(sqr.avail_len), bs - 1});
                        for (int i = 0; i < sam_graft_len; ++i) sam_graft_toks[i] = sam_draft[i];
                    }
                }

                // Per-step Context-Aware Mode:
                //   j_ctx_step: 0=CODE/strict (fences, inline backticks, raw code, SAM, anti-loop), 1=visible prose, 2=<think>
                //   step_code_moe: ONLY active on multi-token code blocks (fences / raw code) OR anti-loop (NEVER prose/inline backticks!)
                const int j_ctx_step = (j_in_code_fence || j_in_inline_code || j_in_raw_code || sam_bypass || j_anti_loop_lock > 0) ? 0 : (j_in_think ? 2 : 1);
                const float step_soft_beta = (j_anti_loop_lock > 0 || j_soft_loop_lock > 0) ? 1.0f : sp.soft_beta;
                const bool step_code_moe = want_code_moe && (j_in_code_fence || j_in_raw_code || j_anti_loop_lock > 0);

                // Wave B: Zero-Syscall Host-RAM Structural N-Gram Hybrid Drafter (MM=3..5, 100% lossless target verify!)
                int ngram_blend_len = 0;
                int32_t ngram_blend_toks[ENG_MAX_SPEC_M];
                ngram_dr.last_used = 0;
                if (s_ngram_draft > 0 && !sam_bypass && !j_in_think && j_anti_loop_lock == 0 && j_soft_loop_lock == 0 &&
                    (!is_stoch || step_sp.rsm == RsmMode::STANDARD || step_sp.rsm == RsmMode::BLOCK)) {
                    if (ngram_dr.cooldown > 0) {
                        ngram_dr.cooldown--;
                    } else {
                        int32_t ng_draft[ENG_MAX_SPEC_M];
                        int ng_avail = 0;
                        bool ng_from_p = false;
                        const int ng_mm = ngram_dr.query(history, prompt_ids.size(), s_ngram_min_mm, ENG_MAX_SPEC_M - 1, ng_draft, ng_avail, ng_from_p);
                        if (ng_mm >= 4 && ng_avail >= K_step) {
                            // High-confidence structural 4/5-gram match -> skip 1.1 ms drafter & verify losslessly with point-mass q=1.0!
                            int chosen_ng_m = M_step;
                            if (ng_from_p && sam_bypass_m >= 16) {
                                if (ng_mm >= 5 && ng_avail >= 63 && sam_bypass_m >= 64) chosen_ng_m = 64;
                                else if (ng_mm >= 5 && ng_avail >= 31 && sam_bypass_m >= 32) chosen_ng_m = 32;
                                else if (ng_avail >= 15) chosen_ng_m = 16;
                            }
                            chosen_ng_m = std::min(chosen_ng_m, rem_ctx_slots);
                            sam_bypass = true;
                            step_use_tree = false;
                            step_M = chosen_ng_m;
                            step_K = chosen_ng_m - 1;
                            res.sam_bypass_steps++;
                            ngram_dr.last_used = 1;
                            prof_ng_byp++;
                            h_pin->tok_ids[0] = anchor;
                            for (int i = 0; i < step_K; ++i) h_pin->tok_ids[1 + i] = ng_draft[i];
                            ENG_CUDA_CHECK(cudaMemcpyAsync(d_draft_toks, h_pin->tok_ids + 1, step_K * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                            ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_pin->tok_ids, step_M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                            if (is_stoch) {
                                gpu_prep_sam_pointmass_q_k<<<1, 256, 0, stream>>>(d_draft_toks, d_q_ids, d_q_probs, d_q_lens, step_K);
                            }
                        } else if ((use_tree || eff_conf_dtfork >= 3) && sam_graft_len == 0 && ng_from_p && ng_mm >= 3 && ng_avail >= 1) {
                            sam_graft_len = std::min({8, ng_avail, bs - 1});
                            for (int i = 0; i < sam_graft_len; ++i) sam_graft_toks[i] = ng_draft[i];
                        } else if (!use_tree && s_ngram_draft >= 2 && ng_mm >= 3 && ng_avail >= 3 && (ng_from_p || j_ctx_step == 0)) {
                            // Partial structural blend into slots [0..L-1] (lossless point-mass q=1.0 on blended prefix, DSpark q on suffix!)
                            ngram_blend_len = std::min(ng_avail, K_step);
                            for (int i = 0; i < ngram_blend_len; ++i) ngram_blend_toks[i] = ng_draft[i];
                            ngram_dr.last_used = 2;
                            prof_ng_blend++;
                        }
                    }
                }
                const int step_moe_prof = (sam_bypass && step_M >= 16 && (moe_sam_ecap >= 0 || moe_sam_2bit || moe_sam_tail_qtip || moe_sam_hero_mipmap >= 0)) ? 3 : ((j_ctx_step == 2 && moe_think_ecap >= 0) ? 1 : (step_code_moe ? 2 : 0));

                auto t_st0 = s_step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (!sam_bypass) {
                    // V5.8.6 Visible-Prose Fast-Path (j_ctx_step == 1, excluding code fences 0 and <think> 2):
                    //   - Dirac point-mass draft proposals (dr_temp = 0.0f) eliminate stochastic proposal noise on prose while remaining
                    //     100% 0-TV exact w.r.t. target step_sp.temperature via Leviathan/Chen point-mass rejection min(1, p(c)/1) = p(c).
                    //   - Single-tile M <= 8 cap when frustum_ema < 3.8f avoids 2-tile M=9..16 overhead on high-entropy prose.
                    static const int s_prose_t0 = []() { const char* e = getenv("Q4_PROSE_T0"); return e ? atoi(e) : 1; }();
                    static const int s_prose_max_m = []() { const char* e = getenv("Q4_PROSE_MAX_M"); return e ? atoi(e) : 8; }();
                    static const float s_prose_ema_cap = []() { const char* e = getenv("Q4_PROSE_EMA_CAP"); return e ? static_cast<float>(atof(e)) : 3.8f; }();
                    const bool prose_single_tile = (j_ctx_step == 1 && !step_use_tree && s_prose_max_m >= 4 && frustum_ema < s_prose_ema_cap);
                    const int step_bs = prose_single_tile ? std::min(bs, std::max(2, s_prose_max_m)) : bs;
                    if (!step_use_tree && step_M > step_bs) {
                        step_M = step_bs;
                        step_K = step_M - 1;
                    }

                    // Prepare DFlash2 input block: [anchor, MASK, MASK, ..., MASK] + Session-TAGE 4-tok history tail + live seed!
                    const size_t hn = history.size();
                    h_pin->dr_pos_base = cur_pos;
                    h_pin->dr_tok_ids[0] = anchor;
                    for (int i = 1; i < step_bs; ++i) h_pin->dr_tok_ids[i] = drafter.mask_token_id;
                    memset(&h_pin->hm, 0, sizeof(DrHeadMeta));
                    h_pin->hm.bonus_tok = anchor;
                    h_pin->hm.step_idx = step_idx;
                    h_pin->hm.seed = sp.seed;
                    h_pin->hm.prev2_tok = (hn >= 2) ? history[hn - 2] : -1;
                    h_pin->hm.prev3_tok = (hn >= 3) ? history[hn - 3] : -1;
                    h_pin->hm.prev4_tok = (hn >= 4) ? history[hn - 4] : -1;
                    h_pin->hm.sam_graft_len = sam_graft_len;
                    for (int i = 0; i < sam_graft_len; ++i) h_pin->hm.sam_graft_toks[i] = sam_graft_toks[i];

                    const bool prose_force_t0 = (j_ctx_step == 1 && !step_use_tree && s_prose_t0 > 0);
                    const float dr_temp = (is_stoch && !prose_force_t0) ? resolve_draft_temp(step_sp.temperature) : 0.0f;
                    h_pin->hm.temperature = dr_temp;
                    h_pin->hm.pad_temp    = step_sp.temperature;
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_pos_base, &h_pin->dr_pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_tok_ids, h_pin->dr_tok_ids, step_bs * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_hm, &h_pin->hm, sizeof(DrHeadMeta), cudaMemcpyHostToDevice, stream));
                    if (drafter.is_dspark16) {
                        const int hn_i = static_cast<int>(hn);
                        for (int i = 0; i < 5; ++i) {
                            const int idx = std::max(0, hn_i - 5 + i);
                            h_pin->ds_hist5[i] = history[idx];
                        }
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_ds_hist_init, h_pin->ds_hist5, 5 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    }

                    int step_2pass = 0;
                    if (dspark_2pass > 0 && drafter.is_dspark16 && drafter.layer_causal[0]) {
                        if (dspark_2pass_mode == 0)      step_2pass = dspark_2pass;
                        else if (dspark_2pass_mode == 1) step_2pass = (j_ctx_step != 1) ? dspark_2pass : 0;
                        else if (dspark_2pass_mode == 2) step_2pass = (j_ctx_step == 2) ? dspark_2pass : 0;
                        else if (dspark_2pass_mode == 3) step_2pass = (j_ctx_step != 0) ? dspark_2pass : 0;
                        else if (dspark_2pass_mode == 4) step_2pass = (frustum_ema < 5.0f) ? dspark_2pass : 0;
                    }
                    run_drafter_step_graphed(step_bs, dr_temp, sp.seed, t_kind, step_M, 0, false, (j_anti_loop_lock == 0), sp.top_k, sp.top_p, step_2pass);
                    if (s_conf_m > 0 && !step_use_tree && drafter.is_dspark16 && step_bs >= 3) {
                        const int k_avail = std::min(step_bs - 1, 15);
                        const float* conf_src = (s_conf_m == 2) ? d_dr_top1_probs : d_dr_conf_probs;
                        ENG_CUDA_CHECK(cudaMemcpyAsync(h_pin->dr_conf, conf_src, k_avail * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        if (eff_conf_dtfork > 0 && d_dr_res_gain != nullptr) {
                            ENG_CUDA_CHECK(cudaMemcpyAsync(h_pin->dr_res_gain, d_dr_res_gain, k_avail * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        }
                        if (!pending_emit.empty()) {
                            if (cb) {
                                for (int32_t ptk : pending_emit) cb(ptk, cb_ctx);
                            }
                            pending_emit.clear();
                        }
                        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                        // Silicon-measured V5.8.2/V5.8.3 Target+Verify+PostCommit ms on GB10 (M_TILES=1 for M<=8, M_TILES=2 for M=9..16)
                        static constexpr double kTgtPcShort[17] = {
                            11.64, 11.64, 12.97, 13.74, 14.17, 14.59, 15.38, 15.52,
                            15.67, 16.95, 17.39, 17.70, 18.00, 18.26, 18.52, 18.77, 19.01
                        };
                        static constexpr double kTgtPcQsa[17] = {
                            12.10, 12.10, 13.45, 14.26, 15.11, 15.30, 15.92, 16.19,
                            16.46, 17.85, 18.28, 18.75, 19.22, 19.43, 19.63, 19.88, 20.13
                        };
                        const bool conf_is_qsa = ((cur_pos + 8) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
                        const double* kTgtPc = conf_is_qsa ? kTgtPcQsa : kTgtPcShort;
                        const double dr_fixed_ms = 0.82 + 0.039 * static_cast<double>(step_bs) + (step_2pass > 0 ? 0.65 : 0.0);
                        const double hc_qtip_off = target.has_hc_qtip ? 0.95 : 0.0;

                        double eff_scale = static_cast<double>(s_conf_scale);
                        double eff_gamma = static_cast<double>(s_conf_gamma);
                        if (!s_conf_custom_sg && s_conf_m == 1) {
                            const float t_eff = (step_sp.temperature > 0.0f) ? step_sp.temperature : 0.15f;
                            if (t_eff <= 0.35f) {
                                eff_scale = 0.96;
                                eff_gamma = 0.75;
                            } else if (t_eff <= 0.70f) {
                                const double u = (static_cast<double>(t_eff) - 0.35) / 0.35;
                                eff_scale = 0.96 - 0.04 * u;
                                eff_gamma = 0.75 + 0.18 * u;
                            } else {
                                const double u = std::min(1.0, (static_cast<double>(t_eff) - 0.70) / 0.35);
                                eff_scale = 0.92 - 0.03 * u;
                                eff_gamma = 0.93 + 0.10 * u;
                            }
                        }

                        const int rem_toks = std::max(1, max_tokens - static_cast<int>(res.generated_ids.size()));
                        const int prose_m_lim = prose_single_tile ? std::max(2, s_prose_max_m) : 16;
                        const int max_cand_m = std::min({step_bs, s_conf_max_m, prose_m_lim, 16, std::max(2, rem_toks)});
                        const int min_cand_m = std::min(s_conf_min_m, max_cand_m);
                        double surv = 1.0, exp_tok = 1.0;
                        double best_rate = -1.0;
                        int best_m = min_cand_m;
                        double surv_at[16] = {0.0};
                        double q_at[16] = {0.0};
                        double exp_lin_at[17] = {1.0, 1.0};
                        for (int m = 2; m <= max_cand_m; ++m) {
                            const int d_idx = m - 2;
                            surv_at[d_idx] = surv;
                            float p = h_pin->dr_conf[d_idx];
                            if (d_idx < ngram_blend_len) p = std::max(p, 0.85f);
                            double q = eff_scale * std::pow(static_cast<double>(std::max(1e-4f, std::min(1.0f, p))), eff_gamma);
                            if (q > 1.0) q = 1.0;
                            q_at[d_idx] = q;
                            surv *= q;
                            exp_tok += surv;
                            exp_lin_at[m] = exp_tok;
                            if (m < min_cand_m) continue;
                            if (s_conf_set == 0 && (m == 7 || m == 9 || m == 11 || m == 13 || m == 15)) continue;
                            if (s_conf_set == 2 && (m & 1)) continue;
                            const double eff_tok = std::min(exp_tok, static_cast<double>(rem_toks));
                            const double step_cost = std::max(8.0, kTgtPc[m] + dr_fixed_ms - hc_qtip_off);
                            const double rate = eff_tok / step_cost;
                            if (rate > best_rate) {
                                best_rate = rate;
                                best_m = m;
                            }
                        }
                        step_M = best_m;
                        step_K = best_m - 1;
                        if (ngram_blend_len > step_K) ngram_blend_len = step_K;

                        // V5.9.1-RH (--conf-dtfork): Confidence-Paced Tile-Slack Residual DT-Fork Promotion (stacks with Block-DTFork!)
                        if (eff_conf_dtfork > 0 && ngram_blend_len == 0 && k_avail >= 4) {
                            const int max_tree_lim = std::min({s_conf_max_m, prose_m_lim, 16, std::max(2, rem_toks)});
                            const int cand_mt[3] = {8, 12, 16};
                            double best_tree_rate = best_rate * static_cast<double>(eff_dtfork_margin);
                            int best_tree_m = -1;
                            int best_tree_L = -1;
                            for (int ci = 0; ci < 3; ++ci) {
                                const int mt = cand_mt[ci];
                                if (mt > max_tree_lim) continue;
                                if (eff_conf_dtfork == 2 && mt > 8 && j_ctx_step == 1) continue;
                                if (eff_conf_dtfork >= 3 && best_m <= 8 && mt > 8) continue;
                                const int l_min = (eff_conf_dtfork >= 3)
                                                ? std::max(3, best_m - 1)
                                                : std::max(3, (mt == 8) ? 4 : ((mt == 12) ? 7 : 9));
                                const int l_max = std::min(k_avail, mt - 2);
                                for (int ls = l_min; ls <= l_max; ++ls) {
                                    const int b_slots = mt - 1 - ls;
                                    if (b_slots <= 0) continue;
                                    double fgains[16];
                                    int n_fg = 0;
                                    if (eff_conf_dtfork >= 3 && sam_graft_len >= 2 && !j_in_think) {
                                        fgains[n_fg++] = 0.22 * std::min(3, sam_graft_len);
                                    }
                                    const int d_lim = std::min(6, ls);
                                    for (int d = 0; d < d_lim; ++d) {
                                        const double rg = static_cast<double>(h_pin->dr_res_gain[d]);
                                        const double g1 = surv_at[d] * (1.0 - q_at[d]) * rg;
                                        if (g1 > 0.015 && n_fg < 16) {
                                            fgains[n_fg++] = g1;
                                            if (d + 1 < k_avail && n_fg < 16) {
                                                const double g2 = g1 * (0.72 * q_at[d + 1]);
                                                if (g2 > 0.015) fgains[n_fg++] = g2;
                                            }
                                        }
                                    }
                                    if (n_fg == 0) continue;
                                    for (int a = 0; a < n_fg - 1; ++a) {
                                        for (int b = a + 1; b < n_fg; ++b) {
                                            if (fgains[b] > fgains[a]) std::swap(fgains[a], fgains[b]);
                                        }
                                    }
                                    double delta_f = 0.0;
                                    const int take = std::min(b_slots, n_fg);
                                    for (int a = 0; a < take; ++a) delta_f += fgains[a];
                                    const double exp_tr = std::min(static_cast<double>(rem_toks), exp_lin_at[ls + 1] + delta_f);
                                    const double cost_tr = std::max(8.0, kTgtPc[mt] + dr_fixed_ms + 0.25 - hc_qtip_off);
                                    const double rate_tr = exp_tr / cost_tr;
                                    if (rate_tr > best_tree_rate) {
                                        best_tree_rate = rate_tr;
                                        best_tree_m = mt;
                                        best_tree_L = ls;
                                    }
                                }
                            }
                            if (best_tree_m > 0 && best_tree_L > 0) {
                                step_use_tree = true;
                                step_M = best_tree_m;
                                step_K = best_tree_m - 1;
                                tree_car2_primary_only = 1;
                                launch_conf_dtfork_build(step_bs, step_M, best_tree_L, dr_temp, (j_anti_loop_lock == 0));
                            }
                        }
                    }
                    if (ngram_blend_len > 0) {
                        h_pin->tok_ids[0] = anchor;
                        for (int i = 0; i < ngram_blend_len; ++i) h_pin->tok_ids[1 + i] = ngram_blend_toks[i];
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_draft_toks, h_pin->tok_ids + 1, ngram_blend_len * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        if (is_stoch) {
                            gpu_prep_sam_pointmass_q_k<<<1, 256, 0, stream>>>(d_draft_toks, d_q_ids, d_q_probs, d_q_lens, ngram_blend_len);
                        }
                    }
                    gpu_prep_verify_ids_k<<<1, 32, 0, stream>>>(anchor, d_draft_toks, d_tok_ids, step_K);
                }

                // Populate linear survival probabilities for Prob-Weighted MoE ecap/coalesce (tree modes already set d_tok_reach!)
                if (!step_use_tree && (moe_ecap > 0 || moe_code_ecap > 0 || moe_sam_ecap > 0)) {
                    compute_tok_reach_k<<<1, 1, 0, stream>>>(
                        sam_bypass ? nullptr : d_dr_top1_probs, nullptr, nullptr, nullptr, nullptr,
                        d_tok_reach, step_M, sam_bypass ? 1 : 0, 0);
                }

                // Wave B Zero-Bubble: Enqueue ALL small H2D metadata (pos_base, pending_gdn, VerifyStepMeta, recent_hist)
                // BEFORE Target so Verify launches back-to-back right behind Target with zero H2D stall!
                h_pin->pos_base = cur_pos;
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_pos_base, &h_pin->pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                if (enable_c1_lazy_gdn) {
                    h_pin->pending_gdn = PendingGdnCommit{c1_pend_L, c1_pend_use_path, c1_pend_parity, 0};
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_pending_gdn, &h_pin->pending_gdn, sizeof(PendingGdnCommit), cudaMemcpyHostToDevice, stream));
                }
                const bool need_vmeta = is_stoch || (enable_session_tage && d_tage_tbl != nullptr);
                if (need_vmeta) {
                    const size_t hn = history.size();
                    const int rlen = std::min<int>(static_cast<int>(hn), 64);
                    for (int i = 0; i < rlen; ++i) h_pin->recent_hist[i] = history[hn - rlen + i];
                    memset(&h_pin->vm, 0, sizeof(VerifyStepMeta));
                    h_pin->vm.step_idx = step_idx;
                    h_pin->vm.seed = sp.seed;
                    h_pin->vm.soft_beta = step_soft_beta;
                    h_pin->vm.ctx_mode = j_ctx_step;
                    h_pin->vm.recent_hist_len = rlen;
                    const int ht = std::min<int>(static_cast<int>(hn), 4);
                    h_pin->vm.hist_tail_len = ht;
                    for (int i = 0; i < ht; ++i) h_pin->vm.hist_tail4[4 - ht + i] = history[hn - ht + i];
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_vm, &h_pin->vm, sizeof(VerifyStepMeta), cudaMemcpyHostToDevice, stream));
                    if (is_stoch && rlen > 0) {
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_recent_hist, h_pin->recent_hist, rlen * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    }
                }

                // Enqueue Target + Verify + D2H vout back-to-back onto stream!
                static const float s_vl1_tau_gen = []() { const char* e = getenv("Q4_VL1_TAU"); return e ? static_cast<float>(atof(e)) : 0.0f; }();
                const float eff_vl1_tau = (vl1_tau > 0.0f) ? vl1_tau : s_vl1_tau_gen;
                vl1_step_active = (eff_vl1_tau > 0.0f && !step_use_tree && !sam_bypass && drafter.is_dspark16 && step_M >= 3);
                if (vl1_step_active) {
                    q4_vl1_build_mask_b1_k<<<1, 32, 0, stream>>>(d_dr_conf_probs, d_vl1_src_row, d_vl1_k_cap, step_M, eff_vl1_tau);
                }
                const bool is_qsa = ((cur_pos + step_M) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
                run_target_step_graphed(step_M, false, is_qsa, step_use_tree, true, sp, is_stoch, step_moe_prof);

                const bool j_need_sig = is_stoch && (d_tok_safety_lut != nullptr) && (j_ctx_step > 0) &&
                                        (judge_max_bridges > 0 || judge_direct_dz > 0.0f);
                SamplingParams verify_sp = step_sp;
                if (sam_bypass) verify_sp.rsm = RsmMode::STANDARD;
                run_verify_c1_graphed(step_M, step_use_tree, is_stoch, j_need_sig, verify_sp);
                vl1_step_active = false;
                ENG_CUDA_CHECK(cudaMemcpyAsync(h_pin->vout, d_vout, (3 + step_K) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));

                auto t_st1 = s_step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                // Wave B Zero-Bubble IPC Overlap: While GPU executes the ~14ms Drafter+Target+Verify pipeline,
                // flush previous step's CPU token callbacks & update Host-RAM N-gram index (100% hidden inside GPU time!)
                if (!pending_emit.empty()) {
                    if (cb) {
                        for (int32_t ptk : pending_emit) cb(ptk, cb_ctx);
                    }
                    pending_emit.clear();
                }
                auto t_st2 = s_step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

                ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                auto t_st3 = s_step_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

                int n_acc = h_pin->vout[0];
                const int orig_n_acc = n_acc;
                int32_t bonus_tok = h_pin->vout[1];
                bool truncated_phase_edge = false;
                if (is_stoch && has_phase_temp_cfg()) {
                    for (int i = 0; i < n_acc; ++i) {
                        const int32_t tk_i = h_pin->vout[3 + i];
                        const bool hit_think_edge = (temp_think >= 0.0f || thermal_kick_temp > 0.0f) &&
                                                    ((j_in_think && tk_i == 248069) || (!j_in_think && tk_i == 248068));
                        const bool hit_code_edge  = (!j_in_think && temp_code >= 0.0f) &&
                                                    (tk_i == 52451 || tk_i == 71093);
                        if (hit_think_edge || hit_code_edge) {
                            // Exact 0-TV phase boundary: commit up to tk_i at current phase temperature,
                            // make tk_i the bonus/anchor token, and start the next step cleanly at the new phase temperature!
                            n_acc = i;
                            bonus_tok = tk_i;
                            truncated_phase_edge = (i < orig_n_acc);
                            break;
                        }
                    }
                }
                if (truncated_phase_edge && gen_seen_initialized && d_gen_seen != nullptr) {
                    // H3 Fix: Remove discarded post-boundary draft tokens from d_gen_seen and re-mark exact emitted tokens
                    ENG_CUDA_CHECK(cudaMemsetAsync(d_gen_seen, 0, Q4Plan::VOCAB_SIZE, stream));
                    const size_t g_tot = res.generated_ids.size();
                    for (size_t goff = 0; goff < g_tot; goff += ENG_MAX_SPEC_M) {
                        const int gchunk = static_cast<int>(std::min<size_t>(ENG_MAX_SPEC_M, g_tot - goff));
                        memcpy(h_pin->tok_ids, res.generated_ids.data() + goff, gchunk * sizeof(int32_t));
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_pin->tok_ids, gchunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        q4_mark_seen_buf_k<<<1, 64, 0, stream>>>(d_gen_seen, d_tok_ids, gchunk);
                        if (goff + static_cast<size_t>(gchunk) < g_tot) ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                    for (int i = 0; i < n_acc; ++i) {
                        q4_mark_seen_tok_k<<<1, 1, 0, stream>>>(d_gen_seen, h_pin->vout[3 + i]);
                    }
                    q4_mark_seen_tok_k<<<1, 1, 0, stream>>>(d_gen_seen, bonus_tok);
                }
                const bool do_compact = step_use_tree && (n_acc > 0) && (h_pin->vout[2] != 0);
                const int L_commit = n_acc + 1;

                // Stage 3A: Immediately launch Post-Commit on GPU BEFORE any CPU bookkeeping!
                run_post_commit_c1_graphed(cur_pos, L_commit, step_use_tree, do_compact, !enable_c1_lazy_gdn);
                if (enable_c1_lazy_gdn) {
                    if (do_compact) {
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_pending_path, d_commit_path, L_commit * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
                    }
                    c1_pend_L = L_commit;
                    c1_pend_use_path = do_compact ? 1 : 0;
                    c1_pend_parity ^= 1;
                }
                if (prefix_cache.enabled && debug_dump_dir.empty()) {
                    prefix_cache.cached_tokens.push_back(anchor);
                    for (int i = 0; i < n_acc; ++i) prefix_cache.cached_tokens.push_back(h_pin->vout[3 + i]);
                }
                cur_pos += L_commit;
                dr_ctx_pos = cur_pos;

                res.decode_steps++;
                res.draft_steps++;
                if (do_compact) res.branch_win_steps++;
                res.draft_tokens += step_K;
                res.accepted_tokens += n_acc;
                for (int i = 0; i < n_acc && i < ENG_MAX_SPEC_M; ++i) res.accepted_per_pos[i]++;
                if (ngram_dr.last_used > 0 && n_acc < 2) {
                    ngram_dr.cooldown = 3; // zero-regret guard on false structural match
                }
                if (sam_bypass) {
                    sam_last_acc = (n_acc >= step_K) ? std::max(n_acc, 128) : n_acc;
                } else {
                    frustum_ema = 0.55f * frustum_ema + 0.45f * static_cast<float>(n_acc + 1);
                }
                step_idx++;

                bool hit_eos = false;
                for (int i = 0; i < n_acc && static_cast<int>(res.generated_ids.size()) < max_tokens; ++i) {
                    int32_t tk = h_pin->vout[3 + i];
                    res.generated_ids.push_back(tk);
                    history.push_back(tk);
                    j_track_tok(tk);
                    pending_emit.push_back(tk);
                    if (tk == eos_id) { hit_eos = true; break; }
                }
                if (!hit_eos && static_cast<int>(res.generated_ids.size()) < max_tokens) {
                    res.generated_ids.push_back(bonus_tok);
                    history.push_back(bonus_tok);
                    j_track_tok(bonus_tok);
                    pending_emit.push_back(bonus_tok);
                    if (bonus_tok == eos_id) hit_eos = true;
                }
                if (s_step_prof) {
                    auto t_st4 = std::chrono::steady_clock::now();
                    prof_prep_ms += std::chrono::duration<double, std::milli>(t_st1 - t_st0).count();
                    prof_cb_ms   += std::chrono::duration<double, std::milli>(t_st2 - t_st1).count();
                    prof_sync_ms += std::chrono::duration<double, std::milli>(t_st3 - t_st2).count();
                    prof_post_ms += std::chrono::duration<double, std::milli>(t_st4 - t_st3).count();
                    prof_steps++;
                    if (step_M >= 0 && step_M <= 16) prof_m_hist[step_M]++;
                    prof_m_sum += step_M;
                }
                if (hit_eos) break;
                anchor = bonus_tok;
                if (const char* brk_why = detect_think_loop()) {
                    if (static_cast<int>(res.generated_ids.size()) < max_tokens && cur_pos + ENG_MAX_SPEC_M < max_ctx) {
                        const int prev_think_toks = think_toks_cur;
                        flush_c1_pending_gdn();
                        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                        h_pin->pos_base = cur_pos;
                        h_pin->tok_ids[0] = anchor;
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_pos_base, &h_pin->pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &h_pin->tok_ids[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        const bool is_qsa_brk = ((cur_pos + 1) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
                        enqueue_target_forward(1, false, is_qsa_brk, false, true, false, false, sp.lm_mode, false, 0);
                        enqueue_post_commit_c1_core(1, false, true);
                        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (prefix_cache.enabled && debug_dump_dir.empty()) {
                            prefix_cache.cached_tokens.push_back(anchor);
                        }
                        cur_pos += 1;
                        dr_ctx_pos = cur_pos;
                        constexpr int32_t kThinkEndId = 248069;
                        res.generated_ids.push_back(kThinkEndId);
                        history.push_back(kThinkEndId);
                        j_track_tok(kThinkEndId);
                        pending_emit.push_back(kThinkEndId);
                        think_breaks_cnt++;
                        if (sp.presence_penalty != 0.0f) {
                            q4_mark_seen_tok_k<<<1, 1, 0, stream>>>(d_gen_seen, kThinkEndId);
                        }
                        fprintf(stderr, "[q4_think_guard] broke deliberation loop after %d think tokens (reason=%s, pos=%d) -> emitted </think>\n",
                                prev_think_toks, brk_why, cur_pos);
                        anchor = kThinkEndId;
                    }
                }
            }
        }
        if (!pending_emit.empty()) {
            if (cb) {
                for (int32_t ptk : pending_emit) cb(ptk, cb_ctx);
            }
            pending_emit.clear();
        }
        if (s_step_prof && prof_steps > 0) {
            fprintf(stderr, "[q4_step_prof] steps=%d avg_M=%.2f avg_prep=%.3fms avg_cb_ovl=%.3fms avg_gpu_wait=%.3fms avg_post_cpu=%.3fms ng_byp=%d ng_blend=%d M_hist=[2:%d 3:%d 4:%d 5:%d 6:%d 7:%d 8:%d 10:%d]\n",
                    prof_steps, static_cast<double>(prof_m_sum) / prof_steps, prof_prep_ms / prof_steps, prof_cb_ms / prof_steps,
                    prof_sync_ms / prof_steps, prof_post_ms / prof_steps, prof_ng_byp, prof_ng_blend,
                    prof_m_hist[2], prof_m_hist[3], prof_m_hist[4], prof_m_hist[5],
                    prof_m_hist[6], prof_m_hist[7], prof_m_hist[8], prof_m_hist[10]);
        }

        flush_c1_pending_gdn();
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t_decode_end = std::chrono::steady_clock::now();
        res.decode_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();

        // Save end-of-turn snapshot for multi-turn continuation hits (after decode_ms measured!)
        if (!aborted_early && prefix_cache.enabled && debug_dump_dir.empty() && cur_pos >= Q4PrefixCache::ARCHIVE_MIN_POS) {
            save_prefix_snapshot(cur_pos);
        }
        return res;
    }

    // ========================================================================
    // Stage 2D: Continuous-Batched B=1..4 Packed M<=24 Serving!
    //   - B=1 on slot 0 uses full UBTree-12 + Dual-SAM + Session-TAGE + Car #2 (ZERO B=1 overhead!)
    //   - B=2 (2x8=16), B=3 (3x8=24), B=4 (4x6=24) pack all streams into ONE target forward + 1 sync!
    //   - Lazy next-step GDN commit eliminates 4x GDN commit DRAM cost (~1 ms/step saved at B=4!)
    //   - 100% isolated per-slot state across GDN, PLE, QSA, Full-Attn KV, and DFlash2 SWA KV!
    // ========================================================================

    struct LiveContextTracker {
        bool in_think = false;
        bool in_code_fence = false;
        bool in_inline_code = false;
        bool in_raw_code = false;
        bool at_line_start = true;
        int  blank_line_cnt = 0;
        int  anti_loop_lock = 0;
        int  soft_loop_lock = 0;
        int  thermal_kick_rem = 0;
        int  thermal_kick_cd  = 0;
        int  think_toks_cur   = 0;
        int  think_breaks_cnt = 0;

        void init_from_prompt(const std::vector<int32_t>& prompt_ids) {
            in_think = false; in_code_fence = false; in_inline_code = false;
            in_raw_code = false; at_line_start = true; blank_line_cnt = 0;
            anti_loop_lock = 0; soft_loop_lock = 0;
            thermal_kick_rem = 0; thermal_kick_cd = 0;
            think_toks_cur = 0; think_breaks_cnt = 0;
            for (size_t pi = prompt_ids.size(); pi > 0; --pi) {
                const int32_t ptok = prompt_ids[pi - 1];
                if (ptok == 248068) { in_think = true; break; }
                if (ptok == 248069 || ptok == 248045) { in_think = false; break; }
            }
        }

        void track_tok(int32_t tk, const std::vector<uint8_t>& lut, int lut_ver, int code_strict, bool want_code_moe) {
            if (tk == 248068) {
                in_think = true; in_raw_code = false; in_inline_code = false;
                at_line_start = true; blank_line_cnt = 0; think_toks_cur = 0;
            } else if (tk == 248069) {
                in_think = false; in_code_fence = false; in_inline_code = false;
                in_raw_code = false; at_line_start = true; blank_line_cnt = 0; think_toks_cur = 0;
            } else {
                if (in_think) think_toks_cur++;
                if (!lut.empty() && tk >= 0 && tk < static_cast<int32_t>(lut.size())) {
                const uint8_t fl = lut[tk];
                if (fl & 0x80u) {
                    in_code_fence = !in_code_fence;
                    in_inline_code = false;
                    in_raw_code = false;
                } else if ((fl & 0x40u) && !in_code_fence) {
                    in_inline_code = !in_inline_code;
                }
                if (fl & 0x20u) in_inline_code = false;
                if (lut_ver >= 6 && code_strict) {
                    if (!in_think && !in_code_fence && at_line_start && (fl & 0x10u)) {
                        in_raw_code = true;
                    }
                    if (fl & 0x20u) {
                        at_line_start = true;
                        if (!(fl & 0x80u) && !(fl & 0x40u)) {
                            const bool is_dbl_nl = (tk == 271 || tk == 845 || tk == 987 || tk == 1358 || tk == 4558);
                            blank_line_cnt += is_dbl_nl ? 2 : 1;
                        }
                    } else {
                        at_line_start = false;
                        if (in_raw_code && blank_line_cnt >= 2 && ((fl & 3u) == 2u) && !(fl & 0x10u)) {
                            in_raw_code = false;
                        }
                        blank_line_cnt = 0;
                    }
                }
            } else if (want_code_moe && (tk == 52451 || tk == 71093)) {
                in_code_fence = !in_code_fence;
                in_inline_code = false;
                in_raw_code = false;
            }
            }
        }

        const char* detect_think_loop(const std::vector<int32_t>& gen_ids) const {
            static const bool s_tl_break = []() { const char* e = getenv("Q4_THINK_LOOP_BREAK"); return !e || e[0] != '0'; }();
            static const int  s_tl_max   = []() { const char* e = getenv("Q4_MAX_THINK_TOKS"); return e ? atoi(e) : 12288; }();
            static const int  s_tl_min   = []() { const char* e = getenv("Q4_MIN_THINK_BREAK"); return e ? std::max(128, atoi(e)) : 640; }();
            if (!s_tl_break || !in_think || think_breaks_cnt >= 2) return nullptr;
            if (s_tl_max > 0 && think_toks_cur >= s_tl_max) return "max_think_cap";
            if (think_toks_cur < s_tl_min) return nullptr;
            const int gn = static_cast<int>(gen_ids.size());
            const int W = std::min({think_toks_cur, gn, 384});
            if (W < 256) return nullptr;
            auto h4_fn = [](int32_t a, int32_t b, int32_t c, int32_t d) -> uint64_t {
                uint64_t h = 0x9e3779b97f4a7c15ull;
                auto mix = [&](int32_t v) {
                    h ^= static_cast<uint64_t>(static_cast<uint32_t>(v)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                    h ^= (h >> 30); h *= 0xbf58476d1ce4e5b9ull;
                    h ^= (h >> 27); h *= 0x94d049bb133111ebull;
                    h ^= (h >> 31);
                };
                mix(a); mix(b); mix(c); mix(d);
                return h;
            };
            const int32_t* w = gen_ids.data() + (gn - W);
            uint64_t h4[384];
            int n_g = 0;
            for (int i = 0; i <= W - 4; ++i) {
                const int32_t a = w[i], b = w[i + 1], c = w[i + 2], d = w[i + 3];
                if (a == b && b == c && c == d) continue;
                h4[n_g++] = h4_fn(a, b, c, d);
            }
            if (n_g < 64) return nullptr;
            std::sort(h4, h4 + n_g);
            int max4 = 1, rep_pos = 0, uniq4 = 0;
            for (int i = 0; i < n_g; ) {
                int j = i + 1;
                while (j < n_g && h4[j] == h4[i]) ++j;
                ++uniq4;
                const int cnt = j - i;
                if (cnt > max4) max4 = cnt;
                if (cnt >= 3) rep_pos += cnt;
                i = j;
            }
            if (max4 >= 12 && uniq4 * 100 < n_g * 58) return "tight_4g";
            if (max4 >= 6 && rep_pos * 100 >= W * 50) return "cycle_4g";
            if (W >= 256) {
                uint64_t h2[256];
                const int32_t* w2 = gen_ids.data() + (gn - 256);
                for (int i = 0; i <= 256 - 4; ++i) h2[i] = h4_fn(w2[i], w2[i + 1], w2[i + 2], w2[i + 3]);
                std::sort(h2, h2 + 253);
                const int uniq256 = static_cast<int>(std::unique(h2, h2 + 253) - h2);
                if (uniq256 < 88) return "low_uniq";
            }
            return nullptr;
        }

        void update_anti_loop(const std::vector<int32_t>& history, const std::vector<uint8_t>& lut, bool active) {
            if (!active || history.size() < 12) return;
            const size_t hn = history.size();
            bool hard_loop_hit = false;
            bool soft_loop_hit = false;
            if (hn >= 16) {
                const size_t lo8 = (hn > 384) ? (hn - 384) : 0;
                int c6 = 0;
                for (size_t i = lo8; i + 8 < hn; ++i) {
                    if (history[i] == history[hn - 8] && history[i + 1] == history[hn - 7] &&
                        history[i + 2] == history[hn - 6] && history[i + 3] == history[hn - 5] &&
                        history[i + 4] == history[hn - 4] && history[i + 5] == history[hn - 3] &&
                        history[i + 6] == history[hn - 2] && history[i + 7] == history[hn - 1]) {
                        hard_loop_hit = true;
                        break;
                    }
                    if (history[i] == history[hn - 6] && history[i + 1] == history[hn - 5] &&
                        history[i + 2] == history[hn - 4] && history[i + 3] == history[hn - 3] &&
                        history[i + 4] == history[hn - 2] && history[i + 5] == history[hn - 1]) {
                        if (++c6 >= 2) { hard_loop_hit = true; break; }
                    }
                }
            }
            if (!hard_loop_hit) {
                int c4 = 0, c3 = 0, c2 = 0;
                const size_t lo4 = (hn > 84) ? (hn - 84) : 0;
                const size_t lo3 = (hn > 67) ? (hn - 67) : 0;
                const size_t lo2 = (hn > 50) ? (hn - 50) : 0;
                for (size_t i = lo4; i + 4 < hn; ++i) {
                    if (history[i] == history[hn - 4] && history[i + 1] == history[hn - 3] &&
                        history[i + 2] == history[hn - 2] && history[i + 3] == history[hn - 1]) {
                        if (++c4 >= 3) { soft_loop_hit = true; break; }
                    }
                }
                if (!soft_loop_hit) {
                    for (size_t i = lo3; i + 3 < hn; ++i) {
                        if (history[i] == history[hn - 3] && history[i + 1] == history[hn - 2] &&
                            history[i + 2] == history[hn - 1]) {
                            if (++c3 >= 5) { soft_loop_hit = true; break; }
                        }
                    }
                }
                if (!soft_loop_hit) {
                    bool c2_trivial = false;
                    if (!lut.empty()) {
                        auto is_syn = [&](int32_t tk) -> bool {
                            if (tk < 0 || tk >= static_cast<int32_t>(lut.size())) return true;
                            const uint8_t fl = lut[tk];
                            return ((fl & 0xE0u) != 0u) || ((fl & 3u) == 0u);
                        };
                        c2_trivial = is_syn(history[hn - 2]) && is_syn(history[hn - 1]);
                    }
                    if (!c2_trivial) {
                        for (size_t i = lo2; i + 2 < hn; ++i) {
                            if (history[i] == history[hn - 2] && history[i + 1] == history[hn - 1]) {
                                if (++c2 >= 8) { soft_loop_hit = true; break; }
                            }
                        }
                    }
                }
            }
            if (hard_loop_hit) anti_loop_lock = 32;
            else if (anti_loop_lock > 0) anti_loop_lock--;
            if (soft_loop_hit) soft_loop_lock = 16;
            else if (soft_loop_lock > 0) soft_loop_lock--;
            if (in_think) {
                if ((hard_loop_hit || soft_loop_hit) && thermal_kick_rem == 0 && thermal_kick_cd == 0) {
                    thermal_kick_rem = 4;
                    thermal_kick_cd  = 12;
                } else {
                    if (thermal_kick_rem > 0) thermal_kick_rem--;
                    if (thermal_kick_cd > 0)  thermal_kick_cd--;
                }
            } else {
                thermal_kick_rem = 0;
                thermal_kick_cd  = 0;
            }
        }
    };

    struct BatchStreamSlot {
        int slot_id = 0;
        bool active = false;
        bool finished = false;
        TokenCallback cb = nullptr;
        void* cb_ctx = nullptr;

        std::vector<int32_t> prompt_ids;
        std::vector<int32_t> history;
        std::vector<float>   prompt_lps;
        GenResult res{};
        SamplingParams sp{};
        int max_tokens = 32;
        int eos_id = Q4Plan::EOS_TOKEN_ID;
        uint64_t cache_salt = 0;
        bool want_prompt_logprobs = false;
        bool want_think_cap_50pct = false;

        int pos = 0;
        int dr_ctx_pos = 0;
        int32_t anchor = 0;
        uint64_t step_idx = 1;
        float frustum_ema = 2.5f;
        int sam_last_acc = 128;
        int pend_L = 0;
        int pend_parity = 0;
        LiveContextTracker ctx{};
        std::chrono::steady_clock::time_point t_decode_start{};
    };

    void prefill_into_batch_slot(BatchStreamSlot& sl, std::vector<BatchStreamSlot*>* decode_interleave = nullptr) {
        sl.res = GenResult{};
        sl.res.prompt_tokens = static_cast<int>(sl.prompt_ids.size());
        sl.prompt_lps.clear();
        sl.finished = false;
        sl.pend_L = 0;
        sl.pend_parity = 0;
        sl.frustum_ema = 2.5f;
        sl.sam_last_acc = 128;
        if (sl.prompt_ids.empty() || static_cast<int>(sl.prompt_ids.size()) >= max_ctx || sl.max_tokens <= 0) {
            sl.finished = true;
            return;
        }
        if (decode_interleave && !decode_interleave->empty()) {
            flush_c1_pending_gdn();
        }
        sl.max_tokens = std::min(sl.max_tokens, max_ctx - static_cast<int>(sl.prompt_ids.size()));
        const bool is_stoch = (sl.sp.temperature > 0.0f);
        auto t_pf0 = std::chrono::steady_clock::now();
        const int P = static_cast<int>(sl.prompt_ids.size());
        int off = 0;

        if (sl.slot_id == 0) {
            sl.res.prefix_queries = P;
            int restored_pos = 0;
            if (find_and_restore_prefix(sl.prompt_ids, restored_pos, sl.cache_salt, sl.want_prompt_logprobs)) {
                off = restored_pos;
                sl.res.prefix_hits = restored_pos;
            }
            sl.pos = off;
            sl.dr_ctx_pos = off;
            cur_pos = off;
            dr_ctx_pos = off;
        } else {
            sl.res.prefix_queries = P;
            int restored_pos = 0;
            if (find_and_restore_prefix_to_slot(sl.slot_id, sl.prompt_ids, restored_pos, sl.cache_salt, sl.want_prompt_logprobs)) {
                off = restored_pos;
                sl.res.prefix_hits = restored_pos;
            }
            sl.pos = off;
            sl.dr_ctx_pos = off;
        }

        int32_t* d_lp_tids = nullptr;
        float*   d_lp_out  = nullptr;
        if (sl.want_prompt_logprobs) {
            sl.prompt_lps.assign(static_cast<size_t>(P) + 1, 0.0f);
            ENG_CUDA_CHECK(cudaMalloc(&d_lp_tids, 64 * sizeof(int32_t)));
            ENG_CUDA_CHECK(cudaMalloc(&d_lp_out,  64 * sizeof(float)));
        }

        const bool use_pc = (sl.slot_id == 0) && prefix_cache.enabled && debug_dump_dir.empty();
        const bool do_p_minus_1_snap = use_pc && (P > 32);
        const int pf_c_align = std::max(512, std::min(ENG_MAX_PREFILL_CHUNK, prefill_chunk));
        const int base_snap_stride = std::max(prefix_cache.snap_stride, pf_c_align);
        const int eff_snap_stride = (P >= 8192)
            ? std::max(base_snap_stride, ((P + pf_c_align - 1) / pf_c_align) * pf_c_align)
            : prefix_cache.snap_stride;
        int last_snap_pos = (use_pc && !prefix_cache.snaps.empty()) ? prefix_cache.snaps.back()->pos : 0;
        int32_t first_tok = 0;

        while (off < P) {
            const int chunk_off = off;
            const bool has_running_dec = (decode_interleave != nullptr && !decode_interleave->empty());
            const int max_pf_c = has_running_dec
                ? std::min({ENG_MAX_PREFILL_CHUNK, prefill_chunk, 2048})
                : std::min(ENG_MAX_PREFILL_CHUNK, prefill_chunk);
            const int next_snap_pos = std::min(P - 1, last_snap_pos + eff_snap_stride);
            int chunk = 0;
            if (do_p_minus_1_snap && off < P - 1) {
                int cap_end = (next_snap_pos > sl.pos) ? next_snap_pos : (P - 1);
                chunk = std::min(max_pf_c, cap_end - off);
            } else {
                chunk = std::min(max_pf_c, P - off);
            }
            const bool is_last_chunk = (off + chunk == P);
            q4_set_i32_k<<<1, 1, 0, stream>>>(d_pos_base, sl.pos);
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, sl.prompt_ids.data() + off, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

            const int chunk_end = sl.pos + chunk;
            const bool need_dr_ctx = drafter.loaded && (
                (chunk_end > P - ENG_DR_RING_CAP) ||
                (do_p_minus_1_snap && chunk_end > next_snap_pos - ENG_DR_RING_CAP));

            const bool is_qsa = ((sl.pos + chunk) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
            if (((chunk == 1 && is_last_chunk) ||
                 (chunk == max_pf_c && !is_last_chunk && !need_dr_ctx) ||
                 (chunk == max_pf_c - 1 && !is_last_chunk)) &&
                use_cuda_graph && sl.slot_id == 0 && !sl.want_prompt_logprobs) {
                run_target_step_graphed(chunk, true, is_qsa, false, need_dr_ctx, sl.sp, is_last_chunk && is_stoch, 0, is_last_chunk);
            } else {
                enqueue_target_forward(chunk, true, is_qsa, false, need_dr_ctx, is_last_chunk,
                                       is_last_chunk && is_stoch, sl.sp.lm_mode, false, 0,
                                       sl.slot_id, nullptr, 1, 0, sl.pos);
            }
            if (drafter.loaded) {
                if (need_dr_ctx) enqueue_drafter_store_ctx_kv(chunk, sl.pos, sl.slot_id, 0);
                sl.dr_ctx_pos = sl.pos + chunk;
            }
            if (use_pc) {
                prefix_cache.cached_tokens.insert(prefix_cache.cached_tokens.end(),
                                                  sl.prompt_ids.begin() + off, sl.prompt_ids.begin() + off + chunk);
            }
            sl.pos += chunk;
            off += chunk;
            if (sl.slot_id == 0) { cur_pos = sl.pos; dr_ctx_pos = sl.dr_ctx_pos; }

            if (do_p_minus_1_snap && !is_last_chunk &&
                (off == P - 1 || (sl.pos - last_snap_pos >= eff_snap_stride))) {
                save_prefix_snapshot(sl.pos, false);
                last_snap_pos = sl.pos;
            }

            if (is_last_chunk) {
                if (!is_stoch) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(&h_pin->top1_p[0], d_top1_packed, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    first_tok = static_cast<int32_t>(h_pin->top1_p[0] & 0xFFFFFFFFull);
                } else {
                    sl.ctx.init_from_prompt(sl.prompt_ids);
                    const float pf_temp = resolve_phase_temp(sl.sp.temperature, sl.ctx.in_think, false, 0);
                    gpu_build_dist_top96_k<<<1, 128, 0, stream>>>(
                        lm_top32_dist_ptr(), 1, pf_temp, sl.sp.top_k, sl.sp.top_p,
                        d_p_ids, d_p_probs, d_p_lens, d_p_logits, d_p_ent,
                        1, sl.sp.seed, 0ull, 1, d_vout, nullptr, nullptr, nullptr, tp_size);
                    ENG_CUDA_CHECK(cudaMemcpyAsync(&h_pin->vout[0], d_vout, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    first_tok = h_pin->vout[0];
                }
            }

            if (sl.want_prompt_logprobs && d_lp_tids && d_lp_out) {
                const int V_loc = dims().vocab_local;
                int32_t h_tids[64];
                for (int sub = 0; sub < chunk; sub += 64) {
                    const int b_lp = std::min(64, chunk - sub);
                    for (int r = 0; r < b_lp; ++r) {
                        const int p_idx = chunk_off + sub + r;
                        h_tids[r] = (p_idx + 1 < P) ? sl.prompt_ids[p_idx + 1] : first_tok;
                    }
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_lp_tids, h_tids, b_lp * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    lt.run_bf16_f32(target.lm_head_bf16, x_buf + static_cast<size_t>(sub) * 2048, d_lm_full_logits, b_lp, V_loc, 2048, stream);
                    q4_teacher_logprob_f32_k<<<b_lp, 256, 0, stream>>>(d_lm_full_logits, d_lp_tids, d_lp_out, V_loc, dims().vocab_off);
                    ENG_CUDA_CHECK(cudaMemcpyAsync(sl.prompt_lps.data() + (chunk_off + sub + 1), d_lp_out, b_lp * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
                ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            }

            // Interleave 1 decode step for active in-flight streams between 1,024-tok prefill chunks (STAG. C4 < 0.3s gap!)
            if (!is_last_chunk && decode_interleave && !decode_interleave->empty()) {
                step_batch_decode(*decode_interleave);
                flush_c1_pending_gdn();
                decode_interleave->erase(
                    std::remove_if(decode_interleave->begin(), decode_interleave->end(),
                                   [](const BatchStreamSlot* s) { return s->finished; }),
                    decode_interleave->end());
            }
        }
        if (d_lp_tids) cudaFree(d_lp_tids);
        if (d_lp_out)  cudaFree(d_lp_out);
        auto t_pf1 = std::chrono::steady_clock::now();
        sl.res.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

        sl.history = sl.prompt_ids;
        sl.history.push_back(first_tok);
        sl.res.generated_ids.push_back(first_tok);
        sl.ctx.init_from_prompt(sl.prompt_ids);
        sl.ctx.track_tok(first_tok, h_tok_safety_lut, judge_lut_ver, judge_code_strict, has_code_moe_cfg() || (temp_code >= 0.0f));
        if (sl.sp.presence_penalty != 0.0f && d_gen_seen != nullptr) {
            uint8_t* slot_seen = d_gen_seen + static_cast<size_t>(sl.slot_id) * Q4Plan::VOCAB_SIZE;
            ENG_CUDA_CHECK(cudaMemsetAsync(slot_seen, 0, Q4Plan::VOCAB_SIZE, stream));
            q4_mark_seen_tok_k<<<1, 1, 0, stream>>>(slot_seen, first_tok);
        }
        if (sl.cb) sl.cb(first_tok, sl.cb_ctx);

        sl.anchor = first_tok;
        sl.step_idx = 1;
        sl.t_decode_start = std::chrono::steady_clock::now();

        if (sl.max_tokens <= 1 || q4_is_eos_tok(first_tok, sl.eos_id) || sl.pos + 2 >= max_ctx) {
            sl.finished = true;
            sl.res.decode_ms = 0.0;
            if (use_pc && sl.pos >= Q4PrefixCache::ARCHIVE_MIN_POS) save_prefix_snapshot(sl.pos, false);
            return;
        }
        if (sl.slot_id == 0 && enable_session_tage && d_tage_tbl) {
            ENG_CUDA_CHECK(cudaMemsetAsync(d_tage_tbl, 0, ENG_TAGE_TOTAL_SLOTS * sizeof(SessionTageSlot), stream));
            if (sl.history.size() > tage_ingest_cap) {
                if (d_tage_ingest_buf) cudaFree(d_tage_ingest_buf);
                tage_ingest_cap = std::max<size_t>(sl.history.size(), 32768);
                ENG_CUDA_CHECK(cudaMalloc(&d_tage_ingest_buf, tage_ingest_cap * sizeof(int32_t)));
            }
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_tage_ingest_buf, sl.history.data(), sl.history.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            session_tage_ingest_k<<<64, 128, 0, stream>>>(
                d_tage_tbl, d_tage_ingest_buf, static_cast<int>(sl.history.size()), 1, 0u, 2u);
        }
    }

    void step_batch_decode(std::vector<BatchStreamSlot*>& active) {
        const int B = static_cast<int>(active.size());
        if (B <= 0) return;
        const bool want_code_moe = has_code_moe_cfg();
        const bool want_code_fence_trk = want_code_moe || (temp_code >= 0.0f);

        // ---- Fast Path: Single Stream on Slot 0 -> Full UBTree-12 + Dual-SAM + Session-TAGE + Car #2 (0 ms B=1 overhead!) ----
        if (B == 1 && active[0]->slot_id == 0) {
            BatchStreamSlot* sl = active[0];
            if (sl->pend_L > 0) flush_pending_gdn_slot(0, sl->pend_L, sl->pend_parity);
            const bool is_stoch = (sl->sp.temperature > 0.0f);
            const bool use_pc = prefix_cache.enabled && debug_dump_dir.empty();

            if (!drafter.loaded) {
                h_pin->pos_base = sl->pos;
                h_pin->tok_ids[0] = sl->anchor;
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_pos_base, &h_pin->pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &h_pin->tok_ids[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                const bool is_qsa = ((sl->pos + 1) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
                run_target_step_graphed(1, true, is_qsa, false, false, sl->sp, is_stoch, 0);
                int32_t nxt = 0;
                if (!is_stoch) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(&h_pin->top1_p[0], d_top1_packed, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    nxt = static_cast<int32_t>(h_pin->top1_p[0] & 0xFFFFFFFFull);
                } else {
                    const float ar_temp = resolve_phase_temp(sl->sp.temperature, sl->ctx.in_think, sl->ctx.in_code_fence, sl->ctx.thermal_kick_rem);
                    gpu_build_dist_top96_k<<<1, 128, 0, stream>>>(
                        lm_top32_dist_ptr(), 1, ar_temp, sl->sp.top_k, sl->sp.top_p,
                        d_p_ids, d_p_probs, d_p_lens, d_p_logits, d_p_ent,
                        1, sl->sp.seed, sl->step_idx, 1, d_vout, nullptr, nullptr, nullptr, tp_size);
                    ENG_CUDA_CHECK(cudaMemcpyAsync(&h_pin->vout[0], d_vout, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    nxt = h_pin->vout[0];
                }
                if (use_pc) prefix_cache.cached_tokens.push_back(sl->anchor);
                sl->pos += 1; cur_pos = sl->pos;
                sl->res.decode_steps++; sl->step_idx++;
                sl->res.generated_ids.push_back(nxt); sl->history.push_back(nxt);
                sl->ctx.track_tok(nxt, h_tok_safety_lut, judge_lut_ver, judge_code_strict, want_code_fence_trk);
                if (sl->cb) sl->cb(nxt, sl->cb_ctx);
                sl->anchor = nxt;
                if (q4_is_eos_tok(nxt, sl->eos_id) || static_cast<int>(sl->res.generated_ids.size()) >= sl->max_tokens || sl->pos + ENG_MAX_SPEC_M >= max_ctx) {
                    sl->finished = true;
                }
                return;
            }

            const int rem_ctx_slots = std::max(2, max_ctx - sl->pos - 1);
            const int bs = std::min(rem_ctx_slots, (drafter.is_dspark16 && dspark_bs > 0) ? dspark_bs : drafter.block_size);
            const bool use_tree = is_tree_mode();
            const int t_kind = tree_kind_code();
            const int M_step = std::min(rem_ctx_slots, use_tree ? std::min(ENG_MAX_SPEC_M, std::max(bs, spec_m)) : bs);
            const int K_step = M_step - 1;
            int step_M = M_step;
            int step_K = K_step;
            bool step_use_tree = use_tree;

            sl->ctx.update_anti_loop(sl->history, h_tok_safety_lut, (enable_sam || enable_session_tage || d_tok_safety_lut || want_code_moe || sl->sp.soft_beta > 1.0f || thermal_kick_temp > 0.0f));
            SamplingParams step_sp = sl->sp;
            static const int s_auto_0tv_b1 = []() { const char* e = getenv("Q4_AUTO_0TV"); return e ? atoi(e) : 1; }();
            const bool use_auto_0tv_b1 = auto_0tv_dispatch && (s_auto_0tv_b1 > 0);
            if (rsm_force_block || (use_auto_0tv_b1 && is_stoch)) step_sp.rsm = RsmMode::BLOCK;
            step_sp.temperature = resolve_phase_temp(sl->sp.temperature, sl->ctx.in_think, sl->ctx.in_code_fence, sl->ctx.thermal_kick_rem);

            static const int s_b1_env_conf_dtfork = []() { const char* e = getenv("Q4_CONF_DTFORK"); return e ? atoi(e) : 0; }();
            static const float s_b1_env_dtfork_margin = []() { const char* e = getenv("Q4_CONF_DTFORK_MARGIN"); return e ? static_cast<float>(atof(e)) : 0.0f; }();
            const int raw_b1_dtfork = (conf_dtfork > 0) ? conf_dtfork : s_b1_env_conf_dtfork;
            const int eff_conf_dtfork = raw_b1_dtfork;
            const float eff_dtfork_margin = (s_b1_env_dtfork_margin > 0.5f) ? s_b1_env_dtfork_margin : conf_dtfork_margin;

            int sam_graft_len = 0;
            int32_t sam_graft_toks[8] = {0};
            bool sam_bypass = false;
            if (enable_sam && sam_query_upd && sl->ctx.anti_loop_lock == 0) {
                DualSamQueryResult sqr{};
                int32_t sam_draft[ENG_MAX_SPEC_M] = {0};
                float sam_conf[ENG_MAX_SPEC_M] = {0};
                const int raw_sam_m = std::min(rem_ctx_slots, (sam_bypass_m >= 8) ? std::min(ENG_MAX_SPEC_M, sam_bypass_m) : M_step);
                int sam_m = raw_sam_m;
                if (sam_adaptive && sam_bypass_m >= 64) {
                    if (sl->sam_last_acc >= 96)      sam_m = raw_sam_m;
                    else if (sl->sam_last_acc >= 56) sam_m = std::min(raw_sam_m, 128);
                    else if (sl->sam_last_acc >= 32) sam_m = std::min(raw_sam_m, 64);
                    else                             sam_m = std::min(raw_sam_m, 48);
                }
                const int sam_k = sam_m - 1;
                const int req_k = std::max(K_step, sam_k);
                const int32_t sam_prompt_lim = std::max<int32_t>(2, static_cast<int32_t>(sl->prompt_ids.size()));
                int32_t mlen = sam_query_upd(0, sl->history.data(), static_cast<int32_t>(sl->history.size()),
                                             std::min(2, sam_graft_min_match), ENG_MAX_SPEC_M, req_k, sam_prompt_lim, sam_draft, sam_conf, &sqr);
                const bool sam_from_prompt = (sqr.source == 0 && sqr.avail_len > 0);
                const bool allow_bypass = sam_from_prompt && !sl->ctx.in_think && (!use_tree || sam_bypass_m >= 8)
                                       && (!is_stoch || step_sp.rsm == RsmMode::STANDARD || step_sp.rsm == RsmMode::BLOCK);
                int chosen_bypass_m = 0;
                if (allow_bypass && mlen >= sam_min_match) {
                    if (sqr.avail_len >= sam_k) chosen_bypass_m = sam_m;
                    else if (sam_m > 160 && sqr.avail_len >= 159) chosen_bypass_m = 160;
                    else if (sam_m > 128 && sqr.avail_len >= 127) chosen_bypass_m = 128;
                    else if (sam_m > 96 && sqr.avail_len >= 95) chosen_bypass_m = 96;
                    else if (sam_m > 64 && sqr.avail_len >= 63) chosen_bypass_m = 64;
                    else if (sam_m > 48 && sqr.avail_len >= 47) chosen_bypass_m = 48;
                    else if (sam_m > 32 && sqr.avail_len >= 31) chosen_bypass_m = 32;
                    else if (sam_m > 24 && sqr.avail_len >= 23) chosen_bypass_m = 24;
                    else if (sam_m > 16 && sqr.avail_len >= 15) chosen_bypass_m = 16;
                    else if (sqr.avail_len >= K_step) chosen_bypass_m = M_step;
                }
                if (chosen_bypass_m >= 8) {
                    sam_bypass = true;
                    step_use_tree = false;
                    step_M = chosen_bypass_m;
                    step_K = chosen_bypass_m - 1;
                    sl->res.sam_bypass_steps++;
                    h_pin->tok_ids[0] = sl->anchor;
                    for (int i = 0; i < step_K; ++i) h_pin->tok_ids[1 + i] = sam_draft[i];
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_draft_toks, h_pin->tok_ids + 1, step_K * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_pin->tok_ids, step_M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    if (is_stoch) {
                        gpu_prep_sam_pointmass_q_k<<<1, 256, 0, stream>>>(d_draft_toks, d_q_ids, d_q_probs, d_q_lens, step_K);
                    }
                } else if ((use_tree || eff_conf_dtfork >= 3) && mlen >= sam_graft_min_match && sqr.avail_len >= 1) {
                    sam_graft_len = std::min({8, static_cast<int>(sqr.avail_len), bs - 1});
                    for (int i = 0; i < sam_graft_len; ++i) sam_graft_toks[i] = sam_draft[i];
                }
            }

            const int j_ctx_step = (sl->ctx.in_code_fence || sl->ctx.in_inline_code || sl->ctx.in_raw_code || sam_bypass || sl->ctx.anti_loop_lock > 0)
                                 ? 0 : (sl->ctx.in_think ? 2 : 1);
            const float step_soft_beta = (sl->ctx.anti_loop_lock > 0 || sl->ctx.soft_loop_lock > 0) ? 1.0f : sl->sp.soft_beta;
            const bool step_code_moe = want_code_moe && (sl->ctx.in_code_fence || sl->ctx.in_raw_code || sl->ctx.anti_loop_lock > 0);
            const int step_moe_prof = (sam_bypass && step_M >= 16 && (moe_sam_ecap >= 0 || moe_sam_2bit || moe_sam_tail_qtip || moe_sam_hero_mipmap >= 0))
                                    ? 3 : ((j_ctx_step == 2 && moe_think_ecap >= 0) ? 1 : (step_code_moe ? 2 : 0));

            if (!sam_bypass) {
                static const int s_b1_prose_t0 = []() { const char* e = getenv("Q4_PROSE_T0"); return e ? atoi(e) : 1; }();
                static const int s_b1_prose_max_m = []() { const char* e = getenv("Q4_PROSE_MAX_M"); return e ? atoi(e) : 8; }();
                static const float s_b1_prose_ema_cap = []() { const char* e = getenv("Q4_PROSE_EMA_CAP"); return e ? static_cast<float>(atof(e)) : 3.8f; }();
                static const int s_b1_conf_m = []() { const char* e = getenv("Q4_CONF_M"); return e ? atoi(e) : 1; }();
                static const int s_b1_conf_min_m = []() { const char* e = getenv("Q4_CONF_MIN_M"); return e ? std::max(2, std::min(16, atoi(e))) : 3; }();
                static const int s_b1_conf_max_m = []() { const char* e = getenv("Q4_CONF_MAX_M"); return e ? std::max(2, std::min(16, atoi(e))) : 16; }();
                static const int s_b1_conf_set = []() { const char* e = getenv("Q4_CONF_SET"); return e ? atoi(e) : 0; }();

                const bool prose_single_tile = (j_ctx_step == 1 && !step_use_tree && s_b1_prose_max_m >= 4 && sl->frustum_ema < s_b1_prose_ema_cap);
                const int step_bs = prose_single_tile ? std::min(bs, std::max(2, s_b1_prose_max_m)) : bs;
                if (!step_use_tree && step_M > step_bs) {
                    step_M = step_bs;
                    step_K = step_M - 1;
                }

                const size_t hn = sl->history.size();
                h_pin->dr_pos_base = sl->pos;
                h_pin->dr_tok_ids[0] = sl->anchor;
                for (int i = 1; i < step_bs; ++i) h_pin->dr_tok_ids[i] = drafter.mask_token_id;
                memset(&h_pin->hm, 0, sizeof(DrHeadMeta));
                h_pin->hm.bonus_tok = sl->anchor;
                h_pin->hm.step_idx = sl->step_idx;
                h_pin->hm.seed = sl->sp.seed;
                h_pin->hm.prev2_tok = (hn >= 2) ? sl->history[hn - 2] : -1;
                h_pin->hm.prev3_tok = (hn >= 3) ? sl->history[hn - 3] : -1;
                h_pin->hm.prev4_tok = (hn >= 4) ? sl->history[hn - 4] : -1;
                h_pin->hm.sam_graft_len = sam_graft_len;
                for (int i = 0; i < sam_graft_len; ++i) h_pin->hm.sam_graft_toks[i] = sam_graft_toks[i];
                const bool prose_force_t0 = (j_ctx_step == 1 && !step_use_tree && s_b1_prose_t0 > 0);
                const float dr_temp = (is_stoch && !prose_force_t0) ? resolve_draft_temp(step_sp.temperature) : 0.0f;
                h_pin->hm.temperature = dr_temp;
                h_pin->hm.pad_temp    = step_sp.temperature;
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_pos_base, &h_pin->dr_pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_tok_ids, h_pin->dr_tok_ids, step_bs * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_hm, &h_pin->hm, sizeof(DrHeadMeta), cudaMemcpyHostToDevice, stream));
                if (drafter.is_dspark16) {
                    const int hn_i = static_cast<int>(hn);
                    for (int i = 0; i < 5; ++i) h_pin->ds_hist5[i] = sl->history[std::max(0, hn_i - 5 + i)];
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_ds_hist_init, h_pin->ds_hist5, 5 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                }
                int step_2pass = 0;
                if (dspark_2pass > 0 && drafter.is_dspark16 && drafter.layer_causal[0]) {
                    if (dspark_2pass_mode == 0)      step_2pass = dspark_2pass;
                    else if (dspark_2pass_mode == 1) step_2pass = (j_ctx_step != 1) ? dspark_2pass : 0;
                    else if (dspark_2pass_mode == 2) step_2pass = (j_ctx_step == 2) ? dspark_2pass : 0;
                    else if (dspark_2pass_mode == 3) step_2pass = (j_ctx_step != 0) ? dspark_2pass : 0;
                    else if (dspark_2pass_mode == 4) step_2pass = (sl->frustum_ema < 5.0f) ? dspark_2pass : 0;
                }
                run_drafter_step_graphed(step_bs, dr_temp, sl->sp.seed, t_kind, step_M, 0, false, (sl->ctx.anti_loop_lock == 0), sl->sp.top_k, sl->sp.top_p, step_2pass);
                if (s_b1_conf_m > 0 && !step_use_tree && drafter.is_dspark16 && step_bs >= 3) {
                    const int k_avail = std::min(step_bs - 1, 15);
                    const float* conf_src = (s_b1_conf_m == 2) ? d_dr_top1_probs : d_dr_conf_probs;
                    ENG_CUDA_CHECK(cudaMemcpyAsync(h_pin->dr_conf, conf_src, k_avail * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    if (eff_conf_dtfork > 0 && d_dr_res_gain != nullptr) {
                        ENG_CUDA_CHECK(cudaMemcpyAsync(h_pin->dr_res_gain, d_dr_res_gain, k_avail * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    }
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    static constexpr double kTgtPcShort[17] = {
                        11.64, 11.64, 12.97, 13.74, 14.17, 14.59, 15.38, 15.52,
                        15.67, 16.95, 17.39, 17.70, 18.00, 18.26, 18.52, 18.77, 19.01
                    };
                    static constexpr double kTgtPcQsa[17] = {
                        12.10, 12.10, 13.45, 14.26, 15.11, 15.30, 15.92, 16.19,
                        16.46, 17.85, 18.28, 18.75, 19.22, 19.43, 19.63, 19.88, 20.13
                    };
                    const bool conf_is_qsa = ((sl->pos + 8) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
                    const double* kTgtPc = conf_is_qsa ? kTgtPcQsa : kTgtPcShort;
                    const double dr_fixed_ms = 0.82 + 0.039 * static_cast<double>(step_bs) + (step_2pass > 0 ? 0.65 : 0.0);
                    const double hc_qtip_off = target.has_hc_qtip ? 0.95 : 0.0;
                    const float t_eff = (step_sp.temperature > 0.0f) ? step_sp.temperature : 0.15f;
                    double eff_scale = 0.96, eff_gamma = 0.75;
                    if (t_eff > 0.35f && t_eff <= 0.70f) {
                        const double u = (static_cast<double>(t_eff) - 0.35) / 0.35;
                        eff_scale = 0.96 - 0.04 * u; eff_gamma = 0.75 + 0.18 * u;
                    } else if (t_eff > 0.70f) {
                        const double u = std::min(1.0, (static_cast<double>(t_eff) - 0.70) / 0.35);
                        eff_scale = 0.92 - 0.03 * u; eff_gamma = 0.93 + 0.10 * u;
                    }
                    const int rem_toks = std::max(1, sl->max_tokens - static_cast<int>(sl->res.generated_ids.size()));
                    const int prose_m_lim = prose_single_tile ? std::max(2, s_b1_prose_max_m) : 16;
                    const int max_cand_m = std::min({step_bs, s_b1_conf_max_m, prose_m_lim, 16, std::max(2, rem_toks)});
                    const int min_cand_m = std::min(s_b1_conf_min_m, max_cand_m);
                    double surv = 1.0, exp_tok = 1.0, best_rate = -1.0;
                    int best_m = min_cand_m;
                    double surv_at[16] = {0.0};
                    double q_at[16] = {0.0};
                    double exp_lin_at[17] = {1.0, 1.0};
                    for (int m = 2; m <= max_cand_m; ++m) {
                        const int d_idx = m - 2;
                        surv_at[d_idx] = surv;
                        float p = h_pin->dr_conf[d_idx];
                        double q = std::min(1.0, eff_scale * std::pow(static_cast<double>(std::max(1e-4f, std::min(1.0f, p))), eff_gamma));
                        q_at[d_idx] = q;
                        surv *= q; exp_tok += surv;
                        exp_lin_at[m] = exp_tok;
                        if (m < min_cand_m) continue;
                        if (s_b1_conf_set == 0 && (m == 7 || m == 9 || m == 11 || m == 13 || m == 15)) continue;
                        const double rate = std::min(exp_tok, static_cast<double>(rem_toks)) / std::max(8.0, kTgtPc[m] + dr_fixed_ms - hc_qtip_off);
                        if (rate > best_rate) { best_rate = rate; best_m = m; }
                    }
                    step_M = best_m;
                    step_K = best_m - 1;

                    // V5.9.1-RH (--conf-dtfork): Confidence-Paced Tile-Slack Residual DT-Fork Promotion (stacks with Block-DTFork!)
                    if (eff_conf_dtfork > 0 && k_avail >= 4) {
                        const int max_tree_lim = std::min({s_b1_conf_max_m, prose_m_lim, 16, std::max(2, rem_toks)});
                        const int cand_mt[3] = {8, 12, 16};
                        double best_tree_rate = best_rate * static_cast<double>(eff_dtfork_margin);
                        int best_tree_m = -1;
                        int best_tree_L = -1;
                        for (int ci = 0; ci < 3; ++ci) {
                            const int mt = cand_mt[ci];
                            if (mt > max_tree_lim) continue;
                            if (eff_conf_dtfork == 2 && mt > 8 && j_ctx_step == 1) continue;
                            if (eff_conf_dtfork >= 3 && best_m <= 8 && mt > 8) continue;
                            const int l_min = (eff_conf_dtfork >= 3)
                                            ? std::max(3, best_m - 1)
                                            : std::max(3, (mt == 8) ? 4 : ((mt == 12) ? 7 : 9));
                            const int l_max = std::min(k_avail, mt - 2);
                            for (int ls = l_min; ls <= l_max; ++ls) {
                                const int b_slots = mt - 1 - ls;
                                if (b_slots <= 0) continue;
                                double fgains[16];
                                int n_fg = 0;
                                if (eff_conf_dtfork >= 3 && sam_graft_len >= 2 && !sl->ctx.in_think) {
                                    fgains[n_fg++] = 0.22 * std::min(3, sam_graft_len);
                                }
                                const int d_lim = std::min(6, ls);
                                for (int d = 0; d < d_lim; ++d) {
                                    const double rg = static_cast<double>(h_pin->dr_res_gain[d]);
                                    const double g1 = surv_at[d] * (1.0 - q_at[d]) * rg;
                                    if (g1 > 0.015 && n_fg < 16) {
                                        fgains[n_fg++] = g1;
                                        if (d + 1 < k_avail && n_fg < 16) {
                                            const double g2 = g1 * (0.72 * q_at[d + 1]);
                                            if (g2 > 0.015) fgains[n_fg++] = g2;
                                        }
                                    }
                                }
                                if (n_fg == 0) continue;
                                for (int a = 0; a < n_fg - 1; ++a) {
                                    for (int b = a + 1; b < n_fg; ++b) {
                                        if (fgains[b] > fgains[a]) std::swap(fgains[a], fgains[b]);
                                    }
                                }
                                double delta_f = 0.0;
                                const int take = std::min(b_slots, n_fg);
                                for (int a = 0; a < take; ++a) delta_f += fgains[a];
                                const double exp_tr = std::min(static_cast<double>(rem_toks), exp_lin_at[ls + 1] + delta_f);
                                const double cost_tr = std::max(8.0, kTgtPc[mt] + dr_fixed_ms + 0.25 - hc_qtip_off);
                                const double rate_tr = exp_tr / cost_tr;
                                if (rate_tr > best_tree_rate) {
                                    best_tree_rate = rate_tr;
                                    best_tree_m = mt;
                                    best_tree_L = ls;
                                }
                            }
                        }
                        if (best_tree_m > 0 && best_tree_L > 0) {
                            step_use_tree = true;
                            step_M = best_tree_m;
                            step_K = best_tree_m - 1;
                            tree_car2_primary_only = 1;
                            launch_conf_dtfork_build(step_bs, step_M, best_tree_L, dr_temp, (sl->ctx.anti_loop_lock == 0));
                        }
                    }
                }
                gpu_prep_verify_ids_k<<<1, 32, 0, stream>>>(sl->anchor, d_draft_toks, d_tok_ids, step_K);
            }
            if (!step_use_tree && (moe_ecap > 0 || moe_code_ecap > 0 || moe_sam_ecap > 0)) {
                compute_tok_reach_k<<<1, 1, 0, stream>>>(
                    sam_bypass ? nullptr : d_dr_top1_probs, nullptr, nullptr, nullptr, nullptr,
                    d_tok_reach, step_M, sam_bypass ? 1 : 0, 0);
            }

            h_pin->pos_base = sl->pos;
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_pos_base, &h_pin->pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            if (enable_c1_lazy_gdn) {
                h_pin->pending_gdn = PendingGdnCommit{c1_pend_L, c1_pend_use_path, c1_pend_parity, 0};
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_pending_gdn, &h_pin->pending_gdn, sizeof(PendingGdnCommit), cudaMemcpyHostToDevice, stream));
            }
            static const float s_vl1_tau_b1 = []() { const char* e = getenv("Q4_VL1_TAU"); return e ? static_cast<float>(atof(e)) : 0.0f; }();
            const float eff_vl1_tau_s1 = (vl1_tau > 0.0f) ? vl1_tau : s_vl1_tau_b1;
            vl1_step_active = (eff_vl1_tau_s1 > 0.0f && !step_use_tree && !sam_bypass && drafter.is_dspark16 && step_M >= 3);
            if (vl1_step_active) {
                q4_vl1_build_mask_b1_k<<<1, 32, 0, stream>>>(d_dr_conf_probs, d_vl1_src_row, d_vl1_k_cap, step_M, eff_vl1_tau_s1);
            }
            const bool is_qsa = ((sl->pos + step_M) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
            run_target_step_graphed(step_M, false, is_qsa, step_use_tree, true, sl->sp, is_stoch, step_moe_prof);

            const bool need_vmeta = is_stoch || (enable_session_tage && d_tage_tbl != nullptr);
            int rlen = 0;
            if (need_vmeta) {
                const size_t hn = sl->history.size();
                rlen = std::min<int>(static_cast<int>(hn), 64);
                for (int i = 0; i < rlen; ++i) h_pin->recent_hist[i] = sl->history[hn - rlen + i];
                memset(&h_pin->vm, 0, sizeof(VerifyStepMeta));
                h_pin->vm.step_idx = sl->step_idx;
                h_pin->vm.seed = sl->sp.seed;
                h_pin->vm.soft_beta = step_soft_beta;
                h_pin->vm.ctx_mode = j_ctx_step;
                h_pin->vm.recent_hist_len = rlen;
                const int ht = std::min<int>(static_cast<int>(hn), 4);
                h_pin->vm.hist_tail_len = ht;
                for (int i = 0; i < ht; ++i) h_pin->vm.hist_tail4[4 - ht + i] = sl->history[hn - ht + i];
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_vm, &h_pin->vm, sizeof(VerifyStepMeta), cudaMemcpyHostToDevice, stream));
                if (is_stoch && rlen > 0) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_recent_hist, h_pin->recent_hist, rlen * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                }
            }

            const bool j_need_sig = is_stoch && (d_tok_safety_lut != nullptr) && (j_ctx_step > 0) &&
                                    (judge_max_bridges > 0 || judge_direct_dz > 0.0f);
            SamplingParams verify_sp = step_sp;
            if (sam_bypass) verify_sp.rsm = RsmMode::STANDARD;
            run_verify_c1_graphed(step_M, step_use_tree, is_stoch, j_need_sig, verify_sp);
            vl1_step_active = false;
            ENG_CUDA_CHECK(cudaMemcpyAsync(h_pin->vout, d_vout, (3 + step_K) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));

            int n_acc = h_pin->vout[0];
            int32_t bonus_tok = h_pin->vout[1];
            if (is_stoch && has_phase_temp_cfg()) {
                for (int i = 0; i < n_acc; ++i) {
                    const int32_t tk_i = h_pin->vout[3 + i];
                    const bool hit_think_edge = (temp_think >= 0.0f || thermal_kick_temp > 0.0f) &&
                                                ((sl->ctx.in_think && tk_i == 248069) || (!sl->ctx.in_think && tk_i == 248068));
                    const bool hit_code_edge  = (!sl->ctx.in_think && temp_code >= 0.0f) &&
                                                (tk_i == 52451 || tk_i == 71093);
                    if (hit_think_edge || hit_code_edge) {
                        n_acc = i;
                        bonus_tok = tk_i;
                        break;
                    }
                }
            }
            const bool do_compact = step_use_tree && (n_acc > 0) && (h_pin->vout[2] != 0);
            const int L_commit = n_acc + 1;
            if (sam_bypass) sl->sam_last_acc = n_acc;
            else            sl->frustum_ema = 0.85f * sl->frustum_ema + 0.15f * static_cast<float>(L_commit);
            run_post_commit_c1_graphed(sl->pos, L_commit, step_use_tree, do_compact, !enable_c1_lazy_gdn);
            if (enable_c1_lazy_gdn) {
                if (do_compact) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_pending_path, d_commit_path, L_commit * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
                }
                c1_pend_L = L_commit;
                c1_pend_use_path = do_compact ? 1 : 0;
                c1_pend_parity ^= 1;
            }
            if (use_pc) {
                prefix_cache.cached_tokens.push_back(sl->anchor);
                for (int i = 0; i < n_acc; ++i) prefix_cache.cached_tokens.push_back(h_pin->vout[3 + i]);
            }
            sl->pos += L_commit; sl->dr_ctx_pos = sl->pos;
            cur_pos = sl->pos; dr_ctx_pos = sl->pos;

            sl->res.decode_steps++; sl->res.draft_steps++;
            if (do_compact) sl->res.branch_win_steps++;
            sl->res.draft_tokens += step_K; sl->res.accepted_tokens += n_acc;
            for (int i = 0; i < n_acc && i < ENG_MAX_SPEC_M; ++i) sl->res.accepted_per_pos[i]++;
            sl->step_idx++;

            bool hit_eos = false;
            for (int i = 0; i < n_acc && static_cast<int>(sl->res.generated_ids.size()) < sl->max_tokens; ++i) {
                int32_t tk = h_pin->vout[3 + i];
                sl->res.generated_ids.push_back(tk); sl->history.push_back(tk);
                sl->ctx.track_tok(tk, h_tok_safety_lut, judge_lut_ver, judge_code_strict, want_code_fence_trk);
                if (sl->cb) sl->cb(tk, sl->cb_ctx);
                if (q4_is_eos_tok(tk, sl->eos_id)) { hit_eos = true; break; }
            }
            if (!hit_eos && static_cast<int>(sl->res.generated_ids.size()) < sl->max_tokens) {
                sl->res.generated_ids.push_back(bonus_tok); sl->history.push_back(bonus_tok);
                sl->ctx.track_tok(bonus_tok, h_tok_safety_lut, judge_lut_ver, judge_code_strict, want_code_fence_trk);
                if (sl->cb) sl->cb(bonus_tok, sl->cb_ctx);
                if (q4_is_eos_tok(bonus_tok, sl->eos_id)) hit_eos = true;
            }
            sl->anchor = bonus_tok;
            if (!hit_eos && static_cast<int>(sl->res.generated_ids.size()) < sl->max_tokens && sl->pos + ENG_MAX_SPEC_M < max_ctx) {
                const char* brk_why = sl->ctx.detect_think_loop(sl->res.generated_ids);
                if (!brk_why && sl->want_think_cap_50pct && sl->ctx.in_think && sl->ctx.think_breaks_cnt == 0 && sl->max_tokens >= 4096) {
                    const int think_cap = sl->max_tokens / 2;
                    if (static_cast<int>(sl->res.generated_ids.size()) >= think_cap) brk_why = "think_budget_50pct";
                }
                if (brk_why) {
                    const int prev_think_toks = sl->ctx.think_toks_cur;
                    flush_c1_pending_gdn();
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    h_pin->pos_base = sl->pos;
                    h_pin->tok_ids[0] = sl->anchor;
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_pos_base, &h_pin->pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &h_pin->tok_ids[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    const bool is_qsa_brk = ((sl->pos + 1) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
                    enqueue_target_forward(1, false, is_qsa_brk, false, true, false, false, sl->sp.lm_mode, false, 0);
                    enqueue_post_commit_c1_core(1, false, true);
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (use_pc) prefix_cache.cached_tokens.push_back(sl->anchor);
                    sl->pos += 1; sl->dr_ctx_pos = sl->pos;
                    cur_pos = sl->pos; dr_ctx_pos = sl->pos;
                    constexpr int32_t kThinkEndId = 248069;
                    sl->res.generated_ids.push_back(kThinkEndId);
                    sl->history.push_back(kThinkEndId);
                    sl->ctx.track_tok(kThinkEndId, h_tok_safety_lut, judge_lut_ver, judge_code_strict, want_code_fence_trk);
                    sl->ctx.think_breaks_cnt++;
                    if (sl->cb) sl->cb(kThinkEndId, sl->cb_ctx);
                    fprintf(stderr, "[q4_think_guard] B1 broke deliberation loop after %d think tokens (reason=%s, pos=%d) -> emitted </think>\n",
                            prev_think_toks, brk_why, sl->pos);
                    sl->anchor = kThinkEndId;
                }
            }
            if (hit_eos || static_cast<int>(sl->res.generated_ids.size()) >= sl->max_tokens || sl->pos + ENG_MAX_SPEC_M >= max_ctx) {
                flush_c1_pending_gdn();
                sl->finished = true;
            }
            return;
        }
        flush_c1_pending_gdn();

        // ---- Batched Packed Path (B=2..64 OR B=1 on slot_id > 0): ONE Target Forward + ONE Sync! ----
        const int bs = !drafter.loaded ? 1 : ((drafter.is_dspark16 && dspark_bs > 0) ? dspark_bs : drafter.block_size);
        const int M_b = !drafter.loaded ? 1
                      : ((batch_mb_override > 0) ? std::max(1, std::min(batch_mb_override, bs))
                                                 : ((B <= 3) ? std::min(bs, 8) : ((B == 4) ? std::min(bs, 6) : 4)));
        const int K_b = M_b - 1;

        int j_ctx_b[ENG_MAX_BATCH];
        float soft_beta_b[ENG_MAX_BATCH];
        bool any_code_moe = false;
        bool all_think = true;
        bool any_qsa = false;
        bool any_stoch = false;

        // 1. Batched Packed Drafting & Packing (ONE 5L weight pass + ONE lm_head + ZERO host sync!)
        int slot_ids_b[ENG_MAX_BATCH];
        float temps_b[ENG_MAX_BATCH];
        float dr_temps_b[ENG_MAX_BATCH];
        uint64_t seeds_b[ENG_MAX_BATCH];
        int copy_qs_b[ENG_MAX_BATCH];
        for (int b = 0; b < B; ++b) {
            BatchStreamSlot* sl = active[b];
            const bool s_stoch = (sl->sp.temperature > 0.0f);
            any_stoch |= s_stoch;
            any_qsa |= (((sl->pos + M_b) >> 2) > Q4Plan::QSA_GROUP_BUDGET);

            sl->ctx.update_anti_loop(sl->history, h_tok_safety_lut, (d_tok_safety_lut || want_code_moe || sl->sp.soft_beta > 1.0f || thermal_kick_temp > 0.0f));
            const int jc = (sl->ctx.in_code_fence || sl->ctx.in_inline_code || sl->ctx.in_raw_code || sl->ctx.anti_loop_lock > 0)
                         ? 0 : (sl->ctx.in_think ? 2 : 1);
            j_ctx_b[b] = jc;
            soft_beta_b[b] = (sl->ctx.anti_loop_lock > 0 || sl->ctx.soft_loop_lock > 0) ? 1.0f : sl->sp.soft_beta;
            if (want_code_moe && (sl->ctx.in_code_fence || sl->ctx.in_raw_code || sl->ctx.anti_loop_lock > 0)) any_code_moe = true;
            if (jc != 2) all_think = false;

            slot_ids_b[b] = sl->slot_id;
            h_pin->slot_ids_b[b] = sl->slot_id;
            temps_b[b]    = resolve_phase_temp(sl->sp.temperature, sl->ctx.in_think, sl->ctx.in_code_fence, sl->ctx.thermal_kick_rem);
            dr_temps_b[b] = s_stoch ? resolve_draft_temp(temps_b[b]) : 0.0f;
            seeds_b[b]    = sl->sp.seed;
            copy_qs_b[b]  = s_stoch ? 1 : 0;

            if (drafter.loaded && M_b > 1) {
                h_pin->dr_pos_base_b[b] = sl->pos;
                h_pin->dr_tok_ids[b * M_b + 0] = sl->anchor;
                for (int i = 1; i < M_b; ++i) h_pin->dr_tok_ids[b * M_b + i] = drafter.mask_token_id;
                memset(&h_pin->hm_b[b], 0, sizeof(DrHeadMeta));
                h_pin->hm_b[b].bonus_tok = sl->anchor;
                h_pin->hm_b[b].step_idx = sl->step_idx;
                h_pin->hm_b[b].seed = sl->sp.seed;
                h_pin->hm_b[b].temperature = dr_temps_b[b];
                if (drafter.is_dspark16) {
                    const size_t hn = sl->history.size();
                    h_pin->ds_hist5_b[b][0] = (hn >= 5) ? sl->history[hn - 5] : 0;
                    h_pin->ds_hist5_b[b][1] = (hn >= 4) ? sl->history[hn - 4] : 0;
                    h_pin->ds_hist5_b[b][2] = (hn >= 3) ? sl->history[hn - 3] : 0;
                    h_pin->ds_hist5_b[b][3] = (hn >= 2) ? sl->history[hn - 2] : 0;
                    h_pin->ds_hist5_b[b][4] = sl->anchor;
                }
            } else {
                h_pin->tok_ids[b] = sl->anchor;
            }
        }
        if (drafter.loaded && M_b > 1) {
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_pin->slot_ids_b, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_pos_base_b, h_pin->dr_pos_base_b, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_tok_ids, h_pin->dr_tok_ids, B * M_b * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_hm_b, h_pin->hm_b, B * sizeof(DrHeadMeta), cudaMemcpyHostToDevice, stream));
            if (drafter.is_dspark16) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_ds_hist_init, h_pin->ds_hist5_b, B * 5 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            }
            run_drafter_batch_graphed(B, M_b, slot_ids_b, dr_temps_b, seeds_b, copy_qs_b);
        } else {
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_pin->tok_ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            if (moe_ecap > 0) {
                compute_tok_reach_k<<<1, 1, 0, stream>>>(nullptr, nullptr, nullptr, nullptr, nullptr, d_tok_reach, B, 1, 0);
            }
        }

        // 2. ONE Packed Target Forward for ALL B Streams!
        memset(&h_pin->bmeta, 0, sizeof(BatchPackMeta));
        h_pin->bmeta.B = B;
        h_pin->bmeta.M_b = M_b;
        for (int b = 0; b < B; ++b) {
            h_pin->bmeta.slot_id[b]     = active[b]->slot_id;
            h_pin->bmeta.pos_base[b]    = active[b]->pos;
            h_pin->bmeta.pend_L[b]      = active[b]->pend_L;
            h_pin->bmeta.pend_parity[b] = active[b]->pend_parity;
        }
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_bmeta, &h_pin->bmeta, sizeof(BatchPackMeta), cudaMemcpyHostToDevice, stream));

        const int batch_moe_prof = any_code_moe ? 2 : ((all_think && moe_think_ecap >= 0) ? 1 : 0);
        static const float s_vl1_tau_bat = []() { const char* e = getenv("Q4_VL1_TAU"); return e ? static_cast<float>(atof(e)) : 0.0f; }();
        const float eff_vl1_tau_b = (vl1_tau > 0.0f) ? vl1_tau : s_vl1_tau_bat;
        vl1_step_active = (eff_vl1_tau_b > 0.0f && M_b >= 2 && drafter.loaded);
        if (vl1_step_active) {
            q4_vl1_build_mask_batched_k<<<(B + 31) / 32, 32, 0, stream>>>(
                d_b_q_probs, d_b_q_lens, d_vl1_src_row, d_vl1_k_cap, B, M_b, eff_vl1_tau_b);
        }
        run_target_batch_graphed(B, M_b, any_qsa, any_stoch, active[0]->sp.lm_mode, batch_moe_prof);

        // 3. Zero-Loop Batched GPU Verification (1 bulk H2D + 2 kernel launches + 1 sync!)
        bool homo_std = (B > 1 && M_b > 1 && judge_max_bridges == 0 && judge_direct_dz <= 0.0f &&
                         active[0]->sp.rsm == RsmMode::STANDARD && active[0]->sp.soft_beta <= 1.0f &&
                         active[0]->sp.fly_tau <= 0.0f && !active[0]->sp.safefly_w1 &&
                         active[0]->sp.presence_penalty == 0.0f);
        if (homo_std) {
            for (int b = 1; b < B; ++b) {
                if (temps_b[b] != temps_b[0] ||
                    active[b]->sp.top_k != active[0]->sp.top_k ||
                    active[b]->sp.top_p != active[0]->sp.top_p ||
                    active[b]->sp.rsm != RsmMode::STANDARD ||
                    active[b]->sp.safefly_w1 ||
                    active[b]->sp.presence_penalty != 0.0f) { homo_std = false; break; }
            }
        }
        if (homo_std) {
            const bool is_g = (temps_b[0] <= 0.0f);
            if (!is_g) {
                for (int b = 0; b < B; ++b) {
                    memset(&h_pin->vm_b[b], 0, sizeof(VerifyStepMeta));
                    h_pin->vm_b[b].step_idx = active[b]->step_idx;
                    h_pin->vm_b[b].seed     = active[b]->sp.seed;
                }
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_vm_b, h_pin->vm_b, B * sizeof(VerifyStepMeta), cudaMemcpyHostToDevice, stream));
                gpu_build_dist_top96_k<<<B * M_b, 128, 0, stream>>>(
                    lm_top32_dist_ptr(), B * M_b, temps_b[0], active[0]->sp.top_k, active[0]->sp.top_p,
                    d_p_ids, d_p_probs, d_p_lens, d_p_logits, d_p_ent,
                    0, active[0]->sp.seed, active[0]->step_idx, 1, nullptr, nullptr, nullptr, nullptr, tp_size);
            } else {
                // Greedy fast-path still fills top-1 via gpu_verify_greedy_lin_k per stream OR q4_verify_std_batched_k
                gpu_build_dist_top96_k<<<B * M_b, 128, 0, stream>>>(
                    lm_top32_dist_ptr(), B * M_b, 1.0f, 1, 1.0f,
                    d_p_ids, d_p_probs, d_p_lens, d_p_logits, d_p_ent,
                    0, 0, 0, 1, nullptr, nullptr, nullptr, nullptr, tp_size);
            }
            q4_verify_std_batched_k<<<B, 32, 0, stream>>>(
                d_b_draft_toks, d_b_q_ids, d_b_q_probs, d_b_q_lens,
                d_p_ids, d_p_probs, d_p_lens, d_vm_b, d_vout_b,
                B, M_b, is_g ? 1 : 0, vl1_step_active ? d_vl1_k_cap : nullptr);
        } else {
        for (int b = 0; b < B; ++b) {
            BatchStreamSlot* sl = active[b];
            const bool s_stoch = (temps_b[b] > 0.0f);
            const int tok_off = b * M_b;
            uint8_t* slot_seen = (sl->sp.presence_penalty != 0.0f && d_gen_seen != nullptr)
                ? (d_gen_seen + static_cast<size_t>(sl->slot_id) * Q4Plan::VOCAB_SIZE)
                : nullptr;
            if (M_b == 1) {
                if (s_stoch) {
                    gpu_build_dist_top96_k<<<1, 128, 0, stream>>>(
                        lm_top32_dist_ptr() + tok_off * 32, 1, temps_b[b], sl->sp.top_k, sl->sp.top_p,
                        d_p_ids + tok_off * 32, d_p_probs + tok_off * 32, d_p_lens + tok_off,
                        d_p_logits + tok_off * 32, d_p_ent + tok_off,
                        1, sl->sp.seed, sl->step_idx, 1, d_vout_b + b * 32, nullptr, nullptr, nullptr, tp_size,
                        sl->sp.presence_penalty, slot_seen, nullptr, nullptr, B * M_b);
                }
            } else if (!s_stoch) {
                gpu_verify_greedy_lin_k<<<1, 32, 0, stream>>>(
                    d_top1_packed + tok_off, d_b_draft_toks + b * ENG_MAX_SPEC_M, K_b, d_vout_b + b * 32);
            } else {
                const size_t hn = sl->history.size();
                const int rlen = std::min<int>(static_cast<int>(hn), 64);
                for (int i = 0; i < rlen; ++i) h_pin->recent_hist_b[b][i] = sl->history[hn - rlen + i];
                memset(&h_pin->vm_b[b], 0, sizeof(VerifyStepMeta));
                h_pin->vm_b[b].step_idx = sl->step_idx;
                h_pin->vm_b[b].seed = sl->sp.seed;
                h_pin->vm_b[b].soft_beta = soft_beta_b[b];
                h_pin->vm_b[b].ctx_mode = j_ctx_b[b];
                h_pin->vm_b[b].recent_hist_len = rlen;
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_vm_b + b, &h_pin->vm_b[b], sizeof(VerifyStepMeta), cudaMemcpyHostToDevice, stream));
                if (rlen > 0) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_recent_hist_b + b * 64, h_pin->recent_hist_b[b], rlen * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                }
                gpu_build_dist_top96_k<<<M_b, 128, 0, stream>>>(
                    lm_top32_dist_ptr() + tok_off * 32, M_b, temps_b[b], sl->sp.top_k, sl->sp.top_p,
                    d_p_ids + tok_off * 32, d_p_probs + tok_off * 32, d_p_lens + tok_off,
                    d_p_logits + tok_off * 32, d_p_ent + tok_off,
                    0, sl->sp.seed, sl->step_idx, 1, nullptr, nullptr, nullptr, nullptr, tp_size,
                    sl->sp.presence_penalty, slot_seen, d_b_draft_toks + b * ENG_MAX_SPEC_M, nullptr, B * M_b);
                const bool j_need_sig = (d_tok_safety_lut != nullptr) && (j_ctx_b[b] > 0) &&
                                        (judge_max_bridges > 0 || judge_direct_dz > 0.0f);
                if (j_need_sig) {
                    judge_compute_signals_k<<<M_b, 32, 0, stream>>>(
                        target.embed_tokens, x_buf + static_cast<size_t>(tok_off) * 2048,
                        d_b_draft_toks + b * ENG_MAX_SPEC_M, nullptr, d_p_ids + tok_off * 32,
                        d_judge_emb_cos + tok_off, d_judge_h_cos + tok_off, M_b, 0);
                }
                gpu_verify_block_or_std_k<<<1, 32, 0, stream>>>(
                    d_b_draft_toks + b * ENG_MAX_SPEC_M,
                    d_b_q_ids + (b * ENG_MAX_SPEC_M) * 32,
                    d_b_q_probs + (b * ENG_MAX_SPEC_M) * 32,
                    d_b_q_lens + b * ENG_MAX_SPEC_M,
                    d_p_ids + tok_off * 32, d_p_probs + tok_off * 32, d_p_lens + tok_off,
                    d_p_logits + tok_off * 32, d_p_ent + tok_off,
                    K_b, (sl->sp.rsm == RsmMode::STANDARD) ? 1 : 0, sl->sp.fly_tau,
                    soft_beta_b[b], sl->sp.soft_hmin, sl->sp.soft_dz, sl->sp.soft_pmin,
                    sl->sp.seed, sl->step_idx, d_vout_b + b * 32, 0,
                    sl->sp.safefly_w1 ? 1 : 0, sl->sp.safefly_max_bridges,
                    d_tok_safety_lut,
                    j_need_sig ? (d_judge_emb_cos + tok_off) : nullptr,
                    j_need_sig ? (d_judge_h_cos + tok_off) : nullptr,
                    j_ctx_b[b], judge_code_strict, judge_max_bridges, judge_min_cont,
                    judge_hmin, judge_dz, judge_pmin, judge_cos_min, judge_soft_beta,
                    judge_direct_p, judge_direct_dz, judge_think_mult, judge_lut_ver,
                    rlen > 0 ? (d_recent_hist_b + b * 64) : nullptr, rlen, d_vm_b + b);
            }
        }
        }
        ENG_CUDA_CHECK(cudaMemcpyAsync(h_pin->vout_b, d_vout_b, B * 32 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        vl1_step_active = false;
        if (M_b == 1) {
            ENG_CUDA_CHECK(cudaMemcpyAsync(h_pin->top1_p, d_top1_packed, B * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
        }
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));

        // 4. Per-Stream Commit (Lazy GDN + Immediate PLE/QSA + Batched Drafter KV!) & Token Emit!
        int commit_pos_b[ENG_MAX_BATCH];
        int commit_L_b[ENG_MAX_BATCH];
        for (int b = 0; b < B; ++b) {
            BatchStreamSlot* sl = active[b];
            const int sid = sl->slot_id;
            const bool use_pc = (sid == 0) && prefix_cache.enabled && debug_dump_dir.empty();

            int n_acc = 0;
            int32_t bonus_tok = 0;
            if (M_b == 1) {
                bonus_tok = (temps_b[b] > 0.0f) ? h_pin->vout_b[b][0]
                                                : static_cast<int32_t>(h_pin->top1_p[b] & 0xFFFFFFFFull);
            } else {
                n_acc = h_pin->vout_b[b][0];
                bonus_tok = h_pin->vout_b[b][1];
                if (temps_b[b] > 0.0f && has_phase_temp_cfg()) {
                    for (int i = 0; i < n_acc; ++i) {
                        const int32_t tk_i = h_pin->vout_b[b][3 + i];
                        const bool hit_think_edge = (temp_think >= 0.0f || thermal_kick_temp > 0.0f) &&
                                                    ((sl->ctx.in_think && tk_i == 248069) || (!sl->ctx.in_think && tk_i == 248068));
                        const bool hit_code_edge  = (!sl->ctx.in_think && temp_code >= 0.0f) &&
                                                    (tk_i == 52451 || tk_i == 71093);
                        if (hit_think_edge || hit_code_edge) {
                            n_acc = i;
                            bonus_tok = tk_i;
                            break;
                        }
                    }
                }
            }
            const int L_commit = n_acc + 1;
            commit_pos_b[b] = sl->pos;
            commit_L_b[b]   = L_commit;
            h_pin->slot_ids_b[b]   = sid;
            h_pin->commit_pos_b[b] = sl->pos;
            h_pin->commit_L_b[b]   = L_commit;

            // Defer GDN Conv1D + SSM to next step's fused prologue; PLE + QSA committed in 2 batched launches below!
            sl->pend_L = L_commit;
            sl->pend_parity ^= 1;
            if (use_pc && sid == 0) {
                prefix_cache.cached_tokens.push_back(sl->anchor);
                for (int i = 0; i < n_acc; ++i) prefix_cache.cached_tokens.push_back(h_pin->vout_b[b][3 + i]);
            }
            sl->pos += L_commit;
            sl->dr_ctx_pos = sl->pos;
            if (sid == 0) { cur_pos = sl->pos; dr_ctx_pos = sl->pos; }

            sl->res.decode_steps++;
            if (M_b > 1) {
                sl->res.draft_steps++;
                sl->res.draft_tokens += K_b;
                sl->res.accepted_tokens += n_acc;
                for (int i = 0; i < n_acc && i < ENG_MAX_SPEC_M; ++i) sl->res.accepted_per_pos[i]++;
            }
            sl->step_idx++;

            bool hit_eos = false;
            uint8_t* slot_seen = (sl->sp.presence_penalty != 0.0f && d_gen_seen != nullptr)
                ? (d_gen_seen + static_cast<size_t>(sid) * Q4Plan::VOCAB_SIZE)
                : nullptr;
            for (int i = 0; i < n_acc && static_cast<int>(sl->res.generated_ids.size()) < sl->max_tokens; ++i) {
                int32_t tk = h_pin->vout_b[b][3 + i];
                sl->res.generated_ids.push_back(tk);
                sl->history.push_back(tk);
                sl->ctx.track_tok(tk, h_tok_safety_lut, judge_lut_ver, judge_code_strict, want_code_fence_trk);
                if (slot_seen) q4_mark_seen_tok_k<<<1, 1, 0, stream>>>(slot_seen, tk);
                if (sl->cb) sl->cb(tk, sl->cb_ctx);
                if (q4_is_eos_tok(tk, sl->eos_id)) { hit_eos = true; break; }
            }
            if (!hit_eos && static_cast<int>(sl->res.generated_ids.size()) < sl->max_tokens) {
                sl->res.generated_ids.push_back(bonus_tok);
                sl->history.push_back(bonus_tok);
                sl->ctx.track_tok(bonus_tok, h_tok_safety_lut, judge_lut_ver, judge_code_strict, want_code_fence_trk);
                if (slot_seen) q4_mark_seen_tok_k<<<1, 1, 0, stream>>>(slot_seen, bonus_tok);
                if (sl->cb) sl->cb(bonus_tok, sl->cb_ctx);
                if (q4_is_eos_tok(bonus_tok, sl->eos_id)) hit_eos = true;
            }
            sl->anchor = bonus_tok;
            if (hit_eos || static_cast<int>(sl->res.generated_ids.size()) >= sl->max_tokens || sl->pos + std::max(2, M_b) >= max_ctx) {
                flush_pending_gdn_slot(sid, sl->pend_L, sl->pend_parity);
                sl->finished = true;
            }
        }
        // Zero-Loop Batched PLE + QSA Commit for ALL B streams in 2 kernel launches!
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids,   h_pin->slot_ids_b,   B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_b_commit_pos, h_pin->commit_pos_b, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_b_commit_L,   h_pin->commit_L_b,   B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (target.ple.loaded) {
            q4_ple_commit_batched_k<<<dim3(32, B), 256, 0, stream>>>(
                ple_prev_toks, ple_conv_state, ple_stash_toks, ple_stash_gv_norm,
                d_b_slot_ids, d_b_commit_L, B);
        }
        q4_qsa_commit_batched_k<<<dim3(num_attn_slots(), B), 128, 0, stream>>>(
            qsa_k_tail, qsa_stash_k, d_b_slot_ids, d_b_commit_pos, d_b_commit_L, B);
        if (drafter.loaded && M_b > 1) {
            enqueue_drafter_store_ctx_kv_batched(B, M_b, slot_ids_b, commit_pos_b, commit_L_b);
        }
    }

    // ---- CLI Concurrent Batch Benchmark Driver (`--max-batch 4 --batch-cli`) ----
    std::vector<GenResult> generate_batch_cli(
        const std::vector<std::vector<int32_t>>& prompts,
        int max_tokens,
        const SamplingParams& sp,
        int eos_id = Q4Plan::EOS_TOKEN_ID
    ) {
        const int N = static_cast<int>(prompts.size());
        std::vector<GenResult> results(N);
        std::vector<BatchStreamSlot> slots(max_batch);
        std::vector<int> slot_req_idx(max_batch, -1);
        for (int s = 0; s < max_batch; ++s) slots[s].slot_id = s;

        int next_req = 0;
        auto t_wall0 = std::chrono::steady_clock::now();
        double wall_decode_ms = 0.0;
        double pure_decode_ms = 0.0;
        bool decode_started = false;
        std::chrono::steady_clock::time_point t_dec0{};

        while (true) {
            // Fill free slots up to max_batch
            for (int s = 0; s < max_batch && next_req < N; ++s) {
                if (!slots[s].active) {
                    auto& sl = slots[s];
                    sl.active = true;
                    sl.finished = false;
                    sl.cb = nullptr; sl.cb_ctx = nullptr;
                    sl.prompt_ids = prompts[next_req];
                    sl.sp = sp;
                    sl.max_tokens = max_tokens;
                    sl.eos_id = eos_id;
                    slot_req_idx[s] = next_req++;
                    prefill_into_batch_slot(sl);
                    if (sl.finished) {
                        results[slot_req_idx[s]] = sl.res;
                        sl.active = false;
                        slot_req_idx[s] = -1;
                    }
                }
            }

            std::vector<BatchStreamSlot*> act;
            for (int s = 0; s < max_batch; ++s) {
                if (slots[s].active) act.push_back(&slots[s]);
            }
            if (act.empty()) {
                if (next_req >= N) break;
                continue;
            }
            if (!decode_started) { decode_started = true; t_dec0 = std::chrono::steady_clock::now(); }
            auto t_st0 = std::chrono::steady_clock::now();
            step_batch_decode(act);

            for (auto* sl : act) {
                if (sl->finished) {
                    flush_pending_gdn_slot(sl->slot_id, sl->pend_L, sl->pend_parity);
                    ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                    sl->res.decode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - sl->t_decode_start).count();
                    if (sl->slot_id == 0 && prefix_cache.enabled && debug_dump_dir.empty() && sl->pos >= Q4PrefixCache::ARCHIVE_MIN_POS) {
                        save_prefix_snapshot(sl->pos);
                    }
                    results[slot_req_idx[sl->slot_id]] = sl->res;
                    sl->active = false;
                    slot_req_idx[sl->slot_id] = -1;
                }
            }
            pure_decode_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_st0).count();
        }
        auto t_wall1 = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
        wall_decode_ms = decode_started ? std::chrono::duration<double, std::milli>(t_wall1 - t_dec0).count() : 0.0;
        int tot_gen = 0, tot_dec = 0;
        for (const auto& r : results) {
            tot_gen += static_cast<int>(r.generated_ids.size());
            tot_dec += std::max(0, static_cast<int>(r.generated_ids.size()) - 1);
        }
        if (rank == 0) {
            printf("BATCH_SUMMARY N=%d max_batch=%d total_gen=%d wall_ms=%.2f (%.2f wall tok/s) decode_wall_ms=%.2f (%.2f agg_dec tok/s) pure_dec_ms=%.2f (%.2f pure_dec tok/s)\n",
                   N, max_batch, tot_gen, wall_ms, (wall_ms > 0.0 ? tot_gen * 1000.0 / wall_ms : 0.0),
                   wall_decode_ms, (wall_decode_ms > 0.0 ? tot_dec * 1000.0 / wall_decode_ms : 0.0),
                   pure_decode_ms, (pure_decode_ms > 0.0 ? tot_dec * 1000.0 / pure_decode_ms : 0.0));
            fflush(stdout);
        }
        return results;
    }

    // ---- Detailed CUDA-Event Subsystem Profiler ----
    void run_profile(int M, int ctx_len) {
        if (max_batch > 1) {
            const int B = max_batch;
            const int M_b = (batch_mb_override > 0) ? batch_mb_override : M;
            const int M_tot = B * M_b;
            fprintf(stderr, "\n[q4_batch_profile] B=%d M_b=%d (M_tot=%d) ctx=%d gdn_fp16=%d treewy=%d ple4=%d drafter=%d...\n",
                    B, M_b, M_tot, ctx_len, gdn_state_fp16 ? 1 : 0, enable_gdn_treewy ? 1 : 0,
                    target.ple.table_is_4bit ? 1 : 0, drafter.loaded ? 1 : 0);
            reset_kv();
            memset(&h_pin->bmeta, 0, sizeof(BatchPackMeta));
            h_pin->bmeta.B = B;
            h_pin->bmeta.M_b = M_b;
            int slot_ids[ENG_MAX_BATCH], pos_b[ENG_MAX_BATCH], L_c[ENG_MAX_BATCH], cqs[ENG_MAX_BATCH];
            float temps[ENG_MAX_BATCH]; uint64_t seeds[ENG_MAX_BATCH];
            for (int b = 0; b < B; ++b) {
                h_pin->bmeta.slot_id[b] = b;
                h_pin->bmeta.pos_base[b] = ctx_len;
                h_pin->bmeta.pend_L[b] = std::min(M_b, 3);
                h_pin->bmeta.pend_parity[b] = 0;
                slot_ids[b] = b; h_pin->slot_ids_b[b] = b; pos_b[b] = ctx_len; L_c[b] = std::min(M_b, 3); cqs[b] = 1;
                temps[b] = 0.6f; seeds[b] = 42;
                h_pin->dr_pos_base_b[b] = ctx_len;
                memset(&h_pin->hm_b[b], 0, sizeof(DrHeadMeta));
                h_pin->hm_b[b].bonus_tok = 100 + b * 137;
                for (int k = 0; k < 5; ++k) h_pin->ds_hist5_b[b][k] = 100 + b * 137 + k;
                for (int i = 0; i < M_b; ++i) {
                    h_pin->tok_ids[b * M_b + i] = (100 + b * 137 + i * 31) % 30000;
                    h_pin->dr_tok_ids[b * M_b + i] = (i == 0) ? (100 + b * 137) : (drafter.loaded ? drafter.mask_token_id : 100);
                }
            }
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_bmeta, &h_pin->bmeta, sizeof(BatchPackMeta), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_pin->slot_ids_b, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_pin->tok_ids, M_tot * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            if (drafter.loaded) {
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_pos_base_b, h_pin->dr_pos_base_b, B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_tok_ids, h_pin->dr_tok_ids, M_tot * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_hm_b, h_pin->hm_b, B * sizeof(DrHeadMeta), cudaMemcpyHostToDevice, stream));
                if (drafter.is_dspark16) {
                    ENG_CUDA_CHECK(cudaMemcpyAsync(d_ds_hist_init, h_pin->ds_hist5_b, B * 5 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                }
            }
            const bool is_qsa = ((ctx_len + M_b) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
            // Warmup & single detailed subsystem pass
            enqueue_target_forward(M_tot, false, is_qsa, false, drafter.loaded && M_b > 1, true, true, LmHeadMode::EXACT, false, 0, 0, d_bmeta, B, M_b);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            ctrl_bus.barrier();
            SubProf sp{};
            enqueue_target_forward(M_tot, false, is_qsa, false, drafter.loaded && M_b > 1, true, true, LmHeadMode::EXACT, false, 0, 0, d_bmeta, B, M_b, -1, &sp);
            float sum = sp.ple_ms + sp.hc_ms + sp.gdn_gemm_ms + sp.gdn_rec_ms + sp.attn_gemm_ms + sp.attn_core_ms
                      + sp.moe_route_ms + sp.moe_s1_ms + sp.moe_s2_ms + sp.shared_ms + sp.lm_ms + sp.rdma_ms;
            if (rank == 0) {
                fprintf(stderr,
                    "[q4_batch_profile] TARGET BREAKDOWN (tp=%d, sum=%.2f ms):\n"
                    "  PLE        : %6.2f ms\n"
                    "  HC (81x)   : %6.2f ms\n"
                    "  GDN GEMMs  : %6.2f ms\n"
                    "  GDN Rec/TW : %6.2f ms\n"
                    "  Attn GEMMs : %6.2f ms\n"
                    "  Attn Core  : %6.2f ms\n"
                    "  MoE Router : %6.2f ms\n"
                    "  MoE Stage1 : %6.2f ms\n"
                    "  MoE Stage2 : %6.2f ms\n"
                    "  Shared Exp : %6.2f ms\n"
                    "  RDMA (80x) : %6.2f ms\n"
                    "  lm_head    : %6.2f ms\n",
                    tp_size, sum, sp.ple_ms, sp.hc_ms, sp.gdn_gemm_ms, sp.gdn_rec_ms, sp.attn_gemm_ms, sp.attn_core_ms,
                    sp.moe_route_ms, sp.moe_s1_ms, sp.moe_s2_ms, sp.shared_ms, sp.rdma_ms, sp.lm_ms);
            }

            cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            const int iters = 10;
            for (int i = 0; i < 3; ++i) run_target_batch_graphed(B, M_b, is_qsa, true, LmHeadMode::EXACT, 0);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            ctrl_bus.barrier();
            cudaEventRecord(ev0, stream);
            for (int i = 0; i < iters; ++i) run_target_batch_graphed(B, M_b, is_qsa, true, LmHeadMode::EXACT, 0);
            cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1);
            float tgt_g_ms = 0; cudaEventElapsedTime(&tgt_g_ms, ev0, ev1); tgt_g_ms /= iters;

            float dr_ms = 0, skv_ms = 0;
            if (drafter.loaded && M_b > 1) {
                for (int i = 0; i < 3; ++i) run_drafter_batch_graphed(B, M_b, slot_ids, temps, seeds, cqs);
                ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaEventRecord(ev0, stream);
                for (int i = 0; i < iters; ++i) run_drafter_batch_graphed(B, M_b, slot_ids, temps, seeds, cqs);
                cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1);
                cudaEventElapsedTime(&dr_ms, ev0, ev1); dr_ms /= iters;

                enqueue_drafter_store_ctx_kv_batched(B, M_b, slot_ids, pos_b, L_c);
                ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
                cudaEventRecord(ev0, stream);
                for (int i = 0; i < iters; ++i) enqueue_drafter_store_ctx_kv_batched(B, M_b, slot_ids, pos_b, L_c);
                cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1);
                cudaEventElapsedTime(&skv_ms, ev0, ev1); skv_ms /= iters;
            }
            fprintf(stderr, "[q4_batch_profile] GRAPHED Target=%.2f ms | Drafter=%.2f ms | StoreCtxKV=%.2f ms | Total=%.2f ms\n",
                    tgt_g_ms, dr_ms, skv_ms, tgt_g_ms + dr_ms + skv_ms);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            return;
        }
        const bool is_tree = (is_tree_mode() && drafter.loaded && M > 1);
        const int t_kind = is_tree ? tree_kind_code() : 0;
        int prof_bs = drafter.block_size;
        if (drafter.is_dspark16) {
            if (dspark_bs > 0) prof_bs = std::max(2, std::min(16, dspark_bs));
            else if (is_tree && M < prof_bs) prof_bs = std::max(2, M - 2);
            else if (!is_tree) prof_bs = std::max(2, std::min(16, M));
        }
        fprintf(stderr, "\n[q4_profile] Profiling M=%d at ctx_len=%d (dense_mode=%d, hc_qtip=%d, ple4=%d, dspark16=%d, bs=%d, kv_bf16=%d, lm_1bit=%d, ecap=%d, q4_sched=%d, hc_fus=%d, lazy_gdn=%d, treewy=%d, gdn_fp16=%d, tree_kind=%d)...\n",
                M, ctx_len, static_cast<int>(target.dense_mode), target.has_hc_qtip ? 1 : 0, target.ple.table_is_4bit ? 1 : 0,
                drafter.is_dspark16 ? 1 : 0, prof_bs, kv_is_bf16 ? 1 : 0, use_lm_1bit ? 1 : 0,
                moe_ecap, moe_ecap_q4_sched ? 1 : 0, enable_hc_fusion ? 1 : 0, enable_c1_lazy_gdn ? 1 : 0,
                enable_gdn_treewy ? 1 : 0, gdn_state_fp16 ? 1 : 0, t_kind);
        if (ctx_len > max_ctx - M) ctx_len = std::max(0, max_ctx - M);
        reset_kv();
        if (ctx_len > 2048) {
            const int n_g = std::min(max_groups, (ctx_len + 3) >> 2);
            q4_profile_fill_qsa_k<<<dim3((n_g + 255) / 256, num_attn_slots()), 256, 0, stream>>>(
                qsa_k_q4, qsa_k_s8, qsa_k_cache, n_g, max_groups);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (drafter.loaded && is_tree) {
            const int bs = prof_bs;
            h_pin->dr_pos_base = ctx_len;
            h_pin->dr_tok_ids[0] = 100;
            for (int i = 1; i < bs; ++i) h_pin->dr_tok_ids[i] = drafter.mask_token_id;
            memset(&h_pin->hm, 0, sizeof(DrHeadMeta));
            h_pin->hm.bonus_tok = 100;
            h_pin->hm.seed = 42;
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_pos_base, &h_pin->dr_pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_tok_ids, h_pin->dr_tok_ids, bs * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_hm, &h_pin->hm, sizeof(DrHeadMeta), cudaMemcpyHostToDevice, stream));
            if (drafter.is_dspark16) {
                for (int i = 0; i < 5; ++i) h_pin->ds_hist5[i] = 100 + i;
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_ds_hist_init, h_pin->ds_hist5, 5 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            }
            run_drafter_step_graphed(bs, 0.0f, 42, t_kind, M);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        h_pin->pos_base = ctx_len;
        for (int i = 0; i < M; ++i) h_pin->tok_ids[i] = 100 + i;
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_pos_base, &h_pin->pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ENG_CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, h_pin->tok_ids, M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        const bool is_qsa = ((ctx_len + M) >> 2) > Q4Plan::QSA_GROUP_BUDGET;
        if (!is_tree && moe_ecap > 0 && M >= 2) {
            compute_tok_reach_k<<<1, 1, 0, stream>>>(nullptr, nullptr, nullptr, nullptr, nullptr, d_tok_reach, M, 1, 0);
        }
        SamplingParams sp{};

        const bool prof_cd = (M > ENG_MAX_SPEC_M);
        const int prof_mprof = (!prof_cd && M >= 32 && (moe_sam_ecap >= 0 || moe_sam_2bit || moe_sam_tail_qtip || moe_sam_hero_mipmap >= 0)) ? 3 : 0;
        for (int i = 0; i < 3; ++i) {
            run_target_step_graphed(M, prof_cd, is_qsa, is_tree, drafter.loaded, sp, false, prof_mprof);
        }
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        ctrl_bus.barrier();
        {
            SubProf subp{};
            enqueue_target_forward(M, prof_cd, is_qsa, is_tree, drafter.loaded, true, true, LmHeadMode::EXACT, false, prof_mprof, 0, nullptr, 1, M, -1, &subp);
            float ssum = subp.ple_ms + subp.hc_ms + subp.gdn_gemm_ms + subp.gdn_rec_ms + subp.attn_gemm_ms + subp.attn_core_ms
                       + subp.moe_route_ms + subp.moe_s1_ms + subp.moe_s2_ms + subp.shared_ms + subp.rdma_ms + subp.lm_ms;
            if (rank == 0) {
                fprintf(stderr,
                    "[q4_profile] SUBSYSTEM BREAKDOWN M=%d (tp=%d, mprof=%d, sum=%.2f ms): "
                    "PLE=%.2f HC=%.2f GDN_GEMM=%.2f GDN_REC=%.2f ATTN_GEMM=%.2f ATTN_CORE=%.2f "
                    "MOE_RTE=%.2f MOE_S1=%.2f MOE_S2=%.2f SHARED=%.2f RDMA=%.2f LM=%.2f\n",
                    M, tp_size, prof_mprof, ssum, subp.ple_ms, subp.hc_ms, subp.gdn_gemm_ms, subp.gdn_rec_ms,
                    subp.attn_gemm_ms, subp.attn_core_ms, subp.moe_route_ms, subp.moe_s1_ms, subp.moe_s2_ms,
                    subp.shared_ms, subp.rdma_ms, subp.lm_ms);
            }
        }

        cudaEvent_t ev0, ev1;
        ENG_CUDA_CHECK(cudaEventCreate(&ev0));
        ENG_CUDA_CHECK(cudaEventCreate(&ev1));
        const int iters = 20;
        ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        ctrl_bus.barrier();
        ENG_CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) {
            run_target_step_graphed(M, prof_cd, is_qsa, is_tree, drafter.loaded, sp, false, prof_mprof);
        }
        ENG_CUDA_CHECK(cudaEventRecord(ev1, stream));
        ENG_CUDA_CHECK(cudaEventSynchronize(ev1));
        float tgt_ms = 0.0f;
        ENG_CUDA_CHECK(cudaEventElapsedTime(&tgt_ms, ev0, ev1));
        tgt_ms /= iters;
        fprintf(stderr, "[q4_profile] Target M=%d (is_qsa=%d, is_tree=%d, graph=%d): %.3f ms/step\n",
                M, is_qsa ? 1 : 0, is_tree ? 1 : 0, use_cuda_graph ? 1 : 0, tgt_ms);

        if (drafter.loaded) {
            const int bs = prof_bs;
            h_pin->dr_pos_base = ctx_len;
            h_pin->dr_tok_ids[0] = 100;
            for (int i = 1; i < bs; ++i) h_pin->dr_tok_ids[i] = drafter.mask_token_id;
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_pos_base, &h_pin->dr_pos_base, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            ENG_CUDA_CHECK(cudaMemcpyAsync(d_dr_tok_ids, h_pin->dr_tok_ids, bs * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            if (drafter.is_dspark16) {
                for (int i = 0; i < 5; ++i) h_pin->ds_hist5[i] = 100 + i;
                ENG_CUDA_CHECK(cudaMemcpyAsync(d_ds_hist_init, h_pin->ds_hist5, 5 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            }
            for (int i = 0; i < 3; ++i) run_drafter_step_graphed(bs, 0.0f, 42, t_kind, M);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            ENG_CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (int i = 0; i < iters; ++i) run_drafter_step_graphed(bs, 0.0f, 42, t_kind, M);
            ENG_CUDA_CHECK(cudaEventRecord(ev1, stream));
            ENG_CUDA_CHECK(cudaEventSynchronize(ev1));
            float dr_ms = 0.0f;
            ENG_CUDA_CHECK(cudaEventElapsedTime(&dr_ms, ev0, ev1));
            dr_ms /= iters;

            for (int i = 0; i < 3; ++i) run_post_commit_c1_graphed(ctx_len, 4, is_tree, false, !enable_c1_lazy_gdn);
            ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
            ENG_CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (int i = 0; i < iters; ++i) run_post_commit_c1_graphed(ctx_len, 4, is_tree, false, !enable_c1_lazy_gdn);
            ENG_CUDA_CHECK(cudaEventRecord(ev1, stream));
            ENG_CUDA_CHECK(cudaEventSynchronize(ev1));
            float pc_ms = 0.0f;
            ENG_CUDA_CHECK(cudaEventElapsedTime(&pc_ms, ev0, ev1));
            pc_ms /= iters;

            fprintf(stderr, "[q4_profile] Drafter 5L bs=%d: %.3f ms | PostCommit(L=4): %.3f ms | Total step: %.3f ms\n",
                    bs, dr_ms, pc_ms, tgt_ms + dr_ms + pc_ms);
        }
        ENG_CUDA_CHECK(cudaEventDestroy(ev0));
        ENG_CUDA_CHECK(cudaEventDestroy(ev1));
        if (tp_size == 2) ctrl_bus.barrier();
    }

    void destroy() {
        if (stream) ENG_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (aux_stream) ENG_CUDA_CHECK(cudaStreamSynchronize(aux_stream));
        if (tp_size == 2) {
            ctrl_bus.barrier();
            if (rdma_ready) {
                spark_rdma_tp3_shutdown();
                rdma_ready = false;
            }
            ctrl_bus.destroy();
        }
        prefix_cache.clear();
        for (auto& kv : target_graphs) kv.second.destroy();
        for (auto& kv : drafter_graphs) kv.second.destroy();
        for (auto& kv : verify_graphs) kv.second.destroy();
        for (auto& kv : post_commit_graphs) kv.second.destroy();
        lt.destroy_cache();
        if (lt.lt) cublasLtDestroy(lt.lt);
        if (lt.ws) cudaFree(lt.ws);
        if (lt.d_one) cudaFree(lt.d_one);
        if (h_pin) cudaFreeHost(h_pin);
        if (ev_moe_fork) cudaEventDestroy(ev_moe_fork);
        if (ev_moe_join) cudaEventDestroy(ev_moe_join);
        if (aux_stream) cudaStreamDestroy(aux_stream);
        if (stream) cudaStreamDestroy(stream);
        if (d_lm_gathered_top32_u64) cudaFree(d_lm_gathered_top32_u64);
        target.free_all();
        drafter.free_all();
        if (gdn_ssm_state) cudaFree(gdn_ssm_state);
        if (gdn_ssm_state_f16) cudaFree(gdn_ssm_state_f16);
        if (gdn_ssm_state_i8) cudaFree(gdn_ssm_state_i8);
        if (gdn_ssm_scales_f16) cudaFree(gdn_ssm_scales_f16);
        if (gdn_stash_k) cudaFree(gdn_stash_k);
        if (gdn_stash_vt) cudaFree(gdn_stash_vt);
        if (gdn_stash_k_bf16) cudaFree(gdn_stash_k_bf16);
        if (gdn_stash_vt_bf16) cudaFree(gdn_stash_vt_bf16);
        if (tw_kq_hi) cudaFree(tw_kq_hi);
        if (tw_kq_lo) cudaFree(tw_kq_lo);
        if (tw_gkk) cudaFree(tw_gkk);
        if (tw_gkq) cudaFree(tw_gkq);
        if (tw_ell) cudaFree(tw_ell);
        if (tw_beta) cudaFree(tw_beta);
        if (tw_ab) cudaFree(tw_ab);
        if (tw_anc) cudaFree(tw_anc);
        if (d_bmeta) cudaFree(d_bmeta);
        if (d_b_slot_ids) cudaFree(d_b_slot_ids);
        if (d_b_commit_pos) cudaFree(d_b_commit_pos);
        if (d_b_commit_L) cudaFree(d_b_commit_L);
        if (dr_x_fp8) cudaFree(dr_x_fp8);
        if (d_dr_pos_base_b) cudaFree(d_dr_pos_base_b);
        if (d_dr_ctx_pos_b) cudaFree(d_dr_ctx_pos_b);
        if (d_dr_tok_ids_b) cudaFree(d_dr_tok_ids_b);
        if (d_hm_b) cudaFree(d_hm_b);
        if (d_vm_b) cudaFree(d_vm_b);
        if (d_vout_b) cudaFree(d_vout_b);
        if (d_dr_conf_probs) cudaFree(d_dr_conf_probs);
        if (d_dr_res_gain) cudaFree(d_dr_res_gain);
        if (d_vl1_src_row) cudaFree(d_vl1_src_row);
        if (d_vl1_k_cap) cudaFree(d_vl1_k_cap);
        if (d_recent_hist_b) cudaFree(d_recent_hist_b);
        if (d_b_draft_toks) cudaFree(d_b_draft_toks);
        if (d_b_q_ids) cudaFree(d_b_q_ids);
        if (d_b_q_probs) cudaFree(d_b_q_probs);
        if (d_b_q_lens) cudaFree(d_b_q_lens);
        if (d_tok_safety_lut) cudaFree(d_tok_safety_lut);
        if (d_judge_emb_cos) cudaFree(d_judge_emb_cos);
        if (d_judge_h_cos) cudaFree(d_judge_h_cos);
        if (d_recent_hist) cudaFree(d_recent_hist);
        if (d_gen_seen) cudaFree(d_gen_seen);
        if (d_tage_tbl) cudaFree(d_tage_tbl);
        if (d_tage_ingest_buf) cudaFree(d_tage_ingest_buf);
        if (hn_sc4) cudaFree(hn_sc4);
        if (hc_down_part) cudaFree(hc_down_part);
        if (hc_inj_part) cudaFree(hc_inj_part);
        if (ple_kv_out) cudaFree(ple_kv_out);
        if (sh_s1_part) cudaFree(sh_s1_part);
        if (sh_act_sc) cudaFree(sh_act_sc);
        if (d_moe_pf_tiles) cudaFree(d_moe_pf_tiles);
        wy64_scr.free_buf();
        if (sh_had_h2) cudaFree(sh_had_h2);
        if (sh_had_sc) cudaFree(sh_had_sc);
        if (d_pending_path) cudaFree(d_pending_path);
        if (tap_had_h2) cudaFree(tap_had_h2);
        if (dr_fc_had_h2) cudaFree(dr_fc_had_h2);
        if (qsa_k_cache) cudaFree(qsa_k_cache);
        if (qsa_k_q4) cudaFree(qsa_k_q4);
        if (qsa_k_s8) cudaFree(qsa_k_s8);
        if (d_qsa_hist256) cudaFree(d_qsa_hist256);
        if (d_qsa_b0) cudaFree(d_qsa_b0);
        if (d_qsa_cnts) cudaFree(d_qsa_cnts);
        if (d_qsa_cand_gt) cudaFree(d_qsa_cand_gt);
        if (d_qsa_cand_eq) cudaFree(d_qsa_cand_eq);
        if (d_qsa_ugroups) cudaFree(d_qsa_ugroups);
        if (d_qsa_umasks) cudaFree(d_qsa_umasks);
        if (d_qsa_ulen) cudaFree(d_qsa_ulen);
        if (d_qsa_loc_sel) cudaFree(d_qsa_loc_sel);
        if (d_pf_ugroups) cudaFree(d_pf_ugroups);
        if (d_pf_umasks) cudaFree(d_pf_umasks);
        if (d_pf_ulen) cudaFree(d_pf_ulen);
        if (d_pf_loc_mask) cudaFree(d_pf_loc_mask);
        if (tap_hc4_had_h2) cudaFree(tap_hc4_had_h2);
        if (dr_hc4_out) cudaFree(dr_hc4_out);
        if (d_ds_base_bf16) cudaFree(d_ds_base_bf16);
        if (d_ds_hp) cudaFree(d_ds_hp);
        if (d_ds_q34) cudaFree(d_ds_q34);
        if (d_ds_q56) cudaFree(d_ds_q56);
        if (d_ds_hist_init) cudaFree(d_ds_hist_init);
        if (d_ds_hist_cur) cudaFree(d_ds_hist_cur);
        if (d_ds_ei8) cudaFree(d_ds_ei8);
        if (d_ds_efp8) cudaFree(d_ds_efp8);
        if (d_ds_mk_bf16) cudaFree(d_ds_mk_bf16);
        if (d_ds_esc) cudaFree(d_ds_esc);
        if (d_ds_blk_ids) cudaFree(d_ds_blk_ids);
        if (d_ds_blk_vals) cudaFree(d_ds_blk_vals);
        if (d_ds_blk_max) cudaFree(d_ds_blk_max);
        if (d_ds_blk_sum) cudaFree(d_ds_blk_sum);
        if (d_ds_cand_lprobs) cudaFree(d_ds_cand_lprobs);
        if (d_ds_cand_sub_ids) cudaFree(d_ds_cand_sub_ids);
        if (d_ds_spine_pick) cudaFree(d_ds_spine_pick);
        if (sam_dl) dlclose(sam_dl);
    }
};

// ============================================================================
// Binary Unix-Socket IPC Server (Milestone 5 Wire-Compatible with server_ipc_q4.py!)
// ============================================================================

struct __attribute__((packed)) IpcReqHdr {
    uint32_t max_tokens;
    float    temp;
    float    top_p;
    int32_t  top_k;
    uint64_t seed;
    uint32_t eos_id;
    uint32_t rsm_mode;
    uint32_t prompt_len;
    float    presence_penalty;
    uint64_t cache_salt;
    uint32_t flags;
};

struct __attribute__((packed)) IpcStatsPkt {
    int32_t draft_steps;
    int32_t draft_tokens;
    int32_t accepted_tokens;
    int32_t prefix_queries;
    int32_t prefix_hits;
    int32_t sam_bypass_steps;
    int32_t accepted_per_pos[32];
};

static bool read_exact(int fd, void* buf, size_t n) {
    char* p = reinterpret_cast<char*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static bool write_exact(int fd, const void* buf, size_t n) {
    const char* p = reinterpret_cast<const char*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(w);
    }
    return true;
}

struct IpcStreamCtx {
    int conn_fd;
    std::chrono::steady_clock::time_point t_last;
    bool first;
    float prefill_ms;
    bool disconnected;
};

static void ipc_token_cb(int32_t tok, void* vctx) {
    auto* c = reinterpret_cast<IpcStreamCtx*>(vctx);
    if (c->disconnected) return;
    auto now = std::chrono::steady_clock::now();
    float dt = static_cast<float>(std::chrono::duration<double, std::milli>(now - c->t_last).count());
    c->t_last = now;
    if (c->first) { c->prefill_ms = dt; c->first = false; }
    struct { int32_t tok; float prefill_ms; float step_ms; } pkt{tok, c->prefill_ms, dt};
    if (!write_exact(c->conn_fd, &pkt, sizeof(pkt))) c->disconnected = true;
}

static bool ipc_abort_cb(void* vctx) {
    if (!vctx) return false;
    auto* c = reinterpret_cast<IpcStreamCtx*>(vctx);
    if (c->disconnected) return true;
    if (c->conn_fd >= 0) {
        char b = 0;
        ssize_t r = ::recv(c->conn_fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
            c->disconnected = true;
            return true;
        }
    }
    return false;
}

static void run_ipc_server(Q4Engine& eng, const std::string& sock_path, const SamplingParams& default_sp) {
    signal(SIGPIPE, SIG_IGN);
    if (eng.tp_size == 2 && eng.rank != 0) {
        fprintf(stderr, "[q4_engine] TP=2 Rank %d IPC worker ready on ControlBusTP2 (Qwen4-35B-A3B ready!)\n", eng.rank);
        while (true) {
            int32_t cmd = 0;
            if (!eng.ctrl_bus.bcast_i32(cmd) || cmd <= 0) break;
            IpcReqHdr hdr{};
            if (!eng.ctrl_bus.bcast_bytes(&hdr, sizeof(hdr))) break;
            std::vector<int32_t> pids;
            if (!eng.ctrl_bus.bcast_vec_i32(pids)) break;

            SamplingParams sp = default_sp;
            sp.temperature = hdr.temp;
            sp.top_p = hdr.top_p;
            sp.top_k = hdr.top_k;
            sp.seed = hdr.seed;
            sp.rsm = eng.rsm_force_block ? RsmMode::BLOCK : ((hdr.rsm_mode == 1) ? RsmMode::STANDARD : RsmMode::BLOCK);
            sp.presence_penalty = hdr.presence_penalty;

            (void)eng.generate(pids, static_cast<int>(hdr.max_tokens), sp, static_cast<int>(hdr.eos_id), true, nullptr, nullptr, nullptr);
        }
        return;
    }

    unlink(sock_path.c_str());
    int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket AF_UNIX"); exit(1); }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path.c_str());
    if (bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { perror("bind unix"); exit(1); }
    if (listen(sfd, 16) != 0) { perror("listen unix"); exit(1); }
    fprintf(stderr, "[q4_engine] IPC server listening on %s (tp=%d, rank=%d, max_ctx=%d, Qwen4-35B-A3B ready!)\n",
            sock_path.c_str(), eng.tp_size, eng.rank, eng.max_ctx);

    while (true) {
        int cfd = accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;
        IpcReqHdr hdr{};
        if (!read_exact(cfd, &hdr, sizeof(hdr)) || hdr.prompt_len == 0 || hdr.prompt_len >= static_cast<uint32_t>(eng.max_ctx)) {
            close(cfd);
            continue;
        }
        hdr.max_tokens = std::max<uint32_t>(1u, std::min<uint32_t>(hdr.max_tokens, static_cast<uint32_t>(eng.max_ctx) - hdr.prompt_len));
        std::vector<int32_t> pids(hdr.prompt_len);
        if (!read_exact(cfd, pids.data(), hdr.prompt_len * sizeof(int32_t))) {
            close(cfd);
            continue;
        }
        if (eng.tp_size == 2) {
            int32_t cmd = 1;
            if (!eng.ctrl_bus.bcast_i32(cmd) ||
                !eng.ctrl_bus.bcast_bytes(&hdr, sizeof(hdr)) ||
                !eng.ctrl_bus.bcast_vec_i32(pids)) {
                fprintf(stderr, "[q4_engine] FATAL: ControlBusTP2 bcast failed in run_ipc_server\n");
                close(cfd);
                break;
            }
        }
        SamplingParams sp = default_sp;
        sp.temperature = hdr.temp;
        sp.top_p = hdr.top_p;
        sp.top_k = hdr.top_k;
        sp.seed = hdr.seed;
        sp.rsm = eng.rsm_force_block ? RsmMode::BLOCK : ((hdr.rsm_mode == 1) ? RsmMode::STANDARD : RsmMode::BLOCK);
        sp.presence_penalty = hdr.presence_penalty;

        IpcStreamCtx sctx{cfd, std::chrono::steady_clock::now(), true, 0.0f, false};
        auto res = eng.generate(pids, static_cast<int>(hdr.max_tokens), sp, static_cast<int>(hdr.eos_id), true, ipc_token_cb, &sctx, ipc_abort_cb);
        struct { int32_t tok; float prefill_ms; float step_ms; } end_pkt{
            -1, static_cast<float>(res.prefill_ms), static_cast<float>(res.decode_ms)};
        IpcStatsPkt st{};
        st.draft_steps = res.draft_steps;
        st.draft_tokens = res.draft_tokens;
        st.accepted_tokens = res.accepted_tokens;
        st.prefix_queries = res.prefix_queries;
        st.prefix_hits = res.prefix_hits;
        st.sam_bypass_steps = res.sam_bypass_steps;
        for (int i = 0; i < 32; ++i) st.accepted_per_pos[i] = res.accepted_per_pos[i];
        if (!sctx.disconnected) {
            write_exact(cfd, &end_pkt, sizeof(end_pkt));
            write_exact(cfd, &st, sizeof(st));
        }
        close(cfd);
    }
}

static void run_ipc_server_batched(Q4Engine& eng, const std::string& sock_path, const SamplingParams& default_sp) {
    signal(SIGPIPE, SIG_IGN);
    const bool is_master = (eng.tp_size == 1 || eng.rank == 0);
    int sfd = -1;
    if (is_master) {
        unlink(sock_path.c_str());
        sfd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (sfd < 0) { perror("socket AF_UNIX"); exit(1); }
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path.c_str());
        if (bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { perror("bind unix"); exit(1); }
        if (listen(sfd, 32) != 0) { perror("listen unix"); exit(1); }
        fprintf(stderr, "[q4_engine] Continuous-Batched IPC server listening on %s (tp=%d, max_batch=%d, Qwen4-35B-A3B ready!)\n",
                sock_path.c_str(), eng.tp_size, eng.max_batch);
    } else {
        fprintf(stderr, "[q4_engine] TP=2 Rank %d Continuous-Batched IPC worker ready (max_batch=%d)!\n",
                eng.rank, eng.max_batch);
    }

    std::vector<Q4Engine::BatchStreamSlot> slots(eng.max_batch);
    std::vector<IpcStreamCtx> sctx(eng.max_batch);
    for (int s = 0; s < eng.max_batch; ++s) { slots[s].slot_id = s; sctx[s].conn_fd = -1; }

    auto finish_slot = [&](int s) {
        auto& sl = slots[s];
        eng.flush_pending_gdn_slot(s, sl.pend_L, sl.pend_parity);
        ENG_CUDA_CHECK(cudaStreamSynchronize(eng.stream));
        sl.res.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - sl.t_decode_start).count();
        const bool do_post_snap = (s == 0 && eng.prefix_cache.enabled && eng.debug_dump_dir.empty() &&
                                   !sctx[s].disconnected && sl.pos >= Q4PrefixCache::ARCHIVE_MIN_POS);
        if (is_master && !sctx[s].disconnected && sctx[s].conn_fd >= 0) {
            struct { int32_t tok; float prefill_ms; float step_ms; } end_pkt{
                -1, static_cast<float>(sl.res.prefill_ms), static_cast<float>(sl.res.decode_ms)};
            IpcStatsPkt st{};
            st.draft_steps = sl.res.draft_steps;
            st.draft_tokens = sl.res.draft_tokens;
            st.accepted_tokens = sl.res.accepted_tokens;
            st.prefix_queries = sl.res.prefix_queries;
            st.prefix_hits = sl.res.prefix_hits;
            st.sam_bypass_steps = sl.res.sam_bypass_steps;
            for (int i = 0; i < 32; ++i) st.accepted_per_pos[i] = sl.res.accepted_per_pos[i];
            write_exact(sctx[s].conn_fd, &end_pkt, sizeof(end_pkt));
            write_exact(sctx[s].conn_fd, &st, sizeof(st));
            if (sl.want_prompt_logprobs) {
                uint32_t n_lps = static_cast<uint32_t>(sl.prompt_lps.size());
                write_exact(sctx[s].conn_fd, &n_lps, sizeof(n_lps));
                if (n_lps > 0) {
                    write_exact(sctx[s].conn_fd, sl.prompt_lps.data(), n_lps * sizeof(float));
                }
            }
        }
        if (is_master && sctx[s].conn_fd >= 0) close(sctx[s].conn_fd);
        sctx[s].conn_fd = -1;
        if (do_post_snap) {
            eng.cur_pos = sl.pos;
            eng.dr_ctx_pos = sl.dr_ctx_pos;
            eng.save_prefix_snapshot(sl.pos, true);
        }
        sl.prompt_lps.clear();
        sl.want_prompt_logprobs = false;
        sl.cache_salt = 0;
        sl.active = false;
        sl.finished = false;
        sl.cb = nullptr;
        sl.cb_ctx = nullptr;
    };

    while (true) {
        int n_active = 0;
        for (int s = 0; s < eng.max_batch; ++s) if (slots[s].active) n_active++;

        // Accept new clients into free slots (synchronized across TP=2 via ControlBusTP2!)
        while (n_active < eng.max_batch) {
            int32_t free_s = -1;
            IpcReqHdr hdr{};
            std::vector<int32_t> pids;
            int cfd = -1;

            if (is_master) {
                while (true) {
                    struct pollfd pfd{sfd, POLLIN, 0};
                    int timeout_ms = (n_active == 0) ? -1 : 0;
                    int pr = poll(&pfd, 1, timeout_ms);
                    if (pr <= 0 || !(pfd.revents & POLLIN)) break;
                    int a_fd = accept(sfd, nullptr, nullptr);
                    if (a_fd < 0) break;
                    if (!read_exact(a_fd, &hdr, sizeof(hdr)) || hdr.prompt_len == 0 || hdr.prompt_len >= static_cast<uint32_t>(eng.max_ctx)) {
                        close(a_fd);
                        continue;
                    }
                    hdr.max_tokens = std::max<uint32_t>(1u, std::min<uint32_t>(hdr.max_tokens, static_cast<uint32_t>(eng.max_ctx) - hdr.prompt_len));
                    pids.resize(hdr.prompt_len);
                    if (!read_exact(a_fd, pids.data(), hdr.prompt_len * sizeof(int32_t))) {
                        close(a_fd);
                        pids.clear();
                        continue;
                    }
                    for (int s = 0; s < eng.max_batch; ++s) {
                        if (!slots[s].active) { free_s = s; break; }
                    }
                    if (free_s < 0) { close(a_fd); break; }
                    cfd = a_fd;
                    break;
                }
                if (eng.tp_size == 2) {
                    if (!eng.ctrl_bus.bcast_i32(free_s)) return;
                    if (free_s >= 0) {
                        if (!eng.ctrl_bus.bcast_bytes(&hdr, sizeof(hdr)) || !eng.ctrl_bus.bcast_vec_i32(pids)) return;
                    }
                }
            } else {
                if (!eng.ctrl_bus.bcast_i32(free_s)) return;
                if (free_s >= 0) {
                    if (!eng.ctrl_bus.bcast_bytes(&hdr, sizeof(hdr)) || !eng.ctrl_bus.bcast_vec_i32(pids)) return;
                }
            }

            if (free_s < 0) break;

            SamplingParams sp = default_sp;
            sp.temperature = hdr.temp;
            sp.top_p = hdr.top_p;
            sp.top_k = hdr.top_k;
            sp.seed = hdr.seed;
            sp.rsm = eng.rsm_force_block ? RsmMode::BLOCK : ((hdr.rsm_mode == 1) ? RsmMode::STANDARD : RsmMode::BLOCK);
            sp.presence_penalty = hdr.presence_penalty;

            std::vector<Q4Engine::BatchStreamSlot*> running_dec;
            for (int s = 0; s < eng.max_batch; ++s) {
                if (slots[s].active && !slots[s].finished && !sctx[s].disconnected) {
                    running_dec.push_back(&slots[s]);
                }
            }

            sctx[free_s] = IpcStreamCtx{cfd, std::chrono::steady_clock::now(), true, 0.0f, false};
            auto& sl = slots[free_s];
            sl.active = true;
            sl.finished = false;
            sl.cb = is_master ? ipc_token_cb : nullptr;
            sl.cb_ctx = is_master ? &sctx[free_s] : nullptr;
            sl.prompt_ids = std::move(pids);
            sl.sp = sp;
            sl.max_tokens = static_cast<int>(hdr.max_tokens);
            sl.eos_id = static_cast<int>(hdr.eos_id);
            sl.cache_salt = hdr.cache_salt;
            sl.want_prompt_logprobs = ((hdr.flags & 1u) != 0u);
            sl.want_think_cap_50pct = ((hdr.flags & 2u) != 0u);

            eng.prefill_into_batch_slot(sl, running_dec.empty() ? nullptr : &running_dec);
            for (int s = 0; s < eng.max_batch; ++s) {
                if (s != free_s && slots[s].active && (slots[s].finished || sctx[s].disconnected)) {
                    finish_slot(s);
                    n_active = std::max(0, n_active - 1);
                }
            }
            int32_t disc = sctx[free_s].disconnected ? 1 : 0;
            if (eng.tp_size == 2 && !eng.ctrl_bus.bcast_i32(disc)) return;
            sctx[free_s].disconnected = (disc != 0);
            if (sl.finished || sctx[free_s].disconnected) {
                finish_slot(free_s);
            } else {
                n_active++;
            }
        }

        std::vector<Q4Engine::BatchStreamSlot*> act;
        for (int s = 0; s < eng.max_batch; ++s) {
            if (slots[s].active) act.push_back(&slots[s]);
        }
        if (act.empty()) continue;

        eng.step_batch_decode(act);

        if (eng.tp_size == 2) {
            uint64_t disc_mask = 0ull;
            if (is_master) {
                for (int i = 0; i < static_cast<int>(act.size()); ++i) {
                    if (sctx[act[i]->slot_id].disconnected) disc_mask |= (1ull << i);
                }
            }
            if (!eng.ctrl_bus.bcast_bytes(&disc_mask, sizeof(disc_mask))) return;
            if (!is_master) {
                for (int i = 0; i < static_cast<int>(act.size()); ++i) {
                    sctx[act[i]->slot_id].disconnected = ((disc_mask >> i) & 1ull) != 0ull;
                }
            }
        }

        for (auto* sl : act) {
            const int s = sl->slot_id;
            if (sl->finished || sctx[s].disconnected) {
                finish_slot(s);
            }
        }
    }
}

// ============================================================================
// CLI Entrypoint
// ============================================================================

static std::vector<int32_t> parse_prompt_ids(const std::string& arg) {
    std::vector<int32_t> out;
    struct stat st{};
    std::string text;
    if (stat(arg.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        std::ifstream ifs(arg);
        std::stringstream ss;
        ss << ifs.rdbuf();
        text = ss.str();
    } else {
        text = arg;
    }
    for (char& c : text) if (c == ',' || c == '\n' || c == '\r' || c == '\t') c = ' ';
    std::stringstream ss(text);
    int32_t v;
    while (ss >> v) out.push_back(v);
    return out;
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string drafter_dir;
    std::string dspark16_dir;
    std::vector<std::string> prompt_args;
    std::string ipc_sock;
    std::string sam_lib_path;
    int max_tokens = 32;
    int drafter_quant = 0; // 0=bf16, 1=nvfp4, 2=fp8, 3=3bit
    std::string prof_m_str = "8";
    std::string prof_ctx_str = "512";
    bool batch_cli = false;
    int repeat_prompts = 0;

    LoadOptions lopts{};
    bool dense_mode_explicit = false;
    SamplingParams sp{};
    Q4Engine eng{};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_str = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        auto next_int = [&]() -> int { return (i + 1 < argc) ? atoi(argv[++i]) : 0; };
        auto next_flt = [&]() -> float { return (i + 1 < argc) ? static_cast<float>(atof(argv[++i])) : 0.0f; };

        if (a == "--model")                 model_dir = next_str();
        else if (a == "--drafter")          drafter_dir = next_str();
        else if (a == "--dspark16-dir")     dspark16_dir = next_str();
        else if (a == "--dspark-bs")        eng.dspark_bs = std::max(2, std::min(16, next_int()));
        else if (a == "--dspark-2pass")     eng.dspark_2pass = std::max(0, std::min(3, next_int()));
        else if (a == "--dspark-2pass-mode") eng.dspark_2pass_mode = std::max(0, std::min(4, next_int()));
        else if (a == "--rsm-force-block")  eng.rsm_force_block = true;
        else if (a == "--no-auto-0tv")      eng.auto_0tv_dispatch = false;
        else if (a == "--vl1-tau")          eng.vl1_tau = std::max(0.0f, std::min(0.95f, next_flt()));
        else if (a == "--snap-dir")         eng.prefix_cache.snap_dir = next_str();
        else if (a == "--snap-min-tokens")  eng.prefix_cache.snap_min_tokens = std::max(64, next_int());
        else if (a == "--conf-dtfork")      eng.conf_dtfork = std::max(0, std::min(3, next_int()));
        else if (a == "--conf-dtfork-margin") eng.conf_dtfork_margin = std::max(0.80f, std::min(1.50f, next_flt()));
        else if (a == "--drafter-quant") {
            std::string q = next_str();
            if (q == "nvfp4") drafter_quant = 1;
            else if (q == "fp8") drafter_quant = 2;
            else if (q == "3bit") drafter_quant = 3;
            else drafter_quant = 0;
        }
        else if (a == "--dense-mode") {
            std::string m = next_str();
            if (m == "fp8") lopts.dense_mode = DenseMode::FP8;
            else if (m == "nvfp4") lopts.dense_mode = DenseMode::NVFP4;
            else lopts.dense_mode = DenseMode::BF16;
            dense_mode_explicit = true;
        }
        else if (a == "--dense-qtip")       lopts.dense_qtip_path = next_str();
        else if (a == "--hc-qtip")          lopts.hc_qtip_path = next_str();
        else if (a == "--ple-4bit")         lopts.ple_4bit_path = next_str();
        else if (a == "--moe-qtip-w13")     lopts.moe_qtip_w13_path = next_str();
        else if (a == "--moe-qtip-w2")      lopts.moe_qtip_w2_path = next_str();
        else if (a == "--moe-tail-qtip-w13") lopts.moe_tail_qtip_w13_path = next_str();
        else if (a == "--moe-tail-qtip-w2")  lopts.moe_tail_qtip_w2_path = next_str();
        else if (a == "--moe-2bit")         lopts.moe_2bit_path = next_str();
        else if (a == "--lod-patch")        lopts.lod_patch_path = next_str();
        else if (a == "--disagg-nvfp4-prefill") lopts.disagg_nvfp4_prefill = true;
        else if (a == "--kv-dtype")         eng.kv_is_bf16 = (next_str() == "bf16");
        else if (a == "--qsa-k-bf16")       eng.qsa_k_bf16 = true;
        else if (a == "--prefill-chunk")    eng.prefill_chunk = std::max(1, next_int());
        else if (a == "--max-ctx")          eng.max_ctx = next_int();
        else if (a == "--prompt-ids")       prompt_args.push_back(next_str());
        else if (a == "--no-prefix-cache")  eng.prefix_cache.enabled = false;
        else if (a == "--prefix-snap-stride") eng.prefix_cache.snap_stride = std::max(64, next_int());
        else if (a == "--max-tokens")       max_tokens = next_int();
        else if (a == "--temp")             sp.temperature = next_flt();
        else if (a == "--temp-think")       eng.temp_think = next_flt();
        else if (a == "--temp-code")        eng.temp_code = next_flt();
        else if (a == "--thermal-kick")     eng.thermal_kick_temp = next_flt();
        else if (a == "--thermal-kick-steps") eng.thermal_kick_steps = std::max(1, next_int());
        else if (a == "--draft-temp-cap")   eng.draft_temp_cap = next_flt();
        else if (a == "--loop-ckpt")        eng.loop_ckpt_path = next_str();
        else if (a == "--loop-passes")      eng.loop_passes = std::max(1, std::min(5, next_int()));
        else if (a == "--loop-cd-omega")    eng.loop_cd_omega = next_flt();
        else if (a == "--loop-cd-ref")      eng.loop_cd_ref_first = (next_str() != "prev");
        else if (a == "--top-p")            sp.top_p = next_flt();
        else if (a == "--top-k")            sp.top_k = next_int();
        else if (a == "--presence-penalty") sp.presence_penalty = next_flt();
        else if (a == "--seed")             sp.seed = static_cast<uint64_t>(strtoull(next_str().c_str(), nullptr, 10));
        else if (a == "--rsm")              sp.rsm = (next_str() == "standard") ? RsmMode::STANDARD : RsmMode::BLOCK;
        else if (a == "--lm-head-mode") {
            std::string m = next_str();
            if (m == "nvfp4") sp.lm_mode = LmHeadMode::NVFP4;
            else if (m == "full_bf16") sp.lm_mode = LmHeadMode::FULL_BF16;
            else sp.lm_mode = LmHeadMode::EXACT;
        }
        else if (a == "--lm-pass1-1bit")    { lopts.lm_pass1_1bit = true; eng.use_lm_1bit = true; }
        else if (a == "--lm-pass1-nvfp4")   { lopts.lm_pass1_nvfp4 = true; eng.use_lm_nvfp4 = true; }
        else if (a == "--lm-hot-vocab")     lopts.lm_hot_vocab_path = next_str();
        else if (a == "--cache-dir")        lopts.cache_dir = next_str();
        else if (a == "--tree-mode") {
            std::string tm = next_str();
            if (tm == "dtfork")      { eng.tree_mode = TreeMode::DTFORK; eng.tree_car2_primary_only = 1; }
            else if (tm == "ubtree") { eng.tree_mode = TreeMode::UBTREE; }
            else                     { eng.tree_mode = TreeMode::NONE; }
        }
        else if (a == "--tree-m")           eng.spec_m = next_int();
        else if (a == "--ubtree-depth-bonus") eng.ubtree_depth_bonus = next_flt();
        else if (a == "--moe-ecap")         eng.moe_ecap = next_int();
        else if (a == "--moe-ecap-coalesce") eng.moe_ecap_coalesce = 1;
        else if (a == "--moe-ecap-outer")   eng.moe_ecap_outer = next_int();
        else if (a == "--moe-ecap-outer-cap") eng.moe_ecap_outer_cap = next_int();
        else if (a == "--moe-outer-exact-depth") eng.moe_outer_exact_depth = next_int();
        else if (a == "--moe-code-ecap")    eng.moe_code_ecap = next_int();
        else if (a == "--moe-think-ecap")   eng.moe_think_ecap = next_int();
        else if (a == "--moe-sam-ecap")     eng.moe_sam_ecap = next_int();
        else if (a == "--unsafe-raw-sam-ecap") eng.unsafe_raw_sam_ecap = true;
        else if (a == "--moe-sam-2bit")     eng.moe_sam_2bit = true;
        else if (a == "--moe-sam-tail-qtip") eng.moe_sam_tail_qtip = true;
        else if (a == "--moe-hero-mipmap")  eng.moe_hero_mipmap = next_int();
        else if (a == "--moe-sam-hero-mipmap") eng.moe_sam_hero_mipmap = next_int();
        else if (a == "--moe-hero-outer")   eng.moe_hero_outer = next_int();
        else if (a == "--moe-topp")         eng.moe_topp = std::stof(next_str());
        else if (a == "--moe-weight-min")   eng.moe_weight_min = std::stof(next_str());
        else if (a == "--moe-weight-min-outer") eng.moe_weight_min_outer = next_int();
        else if (a == "--moe-hero-ecap-prot") eng.moe_hero_ecap_prot = next_int();
        else if (a == "--moe-sticky-eps")   eng.moe_sticky_eps = std::stof(next_str());
        else if (a == "--moe-code-sticky-eps") eng.moe_code_sticky_eps = std::stof(next_str());
        else if (a == "--moe-sticky-outer") eng.moe_sticky_outer = next_int();
        else if (a == "--moe-odd-topk")     eng.moe_odd_topk = next_int();
        else if (a == "--moe-odd-outer")    eng.moe_odd_outer = next_int();
        else if (a == "--moe-all-topk")     eng.moe_all_topk = next_int();
        else if (a == "--moe-depth-start")  eng.moe_depth_start = next_int();
        else if (a == "--moe-depth-topk")   eng.moe_depth_topk = next_int();
        else if (a == "--moe-depth-sticky") eng.moe_depth_sticky = std::stof(next_str());
        else if (a == "--moe-depth-outer")  eng.moe_depth_outer = next_int();
        else if (a == "--moe-async")        eng.moe_async = true;
        else if (a == "--l2-pin")           eng.l2_pin = true;
        else if (a == "--moe-ecap-q4-sched") eng.moe_ecap_q4_sched = true;
        else if (a == "--moe-ecap-mid")     eng.moe_ecap_mid = next_int();
        else if (a == "--moe-ecap-deep")    eng.moe_ecap_deep = next_int();
        else if (a == "--no-hc-fusion")     eng.enable_hc_fusion = false;
        else if (a == "--no-lazy-gdn")      eng.enable_c1_lazy_gdn = false;
        else if (a == "--gdn-treewy")       eng.enable_gdn_treewy = true;
        else if (a == "--gdn-state-fp16")   eng.gdn_state_fp16 = true;
        else if (a == "--gdn-state-int8")   eng.gdn_state_int8 = true;
        else if (a == "--max-batch")        eng.max_batch = std::max(1, std::min(ENG_MAX_BATCH, next_int()));
        else if (a == "--batch-mb")         eng.batch_mb_override = std::max(1, std::min(16, next_int()));
        else if (a == "--repeat-prompts")   repeat_prompts = std::max(1, next_int());
        else if (a == "--moe-batch-ecap-b2") eng.moe_batch_ecap_b2 = next_int();
        else if (a == "--moe-batch-ecap-b3") eng.moe_batch_ecap_b3 = next_int();
        else if (a == "--moe-batch-ecap-b4") eng.moe_batch_ecap_b4 = next_int();
        else if (a == "--moe-batch-outer-add") eng.moe_batch_outer_add = next_int();
        else if (a == "--batch-ecap")       eng.batch_ecap = next_int();
        else if (a == "--batch-ecap-outer") eng.batch_ecap_outer = next_int();
        else if (a == "--batch-cli")        batch_cli = true;
        else if (a == "--fly-tau")          sp.fly_tau = next_flt();
        else if (a == "--soft-beta")        sp.soft_beta = next_flt();
        else if (a == "--soft-hmin")        sp.soft_hmin = next_flt();
        else if (a == "--soft-dz")          sp.soft_dz = next_flt();
        else if (a == "--soft-pmin")        sp.soft_pmin = next_flt();
        else if (a == "--safefly-w1")       sp.safefly_w1 = true;
        else if (a == "--judge-lut")        eng.judge_lut_path = next_str();
        else if (a == "--judge-code-strict") eng.judge_code_strict = next_int();
        else if (a == "--judge-max-bridges") eng.judge_max_bridges = next_int();
        else if (a == "--judge-min-cont")   eng.judge_min_cont = next_int();
        else if (a == "--judge-hmin")       eng.judge_hmin = next_flt();
        else if (a == "--judge-dz")         eng.judge_dz = next_flt();
        else if (a == "--judge-pmin")       eng.judge_pmin = next_flt();
        else if (a == "--judge-cos-min")    eng.judge_cos_min = next_flt();
        else if (a == "--judge-soft-beta")  eng.judge_soft_beta = next_flt();
        else if (a == "--judge-direct-p")   eng.judge_direct_p = next_flt();
        else if (a == "--judge-direct-dz")  eng.judge_direct_dz = next_flt();
        else if (a == "--judge-think-mult") eng.judge_think_mult = next_flt();
        else if (a == "--tree-car2-primary-only") eng.tree_car2_primary_only = 1;
        else if (a == "--session-tage")     eng.enable_session_tage = true;
        else if (a == "--session-tage-scale") eng.session_tage_scale = next_flt();
        else if (a == "--session-tage-min-l") eng.session_tage_min_l = std::max(2, std::min(5, next_int()));
        else if (a == "--cuda-graph")       eng.use_cuda_graph = true;
        else if (a == "--enable-sam")       eng.enable_sam = true;
        else if (a == "--sam-lib" || a == "--sam-so") { sam_lib_path = next_str(); eng.enable_sam = true; }
        else if (a == "--sam-min-match")    eng.sam_min_match = next_int();
        else if (a == "--sam-graft-min-match") eng.sam_graft_min_match = next_int();
        else if (a == "--sam-bypass-m")     eng.sam_bypass_m = std::max(0, std::min(ENG_MAX_SPEC_M, next_int()));
        else if (a == "--sam-adaptive")     eng.sam_adaptive = true;
        else if (a == "--moe-front-protect") eng.moe_front_protect = std::max(0, std::min(39, next_int()));
        else if (a == "--moe-deep-topk")    eng.moe_deep_topk = std::max(0, std::min(8, next_int()));
        else if (a == "--adaptive-m")       eng.adaptive_m = true;
        else if (a == "--adaptive-m-lo")    { eng.adaptive_m = true; eng.adaptive_m_lo  = std::max(3, std::min(16, next_int())); }
        else if (a == "--adaptive-m-mid")   { eng.adaptive_m = true; eng.adaptive_m_mid = std::max(3, std::min(16, next_int())); }
        else if (a == "--adaptive-m-hi")    { eng.adaptive_m = true; eng.adaptive_m_hi  = std::max(3, std::min(16, next_int())); }
        else if (a == "--adaptive-m-tlo")   { eng.adaptive_m = true; eng.adaptive_m_tlo = next_flt(); }
        else if (a == "--adaptive-m-thi")   { eng.adaptive_m = true; eng.adaptive_m_thi = next_flt(); }
        else if (a == "--debug-dump")       eng.debug_dump_dir = next_str();
        else if (a == "--profile")          eng.enable_profile = true;
        else if (a == "--profile-m")        prof_m_str = next_str();
        else if (a == "--profile-ctx")      prof_ctx_str = next_str();
        else if (a == "--ipc-sock")         ipc_sock = next_str();
        else if (a == "--threads")          lopts.num_threads = next_int();
        else if (a == "--skip-ple")         lopts.skip_ple_table = true;
        else if (a == "--tp")               { eng.tp_size = next_int(); lopts.tp_size = eng.tp_size; }
        else if (a == "--rank")             { eng.rank = next_int(); lopts.rank = eng.rank; }
        else if (a == "--rdma-master")      eng.rdma_master = next_str();
        else if (a == "--rdma-port")        eng.rdma_port = next_int();
        else if (a == "--rdma-devs")        eng.rdma_devs = next_str();
        else if (a == "--rdma-gid")         eng.rdma_gid = next_int();
        else if (a == "--rdma-dual-min")    eng.rdma_dual_min = next_int();
        else {
            fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (const char* e = getenv("Q4_SNAP_DIR")) {
        if (eng.prefix_cache.snap_dir.empty() && e[0] != '\0') eng.prefix_cache.snap_dir = e;
    }
    if (const char* e = getenv("Q4_RSM_FORCE_BLOCK")) {
        if (atoi(e) > 0) eng.rsm_force_block = true;
    }
    if (eng.rsm_force_block) sp.rsm = RsmMode::BLOCK;
    if (eng.rsm_force_block || eng.conf_dtfork > 0 || eng.dspark_2pass > 0) {
        fprintf(stderr, "[q4_engine] V5.9.1-RH config: rsm_force_block=%d, conf_dtfork=%d (margin=%.4f), dspark_2pass=%d (mode=%d)\n",
                eng.rsm_force_block ? 1 : 0, eng.conf_dtfork, eng.conf_dtfork_margin, eng.dspark_2pass, eng.dspark_2pass_mode);
    }

    if (eng.tp_size != 1 && eng.tp_size != 2) {
        fprintf(stderr, "FATAL: --tp must be 1 or 2 (got %d)\n", eng.tp_size);
        return 1;
    }
    if (eng.rank < 0 || eng.rank >= eng.tp_size) {
        fprintf(stderr, "FATAL: --rank %d out of range for --tp %d\n", eng.rank, eng.tp_size);
        return 1;
    }
    lopts.tp_size = eng.tp_size;
    lopts.rank = eng.rank;

    if (model_dir.empty()) {
        fprintf(stderr, "Usage: %s --model <qwen4_dir> [--drafter <dflash2_dir>] [--dense-mode bf16|fp8|nvfp4] ...\n", argv[0]);
        return 1;
    }

    if (!eng.debug_dump_dir.empty()) {
        mkdir(eng.debug_dump_dir.c_str(), 0755);
    }

    if ((!lopts.dense_qtip_path.empty() || !lopts.hc_qtip_path.empty()) && !dense_mode_explicit) {
        lopts.dense_mode = DenseMode::NVFP4; // Stage 3A/3C: Ultra-fast QTIP/NVFP4 HC Mega-Fusion + PLE paired with QTIP decode & FP8 prefill!
    }
    if (!load_target_weights(model_dir, lopts, eng.target)) {
        fprintf(stderr, "[q4_engine] FAILED to load target weights from %s\n", model_dir.c_str());
        return 1;
    }

    if (!dspark16_dir.empty()) {
        if (!load_dspark16_weights(dspark16_dir, eng.drafter, true, lopts.num_threads, model_dir)) {
            fprintf(stderr, "[q4_engine] FAILED to load ALDRISE Q4-DSpark-16 weights from %s\n", dspark16_dir.c_str());
            return 1;
        }
        if (eng.tree_mode == TreeMode::NONE) {
            eng.spec_m = (eng.dspark_bs > 0) ? eng.dspark_bs : eng.drafter.block_size;
        }
    } else if (!drafter_dir.empty()) {
        if (!load_drafter_weights(drafter_dir, eng.drafter, true, drafter_quant, lopts.cache_dir, lopts.num_threads)) {
            fprintf(stderr, "[q4_engine] FAILED to load drafter weights from %s\n", drafter_dir.c_str());
            return 1;
        }
        if (eng.tree_mode == TreeMode::NONE) eng.spec_m = eng.drafter.block_size;
    }

    if (eng.enable_sam && sam_lib_path.empty()) {
        struct stat st{};
        std::string exe_dir = "./";
        char exe_buf[4096] = {0};
        ssize_t elen = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
        if (elen > 0) {
            std::string ep(exe_buf, static_cast<size_t>(elen));
            auto slash = ep.find_last_of('/');
            if (slash != std::string::npos) exe_dir = ep.substr(0, slash + 1);
        }
        if (stat((exe_dir + "libdual_sam_v2.so").c_str(), &st) == 0) sam_lib_path = exe_dir + "libdual_sam_v2.so";
        else if (stat("./libdual_sam_v2.so", &st) == 0) sam_lib_path = "./libdual_sam_v2.so";
        else if (stat((exe_dir + "libdual_sam_suffix.so").c_str(), &st) == 0) sam_lib_path = exe_dir + "libdual_sam_suffix.so";
        else if (stat("./libdual_sam_suffix.so", &st) == 0) sam_lib_path = "./libdual_sam_suffix.so";
    }
    if (eng.enable_sam && !sam_lib_path.empty()) {
        eng.sam_dl = dlopen(sam_lib_path.c_str(), RTLD_NOW);
        if (eng.sam_dl) {
            eng.sam_query_upd  = reinterpret_cast<fn_sam_query_upd_t>(dlsym(eng.sam_dl, "dual_sam_query_and_update"));
            eng.sam_query_tree = reinterpret_cast<fn_sam_query_tree_t>(dlsym(eng.sam_dl, "dual_sam_query_tree"));
            eng.sam_clear      = reinterpret_cast<fn_sam_clear_t>(dlsym(eng.sam_dl, "dual_sam_clear"));
            eng.sam_decide     = reinterpret_cast<fn_sam_decide_t>(dlsym(eng.sam_dl, "dual_sam_decide"));
            fprintf(stderr, "[q4_engine] Dual-SAM loaded from %s\n", sam_lib_path.c_str());
        } else {
            fprintf(stderr, "[q4_engine] WARNING: failed to dlopen %s: %s\n", sam_lib_path.c_str(), dlerror());
            eng.enable_sam = false;
        }
    }

    if (batch_cli && (prompt_args.size() > 1 || repeat_prompts > 1) && eng.max_batch <= 1) {
        eng.max_batch = std::min<int>(ENG_MAX_BATCH, std::max<int>(repeat_prompts, static_cast<int>(prompt_args.size())));
    }
    eng.init_runtime();
    if (eng.rank == 0 && (eng.has_phase_temp_cfg() || eng.draft_temp_cap > 0.0f)) {
        fprintf(stderr, "[q4_engine] V5.9.1 Hardened Phase-Aware Sampling + 0-TV Drafter Cap + Post-Think Cycle Guard active: temp_think=%.2f temp_code=%.2f thermal_kick=%.2f (steps=%d) draft_temp_cap=%.2f\n",
                eng.temp_think, eng.temp_code, eng.thermal_kick_temp, eng.thermal_kick_steps, eng.draft_temp_cap);
    }

    if (eng.enable_profile) {
        auto parse_csv_ints = [](const std::string& s) {
            std::vector<int> v;
            std::string t = s;
            for (char& c : t) if (c == ',') c = ' ';
            std::stringstream ss(t);
            int x;
            while (ss >> x) v.push_back(x);
            return v;
        };
        auto prof_ms = parse_csv_ints(prof_m_str);
        auto prof_ctxs = parse_csv_ints(prof_ctx_str);
        if (prof_ms.empty()) prof_ms.push_back(8);
        if (prof_ctxs.empty()) prof_ctxs.push_back(512);
        for (int pc : prof_ctxs) {
            for (int pm : prof_ms) {
                eng.run_profile(pm, pc);
            }
        }
        eng.destroy();
        return 0;
    }

    if (!ipc_sock.empty()) {
        run_ipc_server_batched(eng, ipc_sock, sp);
        eng.destroy();
        return 0;
    }

    if (prompt_args.empty()) {
        prompt_args.push_back("151644,872,198,9707,151645,198,151644,77091,198");
    }
    if (repeat_prompts > 0 && static_cast<int>(prompt_args.size()) < repeat_prompts) {
        size_t base_n = prompt_args.size();
        while (static_cast<int>(prompt_args.size()) < repeat_prompts) {
            prompt_args.push_back(prompt_args[prompt_args.size() % base_n]);
        }
    }
    if (batch_cli && prompt_args.size() > 1) {
        if (eng.max_batch <= 1) eng.max_batch = std::min<int>(ENG_MAX_BATCH, static_cast<int>(prompt_args.size()));
        std::vector<std::vector<int32_t>> all_pids;
        if (eng.tp_size == 2) {
            int32_t n_p = 0;
            if (eng.rank == 0) {
                all_pids.reserve(prompt_args.size());
                for (const auto& pa : prompt_args) all_pids.push_back(parse_prompt_ids(pa));
                n_p = static_cast<int32_t>(all_pids.size());
            }
            eng.ctrl_bus.bcast_i32(n_p);
            if (eng.rank != 0) all_pids.resize(static_cast<size_t>(n_p));
            for (int32_t pi = 0; pi < n_p; ++pi) eng.ctrl_bus.bcast_vec_i32(all_pids[pi]);
            eng.ctrl_bus.bcast_i32(max_tokens);
        } else {
            all_pids.reserve(prompt_args.size());
            for (const auto& pa : prompt_args) all_pids.push_back(parse_prompt_ids(pa));
        }
        auto results = eng.generate_batch_cli(all_pids, max_tokens, sp, Q4Plan::EOS_TOKEN_ID);
        if (eng.rank == 0) {
            for (size_t ri = 0; ri < results.size(); ++ri) {
                const auto& res = results[ri];
                const int n_gen = static_cast<int>(res.generated_ids.size());
                const int n_dec = std::max(0, n_gen - 1);
                const double dec_tps = (res.decode_ms > 0.0 && n_dec > 0) ? (n_dec * 1000.0 / res.decode_ms) : 0.0;
                const double pf_tps  = (res.prefill_ms > 0.0) ? (res.prompt_tokens * 1000.0 / res.prefill_ms) : 0.0;
                const double al = (res.draft_steps > 0) ? (1.0 + static_cast<double>(res.accepted_tokens) / res.draft_steps) : 1.0;
                printf("RESULT[%zu] prompt=%d gen=%d prefill_ms=%.2f (%.1f tok/s) decode_ms=%.2f (%.2f tok/s) steps=%d AL=%.3f sam_bypass=%d prefix_hits=%d/%d\n",
                       ri, res.prompt_tokens, n_gen, res.prefill_ms, pf_tps, res.decode_ms, dec_tps,
                       res.decode_steps, al, res.sam_bypass_steps, res.prefix_hits, res.prefix_queries);
                printf("TOKENS[%zu]:", ri);
                for (int i = 0; i < n_gen; ++i) printf("%s%d", (i == 0 ? " " : ","), res.generated_ids[i]);
                printf("\n");
            }
            fflush(stdout);
        }
        eng.destroy();
        return 0;
    }

    int32_t n_prompts = static_cast<int32_t>(prompt_args.size());
    if (eng.tp_size == 2) {
        eng.ctrl_bus.bcast_i32(n_prompts);
        eng.ctrl_bus.bcast_i32(max_tokens);
    }
    for (int32_t ri = 0; ri < n_prompts; ++ri) {
        std::vector<int32_t> pids;
        if (eng.rank == 0) pids = parse_prompt_ids(prompt_args[ri]);
        if (eng.tp_size == 2) {
            eng.ctrl_bus.bcast_vec_i32(pids);
            eng.ctrl_bus.barrier();
        }
        auto res = eng.generate(pids, max_tokens, sp, Q4Plan::EOS_TOKEN_ID, true);

        if (eng.rank == 0) {
            const int n_gen = static_cast<int>(res.generated_ids.size());
            const int n_dec = std::max(0, n_gen - 1);
            const double dec_tps = (res.decode_ms > 0.0 && n_dec > 0) ? (n_dec * 1000.0 / res.decode_ms) : 0.0;
            const double pf_tps  = (res.prefill_ms > 0.0) ? (res.prompt_tokens * 1000.0 / res.prefill_ms) : 0.0;
            const double al = (res.draft_steps > 0) ? (1.0 + static_cast<double>(res.accepted_tokens) / res.draft_steps) : 1.0;

            printf("RESULT prompt=%d gen=%d prefill_ms=%.2f (%.1f tok/s) decode_ms=%.2f (%.2f tok/s) steps=%d AL=%.3f br_win=%d sam_bypass=%d prefix_hits=%d/%d\n",
                   res.prompt_tokens, n_gen, res.prefill_ms, pf_tps, res.decode_ms, dec_tps,
                   res.decode_steps, al, res.branch_win_steps, res.sam_bypass_steps, res.prefix_hits, res.prefix_queries);
            printf("TOKENS:");
            for (int i = 0; i < n_gen; ++i) printf("%s%d", (i == 0 ? " " : ","), res.generated_ids[i]);
            printf("\n");
            fflush(stdout);
        }
    }

    eng.destroy();
    return 0;
}
