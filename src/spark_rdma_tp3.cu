// Zero-Copy 3-Node RoCE v2 RDMA Collectives for NVIDIA DGX Spark (GB10, sm_121)
//
// Auto-configuring multi-topology engine (ported from ALDRISE DSV41):
//   - Zero-config discovery via sysfs /sys/class/infiniband/*/ports/1/gid_attrs/* + getifaddrs():
//     selects active RoCE v2 IPv4 GIDs, pairs shared-subnet /24 NICs across peers during TCP catalog exchange.
//   - Automatic topology solver: TP=2 dual-rail mesh, TOPO_MESH_3 (triangle/switched), arbitrary-hub
//     TOPO_HUB_3 (3-of-4 chain A<->Hub<->B with hub_rank in {0,1,2}), and TOPO_RING_4 planning.
//   - Legacy explicit dev_names_csv + peer_masks + gid_index still honored for 100% ABI compatibility.
//   - Hybrid lock-free atomic spin-then-park worker pool (200k spin/yield iterations, then cv park)
//     for hub relay/reduction path (<0.3 us hot wakeup, 0% idle CPU burn).
//   - Switchless full-mesh triangle topology: 4 HCAs/node (2 dedicated 200G rails to Peer A + 2 to Peer B):
//       HCAs: [rocep1s0f1, roceP2p1s0f1, rocep1s0f0, roceP2p1s0f0], gid_index=3
//       peer_masks: Rank 0=[0, 12, 3], Rank 1=[3, 0, 12], Rank 2=[12, 3, 0]
//   - 1-hop simultaneous dual-peer RDMA_WRITE_WITH_IMM (all 4 HCAs fire in parallel for payloads >= dual_min_bytes).
//   - CUDA-Graph safe monotonic GPU-owned `gpu_seq` (zero host sync per collective).
//   - Canonical rank-order reduction ((r0 + r1) + r2) guarantees bit-identical results across all 3 ranks!
//   - Collectives:
//       1. spark_rdma_tp3_allreduce_bf16_oop              (vectorized uint4 3-way BF16 sum, FP32 accum -> BF16)
//       2. spark_rdma_tp3_allreduce_res_gemma_rmsnorm     (FUSED 1-CTA AllReduce + Residual Add + exact FP32 GemmaRMSNorm, H=2048)
//       3. spark_rdma_tp3_allmax_f32                      (3-way FP32 max for distributed lm_head top-1)
//       4. spark_rdma_tp3_allsum_f64                      (3-way FP64 sum for exact partition / verification)
//   - Bounded watchdog timeout (`AGY_RDMA_TIMEOUT_MS`, default 5000ms) cleanly breaks GPU spin via `error_flag`.
//   - Local verification hooks (`spark_rdma_tp3_probe_local_hcas`, `spark_rdma_tp3_init_sim`, `spark_rdma_tp3_sim_shutdown`)
//     for single-node compilation, real 4-HCA verbs self-check, and synthetic 3-rank CUDA-graph correctness testing.
//
// Compile:
//   nvcc -O3 -arch=sm_121 -std=c++17 -shared -Xcompiler -fPIC \
//        spark_rdma_tp3.cu -o libspark_rdma_tp3.so -libverbs -lpthread

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <dirent.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/mman.h>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static constexpr int TP3_WORLD = 4;
static constexpr int TP3_MAX_DEVS = 8;
static constexpr int TP3_MAX_RAILS_PER_PEER = 2;
static constexpr int TP3_MAX_NICS = TP3_MAX_DEVS;

enum TopoModeTP3 : int {
    TOPO_HUB_3_TP3  = 0,
    TOPO_MESH_3_TP3 = 1,
    TOPO_RING_4_TP3 = 2,
    TOPO_MESH_4_TP3 = 3,
    TOPO_MESH_2_TP3 = 4
};
static constexpr int TP3_NUM_SLOTS = 8;
static constexpr int TP3_MAX_BYTES = 8388608;     // 8 MiB/slot (covers up to M=2048, H=2048 BF16 prefill chunk!)
static constexpr int TP3_SLOT_STRIDE = 8388608;
static constexpr int TP3_INT8_HDR_BYTES = 256;    // 128 * sizeof(__half) = 256B (16B/128B aligned, 128 groups of 16 elems)
static constexpr int TP3_INT8_ROW_BYTES = 2304;   // 256B lossless FP16 group-16 amax scales + 2048B symmetric int8 (-43.8% wire!)

struct alignas(64) SlotCtrlTP3 {
    volatile uint64_t send_seq;    // GPU writes seq after send_buf[slot] is visible
    volatile uint32_t send_bytes;  // GPU writes byte count before send_seq
    volatile uint32_t _pad0;
    volatile uint64_t recv_seq;    // Proxy writes seq once BOTH peers' RDMA writes land
    uint64_t _pad1[5];
};

struct alignas(64) SharedRingTP3 {
    uint8_t send_buf[TP3_NUM_SLOTS][TP3_SLOT_STRIDE];
    uint8_t recv_buf[TP3_NUM_SLOTS][TP3_WORLD][TP3_SLOT_STRIDE]; // indexed by [slot][src_rank] (up to 4 ranks)
    SlotCtrlTP3 ctrl[TP3_NUM_SLOTS];
    volatile uint64_t gpu_seq;     // Monotonic counter updated ONLY on GPU (CUDA Graph safe!)
    volatile uint32_t error_flag;  // Non-zero on peer timeout / IB error -> breaks GPU spin cleanly
    volatile uint32_t rank_id;     // Local rank (0..world_size-1)
    volatile uint32_t world_size;  // Active TP world size (2, 3, or 4)
};

struct RailConnInfoTP3 {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    int32_t  active_mtu;
    uint64_t recv_base_addr;       // Base address of peer's SharedRingTP3::recv_buf
    union ibv_gid gid;
};

struct PeerConnBundleTP3 {
    uint32_t src_rank;
    uint32_t dst_rank;
    uint32_t num_rails;
    uint32_t _pad;
    RailConnInfoTP3 rail[TP3_MAX_RAILS_PER_PEER];
};

struct NodeHandshakeTP3 {
    uint32_t rank;
    uint32_t _pad;
    PeerConnBundleTP3 to_peer[TP3_WORLD];
};

struct DiscoveredNicTP3 {
    char dev_name[64];
    char netdev_name[32];
    uint32_t ipv4;      // host byte order
    uint32_t netmask;   // host byte order
    int32_t gid_index;
    int32_t active_mtu;
    union ibv_gid gid;
};

struct NodeNicCatalogTP3 {
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_nics;
    uint32_t pad;
    DiscoveredNicTP3 nics[TP3_MAX_NICS];
};

struct NicStateTP3 {
    struct ibv_context* ib_ctx;
    struct ibv_pd* pd;
    struct ibv_mr* mr;
    union ibv_gid gid;
    int32_t gid_index;
    int32_t active_mtu;
    uint32_t ipv4;
    uint32_t netmask;
    char dev_name[64];
};

struct PeerRailStateTP3 {
    int nic_idx;
    int32_t local_gid_index;
    struct ibv_cq* send_cq;
    struct ibv_cq* recv_cq;
    struct ibv_qp* qp;
    RailConnInfoTP3 local;
    RailConnInfoTP3 remote;
    uint32_t outstanding_sends;
};

struct ComputePoolTP3;
struct HubRelayJobTP3;

struct PeerLinkTP3 {
    int peer_rank;
    int num_rails;
    PeerRailStateTP3 rails[TP3_MAX_RAILS_PER_PEER];
};

struct SparkRdmaTP3Ctx {
    int world_size;
    int num_peers;
    int rank;
    int gid_index;
    int num_devs;
    uint32_t peer_masks[TP3_WORLD];
    uint32_t dual_min_bytes;
    uint64_t timeout_ns;
    bool exit_on_fatal;

    int topo_mode;
    int hub_rank;
    int auto_mode;
    int reduce_threads;
    int cyc[4];
    int my_cyc_pos;

    NicStateTP3 nics[TP3_MAX_DEVS];
    PeerLinkTP3 peers[TP3_WORLD];  // Active remote peer links (ascending rank order, up to 4 ranks)

    SharedRingTP3* ring_host;
    SharedRingTP3* ring_dev;
    bool used_cuda_host_alloc;
    bool used_host_register;

    pthread_t proxy_thread;
    std::atomic<bool> stop_flag{false};
    bool initialized{false};
    bool sim_mode{false};
    bool pdl_enabled{true};
    bool int8_enabled{true};
    int  proxy_cpu{5};             // Cortex-X925 3.900 GHz P-core on DGX Spark GB10 (CPUs 5..9, 15..19)

    ComputePoolTP3* pool;

    // Synthetic simulation peer buffers (single-node unit test mode)
    uint8_t* sim_peer_src[TP3_WORLD];
    uint32_t sim_peer_bytes;
    int sim_delay_us;
    bool sim_force_timeout;
};

static SparkRdmaTP3Ctx g_tp3;

static inline uint64_t mono_ns_tp3() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

static inline void cpu_relax_tp3() {
    #if defined(__aarch64__) && !defined(__CUDA_ARCH__)
    asm volatile("yield" ::: "memory");
    #else
    sched_yield();
    #endif
}

static inline int parse_env_int_tp3(const char* name, int def) {
    const char* e = getenv(name);
    if (!e || !e[0]) return def;
    return atoi(e);
}

// Hybrid Lock-Free Atomic Spin-then-Park Worker Pool:
// Stays hot in user space (<0.3 us wakeup, zero futex syscalls) across consecutive collectives,
// spins/yields 200k iterations before parking on condition_variable so idle server CPU burn is 0%.
struct ComputePoolTP3 {
    int nworkers = 0;
    std::vector<std::thread> threads;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done{0};
    std::atomic<int> sleeping{0};
    std::atomic<bool> stop{false};
    void (*fn)(void*, int, int) = nullptr;
    void* ctx = nullptr;
    int total_threads = 0;
    std::mutex park_mu;
    std::condition_variable park_cv;

    void worker_loop(int tid) {
        uint64_t last = 0;
        for (;;) {
            uint64_t cur = gen.load(std::memory_order_acquire);
            if (cur == last) {
                int spins = 0;
                while ((cur = gen.load(std::memory_order_acquire)) == last) {
                    if (stop.load(std::memory_order_relaxed)) return;
                    if (++spins > 200000) {
                        sleeping.fetch_add(1, std::memory_order_acq_rel);
                        std::unique_lock<std::mutex> lk(park_mu);
                        park_cv.wait(lk, [&]() {
                            return stop.load(std::memory_order_relaxed) ||
                                   gen.load(std::memory_order_acquire) != last;
                        });
                        sleeping.fetch_sub(1, std::memory_order_relaxed);
                        if (stop.load(std::memory_order_relaxed)) return;
                        cur = gen.load(std::memory_order_acquire);
                        break;
                    }
                    cpu_relax_tp3();
                }
            }
            if (stop.load(std::memory_order_relaxed)) return;
            last = cur;
            fn(ctx, tid, total_threads);
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void start(int nw) {
        if (nw <= 0) return;
        nworkers = nw;
        stop.store(false, std::memory_order_relaxed);
        threads.reserve(static_cast<size_t>(nw));
        for (int i = 1; i <= nw; ++i) {
            threads.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    void run(void (*f)(void*, int, int), void* c) {
        if (nworkers <= 0) {
            f(c, 0, 1);
            return;
        }
        fn = f;
        ctx = c;
        total_threads = nworkers + 1;
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        if (sleeping.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(park_mu);
            park_cv.notify_all();
        }
        f(c, 0, nworkers + 1);
        while (done.load(std::memory_order_acquire) < nworkers) {
            cpu_relax_tp3();
        }
    }

    void stop_pool() {
        if (nworkers <= 0 && threads.empty()) return;
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(park_mu);
            park_cv.notify_all();
        }
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
        threads.clear();
        nworkers = 0;
    }
};

static int tcp_send_all(int fd, const void* buf, size_t len) {
    const char* p = reinterpret_cast<const char*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, 0);
        if (n <= 0) return -1;
        sent += static_cast<size_t>(n);
    }
    return 0;
}

static int tcp_recv_all(int fd, void* buf, size_t len) {
    char* p = reinterpret_cast<char*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n <= 0) return -1;
        got += static_cast<size_t>(n);
    }
    return 0;
}

static inline void set_tcp_nodelay_tp3(int fd) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    (void)setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
}

static bool read_first_line_tp3(const char* path, char* buf, size_t cap) {
    FILE* f = fopen(path, "r");
    if (!f) return false;
    bool ok = (fgets(buf, static_cast<int>(cap), f) != nullptr);
    fclose(f);
    if (!ok) return false;
    size_t n = strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return n > 0;
}

struct NetIfIpv4TP3 {
    char name[32];
    uint32_t ipv4;
    uint32_t netmask;
};

static void enumerate_ipv4_ifaces_tp3(std::vector<NetIfIpv4TP3>& out) {
    out.clear();
    struct ifaddrs* ifap = nullptr;
    if (getifaddrs(&ifap) != 0 || !ifap) return;
    for (struct ifaddrs* ifa = ifap; ifa != nullptr; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || !ifa->ifa_netmask || !ifa->ifa_name) continue;
        if (ifa->ifa_addr->sa_family != AF_INET) continue;
        if ((ifa->ifa_flags & IFF_UP) == 0 || (ifa->ifa_flags & IFF_LOOPBACK) != 0) continue;
        uint32_t ip = ntohl(reinterpret_cast<struct sockaddr_in*>(ifa->ifa_addr)->sin_addr.s_addr);
        uint32_t nm = ntohl(reinterpret_cast<struct sockaddr_in*>(ifa->ifa_netmask)->sin_addr.s_addr);
        if (ip == 0 || nm == 0) continue;
        NetIfIpv4TP3 item{};
        snprintf(item.name, sizeof(item.name), "%s", ifa->ifa_name);
        item.ipv4 = ip;
        item.netmask = nm;
        out.push_back(item);
    }
    freeifaddrs(ifap);
}

static bool probe_local_roce_nics_tp3(std::vector<DiscoveredNicTP3>& out) {
    out.clear();
    std::vector<NetIfIpv4TP3> ifaces;
    enumerate_ipv4_ifaces_tp3(ifaces);

    int ndev = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&ndev);
    if (!dev_list || ndev <= 0) {
        if (dev_list) ibv_free_device_list(dev_list);
        return false;
    }

    for (int i = 0; i < ndev && static_cast<int>(out.size()) < TP3_MAX_NICS; ++i) {
        const char* dname = ibv_get_device_name(dev_list[i]);
        if (!dname || !dname[0]) continue;
        struct ibv_context* ctx = ibv_open_device(dev_list[i]);
        if (!ctx) continue;
        struct ibv_port_attr pattr{};
        if (ibv_query_port(ctx, 1, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
            ibv_close_device(ctx);
            continue;
        }
        int32_t mtu = static_cast<int32_t>(pattr.active_mtu);
        if (mtu < IBV_MTU_256 || mtu > IBV_MTU_4096) mtu = IBV_MTU_4096;

        // Scan sysfs gid_attrs/types directory for valid GID indices (fallback 0..63).
        int gid_candidates[64];
        bool gid_is_v2[64];
        int ngid = 0;
        char types_dir[256];
        snprintf(types_dir, sizeof(types_dir),
                 "/sys/class/infiniband/%s/ports/1/gid_attrs/types", dname);
        DIR* dir = opendir(types_dir);
        if (dir) {
            struct dirent* de;
            while ((de = readdir(dir)) != nullptr && ngid < 64) {
                if (de->d_name[0] < '0' || de->d_name[0] > '9') continue;
                int g = atoi(de->d_name);
                if (g < 0 || g >= 64) continue;
                gid_candidates[ngid] = g;
                char tpath[300], tbuf[64] = {0};
                snprintf(tpath, sizeof(tpath),
                         "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", dname, g);
                gid_is_v2[ngid] = read_first_line_tp3(tpath, tbuf, sizeof(tbuf)) &&
                                  (strstr(tbuf, "RoCE v2") != nullptr || strstr(tbuf, "V2") != nullptr);
                ngid++;
            }
            closedir(dir);
        }
        if (ngid == 0) {
            for (int g = 0; g < 64; ++g) {
                gid_candidates[ngid] = g;
                char tpath[300], tbuf[64] = {0};
                snprintf(tpath, sizeof(tpath),
                         "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", dname, g);
                gid_is_v2[ngid] = read_first_line_tp3(tpath, tbuf, sizeof(tbuf)) &&
                                  (strstr(tbuf, "RoCE v2") != nullptr || strstr(tbuf, "V2") != nullptr);
                ngid++;
            }
        }
        // Sort candidate gid indices ascending for deterministic selection.
        for (int a = 0; a < ngid; ++a) {
            for (int b = a + 1; b < ngid; ++b) {
                if (gid_candidates[b] < gid_candidates[a]) {
                    int ti = gid_candidates[a]; gid_candidates[a] = gid_candidates[b]; gid_candidates[b] = ti;
                    bool tv = gid_is_v2[a]; gid_is_v2[a] = gid_is_v2[b]; gid_is_v2[b] = tv;
                }
            }
        }

        int best_gid_idx = -1;
        uint32_t best_ip = 0, best_nm = 0;
        char best_ndev[32] = {0};
        union ibv_gid best_gid{};

        for (int ci = 0; ci < ngid; ++ci) {
            const int g = gid_candidates[ci];
            union ibv_gid gid{};
            if (ibv_query_gid(ctx, 1, g, &gid) != 0) continue;
            // Check IPv4-mapped GID ::ffff:a.b.c.d
            bool v4_mapped = (gid.raw[0] == 0 && gid.raw[1] == 0 && gid.raw[2] == 0 && gid.raw[3] == 0 &&
                              gid.raw[4] == 0 && gid.raw[5] == 0 && gid.raw[6] == 0 && gid.raw[7] == 0 &&
                              gid.raw[8] == 0 && gid.raw[9] == 0 && gid.raw[10] == 0xff && gid.raw[11] == 0xff);
            if (!v4_mapped) continue;

            uint32_t g_ip = (static_cast<uint32_t>(gid.raw[12]) << 24) |
                            (static_cast<uint32_t>(gid.raw[13]) << 16) |
                            (static_cast<uint32_t>(gid.raw[14]) << 8)  |
                             static_cast<uint32_t>(gid.raw[15]);
            if (g_ip == 0) continue;

            char ndev_path[300], ndev_buf[64] = {0};
            snprintf(ndev_path, sizeof(ndev_path),
                     "/sys/class/infiniband/%s/ports/1/gid_attrs/ndevs/%d", dname, g);
            (void)read_first_line_tp3(ndev_path, ndev_buf, sizeof(ndev_buf));

            uint32_t nm = 0xffffff00u;
            for (const auto& nif : ifaces) {
                if ((ndev_buf[0] && strcmp(nif.name, ndev_buf) == 0) || nif.ipv4 == g_ip) {
                    nm = nif.netmask;
                    if (!ndev_buf[0]) snprintf(ndev_buf, sizeof(ndev_buf), "%s", nif.name);
                    break;
                }
            }
            const bool is_rocev2 = gid_is_v2[ci];
            if (is_rocev2 || best_gid_idx < 0) {
                best_gid_idx = g;
                best_ip = g_ip;
                best_nm = nm;
                best_gid = gid;
                snprintf(best_ndev, sizeof(best_ndev), "%s", ndev_buf);
                if (is_rocev2) break;
            }
        }
        ibv_close_device(ctx);
        if (best_gid_idx < 0 || best_ip == 0) continue;

        DiscoveredNicTP3 dn{};
        snprintf(dn.dev_name, sizeof(dn.dev_name), "%s", dname);
        snprintf(dn.netdev_name, sizeof(dn.netdev_name), "%s", best_ndev);
        dn.ipv4 = best_ip;
        dn.netmask = best_nm;
        dn.gid_index = best_gid_idx;
        dn.active_mtu = mtu;
        dn.gid = best_gid;
        out.push_back(dn);
    }

    ibv_free_device_list(dev_list);
    // Deterministic sort by IPv4 so rail ordering is identical across runs/nodes.
    std::sort(out.begin(), out.end(), [](const DiscoveredNicTP3& a, const DiscoveredNicTP3& b) {
        if (a.ipv4 != b.ipv4) return a.ipv4 < b.ipv4;
        return strcmp(a.dev_name, b.dev_name) < 0;
    });
    return !out.empty();
}

static bool string_ieq_auto(const char* s, size_t len) {
    while (len > 0 && (*s == ' ' || *s == '\t')) { ++s; --len; }
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t')) { --len; }
    return len == 4 && (s[0] == 'a' || s[0] == 'A') && (s[1] == 'u' || s[1] == 'U') &&
           (s[2] == 't' || s[2] == 'T') && (s[3] == 'o' || s[3] == 'O');
}

static int parse_dev_names_csv_tp3(const char* csv, char out[TP3_MAX_DEVS][64]) {
    if (!csv || !csv[0]) return 0;
    int ndevs = 0;
    const char* p = csv;
    while (*p && ndevs < TP3_MAX_DEVS) {
        const char* comma = strchr(p, ',');
        size_t len = comma ? static_cast<size_t>(comma - p) : strlen(p);
        if (len > 0 && len < 64 && !string_ieq_auto(p, len)) {
            memcpy(out[ndevs], p, len);
            out[ndevs][len] = '\0';
            ndevs++;
        }
        if (!comma) break;
        p = comma + 1;
    }
    return ndevs;
}

static bool csv_is_auto_token(const char* csv) {
    if (!csv || !csv[0]) return true;
    const char* p = csv;
    while (*p) {
        const char* comma = strchr(p, ',');
        size_t len = comma ? static_cast<size_t>(comma - p) : strlen(p);
        if (string_ieq_auto(p, len)) return true;
        if (!comma) break;
        p = comma + 1;
    }
    return false;
}

static bool needs_auto_discovery_tp3(const char* dev_names_csv, int gid_index) {
    if (csv_is_auto_token(dev_names_csv)) return true;
    char names[TP3_MAX_DEVS][64];
    int ndevs = parse_dev_names_csv_tp3(dev_names_csv, names);
    if (ndevs <= 0) return true;
    if (gid_index < 0) return true;
    int nd = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&nd);
    if (!dev_list || nd <= 0) {
        if (dev_list) ibv_free_device_list(dev_list);
        return true;
    }
    bool missing = false;
    for (int d = 0; d < ndevs; ++d) {
        bool found = false;
        for (int i = 0; i < nd; ++i) {
            const char* dn = ibv_get_device_name(dev_list[i]);
            if (dn && strcmp(dn, names[d]) == 0) { found = true; break; }
        }
        if (!found) { missing = true; break; }
    }
    ibv_free_device_list(dev_list);
    return missing;
}

// Star TCP exchange hosted by rank 0 (supports world_size 2 or 3); leaves sockets open for post-RTS barrier.
static int tcp_exchange_3node_open(
    int world_size,
    int rank,
    const char* master_ip,
    int port,
    const NodeHandshakeTP3* local_hs,
    NodeHandshakeTP3 all_hs[TP3_WORLD],
    int* out_listen_fd,
    int out_peer_fds[TP3_WORLD]
) {
    *out_listen_fd = -1;
    for (int i = 0; i < TP3_WORLD; ++i) out_peer_fds[i] = -1;
    const int num_peers = world_size - 1;

    if (rank == 0) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { perror("socket"); return -1; }
        int opt = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = INADDR_ANY;
        if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            perror("bind"); close(fd); return -1;
        }
        if (listen(fd, 4) != 0) {
            perror("listen"); close(fd); return -1;
        }
        *out_listen_fd = fd;
        all_hs[0] = *local_hs;

        int got_mask = 1; // bit 0 = rank 0
        for (int c = 0; c < num_peers; ++c) {
            int conn = accept(fd, nullptr, nullptr);
            if (conn < 0) { perror("accept"); return -1; }
            int one = 1;
            setsockopt(conn, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            NodeHandshakeTP3 hs{};
            if (tcp_recv_all(conn, &hs, sizeof(hs)) != 0 || hs.rank < 1 || hs.rank >= static_cast<uint32_t>(world_size)) {
                fprintf(stderr, "[SPARK_RDMA_TP%d] invalid handshake from worker\n", world_size);
                close(conn);
                return -1;
            }
            if (got_mask & (1 << hs.rank)) {
                fprintf(stderr, "[SPARK_RDMA_TP%d] duplicate rank %u\n", world_size, hs.rank);
                close(conn);
                return -1;
            }
            got_mask |= (1 << hs.rank);
            all_hs[hs.rank] = hs;
            out_peer_fds[hs.rank - 1] = conn;
        }
        // Broadcast full handshake table to all remote ranks
        for (int c = 0; c < num_peers; ++c) {
            if (tcp_send_all(out_peer_fds[c], all_hs, sizeof(NodeHandshakeTP3) * TP3_WORLD) != 0) {
                perror("send all_hs");
                return -1;
            }
        }
    } else {
        int conn = -1;
        for (int attempt = 0; attempt < 3600; ++attempt) {
            conn = socket(AF_INET, SOCK_STREAM, 0);
            if (conn < 0) return -1;
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            inet_pton(AF_INET, master_ip, &addr.sin_addr);
            if (connect(conn, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) break;
            close(conn);
            conn = -1;
            usleep(50000);
        }
        if (conn < 0) {
            fprintf(stderr, "[SPARK_RDMA_TP%d] rank %d connect failed to %s:%d\n", world_size, rank, master_ip, port);
            return -1;
        }
        int one = 1;
        setsockopt(conn, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        out_peer_fds[0] = conn;
        if (tcp_send_all(conn, local_hs, sizeof(NodeHandshakeTP3)) != 0) {
            perror("send local_hs"); return -1;
        }
        if (tcp_recv_all(conn, all_hs, sizeof(NodeHandshakeTP3) * TP3_WORLD) != 0) {
            perror("recv all_hs"); return -1;
        }
    }
    return 0;
}

static int tcp_barrier_3node_close(int world_size, int rank, int listen_fd, int peer_fds[TP3_WORLD]) {
    int rc = 0;
    char tok = 'G';
    const int num_peers = world_size - 1;
    if (rank == 0) {
        for (int c = 0; c < num_peers; ++c) {
            if (peer_fds[c] >= 0) {
                if (tcp_recv_all(peer_fds[c], &tok, 1) != 0) rc = -1;
            }
        }
        for (int c = 0; c < num_peers; ++c) {
            if (peer_fds[c] >= 0) {
                if (tcp_send_all(peer_fds[c], &tok, 1) != 0) rc = -1;
                close(peer_fds[c]);
                peer_fds[c] = -1;
            }
        }
        if (listen_fd >= 0) close(listen_fd);
    } else {
        if (peer_fds[0] >= 0) {
            if (tcp_send_all(peer_fds[0], &tok, 1) != 0) rc = -1;
            if (tcp_recv_all(peer_fds[0], &tok, 1) != 0) rc = -1;
            close(peer_fds[0]);
            peer_fds[0] = -1;
        }
    }
    return rc;
}

static void tcp_close_fds_tp3(int listen_fd, int peer_fds[TP3_WORLD]) {
    if (listen_fd >= 0) close(listen_fd);
    for (int i = 0; i < TP3_WORLD; ++i) {
        if (peer_fds[i] >= 0) { close(peer_fds[i]); peer_fds[i] = -1; }
    }
}

// Star TCP catalog exchange hosted by rank 0; keeps worker sockets open for the handshake + barrier.
static int tcp_catalog_exchange_open_tp3(
    int world_size,
    int rank,
    const char* master_ip,
    int port,
    const NodeNicCatalogTP3* local_cat,
    NodeNicCatalogTP3 all_cats[TP3_WORLD],
    int* out_listen_fd,
    int out_peer_fds[TP3_WORLD]
) {
    *out_listen_fd = -1;
    for (int i = 0; i < TP3_WORLD; ++i) out_peer_fds[i] = -1;
    const int num_peers = world_size - 1;

    if (rank == 0) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { perror("socket"); return -1; }
        int opt = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = INADDR_ANY;
        if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            perror("bind"); close(fd); return -1;
        }
        if (listen(fd, 8) != 0) {
            perror("listen"); close(fd); return -1;
        }
        all_cats[0] = *local_cat;
        uint32_t got = 1u;
        for (int c = 0; c < num_peers; ++c) {
            int conn = accept(fd, nullptr, nullptr);
            if (conn < 0) { perror("accept"); close(fd); return -1; }
            set_tcp_nodelay_tp3(conn);
            NodeNicCatalogTP3 cat{};
            if (tcp_recv_all(conn, &cat, sizeof(cat)) != 0 ||
                cat.rank == 0 || cat.rank >= static_cast<uint32_t>(world_size) ||
                cat.world_size != static_cast<uint32_t>(world_size) ||
                (got & (1u << cat.rank)) != 0u) {
                fprintf(stderr, "[SPARK_RDMA_TP%d] invalid worker catalog (rank=%u world=%u/%d)\n",
                        world_size, cat.rank, cat.world_size, world_size);
                close(conn); close(fd); return -1;
            }
            got |= (1u << cat.rank);
            all_cats[cat.rank] = cat;
            out_peer_fds[cat.rank - 1] = conn;
        }
        close(fd);
        *out_listen_fd = -1;
        if (got != ((1u << world_size) - 1u)) return -1;
        for (int c = 0; c < num_peers; ++c) {
            if (tcp_send_all(out_peer_fds[c], all_cats, sizeof(NodeNicCatalogTP3) * TP3_WORLD) != 0) {
                perror("send all_cats");
                return -1;
            }
        }
    } else {
        int conn = -1;
        for (int attempt = 0; attempt < 6000; ++attempt) {
            int fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return -1;
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            inet_pton(AF_INET, master_ip, &addr.sin_addr);
            if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                conn = fd;
                break;
            }
            close(fd);
            usleep(50000);
        }
        if (conn < 0) {
            fprintf(stderr, "[SPARK_RDMA_TP%d] rank %d connect failed to %s:%d\n",
                    world_size, rank, master_ip, port);
            return -1;
        }
        set_tcp_nodelay_tp3(conn);
        out_peer_fds[0] = conn;
        if (tcp_send_all(conn, local_cat, sizeof(NodeNicCatalogTP3)) != 0 ||
            tcp_recv_all(conn, all_cats, sizeof(NodeNicCatalogTP3) * TP3_WORLD) != 0) {
            perror("catalog exchange");
            return -1;
        }
    }
    return 0;
}

static int tcp_exchange_hs_existing_tp3(
    int world_size,
    int rank,
    const NodeHandshakeTP3* local_hs,
    NodeHandshakeTP3 all_hs[TP3_WORLD],
    int peer_fds[TP3_WORLD]
) {
    if (rank == 0) {
        all_hs[0] = *local_hs;
        for (int r = 1; r < world_size; ++r) {
            if (peer_fds[r - 1] < 0 ||
                tcp_recv_all(peer_fds[r - 1], &all_hs[r], sizeof(NodeHandshakeTP3)) != 0) {
                perror("recv worker hs");
                return -1;
            }
        }
        for (int r = 1; r < world_size; ++r) {
            if (peer_fds[r - 1] < 0 ||
                tcp_send_all(peer_fds[r - 1], all_hs, sizeof(NodeHandshakeTP3) * TP3_WORLD) != 0) {
                perror("send all_hs");
                return -1;
            }
        }
    } else {
        if (peer_fds[0] < 0 ||
            tcp_send_all(peer_fds[0], local_hs, sizeof(NodeHandshakeTP3)) != 0 ||
            tcp_recv_all(peer_fds[0], all_hs, sizeof(NodeHandshakeTP3) * TP3_WORLD) != 0) {
            perror("handshake exchange");
            return -1;
        }
    }
    return 0;
}

struct SolvedPairLinkTP3 {
    int num_rails = 0;
    int nic_a[TP3_MAX_RAILS_PER_PEER] = {-1, -1};
    int nic_b[TP3_MAX_RAILS_PER_PEER] = {-1, -1};
};

static bool solve_cluster_topology_tp3(
    SparkRdmaTP3Ctx* c,
    const NodeNicCatalogTP3 all_cats[TP3_WORLD],
    SolvedPairLinkTP3 pair_links[TP3_WORLD][TP3_WORLD]
) {
    const int W = c->world_size;
    for (int a = 0; a < W; ++a) {
        for (int b = a + 1; b < W; ++b) {
            bool used_a[TP3_MAX_NICS] = {};
            bool used_b[TP3_MAX_NICS] = {};
            SolvedPairLinkTP3 link{};
            for (uint32_t ia = 0; ia < all_cats[a].num_nics && link.num_rails < TP3_MAX_RAILS_PER_PEER; ++ia) {
                if (used_a[ia]) continue;
                const DiscoveredNicTP3& na = all_cats[a].nics[ia];
                for (uint32_t ib = 0; ib < all_cats[b].num_nics; ++ib) {
                    if (used_b[ib]) continue;
                    const DiscoveredNicTP3& nb = all_cats[b].nics[ib];
                    if (na.ipv4 != 0 && nb.ipv4 != 0 && na.netmask == nb.netmask &&
                        (na.ipv4 & na.netmask) == (nb.ipv4 & nb.netmask)) {
                        link.nic_a[link.num_rails] = static_cast<int>(ia);
                        link.nic_b[link.num_rails] = static_cast<int>(ib);
                        link.num_rails++;
                        used_a[ia] = true;
                        used_b[ib] = true;
                        break;
                    }
                }
            }
            pair_links[a][b] = link;
            SolvedPairLinkTP3 rev{};
            rev.num_rails = link.num_rails;
            for (int r = 0; r < link.num_rails; ++r) {
                rev.nic_a[r] = link.nic_b[r];
                rev.nic_b[r] = link.nic_a[r];
            }
            pair_links[b][a] = rev;
        }
    }

    if (W == 2) {
        if (pair_links[0][1].num_rails > 0) {
            c->topo_mode = TOPO_MESH_2_TP3;
            c->hub_rank = -1;
            return true;
        }
        fprintf(stderr, "[SPARK_RDMA_TP2] no shared RoCE subnet between ranks 0 and 1\n");
        return false;
    }

    if (W == 3) {
        const bool e01 = pair_links[0][1].num_rails > 0;
        const bool e12 = pair_links[1][2].num_rails > 0;
        const bool e02 = pair_links[0][2].num_rails > 0;
        const int force_hub = parse_env_int_tp3("AGY_RDMA_FORCE_HUB",
                              parse_env_int_tp3("DSV41_RDMA_FORCE_HUB", -1));
        if (e01 && e12 && e02 && force_hub < 0) {
            c->topo_mode = TOPO_MESH_3_TP3;
            c->hub_rank = -1;
        } else {
            int hub = -1;
            if (force_hub >= 0 && force_hub < 3) {
                int o0 = (force_hub + 1) % 3, o1 = (force_hub + 2) % 3;
                if (pair_links[force_hub][o0].num_rails > 0 &&
                    pair_links[force_hub][o1].num_rails > 0) hub = force_hub;
            }
            if (hub < 0) {
                if (e01 && e12) hub = 1;
                else if (e01 && e02) hub = 0;
                else if (e02 && e12) hub = 2;
            }
            if (hub < 0) {
                fprintf(stderr, "[SPARK_RDMA_TP3] TP=3 topology disconnected (edges: 0-1=%d, 1-2=%d, 0-2=%d)\n",
                        pair_links[0][1].num_rails, pair_links[1][2].num_rails, pair_links[0][2].num_rails);
                return false;
            }
            int l0 = (hub + 1) % 3, l1 = (hub + 2) % 3;
            pair_links[l0][l1].num_rails = 0;
            pair_links[l1][l0].num_rails = 0;
            c->topo_mode = TOPO_HUB_3_TP3;
            c->hub_rank = hub;
        }
        return true;
    }

    // W == 4 planning: full 6-edge mesh or Hamiltonian 4-cycle (TOPO_RING_4_TP3).
    if (W == 4) {
        bool all6 = true;
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b)
                if (pair_links[a][b].num_rails <= 0) all6 = false;
        if (all6 && parse_env_int_tp3("AGY_RDMA_FORCE_RING4",
                                      parse_env_int_tp3("DSV41_RDMA_FORCE_RING4", 0)) == 0) {
            c->topo_mode = TOPO_MESH_4_TP3;
            return true;
        }
        const int perms[3][4] = {
            {0, 1, 2, 3},
            {0, 1, 3, 2},
            {0, 2, 1, 3}
        };
        int found = -1;
        for (int p = 0; p < 3; ++p) {
            const int* cyc = perms[p];
            if (pair_links[cyc[0]][cyc[1]].num_rails > 0 &&
                pair_links[cyc[1]][cyc[2]].num_rails > 0 &&
                pair_links[cyc[2]][cyc[3]].num_rails > 0 &&
                pair_links[cyc[3]][cyc[0]].num_rails > 0) {
                found = p;
                break;
            }
        }
        if (found < 0) {
            fprintf(stderr, "[SPARK_RDMA_TP4] could not find a connected 4-node RoCE ring\n");
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            c->cyc[i] = perms[found][i];
            if (c->cyc[i] == c->rank) c->my_cyc_pos = i;
        }
        pair_links[c->cyc[0]][c->cyc[2]].num_rails = 0;
        pair_links[c->cyc[2]][c->cyc[0]].num_rails = 0;
        pair_links[c->cyc[1]][c->cyc[3]].num_rails = 0;
        pair_links[c->cyc[3]][c->cyc[1]].num_rails = 0;
        c->topo_mode = TOPO_RING_4_TP3;
        return true;
    }
    return false;
}

static const char* topo_mode_name_tp3(int m) {
    switch (m) {
        case TOPO_HUB_3_TP3:  return "TOPO_HUB_3";
        case TOPO_MESH_3_TP3: return "TOPO_MESH_3";
        case TOPO_RING_4_TP3: return "TOPO_RING_4";
        case TOPO_MESH_4_TP3: return "TOPO_MESH_4";
        case TOPO_MESH_2_TP3: return "TOPO_MESH_2";
        default:              return "UNKNOWN";
    }
}

static inline void post_one_recv_tp3(PeerRailStateTP3* r, uint64_t wr_id) {
    struct ibv_recv_wr wr{}, *bad = nullptr;
    wr.wr_id = wr_id;
    wr.num_sge = 0;
    if (ibv_post_recv(r->qp, &wr, &bad) != 0) {
        fprintf(stderr, "[SPARK_RDMA_TP3] ibv_post_recv failed!\n");
    }
}

static inline bool post_rdma_write_imm_gen_tp3(
    SparkRdmaTP3Ctx* c,
    PeerRailStateTP3* r,
    const void* local_buf,
    uint32_t local_off,
    uint32_t len,
    int slot,
    uint64_t seq,
    uint32_t remote_src_rank,
    uint32_t remote_off
) {
    struct ibv_wc wc[16];
    while (r->outstanding_sends >= 8) {
        int n = ibv_poll_cq(r->send_cq, 16, wc);
        if (n < 0) return false;
        if (n > 0) r->outstanding_sends -= static_cast<uint32_t>(n);
    }

    struct ibv_sge sge{};
    sge.addr = reinterpret_cast<uintptr_t>(local_buf) + local_off;
    sge.length = len;
    sge.lkey = c->nics[r->nic_idx].mr->lkey;

    // Remote destination: peer's recv_buf[slot][remote_src_rank][remote_off]
    const uint64_t remote_slot_off =
        (static_cast<uint64_t>(slot) * TP3_WORLD + static_cast<uint64_t>(remote_src_rank)) * TP3_SLOT_STRIDE
        + remote_off;

    struct ibv_send_wr wr{}, *bad = nullptr;
    wr.wr_id = seq;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags = IBV_SEND_SIGNALED | (len <= 256 ? IBV_SEND_INLINE : 0);
    wr.imm_data = htonl(static_cast<uint32_t>(seq & 0xFFFFFFFFu));
    wr.wr.rdma.remote_addr = r->remote.recv_base_addr + remote_slot_off;
    wr.wr.rdma.rkey = r->remote.rkey;

    if (ibv_post_send(r->qp, &wr, &bad) != 0) {
        fprintf(stderr, "[SPARK_RDMA_TP3] ibv_post_send failed rank=%d seq=%llu len=%u\n",
                c->rank, (unsigned long long)seq, len);
        return false;
    }
    r->outstanding_sends++;
    return true;
}

struct HubRelayJobTP3 {
    SparkRdmaTP3Ctx* c;
    SharedRingTP3* ring;
    int slot;
    uint64_t seq;
    uint32_t nbytes;
    int num_jobs;
    int dest_pi[2];
    int src_rank[2];
    bool failed[2];
};

static inline bool send_payload_to_peer_tp3(
    SparkRdmaTP3Ctx* c,
    PeerLinkTP3* pl,
    const void* local_buf,
    uint32_t local_off,
    uint32_t nbytes,
    int slot,
    uint64_t seq,
    uint32_t remote_src_rank,
    uint32_t remote_off,
    uint32_t dual_min,
    int rail_used[TP3_MAX_RAILS_PER_PEER]
) {
    if (pl->num_rails <= 0) return false;
    if (pl->num_rails >= 2 && nbytes >= dual_min) {
        uint32_t half0 = (nbytes >> 1) & ~63u;
        if (half0 == 0) half0 = nbytes >> 1;
        uint32_t half1 = nbytes - half0;
        if (!post_rdma_write_imm_gen_tp3(c, &pl->rails[0], local_buf, local_off,
                                         half0, slot, seq, remote_src_rank, remote_off) ||
            !post_rdma_write_imm_gen_tp3(c, &pl->rails[1], local_buf, local_off + half0,
                                         half1, slot, seq, remote_src_rank, remote_off + half0)) {
            return false;
        }
        if (rail_used) { rail_used[0]++; rail_used[1]++; }
        return true;
    }
    if (!post_rdma_write_imm_gen_tp3(c, &pl->rails[0], local_buf, local_off,
                                     nbytes, slot, seq, remote_src_rank, remote_off)) {
        return false;
    }
    if (rail_used) { rail_used[0]++; }
    return true;
}

static void hub_relay_fn_tp3(void* vctx, int tid, int nt) {
    HubRelayJobTP3* j = reinterpret_cast<HubRelayJobTP3*>(vctx);
    for (int k = tid; k < j->num_jobs; k += nt) {
        const int dest_pi = j->dest_pi[k];
        const int src_rank = j->src_rank[k];
        PeerLinkTP3* pl = &j->c->peers[dest_pi];
        const void* lbuf = j->ring->recv_buf[j->slot][src_rank];
        int used[TP3_MAX_RAILS_PER_PEER] = {0, 0};
        if (!send_payload_to_peer_tp3(j->c, pl, lbuf, 0, j->nbytes, j->slot, j->seq,
                                      static_cast<uint32_t>(src_rank), 0,
                                      j->c->dual_min_bytes, used)) {
            j->failed[k] = true;
        }
    }
}

static inline int find_peer_idx_tp3(const SparkRdmaTP3Ctx* c, int rank) {
    for (int i = 0; i < c->num_peers; ++i) {
        if (c->peers[i].peer_rank == rank) return i;
    }
    return -1;
}

static inline void add_expected_payload_tp3(
    const PeerLinkTP3* pl,
    uint32_t nbytes,
    uint32_t dual_min,
    int exp[TP3_MAX_RAILS_PER_PEER]
) {
    if (pl->num_rails >= 2 && nbytes >= dual_min) {
        exp[0]++;
        exp[1]++;
    } else if (pl->num_rails >= 1) {
        exp[0]++;
    }
}

static bool wait_recvs_expected_tp3(
    SparkRdmaTP3Ctx* c,
    int expected[TP3_WORLD][TP3_MAX_RAILS_PER_PEER],
    uint64_t seq,
    uint64_t timeout_ns
) {
    const uint32_t exp_imm = static_cast<uint32_t>(seq & 0xFFFFFFFFu);
    int pending = 0;
    for (int pi = 0; pi < c->num_peers; ++pi) {
        for (int w = 0; w < c->peers[pi].num_rails; ++w) pending += expected[pi][w];
    }
    struct ibv_wc wc[8];
    uint64_t t_start = 0;
    uint32_t poll_iters = 0;
    bool failed = false;
    while (!failed && pending > 0 && !c->stop_flag.load(std::memory_order_relaxed)) {
        bool progressed = false;
        for (int pi = 0; pi < c->num_peers && !failed; ++pi) {
            PeerLinkTP3* pl = &c->peers[pi];
            for (int w = 0; w < pl->num_rails; ++w) {
                if (expected[pi][w] <= 0) continue;
                int nr = ibv_poll_cq(pl->rails[w].recv_cq, 1, wc);
                if (nr < 0) {
                    fprintf(stderr, "[SPARK_RDMA_TP3] ibv_poll_cq err rank=%d peer=%d rail=%d\n",
                            c->rank, pl->peer_rank, w);
                    failed = true;
                    break;
                }
                if (nr > 0) {
                    if (wc[0].status != IBV_WC_SUCCESS) {
                        fprintf(stderr, "[SPARK_RDMA_TP3] recv WC err=%d rank=%d peer=%d rail=%d seq=%llu\n",
                                wc[0].status, c->rank, pl->peer_rank, w, (unsigned long long)seq);
                        failed = true;
                        break;
                    }
                    if (ntohl(wc[0].imm_data) != exp_imm) {
                        fprintf(stderr, "[SPARK_RDMA_TP3] SEQ MISMATCH rank=%d peer=%d rail=%d got=%u exp=%u\n",
                                c->rank, pl->peer_rank, w, ntohl(wc[0].imm_data), exp_imm);
                        failed = true;
                        break;
                    }
                    post_one_recv_tp3(&pl->rails[w], wc[0].wr_id);
                    expected[pi][w]--;
                    pending--;
                    progressed = true;
                }
            }
        }
        if (!progressed && !failed && pending > 0) {
            for (int pi = 0; pi < c->num_peers; ++pi) {
                PeerLinkTP3* pl = &c->peers[pi];
                for (int w = 0; w < pl->num_rails; ++w) {
                    if (pl->rails[w].outstanding_sends > 0) {
                        int ns = ibv_poll_cq(pl->rails[w].send_cq, 4, wc);
                        if (ns > 0) pl->rails[w].outstanding_sends -= static_cast<uint32_t>(ns);
                    }
                }
            }
            if ((++poll_iters & 4095u) == 0) {
                uint64_t now = mono_ns_tp3();
                if (t_start == 0) t_start = now;
                else if (timeout_ns > 0 && (now - t_start) > timeout_ns) {
                    fprintf(stderr, "[SPARK_RDMA_TP3] WATCHDOG TIMEOUT (%llu ms) rank=%d seq=%llu pending=%d\n",
                            (unsigned long long)(timeout_ns / 1000000ull), c->rank,
                            (unsigned long long)seq, pending);
                    failed = true;
                    break;
                }
            }
        } else if (!progressed) {
            cpu_relax_tp3();
        }
    }
    return !failed && pending == 0;
}

static inline void pin_proxy_thread_tp3(int target_cpu) {
    if (target_cpu < 0) return;
    int ncpu = static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));
    if (ncpu > 0 && target_cpu < ncpu) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(target_cpu, &cpuset);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }
}

static inline bool parse_int8_env_tp3() {
    const char* env = getenv("AGY_RDMA_TP3_INT8");
    if (!env || !env[0]) return true; // default ON when M in [4, 32]
    return !(strcmp(env, "0") == 0 || strcmp(env, "false") == 0 || strcmp(env, "off") == 0);
}

static inline int parse_proxy_cpu_env_tp3() {
    const char* env = getenv("AGY_RDMA_PROXY_CPU");
    if (!env || !env[0]) return 5; // default CPU 5 (Cortex-X925 3.900 GHz P-core)
    return atoi(env);
}

static void* proxy_loop_tp3(void* arg) {
    SparkRdmaTP3Ctx* c = reinterpret_cast<SparkRdmaTP3Ctx*>(arg);
    SharedRingTP3* ring = c->ring_host;

    // Pin proxy thread to Cortex-X925 P-core (AGY_RDMA_PROXY_CPU, default 5) for lowest RoCE jitter
    pin_proxy_thread_tp3(c->proxy_cpu);

    uint64_t next_seq = 1;
    const uint32_t dual_min = c->dual_min_bytes;
    const uint64_t timeout_ns = c->timeout_ns;
    const bool is_hub_topo = (c->topo_mode == TOPO_HUB_3_TP3);
    const bool is_hub_rank = is_hub_topo && (c->rank == c->hub_rank);

    while (!c->stop_flag.load(std::memory_order_relaxed)) {
        const int slot = static_cast<int>(next_seq & (TP3_NUM_SLOTS - 1));
        SlotCtrlTP3* sc = &ring->ctrl[slot];

        if (__atomic_load_n(&sc->send_seq, __ATOMIC_ACQUIRE) == next_seq) {
            const uint32_t nbytes = __atomic_load_n(&sc->send_bytes, __ATOMIC_RELAXED);
            bool failed = false;

            if (nbytes > TP3_MAX_BYTES) {
                fprintf(stderr, "[SPARK_RDMA_TP3] payload %u exceeds max %d\n", nbytes, TP3_MAX_BYTES);
                failed = true;
            }

            int expected[TP3_WORLD][TP3_MAX_RAILS_PER_PEER] = {};

            if (!failed) {
                if (is_hub_topo && !is_hub_rank) {
                    // HUB leaf: send own payload only to hub; expect hub's own + other leaf's forwarded payloads.
                    PeerLinkTP3* pl = &c->peers[0];
                    int used[TP3_MAX_RAILS_PER_PEER] = {0, 0};
                    if (!send_payload_to_peer_tp3(c, pl, ring->send_buf[slot], 0, nbytes,
                                                  slot, next_seq, static_cast<uint32_t>(c->rank), 0,
                                                  dual_min, used)) {
                        failed = true;
                    } else {
                        // Two full payloads arrive from hub on this link (hub data + forwarded leaf data).
                        for (int rep = 0; rep < 2; ++rep) {
                            if (pl->num_rails >= 2 && nbytes >= dual_min) {
                                expected[0][0]++;
                                expected[0][1]++;
                            } else {
                                expected[0][0]++;
                            }
                        }
                    }
                } else if (is_hub_topo && is_hub_rank) {
                    // HUB: send own payload to both leaves, expect one payload from each leaf.
                    for (int pi = 0; pi < c->num_peers && !failed; ++pi) {
                        PeerLinkTP3* pl = &c->peers[pi];
                        int used[TP3_MAX_RAILS_PER_PEER] = {0, 0};
                        if (!send_payload_to_peer_tp3(c, pl, ring->send_buf[slot], 0, nbytes,
                                                      slot, next_seq, static_cast<uint32_t>(c->rank), 0,
                                                      dual_min, used)) {
                            failed = true;
                            break;
                        }
                        if (pl->num_rails >= 2 && nbytes >= dual_min) {
                            expected[pi][0] = 1;
                            expected[pi][1] = 1;
                        } else {
                            expected[pi][0] = 1;
                        }
                    }
                } else if (c->topo_mode == TOPO_RING_4_TP3) {
                    // 4-rank square ring c0<->c1<->c2<->c3<->c0:
                    //   Hop 1: send own payload to left = cyc[(pos+3)&3] and right = cyc[(pos+1)&3].
                    //   Hop 2: relay left neighbor's payload to right neighbor.
                    // After both hops every rank holds all 3 peer payloads in recv_buf[slot][peer_rank].
                    const int pos = c->my_cyc_pos & 3;
                    const int left_rank  = c->cyc[(pos + 3) & 3];
                    const int right_rank = c->cyc[(pos + 1) & 3];
                    const int pi_left  = find_peer_idx_tp3(c, left_rank);
                    const int pi_right = find_peer_idx_tp3(c, right_rank);
                    if (pi_left < 0 || pi_right < 0) {
                        fprintf(stderr, "[SPARK_RDMA_TP4] ring4 missing neighbor links rank=%d left=%d right=%d\n",
                                c->rank, left_rank, right_rank);
                        failed = true;
                    } else {
                        PeerLinkTP3* pl_left  = &c->peers[pi_left];
                        PeerLinkTP3* pl_right = &c->peers[pi_right];

                        // Hop 1: direct send to both cycle neighbors.
                        int used[TP3_MAX_RAILS_PER_PEER] = {0, 0};
                        if (!send_payload_to_peer_tp3(c, pl_left, ring->send_buf[slot], 0, nbytes,
                                                      slot, next_seq, static_cast<uint32_t>(c->rank), 0,
                                                      dual_min, used)) {
                            failed = true;
                        }
                        if (!failed) {
                            used[0] = 0; used[1] = 0;
                            if (!send_payload_to_peer_tp3(c, pl_right, ring->send_buf[slot], 0, nbytes,
                                                          slot, next_seq, static_cast<uint32_t>(c->rank), 0,
                                                          dual_min, used)) {
                                failed = true;
                            }
                        }
                        if (!failed) {
                            add_expected_payload_tp3(pl_left, nbytes, dual_min, expected[pi_left]);
                            add_expected_payload_tp3(pl_right, nbytes, dual_min, expected[pi_right]);
                            failed = !wait_recvs_expected_tp3(c, expected, next_seq, timeout_ns);
                        }

                        // Hop 2: relay payload received from left neighbor -> right neighbor.
                        // Left neighbor's payload is stored in recv_buf[slot][left_rank]; the right
                        // neighbor stores it in recv_buf[slot][left_rank] (its opposite rank).
                        if (!failed) {
                            for (int pi = 0; pi < TP3_WORLD; ++pi)
                                for (int w = 0; w < TP3_MAX_RAILS_PER_PEER; ++w)
                                    expected[pi][w] = 0;
                            used[0] = 0; used[1] = 0;
                            const void* relay_buf = ring->recv_buf[slot][left_rank];
                            if (!send_payload_to_peer_tp3(c, pl_right, relay_buf, 0, nbytes,
                                                          slot, next_seq, static_cast<uint32_t>(left_rank), 0,
                                                          dual_min, used)) {
                                failed = true;
                            } else {
                                add_expected_payload_tp3(pl_left, nbytes, dual_min, expected[pi_left]);
                                failed = !wait_recvs_expected_tp3(c, expected, next_seq, timeout_ns);
                            }
                        }
                    }
                } else {
                    // Direct mesh (TP2 / TOPO_MESH_3 / TOPO_MESH_4): simultaneous all-peer 1-hop exchange.
                    for (int pi = 0; pi < c->num_peers && !failed; ++pi) {
                        PeerLinkTP3* pl = &c->peers[pi];
                        int used[TP3_MAX_RAILS_PER_PEER] = {0, 0};
                        if (!send_payload_to_peer_tp3(c, pl, ring->send_buf[slot], 0, nbytes,
                                                      slot, next_seq, static_cast<uint32_t>(c->rank), 0,
                                                      dual_min, used)) {
                            failed = true;
                            break;
                        }
                        add_expected_payload_tp3(pl, nbytes, dual_min, expected[pi]);
                    }
                }
            }

            if (!failed) {
                failed = !wait_recvs_expected_tp3(c, expected, next_seq, timeout_ns);
            }

            if (!failed && is_hub_rank) {
                // Forward each leaf's received payload to the other leaf (parallel pool relay).
                HubRelayJobTP3 job{};
                job.c = c;
                job.ring = ring;
                job.slot = slot;
                job.seq = next_seq;
                job.nbytes = nbytes;
                job.num_jobs = c->num_peers;
                for (int k = 0; k < c->num_peers && k < 2; ++k) {
                    job.dest_pi[k] = k;
                    job.src_rank[k] = c->peers[1 - k].peer_rank;
                    job.failed[k] = false;
                }
                if (c->pool && c->pool->nworkers > 0) {
                    c->pool->run(hub_relay_fn_tp3, &job);
                } else {
                    hub_relay_fn_tp3(&job, 0, 1);
                }
                for (int k = 0; k < job.num_jobs; ++k) {
                    if (job.failed[k]) failed = true;
                }
            }

            if (failed) {
                __atomic_store_n(&ring->error_flag, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&sc->recv_seq, next_seq, __ATOMIC_RELEASE);
                fflush(stderr);
                if (c->exit_on_fatal) _exit(2);
                next_seq++;
                continue;
            }
            __atomic_store_n(&sc->recv_seq, next_seq, __ATOMIC_RELEASE);
            next_seq++;
        } else {
            cpu_relax_tp3();
        }
    }
    return nullptr;
}

// Local single-node synthetic proxy thread for verifying GPU kernels, CUDA graphs, and watchdog timeout!
static void* sim_proxy_loop_tp3(void* arg) {
    SparkRdmaTP3Ctx* c = reinterpret_cast<SparkRdmaTP3Ctx*>(arg);
    SharedRingTP3* ring = c->ring_host;
    pin_proxy_thread_tp3(c->proxy_cpu);
    uint64_t next_seq = 1;

    while (!c->stop_flag.load(std::memory_order_relaxed)) {
        const int slot = static_cast<int>(next_seq & (TP3_NUM_SLOTS - 1));
        SlotCtrlTP3* sc = &ring->ctrl[slot];
        if (__atomic_load_n(&sc->send_seq, __ATOMIC_ACQUIRE) == next_seq) {
            const uint32_t nbytes = __atomic_load_n(&sc->send_bytes, __ATOMIC_RELAXED);
            if (c->sim_force_timeout) {
                uint64_t t0 = mono_ns_tp3();
                while ((mono_ns_tp3() - t0) < c->timeout_ns && !c->stop_flag.load(std::memory_order_relaxed)) {
                    usleep(1000);
                }
                __atomic_store_n(&ring->error_flag, 1u, __ATOMIC_RELEASE);
                __atomic_store_n(&sc->recv_seq, next_seq, __ATOMIC_RELEASE);
                next_seq++;
                continue;
            }
            if (c->sim_delay_us > 0) usleep(static_cast<useconds_t>(c->sim_delay_us));
            for (int r = 0; r < c->world_size; ++r) {
                if (r == c->rank) continue;
                if (c->sim_peer_src[r] && nbytes <= c->sim_peer_bytes) {
                    memcpy(ring->recv_buf[slot][r], c->sim_peer_src[r], nbytes);
                } else {
                    // Default synthetic loopback: mirror local send_buf into both peer slots
                    memcpy(ring->recv_buf[slot][r], ring->send_buf[slot], nbytes);
                }
            }
            __atomic_store_n(&sc->recv_seq, next_seq, __ATOMIC_RELEASE);
            next_seq++;
        } else {
            #if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
            #else
            sched_yield();
            #endif
        }
    }
    return nullptr;
}

// ============================================================================
// GPU Collectives (CUDA-Graph Safe, Canonical Rank-Order Bit-Exact!)
// ============================================================================

__device__ __forceinline__ uint4 ld_cv_u4_tp3(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ float ld_cv_f32_tp3(const float* ptr) {
    float r;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ double ld_cv_f64_tp3(const double* ptr) {
    double r;
    asm volatile("ld.global.cv.f64 %0, [%1];" : "=d"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint16_t ld_cv_u16_tp3(const uint16_t* ptr) {
    uint16_t r;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(r) : "l"(ptr));
    return r;
}

__device__ __forceinline__ float warp_reduce_sum_tp3(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_tp3(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    }
    return val;
}

__device__ __forceinline__ float4 unpack_i8x4_scale_tp3(uint32_t w, float scale) {
    int8_t b0 = static_cast<int8_t>(w & 0xFFu);
    int8_t b1 = static_cast<int8_t>((w >> 8) & 0xFFu);
    int8_t b2 = static_cast<int8_t>((w >> 16) & 0xFFu);
    int8_t b3 = static_cast<int8_t>((w >> 24) & 0xFFu);
    return make_float4(
        static_cast<float>(b0) * scale,
        static_cast<float>(b1) * scale,
        static_cast<float>(b2) * scale,
        static_cast<float>(b3) * scale
    );
}

// Helper: thread 0 increments gpu_seq, rings doorbell after CTA stages send_buf, optionally triggers Blackwell PDL, waits for recv_seq
__device__ __forceinline__ void tp3_ring_doorbell_and_wait(
    SharedRingTP3* ring, int slot, uint64_t seq, uint32_t nbytes, bool trigger_pdl = false
) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        ring->ctrl[slot].send_bytes = nbytes;
        __threadfence_system();
        ring->ctrl[slot].send_seq = seq;
        __threadfence_system();
    }
    __syncthreads();
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (trigger_pdl) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    #endif
    if (threadIdx.x == 0) {
        volatile uint64_t* rseq_ptr = &ring->ctrl[slot].recv_seq;
        volatile uint32_t* err_ptr = &ring->error_flag;
        uint32_t spins = 0;
        while (*rseq_ptr < seq) {
            if ((++spins & 16383u) == 0 && *err_ptr != 0u) break;
            #if __CUDA_ARCH__ >= 700
            __nanosleep(64);
            #endif
        }
        __threadfence_system();
    }
    __syncthreads();
    __threadfence_system();
}

// 1. Out-of-place (or in-place safe) 2/3/4-way vectorized uint4 BF16 AllReduce
//    Canonical rank order (((r0 + r1) + r2) + r3) in FP32 -> BF16 (bit-identical across all ranks).
__global__ void spark_rdma_tp3_allreduce_bf16_oop_kernel(
    const __nv_bfloat16* in_data,
    __nv_bfloat16* out_data,
    SharedRingTP3* __restrict__ ring,
    int num_elems
) {
    const int tid = threadIdx.x;
    const int nbytes = num_elems * static_cast<int>(sizeof(__nv_bfloat16));
    const int rank = static_cast<int>(ring->rank_id);
    const int ws = static_cast<int>(ring->world_size);

    __shared__ uint64_t s_seq;
    if (tid == 0) {
        uint64_t seq = ring->gpu_seq + 1;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & (TP3_NUM_SLOTS - 1));
    uint8_t* send_dst = ring->send_buf[slot];

    const int n16 = nbytes >> 4;
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(in_data) | reinterpret_cast<uintptr_t>(out_data)) & 15u) == 0);
    if (aligned16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(in_data);
        uint4* dst4 = reinterpret_cast<uint4*>(send_dst);
        for (int i = tid; i < n16; i += blockDim.x) dst4[i] = src4[i];
        for (int i = (n16 << 4) + tid; i < nbytes; i += blockDim.x) {
            send_dst[i] = reinterpret_cast<const uint8_t*>(in_data)[i];
        }
    } else {
        for (int i = tid; i < nbytes; i += blockDim.x) {
            send_dst[i] = reinterpret_cast<const uint8_t*>(in_data)[i];
        }
    }

    tp3_ring_doorbell_and_wait(ring, slot, seq, static_cast<uint32_t>(nbytes));

    const uint4* recv4[TP3_WORLD];
    #pragma unroll
    for (int r = 0; r < TP3_WORLD; ++r) {
        recv4[r] = reinterpret_cast<const uint4*>(ring->recv_buf[slot][r]);
    }

    if (aligned16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(in_data);
        uint4* out4 = reinterpret_cast<uint4*>(out_data);

        for (int i = tid; i < n16; i += blockDim.x) {
            uint4 lv = src4[i];
            uint4 v0 = (rank == 0) ? lv : ld_cv_u4_tp3(recv4[0] + i);
            uint4 v1 = (ws > 1) ? ((rank == 1) ? lv : ld_cv_u4_tp3(recv4[1] + i)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v2 = (ws > 2) ? ((rank == 2) ? lv : ld_cv_u4_tp3(recv4[2] + i)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 v3 = (ws > 3) ? ((rank == 3) ? lv : ld_cv_u4_tp3(recv4[3] + i)) : make_uint4(0u, 0u, 0u, 0u);

            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f0 = __bfloat1622float2(b0[k]);
                float2 f1 = __bfloat1622float2(b1[k]);
                float sx = f0.x + f1.x;
                float sy = f0.y + f1.y;
                if (ws > 2) {
                    float2 f2 = __bfloat1622float2(b2[k]);
                    sx += f2.x;
                    sy += f2.y;
                }
                if (ws > 3) {
                    float2 f3 = __bfloat1622float2(b3[k]);
                    sx += f3.x;
                    sy += f3.y;
                }
                ob[k] = __floats2bfloat162_rn(sx, sy);
            }
            out4[i] = ov;
        }
        const int tail_start = n16 << 3;
        for (int i = tail_start + tid; i < num_elems; i += blockDim.x) {
            float f[TP3_WORLD];
            #pragma unroll
            for (int r = 0; r < TP3_WORLD; ++r) {
                if (r < ws) {
                    if (r == rank) {
                        f[r] = __bfloat162float(in_data[i]);
                    } else {
                        uint16_t rv = ld_cv_u16_tp3(reinterpret_cast<const uint16_t*>(ring->recv_buf[slot][r]) + i);
                        __nv_bfloat16 b;
                        memcpy(&b, &rv, 2);
                        f[r] = __bfloat162float(b);
                    }
                } else {
                    f[r] = 0.0f;
                }
            }
            float sum = f[0] + f[1];
            if (ws > 2) sum += f[2];
            if (ws > 3) sum += f[3];
            out_data[i] = __float2bfloat16_rn(sum);
        }
    } else {
        for (int i = tid; i < num_elems; i += blockDim.x) {
            float f[TP3_WORLD];
            #pragma unroll
            for (int r = 0; r < TP3_WORLD; ++r) {
                if (r < ws) {
                    if (r == rank) {
                        f[r] = __bfloat162float(in_data[i]);
                    } else {
                        uint16_t rv = ld_cv_u16_tp3(reinterpret_cast<const uint16_t*>(ring->recv_buf[slot][r]) + i);
                        __nv_bfloat16 b;
                        memcpy(&b, &rv, 2);
                        f[r] = __bfloat162float(b);
                    }
                } else {
                    f[r] = 0.0f;
                }
            }
            float sum = f[0] + f[1];
            if (ws > 2) sum += f[2];
            if (ws > 3) sum += f[3];
            out_data[i] = __float2bfloat16_rn(sum);
        }
    }
}

// 2a-INT8. FUSED 1-CTA Per-Group-16 Symmetric INT8 Quantized 3-Way AllReduce + Residual + Exact-FP32 RMSNorm (H=2048)!
//          Cuts RDMA wire payload by 43.8% (M * 4096 B -> M * 2304 B: 256B = 128 FP16 amax scales + 2048B int8).
//          Because BF16 has 7-bit mantissa and FP16 has 10-bit mantissa, FP16 amax is 100% lossless across [7.6e-6, 65280]!
//          Zero warp shuffles in quantize (1 lane = 1 exact 16-elem group), ~0.40% rel L2 error, >=0.99999 cosine, 128x outlier isolation!
//          All 3 ranks dequantize the EXACT same quantized bytes (local send_buf[slot] + remote recv_buf[slot][peer])
//          in canonical rank order ((r0 + r1) + r2), guaranteeing 100% BIT-IDENTICAL outputs across Ranks 0, 1, 2!
__global__ void spark_rdma_tp3_allreduce_res_rmsnorm_h2048_int8_multiwarp_kernel(
    const __nv_bfloat16* __restrict__ partial_in,   // [M, 2048]
    const __nv_bfloat16* __restrict__ residual_in,  // [M, 2048]
    const __nv_bfloat16* __restrict__ norm_weight,  // [2048]
    __nv_bfloat16* __restrict__ norm_out,           // [M, 2048]
    __nv_bfloat16* __restrict__ residual_out,       // [M, 2048] (may alias residual_in)
    uint8_t* __restrict__ norm_fp8_out,             // [M, 2048] FP8 E4M3 (optional, nullptr to skip!)
    SharedRingTP3* __restrict__ ring,
    int M,
    float eps,
    float w_offset,
    float fp8_inv_scale,
    int trigger_pdl
) {
    if (M <= 0) return;
    const int tid = threadIdx.x;  // 0..511 (16 warps!)
    const int wid = tid >> 5;     // 0..15
    const int lane = tid & 31;    // 0..31
    const int rank = static_cast<int>(ring->rank_id);
    const int ws = static_cast<int>(ring->world_size);
    const uint32_t nbytes = static_cast<uint32_t>(M * TP3_INT8_ROW_BYTES);

    __shared__ uint64_t s_seq;
    __shared__ float s_w[2048];
    if (tid == 0) {
        uint64_t seq = ring->gpu_seq + 1;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & (TP3_NUM_SLOTS - 1));
    uint8_t* send_base = ring->send_buf[slot];
    const uint4* in4 = reinterpret_cast<const uint4*>(partial_in);

    // 1. Fused per-group-16 symmetric INT8 quantization into send_buf[slot] (1 warp/row, ZERO warp shuffles!)
    for (int row = wid; row < M; row += 16) {
        const int row_bf_base = row * 256;
        uint8_t* row_dst = send_base + row * TP3_INT8_ROW_BYTES;
        uint16_t* dst_scales = reinterpret_cast<uint16_t*>(row_dst);
        uint4* dst_q4 = reinterpret_cast<uint4*>(row_dst + TP3_INT8_HDR_BYTES);

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int grp16 = it * 32 + lane; // 0..127 -> 16 contiguous elems (1 lane owns 1 exact group!)
            uint4 b0 = in4[row_bf_base + grp16 * 2 + 0];
            uint4 b1 = in4[row_bf_base + grp16 * 2 + 1];
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b1);

            float xf[16];
            float amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f0 = __bfloat1622float2(p0[k]);
                float2 f1 = __bfloat1622float2(p1[k]);
                xf[2 * k + 0]     = f0.x;
                xf[2 * k + 1]     = f0.y;
                xf[8 + 2 * k + 0] = f1.x;
                xf[8 + 2 * k + 1] = f1.y;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                         fmaxf(fabsf(f1.x), fabsf(f1.y))));
            }
            const __half amax_h = (amax > 1e-30f) ? __float2half_rn(fminf(amax, 65504.0f)) : __float2half(0.0f);
            const float amax_q = __half2float(amax_h);
            const float inv_scale = (amax_q > 0.0f) ? __fdiv_rn(127.0f, amax_q) : 0.0f;

            // Coalesced 64B store per warp (32 lanes x 2B)!
            dst_scales[grp16] = __half_as_ushort(amax_h);

            uint32_t pk[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(xf[4 * w + 0], inv_scale))));
                int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(xf[4 * w + 1], inv_scale))));
                int q2 = max(-127, min(127, __float2int_rn(__fmul_rn(xf[4 * w + 2], inv_scale))));
                int q3 = max(-127, min(127, __float2int_rn(__fmul_rn(xf[4 * w + 3], inv_scale))));
                pk[w] = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))))
                      | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8)
                      | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16)
                      | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
            }
            uint4 out_q;
            out_q.x = pk[0]; out_q.y = pk[1]; out_q.z = pk[2]; out_q.w = pk[3];
            dst_q4[grp16] = out_q;
        }
    }

    // Preload norm_weight into shared memory before RDMA doorbell
    for (int i = tid; i < 2048; i += blockDim.x) {
        s_w[i] = w_offset + __bfloat162float(norm_weight[i]);
    }

    // 2. Ring doorbell (M * 2304 B -> triggers dual-rail for M >= 4 when dual_min=8192!) & wait
    tp3_ring_doorbell_and_wait(ring, slot, seq, nbytes, trigger_pdl != 0);

    // 3. Canonical rank-order ((r0 + r1) + r2) dequant + residual + exact FP32 RMSNorm (+ optional FP8 out)
    //    Local rank reads its own quantized send_buf[slot] -> 100% BIT-IDENTICAL across all 3 ranks!
    const uint8_t* base_r0 = (rank == 0) ? send_base : ring->recv_buf[slot][0];
    const uint8_t* base_r1 = (rank == 1) ? send_base : ring->recv_buf[slot][1];
    const uint8_t* base_r2 = (rank == 2) ? send_base : ring->recv_buf[slot][2];

    const uint4* res4 = reinterpret_cast<const uint4*>(residual_in);
    uint4* res_out4 = reinterpret_cast<uint4*>(residual_out);
    uint4* norm_out4 = reinterpret_cast<uint4*>(norm_out);
    const bool fp8_aligned16 = (norm_fp8_out != nullptr) && ((reinterpret_cast<uintptr_t>(norm_fp8_out) & 15u) == 0u);

    for (int row = wid; row < M; row += 16) {
        const int row_byte_off = row * TP3_INT8_ROW_BYTES;
        const uint8_t* r0_ptr = base_r0 + row_byte_off;
        const uint8_t* r1_ptr = base_r1 + row_byte_off;
        const uint8_t* r2_ptr = base_r2 + row_byte_off;

        const uint16_t* sc0_ptr = reinterpret_cast<const uint16_t*>(r0_ptr);
        const uint16_t* sc1_ptr = reinterpret_cast<const uint16_t*>(r1_ptr);
        const uint16_t* sc2_ptr = reinterpret_cast<const uint16_t*>(r2_ptr);
        const uint4* q0_ptr = reinterpret_cast<const uint4*>(r0_ptr + TP3_INT8_HDR_BYTES);
        const uint4* q1_ptr = reinterpret_cast<const uint4*>(r1_ptr + TP3_INT8_HDR_BYTES);
        const uint4* q2_ptr = reinterpret_cast<const uint4*>(r2_ptr + TP3_INT8_HDR_BYTES);
        const int row_bf_base = row * 256;

        float rf[64];
        float sum_sq = 0.0f;

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int grp16 = it * 32 + lane;

            uint16_t h0 = (rank == 0) ? sc0_ptr[grp16] : ld_cv_u16_tp3(sc0_ptr + grp16);
            uint16_t h1 = (rank == 1) ? sc1_ptr[grp16] : ld_cv_u16_tp3(sc1_ptr + grp16);
            float s0 = __half2float(__ushort_as_half(h0)) * (1.0f / 127.0f);
            float s1 = __half2float(__ushort_as_half(h1)) * (1.0f / 127.0f);
            float s2 = 0.0f;

            uint4 q0 = (rank == 0) ? q0_ptr[grp16] : ld_cv_u4_tp3(q0_ptr + grp16);
            uint4 q1 = (rank == 1) ? q1_ptr[grp16] : ld_cv_u4_tp3(q1_ptr + grp16);
            uint4 q2 = make_uint4(0u, 0u, 0u, 0u);
            if (ws == 3) {
                uint16_t h2 = (rank == 2) ? sc2_ptr[grp16] : ld_cv_u16_tp3(sc2_ptr + grp16);
                s2 = __half2float(__ushort_as_half(h2)) * (1.0f / 127.0f);
                q2 = (rank == 2) ? q2_ptr[grp16] : ld_cv_u4_tp3(q2_ptr + grp16);
            }

            uint4 rv0 = res4[row_bf_base + grp16 * 2 + 0];
            uint4 rv1 = res4[row_bf_base + grp16 * 2 + 1];
            const __nv_bfloat162* rb0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
            const __nv_bfloat162* rb1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);

            const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
            const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
            const uint32_t w2[4] = {q2.x, q2.y, q2.z, q2.w};

            uint4 r_pack0, r_pack1;
            __nv_bfloat162* ro0 = reinterpret_cast<__nv_bfloat162*>(&r_pack0);
            __nv_bfloat162* ro1 = reinterpret_cast<__nv_bfloat162*>(&r_pack1);

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 f0 = unpack_i8x4_scale_tp3(w0[c], s0);
                float4 f1 = unpack_i8x4_scale_tp3(w1[c], s1);

                // Canonical rank order: (r0 + r1) for ws==2, ((r0 + r1) + r2) for ws==3
                float sum0 = f0.x + f1.x;
                float sum1 = f0.y + f1.y;
                float sum2 = f0.z + f1.z;
                float sum3 = f0.w + f1.w;
                if (ws == 3) {
                    float4 f2 = unpack_i8x4_scale_tp3(w2[c], s2);
                    sum0 += f2.x;
                    sum1 += f2.y;
                    sum2 += f2.z;
                    sum3 += f2.w;
                }

                const __nv_bfloat162* rsrc = (c < 2) ? &rb0[c * 2] : &rb1[(c - 2) * 2];
                float2 ra = __bfloat1622float2(rsrc[0]);
                float2 rb = __bfloat1622float2(rsrc[1]);

                float a0 = sum0 + ra.x;
                float a1 = sum1 + ra.y;
                float a2 = sum2 + rb.x;
                float a3 = sum3 + rb.y;

                rf[it * 16 + c * 4 + 0] = a0;
                rf[it * 16 + c * 4 + 1] = a1;
                rf[it * 16 + c * 4 + 2] = a2;
                rf[it * 16 + c * 4 + 3] = a3;

                sum_sq = fmaf(a0, a0, sum_sq);
                sum_sq = fmaf(a1, a1, sum_sq);
                sum_sq = fmaf(a2, a2, sum_sq);
                sum_sq = fmaf(a3, a3, sum_sq);

                __nv_bfloat162 p_lo = __floats2bfloat162_rn(a0, a1);
                __nv_bfloat162 p_hi = __floats2bfloat162_rn(a2, a3);
                if (c < 2) {
                    ro0[c * 2 + 0] = p_lo;
                    ro0[c * 2 + 1] = p_hi;
                } else {
                    ro1[(c - 2) * 2 + 0] = p_lo;
                    ro1[(c - 2) * 2 + 1] = p_hi;
                }
            }
            res_out4[row_bf_base + grp16 * 2 + 0] = r_pack0;
            res_out4[row_bf_base + grp16 * 2 + 1] = r_pack1;
        }

        sum_sq = warp_reduce_sum_tp3(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / 2048.0f) + eps);

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int grp16 = it * 32 + lane;
            const int base_h = grp16 * 16;
            uint4 y_pack0, y_pack1;
            __nv_bfloat162* yo0 = reinterpret_cast<__nv_bfloat162*>(&y_pack0);
            __nv_bfloat162* yo1 = reinterpret_cast<__nv_bfloat162*>(&y_pack1);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float y0 = rf[it * 16 + 2 * k + 0] * inv_rms * s_w[base_h + 2 * k + 0];
                float y1 = rf[it * 16 + 2 * k + 1] * inv_rms * s_w[base_h + 2 * k + 1];
                yo0[k] = __floats2bfloat162_rn(y0, y1);
                float y2 = rf[it * 16 + 8 + 2 * k + 0] * inv_rms * s_w[base_h + 8 + 2 * k + 0];
                float y3 = rf[it * 16 + 8 + 2 * k + 1] * inv_rms * s_w[base_h + 8 + 2 * k + 1];
                yo1[k] = __floats2bfloat162_rn(y2, y3);
            }
            norm_out4[row_bf_base + grp16 * 2 + 0] = y_pack0;
            norm_out4[row_bf_base + grp16 * 2 + 1] = y_pack1;

            if (norm_fp8_out) {
                uint4 fp8_pack;
                __nv_fp8_e4m3* f8 = reinterpret_cast<__nv_fp8_e4m3*>(&fp8_pack);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f_lo = __bfloat1622float2(yo0[k]);
                    float2 f_hi = __bfloat1622float2(yo1[k]);
                    f8[2 * k + 0]     = __nv_fp8_e4m3(fminf(fmaxf(f_lo.x * fp8_inv_scale, -448.0f), 448.0f));
                    f8[2 * k + 1]     = __nv_fp8_e4m3(fminf(fmaxf(f_lo.y * fp8_inv_scale, -448.0f), 448.0f));
                    f8[8 + 2 * k + 0] = __nv_fp8_e4m3(fminf(fmaxf(f_hi.x * fp8_inv_scale, -448.0f), 448.0f));
                    f8[8 + 2 * k + 1] = __nv_fp8_e4m3(fminf(fmaxf(f_hi.y * fp8_inv_scale, -448.0f), 448.0f));
                }
                if (fp8_aligned16) {
                    reinterpret_cast<uint4*>(norm_fp8_out)[row * 128 + grp16] = fp8_pack;
                } else {
                    __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(norm_fp8_out) + (static_cast<int64_t>(row) * 2048 + base_h);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) dst8[k] = f8[k];
                }
            }
        }
    }
}

// 2a. FUSED 1-CTA 3-Way AllReduce + Residual Add + Exact-FP32 RMSNorm (w_offset=1.0 Gemma, 0.0 Qwen3) for H == 2048!
//     Multi-warp parallel-row path for M >= 2: 1 warp per row (up to 16 rows in parallel, ZERO post-RDMA __syncthreads()!)
//     Optional fused FP8 output (norm_fp8_out != nullptr) eliminates 40+ standalone bf16_to_fp8 launches!
__global__ void spark_rdma_tp3_allreduce_res_rmsnorm_h2048_multiwarp_kernel(
    const __nv_bfloat16* __restrict__ partial_in,   // [M, 2048]
    const __nv_bfloat16* __restrict__ residual_in,  // [M, 2048]
    const __nv_bfloat16* __restrict__ norm_weight,  // [2048]
    __nv_bfloat16* __restrict__ norm_out,           // [M, 2048]
    __nv_bfloat16* __restrict__ residual_out,       // [M, 2048] (may alias residual_in)
    uint8_t* __restrict__ norm_fp8_out,             // [M, 2048] FP8 E4M3 (optional, nullptr to skip!)
    SharedRingTP3* __restrict__ ring,
    int M,
    float eps,
    float w_offset,
    float fp8_inv_scale,
    int trigger_pdl
) {
    if (M <= 0) return;
    const int tid = threadIdx.x;  // 0..511 (16 warps!)
    const int wid = tid >> 5;     // 0..15
    const int lane = tid & 31;    // 0..31
    const int rank = static_cast<int>(ring->rank_id);
    const int ws = static_cast<int>(ring->world_size);
    const int nbytes = M * 2048 * static_cast<int>(sizeof(__nv_bfloat16));

    __shared__ uint64_t s_seq;
    __shared__ float s_w[2048];
    if (tid == 0) {
        uint64_t seq = ring->gpu_seq + 1;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & (TP3_NUM_SLOTS - 1));

    // Stage all M rows into send_buf[slot] across all 512 threads (coalesced uint4!)
    const uint4* in4 = reinterpret_cast<const uint4*>(partial_in);
    uint4* send4 = reinterpret_cast<uint4*>(ring->send_buf[slot]);
    const int total_u4 = M * 256;
    for (int i = tid; i < total_u4; i += blockDim.x) {
        send4[i] = in4[i];
    }

    // Preload norm_weight into shared memory while RDMA is about to fire (overlaps with doorbell!)
    for (int i = tid; i < 2048; i += blockDim.x) {
        s_w[i] = w_offset + __bfloat162float(norm_weight[i]);
    }

    tp3_ring_doorbell_and_wait(ring, slot, seq, static_cast<uint32_t>(nbytes), trigger_pdl != 0);

    const int p0 = (rank == 0) ? 1 : 0;
    const int p1 = (rank == 2) ? 1 : 2;
    const uint4* pa4 = reinterpret_cast<const uint4*>(ring->recv_buf[slot][p0]);
    const uint4* pb4 = reinterpret_cast<const uint4*>(ring->recv_buf[slot][p1]);
    const uint4* res4 = reinterpret_cast<const uint4*>(residual_in);
    uint4* res_out4 = reinterpret_cast<uint4*>(residual_out);
    uint4* norm_out4 = reinterpret_cast<uint4*>(norm_out);

    // Each warp owns 1 complete row (16 rows simultaneously in parallel, ZERO __syncthreads()!)
    for (int row = wid; row < M; row += 16) {
        const int row_base = row * 256;
        float rf[64];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int col4 = it * 32 + lane;
            const int off4 = row_base + col4;
            uint4 lv = in4[off4];
            uint4 av = ld_cv_u4_tp3(pa4 + off4);
            uint4 bv = (ws == 3) ? ld_cv_u4_tp3(pb4 + off4) : make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = res4[off4];

            uint4 v0 = (rank == 0) ? lv : av;
            uint4 v1 = (rank == 1) ? lv : ((rank == 0) ? av : bv);
            uint4 v2 = (rank == 2) ? lv : bv;

            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);

            uint4 r_pack;
            __nv_bfloat162* r_out_b = reinterpret_cast<__nv_bfloat162*>(&r_pack);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f0 = __bfloat1622float2(b0[k]);
                float2 f1 = __bfloat1622float2(b1[k]);
                float2 r2 = __bfloat1622float2(rb[k]);
                float sx = f0.x + f1.x;
                float sy = f0.y + f1.y;
                if (ws == 3) {
                    float2 f2 = __bfloat1622float2(b2[k]);
                    sx += f2.x;
                    sy += f2.y;
                }
                __nv_bfloat162 s_bf = __floats2bfloat162_rn(sx, sy);
                float2 sf = __bfloat1622float2(s_bf);
                float a = sf.x + r2.x;
                float b = sf.y + r2.y;
                rf[it * 8 + 2 * k + 0] = a;
                rf[it * 8 + 2 * k + 1] = b;
                r_out_b[k] = __floats2bfloat162_rn(a, b);
                sum_sq = fmaf(a, a, sum_sq);
                sum_sq = fmaf(b, b, sum_sq);
            }
            res_out4[off4] = r_pack;
        }
        sum_sq = warp_reduce_sum_tp3(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / 2048.0f) + eps);

        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int col4 = it * 32 + lane;
            const int off4 = row_base + col4;
            const int base_h = col4 * 8;
            uint4 y_pack;
            __nv_bfloat162* y_out_b = reinterpret_cast<__nv_bfloat162*>(&y_pack);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float y0 = rf[it * 8 + 2 * k + 0] * inv_rms * s_w[base_h + 2 * k + 0];
                float y1 = rf[it * 8 + 2 * k + 1] * inv_rms * s_w[base_h + 2 * k + 1];
                y_out_b[k] = __floats2bfloat162_rn(y0, y1);
            }
            norm_out4[off4] = y_pack;
            if (norm_fp8_out) {
                __nv_fp8_e4m3* dst8 = reinterpret_cast<__nv_fp8_e4m3*>(norm_fp8_out) + (static_cast<int64_t>(row) * 2048 + base_h);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(y_out_b[k]);
                    dst8[2 * k + 0] = __nv_fp8_e4m3(fminf(fmaxf(f.x * fp8_inv_scale, -448.0f), 448.0f));
                    dst8[2 * k + 1] = __nv_fp8_e4m3(fminf(fmaxf(f.y * fp8_inv_scale, -448.0f), 448.0f));
                }
            }
        }
    }
}

// 2b. Single-row fast path (M == 1): 8 warps cooperate on the 1 row for lowest possible M=1 latency!
__global__ void spark_rdma_tp3_allreduce_res_gemma_rmsnorm_h2048_kernel(
    const __nv_bfloat16* __restrict__ partial_in,   // [M, 2048]
    const __nv_bfloat16* __restrict__ residual_in,  // [M, 2048]
    const __nv_bfloat16* __restrict__ norm_weight,  // [2048]
    __nv_bfloat16* __restrict__ norm_out,           // [M, 2048]
    __nv_bfloat16* __restrict__ residual_out,       // [M, 2048] (may alias residual_in)
    SharedRingTP3* __restrict__ ring,
    int M,
    float eps,
    float w_offset,
    int trigger_pdl
) {
    if (M <= 0) return;
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;    // 0..31
    const int rank = static_cast<int>(ring->rank_id);
    const int ws = static_cast<int>(ring->world_size);
    const int nbytes = M * 2048 * static_cast<int>(sizeof(__nv_bfloat16));

    __shared__ uint64_t s_seq;
    if (tid == 0) {
        uint64_t seq = ring->gpu_seq + 1;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & (TP3_NUM_SLOTS - 1));

    const uint4* in4 = reinterpret_cast<const uint4*>(partial_in);
    uint4* send4 = reinterpret_cast<uint4*>(ring->send_buf[slot]);
    for (int row = 0; row < M; ++row) {
        send4[row * 256 + tid] = in4[row * 256 + tid];
    }

    const uint4 wv = reinterpret_cast<const uint4*>(norm_weight)[tid];
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float wf[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 w2 = __bfloat1622float2(wb[k]);
        wf[2 * k + 0] = w_offset + w2.x;
        wf[2 * k + 1] = w_offset + w2.y;
    }

    tp3_ring_doorbell_and_wait(ring, slot, seq, static_cast<uint32_t>(nbytes), trigger_pdl != 0);

    const int p0 = (rank == 0) ? 1 : 0;
    const int p1 = (rank == 2) ? 1 : 2;
    const uint4* pa4 = reinterpret_cast<const uint4*>(ring->recv_buf[slot][p0]);
    const uint4* pb4 = reinterpret_cast<const uint4*>(ring->recv_buf[slot][p1]);
    const uint4* res4 = reinterpret_cast<const uint4*>(residual_in);
    uint4* res_out4 = reinterpret_cast<uint4*>(residual_out);
    uint4* norm_out4 = reinterpret_cast<uint4*>(norm_out);

    __shared__ float s_warp[8];

    for (int row = 0; row < M; ++row) {
        const int off4 = row * 256 + tid;
        uint4 lv = in4[off4];
        uint4 av = ld_cv_u4_tp3(pa4 + off4);
        uint4 bv = (ws == 3) ? ld_cv_u4_tp3(pb4 + off4) : make_uint4(0u, 0u, 0u, 0u);
        uint4 rv = res4[off4];

        uint4 v0 = (rank == 0) ? lv : av;
        uint4 v1 = (rank == 1) ? lv : ((rank == 0) ? av : bv);
        uint4 v2 = (rank == 2) ? lv : bv;

        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);

        float rf[8];
        uint4 r_pack;
        __nv_bfloat162* r_out_b = reinterpret_cast<__nv_bfloat162*>(&r_pack);
        float sum_sq = 0.0f;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(b0[k]);
            float2 f1 = __bfloat1622float2(b1[k]);
            float2 r2 = __bfloat1622float2(rb[k]);
            float sx = f0.x + f1.x;
            float sy = f0.y + f1.y;
            if (ws == 3) {
                float2 f2 = __bfloat1622float2(b2[k]);
                sx += f2.x;
                sy += f2.y;
            }
            __nv_bfloat162 s_bf = __floats2bfloat162_rn(sx, sy);
            float2 sf = __bfloat1622float2(s_bf);
            float a = sf.x + r2.x;
            float b = sf.y + r2.y;
            rf[2 * k + 0] = a;
            rf[2 * k + 1] = b;
            r_out_b[k] = __floats2bfloat162_rn(a, b);
            sum_sq = fmaf(a, a, sum_sq);
            sum_sq = fmaf(b, b, sum_sq);
        }
        res_out4[off4] = r_pack;

        sum_sq = warp_reduce_sum_tp3(sum_sq);
        if (lane == 0) s_warp[wid] = sum_sq;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_warp[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) s_warp[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv_rms = s_warp[0];

        uint4 y_pack;
        __nv_bfloat162* y_out_b = reinterpret_cast<__nv_bfloat162*>(&y_pack);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float y0 = rf[2 * k + 0] * inv_rms * wf[2 * k + 0];
            float y1 = rf[2 * k + 1] * inv_rms * wf[2 * k + 1];
            y_out_b[k] = __floats2bfloat162_rn(y0, y1);
        }
        norm_out4[off4] = y_pack;
        __syncthreads();
    }
}

// 3. 2-way or 3-way FP32 AllMax (e.g. distributed lm_head global top-1 / online softmax max)
__global__ void spark_rdma_tp3_allmax_f32_kernel(
    float* data,
    SharedRingTP3* __restrict__ ring,
    int num_elems
) {
    const int tid = threadIdx.x;
    const int nbytes = num_elems * static_cast<int>(sizeof(float));
    const int rank = static_cast<int>(ring->rank_id);
    const int ws = static_cast<int>(ring->world_size);

    __shared__ uint64_t s_seq;
    if (tid == 0) {
        uint64_t seq = ring->gpu_seq + 1;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & (TP3_NUM_SLOTS - 1));
    float* send_dst = reinterpret_cast<float*>(ring->send_buf[slot]);
    for (int i = tid; i < num_elems; i += blockDim.x) send_dst[i] = data[i];

    tp3_ring_doorbell_and_wait(ring, slot, seq, static_cast<uint32_t>(nbytes));

    const int p0 = (rank == 0) ? 1 : 0;
    const int p1 = (rank == 2) ? 1 : 2;
    const float* pa = reinterpret_cast<const float*>(ring->recv_buf[slot][p0]);
    const float* pb = reinterpret_cast<const float*>(ring->recv_buf[slot][p1]);
    if (ws == 2) {
        for (int i = tid; i < num_elems; i += blockDim.x) {
            float fl = data[i];
            float fa = ld_cv_f32_tp3(pa + i);
            data[i] = fmaxf(fl, fa);
        }
    } else {
        for (int i = tid; i < num_elems; i += blockDim.x) {
            float fl = data[i];
            float fa = ld_cv_f32_tp3(pa + i);
            float fb = ld_cv_f32_tp3(pb + i);
            data[i] = fmaxf(fl, fmaxf(fa, fb));
        }
    }
}

// 4. 2-way or 3-way FP64 AllSum (canonical rank order for bit-exact partition sums)
__global__ void spark_rdma_tp3_allsum_f64_kernel(
    double* data,
    SharedRingTP3* __restrict__ ring,
    int num_elems
) {
    const int tid = threadIdx.x;
    const int nbytes = num_elems * static_cast<int>(sizeof(double));
    const int rank = static_cast<int>(ring->rank_id);
    const int ws = static_cast<int>(ring->world_size);

    __shared__ uint64_t s_seq;
    if (tid == 0) {
        uint64_t seq = ring->gpu_seq + 1;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & (TP3_NUM_SLOTS - 1));
    double* send_dst = reinterpret_cast<double*>(ring->send_buf[slot]);
    for (int i = tid; i < num_elems; i += blockDim.x) send_dst[i] = data[i];

    tp3_ring_doorbell_and_wait(ring, slot, seq, static_cast<uint32_t>(nbytes));

    const int p0 = (rank == 0) ? 1 : 0;
    const int p1 = (rank == 2) ? 1 : 2;
    const double* pa = reinterpret_cast<const double*>(ring->recv_buf[slot][p0]);
    const double* pb = reinterpret_cast<const double*>(ring->recv_buf[slot][p1]);
    if (ws == 2) {
        for (int i = tid; i < num_elems; i += blockDim.x) {
            double fl = data[i];
            double fa = ld_cv_f64_tp3(pa + i);
            double d0 = (rank == 0) ? fl : fa;
            double d1 = (rank == 1) ? fl : fa;
            data[i] = d0 + d1;
        }
    } else {
        for (int i = tid; i < num_elems; i += blockDim.x) {
            double fl = data[i];
            double fa = ld_cv_f64_tp3(pa + i);
            double fb = ld_cv_f64_tp3(pb + i);
            double d0 = (rank == 0) ? fl : fa;
            double d1 = (rank == 1) ? fl : ((rank == 0) ? fa : fb);
            double d2 = (rank == 2) ? fl : fb;
            data[i] = (d0 + d1) + d2;
        }
    }
}

// 5. 2/3/4-way Raw Bytes AllGather (writes [ws, n_u64] to GPU out in canonical rank order!)
//    Powers on-GPU distributed Top-32 candidate gather + 1-CTA verification with ZERO host sync!
__global__ void spark_rdma_tp3_allgather_u64_kernel(
    const uint64_t* __restrict__ local_in, // [n_u64]
    uint64_t* __restrict__ gathered_out,   // [ws, n_u64] (canonical rank order 0..ws-1!)
    SharedRingTP3* __restrict__ ring,
    int n_u64
) {
    const int tid = threadIdx.x;
    const int nbytes = n_u64 * static_cast<int>(sizeof(uint64_t));
    const int rank = static_cast<int>(ring->rank_id);
    const int ws = static_cast<int>(ring->world_size);

    __shared__ uint64_t s_seq;
    if (tid == 0) {
        uint64_t seq = ring->gpu_seq + 1;
        ring->gpu_seq = seq;
        s_seq = seq;
    }
    __syncthreads();

    const uint64_t seq = s_seq;
    const int slot = static_cast<int>(seq & (TP3_NUM_SLOTS - 1));
    uint64_t* send_dst = reinterpret_cast<uint64_t*>(ring->send_buf[slot]);
    for (int i = tid; i < n_u64; i += blockDim.x) send_dst[i] = local_in[i];

    tp3_ring_doorbell_and_wait(ring, slot, seq, static_cast<uint32_t>(nbytes));

    for (int i = tid; i < n_u64; i += blockDim.x) {
        const uint64_t vl = local_in[i];
        for (int r = 0; r < ws; ++r) {
            uint64_t v;
            if (r == rank) {
                v = vl;
            } else {
                const uint64_t* peer = reinterpret_cast<const uint64_t*>(ring->recv_buf[slot][r]);
                asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(peer + i));
            }
            gathered_out[r * n_u64 + i] = v;
        }
    }
}

// ============================================================================
// Memory allocation & IB Verbs Setup Helpers
// ============================================================================

static int alloc_ring_tp3(SparkRdmaTP3Ctx* c) {
    const char* use_ats = getenv("AGY_RDMA_ATS");
    if (!use_ats || strcmp(use_ats, "0") != 0) {
        void* p = nullptr;
        if (posix_memalign(&p, 65536, sizeof(SharedRingTP3)) != 0 || !p) {
            perror("posix_memalign");
            return -4;
        }
        madvise(p, sizeof(SharedRingTP3), MADV_DONTFORK);
        memset(p, 0, sizeof(SharedRingTP3));
        mlock(p, sizeof(SharedRingTP3));
        c->ring_host = reinterpret_cast<SharedRingTP3*>(p);
        // Register mapped so GPU coherent path works on both ATS and non-ATS systems
        cudaError_t ce = cudaHostRegister(p, sizeof(SharedRingTP3), cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (ce == cudaSuccess) {
            c->used_host_register = true;
            cudaHostGetDevicePointer(&c->ring_dev, c->ring_host, 0);
        } else {
            // Fall back to unified ATS address directly on GB10
            cudaGetLastError();
            c->used_host_register = false;
            c->ring_dev = c->ring_host;
        }
        c->used_cuda_host_alloc = false;
    } else {
        cudaError_t ce = cudaHostAlloc(&c->ring_host, sizeof(SharedRingTP3), cudaHostAllocMapped);
        if (ce != cudaSuccess) {
            fprintf(stderr, "[SPARK_RDMA_TP3] cudaHostAlloc failed: %s\n", cudaGetErrorString(ce));
            return -4;
        }
        memset(c->ring_host, 0, sizeof(SharedRingTP3));
        cudaHostGetDevicePointer(&c->ring_dev, c->ring_host, 0);
        c->used_cuda_host_alloc = true;
        c->used_host_register = false;
    }
    return 0;
}

static void free_ring_tp3(SparkRdmaTP3Ctx* c) {
    if (!c->ring_host) return;
    if (c->used_cuda_host_alloc) {
        cudaFreeHost(c->ring_host);
    } else {
        if (c->used_host_register) cudaHostUnregister(c->ring_host);
        free(c->ring_host);
    }
    c->ring_host = nullptr;
    c->ring_dev = nullptr;
}

static int open_nic_tp3(
    NicStateTP3* nic,
    struct ibv_device** dev_list,
    int num_devs,
    const char* dev_name,
    int gid_index,
    SharedRingTP3* ring_host
) {
    struct ibv_device* dev = nullptr;
    for (int i = 0; i < num_devs; ++i) {
        if (strcmp(ibv_get_device_name(dev_list[i]), dev_name) == 0) {
            dev = dev_list[i];
            break;
        }
    }
    if (!dev) {
        fprintf(stderr, "[SPARK_RDMA_TP3] IB device %s not found\n", dev_name);
        return -2;
    }
    snprintf(nic->dev_name, sizeof(nic->dev_name), "%s", dev_name);
    nic->ib_ctx = ibv_open_device(dev);
    if (!nic->ib_ctx) { perror("ibv_open_device"); return -3; }

    struct ibv_port_attr pattr{};
    if (ibv_query_port(nic->ib_ctx, 1, &pattr) != 0) { perror("ibv_query_port"); return -3; }
    nic->active_mtu = static_cast<int32_t>(pattr.active_mtu);
    if (nic->active_mtu < IBV_MTU_256 || nic->active_mtu > IBV_MTU_4096) nic->active_mtu = IBV_MTU_4096;

    nic->pd = ibv_alloc_pd(nic->ib_ctx);
    if (!nic->pd) { perror("ibv_alloc_pd"); return -4; }

    nic->mr = ibv_reg_mr(nic->pd, ring_host, sizeof(SharedRingTP3),
                         IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!nic->mr) { perror("ibv_reg_mr"); return -5; }

    if (ibv_query_gid(nic->ib_ctx, 1, gid_index, &nic->gid) != 0) {
        perror("ibv_query_gid");
        return -8;
    }
    nic->gid_index = gid_index;
    nic->ipv4 = 0;
    nic->netmask = 0;
    return 0;
}

static int create_rail_qp_tp3(
    SparkRdmaTP3Ctx* c,
    PeerRailStateTP3* rail,
    int nic_idx,
    uint32_t psn_seed
) {
    NicStateTP3* nic = &c->nics[nic_idx];
    rail->nic_idx = nic_idx;
    rail->local_gid_index = nic->gid_index;
    rail->send_cq = ibv_create_cq(nic->ib_ctx, 256, nullptr, nullptr, 0);
    rail->recv_cq = ibv_create_cq(nic->ib_ctx, 256, nullptr, nullptr, 0);
    if (!rail->send_cq || !rail->recv_cq) { perror("ibv_create_cq"); return -6; }

    struct ibv_qp_init_attr qia{};
    qia.send_cq = rail->send_cq;
    qia.recv_cq = rail->recv_cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 128;
    qia.cap.max_recv_wr = 128;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 256;
    rail->qp = ibv_create_qp(nic->pd, &qia);
    if (!rail->qp) { perror("ibv_create_qp"); return -6; }

    struct ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(rail->qp, &attr,
                      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        perror("ibv_modify_qp INIT");
        return -7;
    }

    rail->local.qpn = rail->qp->qp_num;
    rail->local.psn = (psn_seed ^ (rail->qp->qp_num * 2654435761u)) & 0xFFFFFFu;
    rail->local.rkey = nic->mr->rkey;
    rail->local.active_mtu = nic->active_mtu;
    rail->local.recv_base_addr = reinterpret_cast<uint64_t>(c->ring_host->recv_buf);
    rail->local.gid = nic->gid;
    rail->outstanding_sends = 0;
    return 0;
}

static int connect_rail_qp_tp3(PeerRailStateTP3* rail, int gid_index, const RailConnInfoTP3* remote) {
    rail->remote = *remote;
    if (rail->local_gid_index >= 0) gid_index = rail->local_gid_index;
    int32_t mtu = (rail->local.active_mtu < remote->active_mtu) ? rail->local.active_mtu : remote->active_mtu;

    struct ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = static_cast<enum ibv_mtu>(mtu);
    attr.dest_qp_num = remote->qpn;
    attr.rq_psn = remote->psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.dgid = remote->gid;
    attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index);
    attr.ah_attr.grh.hop_limit = 64;
    if (ibv_modify_qp(rail->qp, &attr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                      IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
        perror("ibv_modify_qp RTR");
        return -10;
    }
    for (int i = 0; i < 64; ++i) post_one_recv_tp3(rail, static_cast<uint64_t>(i));

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = rail->local.psn;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(rail->qp, &attr,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                      IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
        perror("ibv_modify_qp RTS");
        return -11;
    }
    return 0;
}

static void destroy_ib_resources_tp3(SparkRdmaTP3Ctx* c) {
    for (int pi = 0; pi < TP3_WORLD; ++pi) {
        for (int w = 0; w < c->peers[pi].num_rails; ++w) {
            PeerRailStateTP3* r = &c->peers[pi].rails[w];
            if (r->qp) { ibv_destroy_qp(r->qp); r->qp = nullptr; }
            if (r->send_cq) { ibv_destroy_cq(r->send_cq); r->send_cq = nullptr; }
            if (r->recv_cq) { ibv_destroy_cq(r->recv_cq); r->recv_cq = nullptr; }
        }
        c->peers[pi].num_rails = 0;
    }
    for (int d = 0; d < c->num_devs; ++d) {
        NicStateTP3* n = &c->nics[d];
        if (n->mr) { ibv_dereg_mr(n->mr); n->mr = nullptr; }
        if (n->pd) { ibv_dealloc_pd(n->pd); n->pd = nullptr; }
        if (n->ib_ctx) { ibv_close_device(n->ib_ctx); n->ib_ctx = nullptr; }
    }
    c->num_devs = 0;
}

// ============================================================================
// Public C API
// ============================================================================

extern "C" {

// General 2-node or 3-node full-mesh dual-rail RoCE v2 initialization.
// dev_names_csv: e.g. TP3: "rocep1s0f1,roceP2p1s0f1,rocep1s0f0,roceP2p1s0f0"
//                     TP2 (node2+node3): rank 0 "rocep1s0f0,roceP2p1s0f0" (masks 0,3,0), rank 1 "rocep1s0f1,roceP2p1s0f1" (masks 3,0,0)
int spark_rdma_tp_init(
    int world_size,
    int rank,
    const char* dev_names_csv,
    uint32_t peer_mask_0,
    uint32_t peer_mask_1,
    uint32_t peer_mask_2,
    int gid_index,
    const char* master_ip,
    int port,
    int dual_min_bytes
) {
    if (g_tp3.initialized) return 0;
    if (world_size < 2 || world_size > TP3_WORLD || rank < 0 || rank >= world_size || !master_ip) return -1;

    memset(&g_tp3, 0, sizeof(g_tp3));
    g_tp3.world_size = world_size;
    g_tp3.rank = rank;
    g_tp3.gid_index = gid_index;
    g_tp3.peer_masks[0] = peer_mask_0;
    g_tp3.peer_masks[1] = peer_mask_1;
    g_tp3.peer_masks[2] = peer_mask_2;
    g_tp3.topo_mode = (world_size == 2) ? TOPO_MESH_2_TP3
                    : ((world_size == 3) ? TOPO_MESH_3_TP3 : TOPO_MESH_4_TP3);
    g_tp3.hub_rank = -1;
    uint32_t dmin = (dual_min_bytes > 0) ? static_cast<uint32_t>(dual_min_bytes) : 8192u;
    const char* dmin_env = getenv("AGY_RDMA_DUAL_MIN");
    if (dmin_env && dmin_env[0]) {
        unsigned long v = strtoul(dmin_env, nullptr, 10);
        if (v > 0) dmin = static_cast<uint32_t>(v);
    }
    g_tp3.dual_min_bytes = dmin;
    g_tp3.int8_enabled = parse_int8_env_tp3();
    g_tp3.proxy_cpu = parse_proxy_cpu_env_tp3();
    g_tp3.reduce_threads = parse_env_int_tp3("AGY_RDMA_REDUCE_THREADS", 2);

    const char* tmo_env = getenv("AGY_RDMA_TIMEOUT_MS");
    uint64_t tmo_ms = (tmo_env && tmo_env[0]) ? static_cast<uint64_t>(strtoull(tmo_env, nullptr, 10)) : 5000ull;
    g_tp3.timeout_ns = tmo_ms * 1000000ull;
    const char* no_exit = getenv("AGY_RDMA_TEST_NO_EXIT");
    g_tp3.exit_on_fatal = !(no_exit && strcmp(no_exit, "1") == 0);

    const bool auto_mode = needs_auto_discovery_tp3(dev_names_csv, gid_index);
    g_tp3.auto_mode = auto_mode ? 1 : 0;

    NodeHandshakeTP3 local_hs{};
    local_hs.rank = static_cast<uint32_t>(rank);
    NodeHandshakeTP3 all_hs[TP3_WORLD]{};
    int listen_fd = -1, peer_fds[TP3_WORLD] = {-1, -1, -1, -1};
    int rc = 0;

    if (auto_mode) {
        std::vector<DiscoveredNicTP3> local_nics;
        if (!probe_local_roce_nics_tp3(local_nics)) {
            fprintf(stderr, "[SPARK_RDMA_TP%d] rank=%d found no active RoCE v2 IPv4 NICs\n", world_size, rank);
            return -1;
        }
        NodeNicCatalogTP3 local_cat{};
        local_cat.rank = static_cast<uint32_t>(rank);
        local_cat.world_size = static_cast<uint32_t>(world_size);
        local_cat.num_nics = static_cast<uint32_t>(std::min<size_t>(local_nics.size(), TP3_MAX_NICS));
        for (uint32_t i = 0; i < local_cat.num_nics; ++i) local_cat.nics[i] = local_nics[i];
        NodeNicCatalogTP3 all_cats[TP3_WORLD]{};
        if (tcp_catalog_exchange_open_tp3(world_size, rank, master_ip, port, &local_cat,
                                          all_cats, &listen_fd, peer_fds) != 0) {
            fprintf(stderr, "[SPARK_RDMA_TP%d] rank=%d catalog exchange failed\n", world_size, rank);
            tcp_close_fds_tp3(listen_fd, peer_fds);
            return -9;
        }
        SolvedPairLinkTP3 pair_links[TP3_WORLD][TP3_WORLD]{};
        if (!solve_cluster_topology_tp3(&g_tp3, all_cats, pair_links)) {
            tcp_close_fds_tp3(listen_fd, peer_fds);
            return -9;
        }
        int cat_to_local[TP3_MAX_NICS];
        for (int i = 0; i < TP3_MAX_NICS; ++i) cat_to_local[i] = -1;
        int lid = 0;
        int pi = 0;
        for (int pr = 0; pr < world_size; ++pr) {
            if (pr == rank) continue;
            const SolvedPairLinkTP3& sl = pair_links[rank][pr];
            if (sl.num_rails <= 0) continue;
            PeerLinkTP3* pl = &g_tp3.peers[pi++];
            pl->peer_rank = pr;
            pl->num_rails = sl.num_rails;
            for (int w = 0; w < sl.num_rails; ++w) {
                const int cat_idx = sl.nic_a[w];
                if (cat_idx < 0 || cat_idx >= static_cast<int>(all_cats[rank].num_nics)) {
                    tcp_close_fds_tp3(listen_fd, peer_fds);
                    return -9;
                }
                if (cat_to_local[cat_idx] < 0) {
                    if (lid >= TP3_MAX_DEVS) { tcp_close_fds_tp3(listen_fd, peer_fds); return -9; }
                    cat_to_local[cat_idx] = lid;
                    const DiscoveredNicTP3& dn = all_cats[rank].nics[cat_idx];
                    NicStateTP3& ns = g_tp3.nics[lid];
                    snprintf(ns.dev_name, sizeof(ns.dev_name), "%s", dn.dev_name);
                    ns.gid = dn.gid;
                    ns.gid_index = dn.gid_index;
                    ns.active_mtu = dn.active_mtu;
                    ns.ipv4 = dn.ipv4;
                    ns.netmask = dn.netmask;
                    lid++;
                }
                pl->rails[w].nic_idx = cat_to_local[cat_idx];
                pl->rails[w].local_gid_index = g_tp3.nics[cat_to_local[cat_idx]].gid_index;
            }
        }
        g_tp3.num_devs = lid;
        g_tp3.num_peers = pi;
        if (g_tp3.num_devs <= 0 || g_tp3.num_peers <= 0) {
            fprintf(stderr, "[SPARK_RDMA_TP%d] rank=%d topology solver selected no active links\n",
                    world_size, rank);
            tcp_close_fds_tp3(listen_fd, peer_fds);
            return -9;
        }
        rc = alloc_ring_tp3(&g_tp3);
        if (rc != 0) { tcp_close_fds_tp3(listen_fd, peer_fds); return rc; }
        g_tp3.ring_host->rank_id = static_cast<uint32_t>(rank);
        g_tp3.ring_host->world_size = static_cast<uint32_t>(world_size);

        int num_ib_devs = 0;
        struct ibv_device** dev_list = ibv_get_device_list(&num_ib_devs);
        if (!dev_list || num_ib_devs == 0) {
            tcp_close_fds_tp3(listen_fd, peer_fds);
            free_ring_tp3(&g_tp3);
            return -1;
        }
        for (int d = 0; d < lid; ++d) {
            char dname[64];
            snprintf(dname, sizeof(dname), "%s", g_tp3.nics[d].dev_name);
            int dgid = g_tp3.nics[d].gid_index;
            uint32_t dip = g_tp3.nics[d].ipv4, dnm = g_tp3.nics[d].netmask;
            rc = open_nic_tp3(&g_tp3.nics[d], dev_list, num_ib_devs, dname, dgid, g_tp3.ring_host);
            if (rc != 0) break;
            g_tp3.nics[d].gid_index = dgid;
            g_tp3.nics[d].ipv4 = dip;
            g_tp3.nics[d].netmask = dnm;
        }
        ibv_free_device_list(dev_list);
        if (rc != 0) {
            tcp_close_fds_tp3(listen_fd, peer_fds);
            destroy_ib_resources_tp3(&g_tp3);
            free_ring_tp3(&g_tp3);
            return rc;
        }
        for (int i = 0; i < g_tp3.num_peers; ++i) {
            PeerLinkTP3* pl = &g_tp3.peers[i];
            PeerConnBundleTP3* b = &local_hs.to_peer[pl->peer_rank];
            b->src_rank = static_cast<uint32_t>(rank);
            b->dst_rank = static_cast<uint32_t>(pl->peer_rank);
            for (int w = 0; w < pl->num_rails; ++w) {
                rc = create_rail_qp_tp3(&g_tp3, &pl->rails[w], pl->rails[w].nic_idx,
                                        0x100000u + static_cast<uint32_t>(rank * 17 + pl->peer_rank * 7 + w));
                if (rc != 0) break;
                b->rail[w] = pl->rails[w].local;
            }
            b->num_rails = static_cast<uint32_t>(pl->num_rails);
            if (rc != 0) break;
        }
        if (rc != 0) {
            tcp_close_fds_tp3(listen_fd, peer_fds);
            destroy_ib_resources_tp3(&g_tp3);
            free_ring_tp3(&g_tp3);
            return rc;
        }
        if (tcp_exchange_hs_existing_tp3(world_size, rank, &local_hs, all_hs, peer_fds) != 0) {
            tcp_close_fds_tp3(listen_fd, peer_fds);
            destroy_ib_resources_tp3(&g_tp3);
            free_ring_tp3(&g_tp3);
            return -9;
        }
    } else {
        // Legacy explicit HCA names + peer masks + gid_index path (100% backwards compatible).
        char dev_names[TP3_MAX_DEVS][64];
        int ndevs = parse_dev_names_csv_tp3(dev_names_csv, dev_names);
        if (ndevs == 0) return -1;
        g_tp3.num_devs = ndevs;

        const uint32_t valid_bits = (1u << std::min(ndevs, 31)) - 1u;
        for (int r = 0; r < world_size; ++r) {
            if (r == rank && g_tp3.peer_masks[r] != 0) return -1;
            if (r != rank && (g_tp3.peer_masks[r] & ~valid_bits) != 0) return -1;
            if (r != rank && __builtin_popcount(g_tp3.peer_masks[r]) > TP3_MAX_RAILS_PER_PEER) return -1;
        }
        bool any_mask = false;
        for (int r = 0; r < world_size; ++r) if (r != rank && g_tp3.peer_masks[r]) any_mask = true;
        if (!any_mask) return -1;

        rc = alloc_ring_tp3(&g_tp3);
        if (rc != 0) return rc;
        g_tp3.ring_host->rank_id = static_cast<uint32_t>(rank);
        g_tp3.ring_host->world_size = static_cast<uint32_t>(world_size);

        int num_ib_devs = 0;
        struct ibv_device** dev_list = ibv_get_device_list(&num_ib_devs);
        if (!dev_list || num_ib_devs == 0) {
            free_ring_tp3(&g_tp3);
            return -1;
        }
        for (int d = 0; d < ndevs; ++d) {
            rc = open_nic_tp3(&g_tp3.nics[d], dev_list, num_ib_devs, dev_names[d], gid_index, g_tp3.ring_host);
            if (rc != 0) {
                ibv_free_device_list(dev_list);
                destroy_ib_resources_tp3(&g_tp3);
                free_ring_tp3(&g_tp3);
                return rc;
            }
        }
        ibv_free_device_list(dev_list);

        int pi = 0;
        for (int pr = 0; pr < world_size; ++pr) {
            if (pr == rank) continue;
            uint32_t mask = g_tp3.peer_masks[pr];
            if (mask == 0) continue;
            PeerLinkTP3* pl = &g_tp3.peers[pi++];
            pl->peer_rank = pr;
            pl->num_rails = 0;
            PeerConnBundleTP3* b = &local_hs.to_peer[pr];
            b->src_rank = static_cast<uint32_t>(rank);
            b->dst_rank = static_cast<uint32_t>(pr);
            for (int d = 0; d < ndevs; ++d) {
                if (((mask >> d) & 1u) == 0) continue;
                int w = pl->num_rails++;
                rc = create_rail_qp_tp3(&g_tp3, &pl->rails[w], d,
                                        0x100000u + static_cast<uint32_t>(rank * 17 + pr * 7 + w));
                if (rc != 0) {
                    destroy_ib_resources_tp3(&g_tp3);
                    free_ring_tp3(&g_tp3);
                    return rc;
                }
                b->rail[w] = pl->rails[w].local;
            }
            b->num_rails = static_cast<uint32_t>(pl->num_rails);
        }
        g_tp3.num_peers = pi;
        if (g_tp3.num_peers <= 0) {
            destroy_ib_resources_tp3(&g_tp3);
            free_ring_tp3(&g_tp3);
            return -1;
        }

        if (tcp_exchange_3node_open(world_size, rank, master_ip, port, &local_hs, all_hs,
                                    &listen_fd, peer_fds) != 0) {
            tcp_barrier_3node_close(world_size, rank, listen_fd, peer_fds);
            destroy_ib_resources_tp3(&g_tp3);
            free_ring_tp3(&g_tp3);
            return -9;
        }

        // Detect topology from exchanged rail bundles (mesh vs arbitrary-hub 3-of-4 chain).
        if (world_size == 2) {
            bool e01 = (all_hs[0].to_peer[1].num_rails > 0) && (all_hs[1].to_peer[0].num_rails > 0);
            if (!e01) {
                tcp_barrier_3node_close(world_size, rank, listen_fd, peer_fds);
                destroy_ib_resources_tp3(&g_tp3);
                free_ring_tp3(&g_tp3);
                return -9;
            }
            g_tp3.topo_mode = TOPO_MESH_2_TP3;
            g_tp3.hub_rank = -1;
        } else if (world_size == 3) {
            bool dir[3][3] = {};
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    if (a != b) dir[a][b] = all_hs[a].to_peer[b].num_rails > 0;
            for (int a = 0; a < 3; ++a) {
                for (int b = a + 1; b < 3; ++b) {
                    if (dir[a][b] != dir[b][a]) {
                        fprintf(stderr, "[SPARK_RDMA_TP3] asymmetric rail bundle between ranks %d and %d\n", a, b);
                        tcp_barrier_3node_close(world_size, rank, listen_fd, peer_fds);
                        destroy_ib_resources_tp3(&g_tp3);
                        free_ring_tp3(&g_tp3);
                        return -9;
                    }
                }
            }
            const bool e01 = dir[0][1];
            const bool e12 = dir[1][2];
            const bool e02 = dir[0][2];
            const int force_hub = parse_env_int_tp3("AGY_RDMA_FORCE_HUB",
                                  parse_env_int_tp3("DSV41_RDMA_FORCE_HUB", -1));
            if (e01 && e12 && e02) {
                g_tp3.topo_mode = TOPO_MESH_3_TP3;
                g_tp3.hub_rank = -1;
            } else {
                int hub = -1;
                if (force_hub >= 0 && force_hub < 3) {
                    int o0 = (force_hub + 1) % 3, o1 = (force_hub + 2) % 3;
                    if (dir[force_hub][o0] && dir[force_hub][o1]) hub = force_hub;
                }
                if (hub < 0) {
                    if (e01 && e12) hub = 1;
                    else if (e01 && e02) hub = 0;
                    else if (e02 && e12) hub = 2;
                }
                if (hub < 0) {
                    fprintf(stderr, "[SPARK_RDMA_TP3] disconnected topology (edges: 0-1=%d, 1-2=%d, 0-2=%d)\n",
                            (int)e01, (int)e12, (int)e02);
                    tcp_barrier_3node_close(world_size, rank, listen_fd, peer_fds);
                    destroy_ib_resources_tp3(&g_tp3);
                    free_ring_tp3(&g_tp3);
                    return -9;
                }
                g_tp3.topo_mode = TOPO_HUB_3_TP3;
                g_tp3.hub_rank = hub;
            }
        } else { // world_size == 4: full 6-edge mesh or Hamiltonian 4-cycle ring
            bool dir[4][4] = {};
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b)
                    if (a != b) dir[a][b] = all_hs[a].to_peer[b].num_rails > 0;
            for (int a = 0; a < 4; ++a) {
                for (int b = a + 1; b < 4; ++b) {
                    if (dir[a][b] != dir[b][a]) {
                        fprintf(stderr, "[SPARK_RDMA_TP4] asymmetric rail bundle between ranks %d and %d\n", a, b);
                        tcp_barrier_3node_close(world_size, rank, listen_fd, peer_fds);
                        destroy_ib_resources_tp3(&g_tp3);
                        free_ring_tp3(&g_tp3);
                        return -9;
                    }
                }
            }
            bool all6 = true;
            for (int a = 0; a < 4; ++a)
                for (int b = a + 1; b < 4; ++b)
                    if (!dir[a][b]) all6 = false;
            const int force_ring4 = parse_env_int_tp3("AGY_RDMA_FORCE_RING4",
                                      parse_env_int_tp3("DSV41_RDMA_FORCE_RING4", 0));
            if (all6 && force_ring4 == 0) {
                g_tp3.topo_mode = TOPO_MESH_4_TP3;
                g_tp3.hub_rank = -1;
            } else {
                const int perms[3][4] = {
                    {0, 1, 2, 3},
                    {0, 1, 3, 2},
                    {0, 2, 1, 3}
                };
                int found = -1;
                for (int p = 0; p < 3; ++p) {
                    const int* cyc = perms[p];
                    if (dir[cyc[0]][cyc[1]] && dir[cyc[1]][cyc[2]] &&
                        dir[cyc[2]][cyc[3]] && dir[cyc[3]][cyc[0]]) {
                        found = p;
                        break;
                    }
                }
                if (found < 0) {
                    fprintf(stderr, "[SPARK_RDMA_TP4] could not find a connected 4-node RoCE ring\n");
                    tcp_barrier_3node_close(world_size, rank, listen_fd, peer_fds);
                    destroy_ib_resources_tp3(&g_tp3);
                    free_ring_tp3(&g_tp3);
                    return -9;
                }
                for (int i = 0; i < 4; ++i) {
                    g_tp3.cyc[i] = perms[found][i];
                    if (g_tp3.cyc[i] == g_tp3.rank) g_tp3.my_cyc_pos = i;
                }
                g_tp3.topo_mode = TOPO_RING_4_TP3;
                g_tp3.hub_rank = -1;
            }
        }
    }

    // Connect QPs to active remote peers (wire rail w <-> remote wire rail w)
    for (int i = 0; i < g_tp3.num_peers; ++i) {
        PeerLinkTP3* pl = &g_tp3.peers[i];
        const PeerConnBundleTP3* remote_bundle = &all_hs[pl->peer_rank].to_peer[rank];
        if (static_cast<int>(remote_bundle->num_rails) != pl->num_rails) {
            fprintf(stderr, "[SPARK_RDMA_TP%d] rail count mismatch rank=%d peer=%d local=%d remote=%u\n",
                    world_size, rank, pl->peer_rank, pl->num_rails, remote_bundle->num_rails);
            tcp_barrier_3node_close(world_size, rank, listen_fd, peer_fds);
            destroy_ib_resources_tp3(&g_tp3);
            free_ring_tp3(&g_tp3);
            return -9;
        }
        for (int w = 0; w < pl->num_rails; ++w) {
            rc = connect_rail_qp_tp3(&pl->rails[w], pl->rails[w].local_gid_index,
                                     &remote_bundle->rail[w]);
            if (rc != 0) {
                tcp_barrier_3node_close(world_size, rank, listen_fd, peer_fds);
                destroy_ib_resources_tp3(&g_tp3);
                free_ring_tp3(&g_tp3);
                return rc;
            }
        }
    }

    if (tcp_barrier_3node_close(world_size, rank, listen_fd, peer_fds) != 0) {
        destroy_ib_resources_tp3(&g_tp3);
        free_ring_tp3(&g_tp3);
        return -12;
    }

    if (g_tp3.topo_mode == TOPO_HUB_3_TP3 && rank == g_tp3.hub_rank) {
        int nw = g_tp3.reduce_threads;
        if (nw < 1) nw = 1;
        if (nw > 4) nw = 4;
        g_tp3.pool = new ComputePoolTP3();
        g_tp3.pool->start(nw);
    }

    g_tp3.stop_flag.store(false);
    g_tp3.sim_mode = false;
    pthread_create(&g_tp3.proxy_thread, nullptr, proxy_loop_tp3, &g_tp3);
    g_tp3.initialized = true;
    fprintf(stderr, "[SPARK_RDMA_TP%d_V2] Rank %d connected mode=%s hub=%d peers=%d HCAs=%d gid=%d auto=%d dual_min=%u int8=%d proxy_cpu=%d reduce_threads=%d\n",
            world_size, rank, topo_mode_name_tp3(g_tp3.topo_mode), g_tp3.hub_rank, g_tp3.num_peers,
            g_tp3.num_devs, g_tp3.nics[0].gid_index, g_tp3.auto_mode, g_tp3.dual_min_bytes,
            g_tp3.int8_enabled ? 1 : 0, g_tp3.proxy_cpu, g_tp3.reduce_threads);
    return 0;
}

// Backward-compatible 3-node full-mesh RoCE v2 initialization.
int spark_rdma_tp3_init(
    int rank,
    const char* dev_names_csv,
    uint32_t peer_mask_0,
    uint32_t peer_mask_1,
    uint32_t peer_mask_2,
    int gid_index,
    const char* master_ip,
    int port,
    int dual_min_bytes
) {
    return spark_rdma_tp_init(
        3, rank, dev_names_csv,
        peer_mask_0, peer_mask_1, peer_mask_2,
        gid_index, master_ip, port, dual_min_bytes
    );
}

// Local 4-HCA verbs hardware self-check (ZERO traffic to node2/node3!):
// Opens all 4 local HCAs, registers SharedRingTP3 MR, creates 4 RC QPs in INIT state, verifies gid_index & MTU, then cleanly tears down.
int spark_rdma_tp3_probe_local_hcas(
    const char* dev_names_csv,
    uint32_t peer_mask_0,
    uint32_t peer_mask_1,
    uint32_t peer_mask_2,
    int rank,
    int gid_index
) {
    SparkRdmaTP3Ctx tmp{};
    tmp.rank = rank;
    tmp.gid_index = gid_index;
    tmp.peer_masks[0] = peer_mask_0;
    tmp.peer_masks[1] = peer_mask_1;
    tmp.peer_masks[2] = peer_mask_2;

    char dev_names[TP3_MAX_DEVS][64];
    int ndevs = 0;
    int gid_per_dev[TP3_MAX_DEVS];
    for (int i = 0; i < TP3_MAX_DEVS; ++i) gid_per_dev[i] = gid_index;
    const bool auto_mode = needs_auto_discovery_tp3(dev_names_csv, gid_index);
    if (auto_mode) {
        std::vector<DiscoveredNicTP3> local_nics;
        if (!probe_local_roce_nics_tp3(local_nics)) {
            fprintf(stderr, "[SPARK_RDMA_TP3] Local HCA auto-discovery found no active RoCE v2 IPv4 NICs\n");
            return -1;
        }
        ndevs = static_cast<int>(std::min<size_t>(local_nics.size(), TP3_MAX_DEVS));
        for (int d = 0; d < ndevs; ++d) {
            snprintf(dev_names[d], sizeof(dev_names[d]), "%s", local_nics[d].dev_name);
            gid_per_dev[d] = local_nics[d].gid_index;
            fprintf(stderr, "[SPARK_RDMA_TP3] Auto-discovered HCA[%d]=%s netdev=%s ipv4=%u.%u.%u.%u/%u.%u.%u.%u gid=%d mtu=%d\n",
                    d, local_nics[d].dev_name, local_nics[d].netdev_name,
                    (local_nics[d].ipv4 >> 24) & 255, (local_nics[d].ipv4 >> 16) & 255,
                    (local_nics[d].ipv4 >> 8) & 255, local_nics[d].ipv4 & 255,
                    (local_nics[d].netmask >> 24) & 255, (local_nics[d].netmask >> 16) & 255,
                    (local_nics[d].netmask >> 8) & 255, local_nics[d].netmask & 255,
                    local_nics[d].gid_index, local_nics[d].active_mtu);
        }
    } else {
        ndevs = parse_dev_names_csv_tp3(dev_names_csv, dev_names);
    }
    if (ndevs <= 0) return -1;
    tmp.num_devs = ndevs;
    int rc = alloc_ring_tp3(&tmp);
    if (rc != 0) return rc;

    int num_ib_devs = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&num_ib_devs);
    if (!dev_list || num_ib_devs == 0) { free_ring_tp3(&tmp); return -1; }

    for (int d = 0; d < ndevs; ++d) {
        rc = open_nic_tp3(&tmp.nics[d], dev_list, num_ib_devs, dev_names[d],
                          gid_per_dev[d], tmp.ring_host);
        if (rc != 0) break;
    }
    ibv_free_device_list(dev_list);

    int qps_created = 0;
    if (rc == 0) {
        int pi = 0;
        for (int pr = 0; pr < TP3_WORLD; ++pr) {
            if (pr == rank) continue;
            PeerLinkTP3* pl = &tmp.peers[pi++];
            pl->peer_rank = pr;
            pl->num_rails = 0;
            uint32_t mask = tmp.peer_masks[pr];
            for (int d = 0; d < ndevs; ++d) {
                if (((mask >> d) & 1u) == 0) continue;
                int w = pl->num_rails++;
                rc = create_rail_qp_tp3(&tmp, &pl->rails[w], d, 0xABC000u + d);
                if (rc != 0) break;
                qps_created++;
            }
            if (rc != 0) break;
        }
    }
    if (rc == 0) {
        fprintf(stderr, "[SPARK_RDMA_TP3] Local HCA probe OK: %d HCAs opened, MR registered (%zu bytes), %d RC QPs in INIT (auto=%d, gid0=%d, mtu=%d)\n",
                ndevs, sizeof(SharedRingTP3), qps_created, auto_mode ? 1 : 0,
                tmp.num_devs > 0 ? tmp.nics[0].gid_index : gid_index,
                tmp.num_devs > 0 ? tmp.nics[0].active_mtu : 0);
    }
    destroy_ib_resources_tp3(&tmp);
    free_ring_tp3(&tmp);
    return rc;
}

// Local synthetic 2-rank or 3-rank mode for single-node kernel & CUDA-graph testing!
int spark_rdma_tp_init_sim(int world_size, int rank, uint64_t timeout_ms, int sim_delay_us) {
    if (g_tp3.initialized) return 0;
    if (world_size < 2 || world_size > TP3_WORLD || rank < 0 || rank >= world_size) return -1;
    memset(&g_tp3, 0, sizeof(g_tp3));
    g_tp3.world_size = world_size;
    g_tp3.num_peers = world_size - 1;
    g_tp3.rank = rank;
    g_tp3.topo_mode = (world_size == 2) ? TOPO_MESH_2_TP3
                    : ((world_size == 3) ? TOPO_MESH_3_TP3 : TOPO_MESH_4_TP3);
    g_tp3.hub_rank = -1;
    g_tp3.pool = nullptr;
    g_tp3.timeout_ns = timeout_ms * 1000000ull;
    g_tp3.exit_on_fatal = false;
    g_tp3.sim_delay_us = sim_delay_us;
    g_tp3.sim_force_timeout = false;
    g_tp3.pdl_enabled = true;
    g_tp3.int8_enabled = parse_int8_env_tp3();
    g_tp3.proxy_cpu = parse_proxy_cpu_env_tp3();

    int rc = alloc_ring_tp3(&g_tp3);
    if (rc != 0) return rc;
    g_tp3.ring_host->rank_id = static_cast<uint32_t>(rank);
    g_tp3.ring_host->world_size = static_cast<uint32_t>(world_size);

    g_tp3.stop_flag.store(false);
    g_tp3.sim_mode = true;
    pthread_create(&g_tp3.proxy_thread, nullptr, sim_proxy_loop_tp3, &g_tp3);
    g_tp3.initialized = true;
    return 0;
}

int spark_rdma_tp3_init_sim(int rank, uint64_t timeout_ms, int sim_delay_us) {
    return spark_rdma_tp_init_sim(3, rank, timeout_ms, sim_delay_us);
}

void spark_rdma_tp3_sim_set_peers(const void* peer0_host, const void* peer1_host, const void* peer2_host, uint32_t nbytes) {
    if (!g_tp3.initialized || !g_tp3.sim_mode) return;
    for (int r = 0; r < TP3_WORLD; ++r) {
        if (g_tp3.sim_peer_src[r]) { free(g_tp3.sim_peer_src[r]); g_tp3.sim_peer_src[r] = nullptr; }
    }
    const void* src[TP3_WORLD] = {peer0_host, peer1_host, peer2_host, nullptr};
    g_tp3.sim_peer_bytes = nbytes;
    for (int r = 0; r < TP3_WORLD; ++r) {
        if (src[r] && nbytes > 0) {
            g_tp3.sim_peer_src[r] = reinterpret_cast<uint8_t*>(malloc(nbytes));
            memcpy(g_tp3.sim_peer_src[r], src[r], nbytes);
        }
    }
}

void spark_rdma_tp3_sim_set_force_timeout(int enable) {
    if (!g_tp3.initialized || !g_tp3.sim_mode) return;
    g_tp3.sim_force_timeout = (enable != 0);
}

uint32_t spark_rdma_tp3_get_error_flag() {
    if (!g_tp3.initialized || !g_tp3.ring_host) return 0;
    return __atomic_load_n(&g_tp3.ring_host->error_flag, __ATOMIC_ACQUIRE);
}

uint64_t spark_rdma_tp3_get_gpu_seq() {
    if (!g_tp3.initialized || !g_tp3.ring_host) return 0;
    return __atomic_load_n(&g_tp3.ring_host->gpu_seq, __ATOMIC_ACQUIRE);
}

void spark_rdma_tp3_allreduce_bf16_oop(const void* in_data, void* out_data, int num_elems, cudaStream_t stream) {
    if (num_elems <= 0) return;
    constexpr int MAX_CHUNK_ELEMS = TP3_MAX_BYTES / 2; // 4,194,304 BF16 elems = 8 MiB, 16-byte aligned
    const __nv_bfloat16* in_ptr = reinterpret_cast<const __nv_bfloat16*>(in_data);
    __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out_data);
    int remaining = num_elems;
    while (remaining > 0) {
        const int chunk = (remaining < MAX_CHUNK_ELEMS) ? remaining : MAX_CHUNK_ELEMS;
        const int threads = (chunk > 32768) ? 1024 : 512;
        spark_rdma_tp3_allreduce_bf16_oop_kernel<<<1, threads, 0, stream>>>(
            in_ptr,
            out_ptr,
            g_tp3.ring_dev,
            chunk
        );
        in_ptr += chunk;
        out_ptr += chunk;
        remaining -= chunk;
    }
}

// 6. Blackwell sm_121 RoCE-Shadow L2 Weight Prefetch Kernel (launched with PDL right after AR+Norm!)
//    Pulls read-only next-layer/MoE weights into GB10's 24 MB L2 cache across 44 SMs concurrently with the 13 us RoCE spin!
__global__ void spark_rdma_tp3_prefetch_l2_pdl_kernel(
    const uint4* __restrict__ p0, int n_u4_0,
    const uint4* __restrict__ p1, int n_u4_1,
    uint32_t* __restrict__ sink
) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    if (p0 && n_u4_0 > 0) {
        // Touch 1 uint4 per 128-byte cache line (step = 8 uint4s = 128 B -> 8x fewer issue cycles for full L2 fill!)
        const int n_lines = n_u4_0 >> 3;
        for (int i = gid; i < n_lines; i += stride) {
            uint4 v;
            asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(p0 + (i << 3)));
            acc ^= v.x;
        }
    }
    if (p1 && n_u4_1 > 0) {
        const int n_lines = n_u4_1 >> 3;
        for (int i = gid; i < n_lines; i += stride) {
            uint4 v;
            asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(p1 + (i << 3)));
            acc ^= v.x;
        }
    }
    if (sink && acc == 0xDEADBEEFu && gid == 0x7FFFFFFF) *sink = acc;
}

void spark_rdma_tp3_set_pdl(int enable) {
    g_tp3.pdl_enabled = (enable != 0);
}

void spark_rdma_tp3_prefetch_l2_pdl(
    const void* p0, int nbytes0,
    const void* p1, int nbytes1,
    cudaStream_t stream
) {
    if (!g_tp3.pdl_enabled) return;
    int n_u4_0 = (p0 && nbytes0 > 0) ? (nbytes0 >> 4) : 0;
    int n_u4_1 = (p1 && nbytes1 > 0) ? (nbytes1 >> 4) : 0;
    if (n_u4_0 == 0 && n_u4_1 == 0) return;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(44, 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;

    const uint4* u0 = reinterpret_cast<const uint4*>(p0);
    const uint4* u1 = reinterpret_cast<const uint4*>(p1);
    uint32_t* sink = nullptr;
    cudaLaunchKernelEx(&cfg, spark_rdma_tp3_prefetch_l2_pdl_kernel, u0, n_u4_0, u1, n_u4_1, sink);
}

void spark_rdma_tp3_allreduce_res_gemma_rmsnorm_h2048(
    const void* partial_in,
    const void* residual_in,
    const void* norm_weight,
    void* norm_out,
    void* residual_out,
    int M,
    float eps,
    cudaStream_t stream
) {
    if (M <= 0) return;
    int pdl = g_tp3.pdl_enabled ? 1 : 0;
    if (g_tp3.int8_enabled && M >= 4 && M <= 32) {
        spark_rdma_tp3_allreduce_res_rmsnorm_h2048_int8_multiwarp_kernel<<<1, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_in),
            reinterpret_cast<const __nv_bfloat16*>(residual_in),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight),
            reinterpret_cast<__nv_bfloat16*>(norm_out),
            reinterpret_cast<__nv_bfloat16*>(residual_out),
            nullptr, g_tp3.ring_dev, M, eps, 1.0f, 1.0f, pdl);
    } else if (M == 1) {
        spark_rdma_tp3_allreduce_res_gemma_rmsnorm_h2048_kernel<<<1, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_in),
            reinterpret_cast<const __nv_bfloat16*>(residual_in),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight),
            reinterpret_cast<__nv_bfloat16*>(norm_out),
            reinterpret_cast<__nv_bfloat16*>(residual_out),
            g_tp3.ring_dev, M, eps, 1.0f, pdl);
    } else {
        spark_rdma_tp3_allreduce_res_rmsnorm_h2048_multiwarp_kernel<<<1, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_in),
            reinterpret_cast<const __nv_bfloat16*>(residual_in),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight),
            reinterpret_cast<__nv_bfloat16*>(norm_out),
            reinterpret_cast<__nv_bfloat16*>(residual_out),
            nullptr, g_tp3.ring_dev, M, eps, 1.0f, 1.0f, pdl);
    }
}

// Milestone 6A/6B: General fused AR + Res + RMSNorm (Gemma w_offset=1.0 OR Qwen3 Drafter w_offset=0.0)
// with optional fused FP8 E4M3 quantized output, per-row symmetric INT8 RDMA (M in [4, 32]), AND Blackwell sm_121 PDL trigger!
void spark_rdma_tp3_allreduce_res_rmsnorm_h2048_ex(
    const void* partial_in,
    const void* residual_in,
    const void* norm_weight,
    void* norm_out,
    void* residual_out,
    void* norm_fp8_out,
    int M,
    float eps,
    float w_offset,
    float fp8_inv_scale,
    cudaStream_t stream
) {
    if (M <= 0) return;
    int pdl = g_tp3.pdl_enabled ? 1 : 0;
    if (g_tp3.int8_enabled && M >= 4 && M <= 32) {
        spark_rdma_tp3_allreduce_res_rmsnorm_h2048_int8_multiwarp_kernel<<<1, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_in),
            reinterpret_cast<const __nv_bfloat16*>(residual_in),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight),
            reinterpret_cast<__nv_bfloat16*>(norm_out),
            reinterpret_cast<__nv_bfloat16*>(residual_out),
            reinterpret_cast<uint8_t*>(norm_fp8_out),
            g_tp3.ring_dev, M, eps, w_offset, fp8_inv_scale, pdl);
    } else if (M == 1 && norm_fp8_out == nullptr) {
        spark_rdma_tp3_allreduce_res_gemma_rmsnorm_h2048_kernel<<<1, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_in),
            reinterpret_cast<const __nv_bfloat16*>(residual_in),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight),
            reinterpret_cast<__nv_bfloat16*>(norm_out),
            reinterpret_cast<__nv_bfloat16*>(residual_out),
            g_tp3.ring_dev, M, eps, w_offset, pdl);
    } else {
        spark_rdma_tp3_allreduce_res_rmsnorm_h2048_multiwarp_kernel<<<1, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(partial_in),
            reinterpret_cast<const __nv_bfloat16*>(residual_in),
            reinterpret_cast<const __nv_bfloat16*>(norm_weight),
            reinterpret_cast<__nv_bfloat16*>(norm_out),
            reinterpret_cast<__nv_bfloat16*>(residual_out),
            reinterpret_cast<uint8_t*>(norm_fp8_out),
            g_tp3.ring_dev, M, eps, w_offset, fp8_inv_scale, pdl);
    }
}

void spark_rdma_tp3_allgather_u64(const void* local_in, void* gathered_out, int n_u64, cudaStream_t stream) {
    if (n_u64 <= 0) return;
    int threads = (n_u64 <= 256) ? 256 : 512;
    spark_rdma_tp3_allgather_u64_kernel<<<1, threads, 0, stream>>>(
        reinterpret_cast<const uint64_t*>(local_in),
        reinterpret_cast<uint64_t*>(gathered_out),
        g_tp3.ring_dev, n_u64);
}

void spark_rdma_tp3_allmax_f32(void* data, int num_elems, cudaStream_t stream) {
    if (num_elems <= 0) return;
    int threads = (num_elems <= 32) ? 32 : 256;
    spark_rdma_tp3_allmax_f32_kernel<<<1, threads, 0, stream>>>(
        reinterpret_cast<float*>(data),
        g_tp3.ring_dev,
        num_elems
    );
}

void spark_rdma_tp3_allsum_f64(void* data, int num_elems, cudaStream_t stream) {
    if (num_elems <= 0) return;
    int threads = (num_elems <= 32) ? 32 : 256;
    spark_rdma_tp3_allsum_f64_kernel<<<1, threads, 0, stream>>>(
        reinterpret_cast<double*>(data),
        g_tp3.ring_dev,
        num_elems
    );
}

void spark_rdma_tp3_shutdown() {
    if (!g_tp3.initialized) return;
    g_tp3.stop_flag.store(true);
    pthread_join(g_tp3.proxy_thread, nullptr);
    if (g_tp3.pool) {
        g_tp3.pool->stop_pool();
        delete g_tp3.pool;
        g_tp3.pool = nullptr;
    }
    if (g_tp3.sim_mode) {
        for (int r = 0; r < TP3_WORLD; ++r) {
            if (g_tp3.sim_peer_src[r]) { free(g_tp3.sim_peer_src[r]); g_tp3.sim_peer_src[r] = nullptr; }
        }
    } else {
        destroy_ib_resources_tp3(&g_tp3);
    }
    free_ring_tp3(&g_tp3);
    g_tp3.initialized = false;
}

} // extern "C"
