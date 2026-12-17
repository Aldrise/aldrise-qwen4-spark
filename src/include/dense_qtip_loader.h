// Zero-Repack Multi-TP (TP=1, TP=2, uneven TP=3) mmap Loader for Offline Calibrated
// QTIP L=16, V=2, HYB-2048 (1-KB SMEM LUT) + Had-64 + Pure r16 Dense Checkpoints
// (q36_dense_qtip_tp1.bin — all 40 layers: 30 GDN + 10 Full-Attn = 130 projections!)
//
// Supports heterogeneous per-projection bitrates:
//   BITS_X2 in {4 (2.0b), 5 (2.5b), 6 (3.0b), 7 (3.5b)}
//   (e.g. --mode all_k6: all 130 projs @ K=6 3.01b;
//         --mode auto_mixed: high-SQNR attn_q/gdn_z/gdn_qkv @ K=5 2.51b, rest @ K=6 3.01b)
//
// Exact GPU Tile Layout per projection [N, K] (N % 32 == 0, K % 64 == 0):
//   Identical bit layout to qtip_moe_loader.h W2 & bench_qtip_tc.cu moe_qtip_stage2_tc_k!
//     W_q:  [N/32, K/16, 2(lo16/hi16), BITS_X2] uint4  (== [N/32, K/16, 2*BITS_X2] uint4)
//     W_rs: [N]                                 __half (pure per-row FP16, 0 inner-loop scales!)
//
// All 7 Dense Projection Kinds across 40 layers of Qwen/Qwen3.6-35B-A3B:
//   - 30 GDN layers ((l+1)%4 != 0):
//       Slot 0: DENSE_PROJ_GDN_QKV [ 8192, 2048]  Q[0..2048), K[2048..4096), V[4096..8192)
//       Slot 1: DENSE_PROJ_GDN_Z   [ 4096, 2048]  Z[0..4096)
//       Slot 2: DENSE_PROJ_GDN_OUT [ 2048, 4096]  32 val heads x 128 cols (2 Had-64/head!)
//       Slot 3: unused (DENSE_PROJ_NONE)
//   - 10 Full-Attn layers ((l+1)%4 == 0):
//       Slot 0: DENSE_PROJ_ATTN_Q  [ 8192, 2048]  16 Q+gate heads x 512 rows
//       Slot 1: DENSE_PROJ_ATTN_K  [  512, 2048]  2 KV heads x 256 rows
//       Slot 2: DENSE_PROJ_ATTN_V  [  512, 2048]  2 KV heads x 256 rows
//       Slot 3: DENSE_PROJ_ATTN_O  [ 2048, 4096]  16 Q heads x 256 cols (4 Had-64/head!)
//
// Zero-Repack Multi-TP Slicing (100% Had-64 aligned for TP=1, TP=2, and uneven TP=3!):
//   - GDN:  hk={16 | 8,8 | 6,5,5}, hv={32 | 16,16 | 12,10,10}
//       * Q, K: 4*hk n32-blks (128 rows/head); V, Z: 4*hv n32-blks (128 rows/head)
//       * gdn_out: 8*hv k16-blks = 2*hv Had-64 blks (128 cols/head)
//   - Attn: hq={16 | 8,8 | 6,5,5}, hkv={2 | 1,1 | 2(rep)}
//       * Q: 16*hq n32-blks (512 rows/head); K, V: 8*hkv n32-blks (256 rows/head)
//       * attn_o: 16*hq k16-blks = 4*hq Had-64 blks (256 cols/head)
//   - Fused loading (load_gdn_qkvz_fused / load_attn_qkv_fused / load_attn_kv_fused)
//     works via pure memcpy whenever the constituent projections share the same bits_x2!
#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace q36_qtip {

static inline void qtip_drop_mapped_pages(const void* ptr, size_t len) {
#if defined(__linux__)
    if (!ptr || len == 0) return;
    const long ps = ::sysconf(_SC_PAGESIZE);
    const size_t page = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
    const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = a & ~(static_cast<uintptr_t>(page) - 1u);
    const uintptr_t end = (a + len + page - 1u) & ~(static_cast<uintptr_t>(page) - 1u);
    (void)::madvise(reinterpret_cast<void*>(start), static_cast<size_t>(end - start), MADV_DONTNEED);
#else
    (void)ptr;
    (void)len;
#endif
}

static inline void qtip_fadvise_drop_all(int fd) {
#if defined(__linux__)
    if (fd >= 0) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
    (void)fd;
#endif
}

static constexpr uint64_t QTIP_DENSE_MAGIC   = 0x5133364451544901ULL; // "Q36DQTI\x01"
static constexpr uint32_t QTIP_DENSE_VERSION = 1u;

enum QtipDenseProjKind : uint32_t {
    DENSE_PROJ_NONE    = 0u,
    DENSE_PROJ_GDN_QKV = 1u,
    DENSE_PROJ_GDN_Z   = 2u,
    DENSE_PROJ_GDN_OUT = 3u,
    DENSE_PROJ_ATTN_Q  = 4u,
    DENSE_PROJ_ATTN_K  = 5u,
    DENSE_PROJ_ATTN_V  = 6u,
    DENSE_PROJ_ATTN_O  = 7u,
};

enum QtipDenseModeId : uint32_t {
    DENSE_MODE_CUSTOM     = 0u,
    DENSE_MODE_ALL_K6     = 1u,
    DENSE_MODE_AUTO_MIXED = 2u,
};

struct alignas(8) QtipDenseProjEntry {
    uint64_t byte_offset;   // 16-byte aligned byte offset from start of file
    uint64_t byte_size;     // exact payload bytes = q_bytes + rs_bytes (0 if unused slot)
    uint32_t kind;          // QtipDenseProjKind (0..7)
    uint32_t rows_N;        // full TP=1 output rows N (multiple of 32)
    uint32_t cols_K;        // full TP=1 input cols K (multiple of 64)
    uint32_t bits_x2;       // 4 (2.0b), 5 (2.5b), 6 (3.0b), 7 (3.5b), or 0 if unused
};
static_assert(sizeof(QtipDenseProjEntry) == 32, "QtipDenseProjEntry must be 32 bytes");

struct alignas(8) QtipDenseFileHdr {
    uint64_t magic;                // QTIP_DENSE_MAGIC
    uint32_t version;              // 1
    uint32_t num_layers;           // 40
    uint32_t num_gdn_layers;       // 30
    uint32_t num_attn_layers;      // 10
    uint32_t hidden_size;          // 2048
    uint32_t out_in_dim;           // 4096
    uint32_t had_size;             // 64
    uint32_t lut_mode;             // 1 = HYB-2048 (256-entry upper-tri __half2 + 2 signs + swap)
    uint32_t flags;                // bit0=1: LSB-first zero-init SHF.R, bit1=0: pure r16
    uint32_t mode_id;              // QtipDenseModeId (1=all_k6, 2=auto_mixed, 0=custom)
    uint64_t reserved[2];          // 0 (fixed header = 64 bytes)
    uint32_t lut_hyb2048[256];     // exact 1-KB canonical HYB-2048 packed __half2 LUT!
    QtipDenseProjEntry projs[40][4]; // 160 * 32 = 5,120 bytes
};
static_assert(sizeof(QtipDenseFileHdr) == 64 + 1024 + 40 * 4 * 32,
              "QtipDenseFileHdr size mismatch (expected 6208 bytes)");

class MappedDenseQtipStore {
public:
    static constexpr size_t NUM_LAYERS = 40;
    static constexpr size_t MAX_SLOTS  = 4;

    static constexpr bool is_full_attn_layer(int layer_idx) {
        return ((layer_idx + 1) % 4) == 0;
    }

    static constexpr size_t expected_proj_q_u4s(size_t N, size_t K, uint32_t bits_x2) {
        return (N >> 5) * (K >> 4) * static_cast<size_t>(2u * bits_x2);
    }

    static constexpr size_t expected_proj_q_bytes(size_t N, size_t K, uint32_t bits_x2) {
        return expected_proj_q_u4s(N, K, bits_x2) * sizeof(uint4);
    }

    static constexpr size_t expected_proj_rs_bytes(size_t N) {
        return N * sizeof(__half);
    }

    static constexpr size_t expected_proj_bytes(size_t N, size_t K, uint32_t bits_x2) {
        return expected_proj_q_bytes(N, K, bits_x2) + expected_proj_rs_bytes(N);
    }

    static constexpr int slot_for_kind(int layer_idx, QtipDenseProjKind kind) {
        if (layer_idx < 0 || layer_idx >= static_cast<int>(NUM_LAYERS)) return -1;
        if (is_full_attn_layer(layer_idx)) {
            switch (kind) {
                case DENSE_PROJ_ATTN_Q: return 0;
                case DENSE_PROJ_ATTN_K: return 1;
                case DENSE_PROJ_ATTN_V: return 2;
                case DENSE_PROJ_ATTN_O: return 3;
                default: return -1;
            }
        } else {
            switch (kind) {
                case DENSE_PROJ_GDN_QKV: return 0;
                case DENSE_PROJ_GDN_Z:   return 1;
                case DENSE_PROJ_GDN_OUT: return 2;
                default: return -1;
            }
        }
    }

    ~MappedDenseQtipStore() { close_file(); }

    bool open_file(const char* path) {
        close_file();
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(QtipDenseFileHdr)) {
            close_file();
            return false;
        }
        size_ = static_cast<size_t>(st.st_size);
        base_ = static_cast<const uint8_t*>(::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (base_ == MAP_FAILED) {
            base_ = nullptr;
            close_file();
            return false;
        }
#if defined(__linux__)
        (void)::madvise(const_cast<uint8_t*>(base_), size_, MADV_SEQUENTIAL);
#endif
        std::memcpy(&hdr_, base_, sizeof(hdr_));

        if (hdr_.magic != QTIP_DENSE_MAGIC ||
            hdr_.version != QTIP_DENSE_VERSION ||
            hdr_.num_layers != NUM_LAYERS ||
            hdr_.num_gdn_layers != 30u ||
            hdr_.num_attn_layers != 10u ||
            hdr_.hidden_size != 2048u ||
            hdr_.out_in_dim != 4096u ||
            hdr_.had_size != 64u ||
            hdr_.lut_mode != 1u ||
            (hdr_.flags & 1u) == 0u) {
            close_file();
            return false;
        }

        // Strictly validate all 40 layers x 4 slots against Qwen3.6-35B-A3B exact dense geometry.
        for (int l = 0; l < static_cast<int>(NUM_LAYERS); ++l) {
            const bool is_attn = is_full_attn_layer(l);
            const uint32_t exp_kind[4] = {
                is_attn ? static_cast<uint32_t>(DENSE_PROJ_ATTN_Q)  : static_cast<uint32_t>(DENSE_PROJ_GDN_QKV),
                is_attn ? static_cast<uint32_t>(DENSE_PROJ_ATTN_K)  : static_cast<uint32_t>(DENSE_PROJ_GDN_Z),
                is_attn ? static_cast<uint32_t>(DENSE_PROJ_ATTN_V)  : static_cast<uint32_t>(DENSE_PROJ_GDN_OUT),
                is_attn ? static_cast<uint32_t>(DENSE_PROJ_ATTN_O)  : static_cast<uint32_t>(DENSE_PROJ_NONE),
            };
            const uint32_t exp_N[4] = {
                is_attn ? 8192u : 8192u,
                is_attn ?  512u : 4096u,
                is_attn ?  512u : 2048u,
                is_attn ? 2048u :    0u,
            };
            const uint32_t exp_K[4] = {
                2048u,
                2048u,
                is_attn ? 2048u : 4096u,
                is_attn ? 4096u :    0u,
            };
            for (int s = 0; s < 4; ++s) {
                const auto& e = hdr_.projs[l][s];
                if (e.kind != exp_kind[s] || e.rows_N != exp_N[s] || e.cols_K != exp_K[s]) {
                    close_file();
                    return false;
                }
                if (e.kind == DENSE_PROJ_NONE) {
                    if (e.byte_size != 0 || e.bits_x2 != 0) {
                        close_file();
                        return false;
                    }
                    continue;
                }
                if (e.bits_x2 < 4u || e.bits_x2 > 7u) {
                    close_file();
                    return false;
                }
                const size_t exp_sz = expected_proj_bytes(e.rows_N, e.cols_K, e.bits_x2);
                if ((e.byte_offset & 15ull) != 0 || e.byte_size != exp_sz ||
                    e.byte_offset + e.byte_size > size_) {
                    close_file();
                    return false;
                }
            }
        }
        return true;
    }

    void close_file() {
        if (base_) {
            qtip_drop_mapped_pages(base_, size_);
            ::munmap(const_cast<uint8_t*>(base_), size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            qtip_fadvise_drop_all(fd_);
            ::close(fd_);
            fd_ = -1;
        }
        size_ = 0;
    }

    const QtipDenseFileHdr& header() const { return hdr_; }
    const uint32_t* lut_hyb2048() const { return hdr_.lut_hyb2048; }

    const QtipDenseProjEntry* proj_entry(int layer_idx, QtipDenseProjKind kind) const {
        if (!base_) return nullptr;
        const int s = slot_for_kind(layer_idx, kind);
        return (s >= 0) ? &hdr_.projs[layer_idx][s] : nullptr;
    }

    uint32_t proj_bits_x2(int layer_idx, QtipDenseProjKind kind) const {
        const auto* e = proj_entry(layer_idx, kind);
        return e ? e->bits_x2 : 0u;
    }

    bool can_fuse_gdn_qkvz(int layer_idx) const {
        if (!base_ || layer_idx < 0 || layer_idx >= static_cast<int>(NUM_LAYERS) || is_full_attn_layer(layer_idx)) {
            return false;
        }
        return hdr_.projs[layer_idx][0].bits_x2 == hdr_.projs[layer_idx][1].bits_x2;
    }

    bool can_fuse_attn_qkv(int layer_idx) const {
        if (!base_ || layer_idx < 0 || layer_idx >= static_cast<int>(NUM_LAYERS) || !is_full_attn_layer(layer_idx)) {
            return false;
        }
        const uint32_t bq = hdr_.projs[layer_idx][0].bits_x2;
        return bq == hdr_.projs[layer_idx][1].bits_x2 && bq == hdr_.projs[layer_idx][2].bits_x2;
    }

    bool can_fuse_attn_kv(int layer_idx) const {
        if (!base_ || layer_idx < 0 || layer_idx >= static_cast<int>(NUM_LAYERS) || !is_full_attn_layer(layer_idx)) {
            return false;
        }
        return hdr_.projs[layer_idx][1].bits_x2 == hdr_.projs[layer_idx][2].bits_x2;
    }

    // Generic zero-repack projection slice loader:
    //   row_off, row_cnt must be multiples of 32 (within [0, rows_N])
    //   col_off, col_cnt must be multiples of 64 (Had-64 aligned, within [0, cols_K])
    //   dst_q  (optional): [row_cnt/32, col_cnt/16, 2*bits_x2] uint4
    //   dst_rs (optional): [row_cnt]                           __half
    bool load_proj_slice(
        int layer_idx, QtipDenseProjKind kind,
        size_t row_off, size_t row_cnt,
        size_t col_off, size_t col_cnt,
        uint4* dst_q, __half* dst_rs
    ) const {
        const auto* ent = proj_entry(layer_idx, kind);
        if (!ent) return false;
        const size_t N = ent->rows_N;
        const size_t K = ent->cols_K;
        if ((row_off & 31ull) != 0 || (row_cnt & 31ull) != 0 || row_cnt == 0 || row_off + row_cnt > N) return false;
        if ((col_off & 63ull) != 0 || (col_cnt & 63ull) != 0 || col_cnt == 0 || col_off + col_cnt > K) return false;

        const size_t u4_pair  = static_cast<size_t>(2u * ent->bits_x2);
        const size_t k16_full = K >> 4;
        const size_t k16_o    = col_off >> 4;
        const size_t k16_c    = col_cnt >> 4;
        const size_t nb_o     = row_off >> 5;
        const size_t nb_c     = row_cnt >> 5;

        const uint8_t* p     = base_ + ent->byte_offset;
        const uint4*  src_q  = reinterpret_cast<const uint4*>(p);
        const __half* src_rs = reinterpret_cast<const __half*>(p + expected_proj_q_bytes(N, K, ent->bits_x2));

        if (dst_q) {
            if (k16_o == 0 && k16_c == k16_full) {
                std::memcpy(
                    dst_q,
                    src_q + nb_o * k16_full * u4_pair,
                    nb_c * k16_full * u4_pair * sizeof(uint4)
                );
            } else {
                for (size_t nb = 0; nb < nb_c; ++nb) {
                    std::memcpy(
                        dst_q + nb * k16_c * u4_pair,
                        src_q + ((nb_o + nb) * k16_full + k16_o) * u4_pair,
                        k16_c * u4_pair * sizeof(uint4)
                    );
                }
            }
        }
        if (dst_rs) {
            std::memcpy(dst_rs, src_rs + row_off, row_cnt * sizeof(__half));
        }
        if (dst_q) {
            const size_t q_begin_u4 = (nb_o * k16_full + k16_o) * u4_pair;
            const size_t q_end_u4 = ((nb_o + nb_c - 1) * k16_full + k16_o + k16_c) * u4_pair;
            qtip_drop_mapped_pages(src_q + q_begin_u4, (q_end_u4 - q_begin_u4) * sizeof(uint4));
        }
        if (dst_rs) {
            qtip_drop_mapped_pages(src_rs + row_off, row_cnt * sizeof(__half));
        }
        return true;
    }

    // ---- Head-Aware Multi-TP Loaders (exact match to dense_ldlq_loader.h splits!) ----

    // GDN in_proj_qkv: TP=1 (hk=16,hv=32), TP=2 (8,16), TP=3 (hk={6,5,5}, hv={12,10,10})
    // Output row order: Q[128*hk], K[128*hk], V[128*hv] -> total rows = 256*hk + 128*hv
    bool load_gdn_qkv(
        int layer_idx, int hk_off, int hk, int hv_off, int hv,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (hk_off < 0 || hk <= 0 || hk_off + hk > 16) return false;
        if (hv_off < 0 || hv <= 0 || hv_off + hv > 32) return false;
        const auto* ent = proj_entry(layer_idx, DENSE_PROJ_GDN_QKV);
        if (!ent) return false;
        if (hk_off == 0 && hk == 16 && hv_off == 0 && hv == 32) {
            return load_proj_slice(layer_idx, DENSE_PROJ_GDN_QKV, 0, 8192, 0, 2048, dst_q, dst_rs);
        }
        const size_t u4_per_n32 = (2048ull >> 4) * static_cast<size_t>(2u * ent->bits_x2);
        const size_t seg_row_off[3] = {
            static_cast<size_t>(128 * hk_off),
            static_cast<size_t>(2048 + 128 * hk_off),
            static_cast<size_t>(4096 + 128 * hv_off),
        };
        const size_t seg_row_cnt[3] = {
            static_cast<size_t>(128 * hk),
            static_cast<size_t>(128 * hk),
            static_cast<size_t>(128 * hv),
        };
        size_t dst_row = 0;
        for (int s = 0; s < 3; ++s) {
            uint4*  dq = dst_q  ? (dst_q  + (dst_row >> 5) * u4_per_n32) : nullptr;
            __half* dr = dst_rs ? (dst_rs + dst_row) : nullptr;
            if (!load_proj_slice(layer_idx, DENSE_PROJ_GDN_QKV, seg_row_off[s], seg_row_cnt[s], 0, 2048, dq, dr)) {
                return false;
            }
            dst_row += seg_row_cnt[s];
        }
        return true;
    }

    // GDN in_proj_z: Z[128*hv]
    bool load_gdn_z(
        int layer_idx, int hv_off, int hv,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (hv_off < 0 || hv <= 0 || hv_off + hv > 32) return false;
        return load_proj_slice(
            layer_idx, DENSE_PROJ_GDN_Z,
            static_cast<size_t>(128 * hv_off), static_cast<size_t>(128 * hv),
            0, 2048, dst_q, dst_rs
        );
    }

    // Fused GDN qkvz [Q(128*hk), K(128*hk), V(128*hv), Z(128*hv)] -> succeeds iff bits_x2(QKV) == bits_x2(Z)!
    bool load_gdn_qkvz_fused(
        int layer_idx, int hk_off, int hk, int hv_off, int hv,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (!can_fuse_gdn_qkvz(layer_idx)) return false;
        if (!load_gdn_qkv(layer_idx, hk_off, hk, hv_off, hv, dst_q, dst_rs)) return false;
        const size_t qkv_rows = static_cast<size_t>(256 * hk + 128 * hv);
        const uint32_t kb = hdr_.projs[layer_idx][0].bits_x2;
        const size_t u4_per_n32 = (2048ull >> 4) * static_cast<size_t>(2u * kb);
        uint4*  zq = dst_q  ? (dst_q  + (qkv_rows >> 5) * u4_per_n32) : nullptr;
        __half* zr = dst_rs ? (dst_rs + qkv_rows) : nullptr;
        return load_gdn_z(layer_idx, hv_off, hv, zq, zr);
    }

    // GDN out_proj: [2048, 128*hv] (Had-64 aligned: 128 cols = 2 Had-64 blks per value head!)
    bool load_gdn_out(
        int layer_idx, int hv_off, int hv,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (hv_off < 0 || hv <= 0 || hv_off + hv > 32) return false;
        return load_proj_slice(
            layer_idx, DENSE_PROJ_GDN_OUT,
            0, 2048,
            static_cast<size_t>(128 * hv_off), static_cast<size_t>(128 * hv),
            dst_q, dst_rs
        );
    }

    // Full-Attn q_proj (Q+gate): [512*hq, 2048]
    bool load_attn_q(
        int layer_idx, int hq_off, int hq,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (hq_off < 0 || hq <= 0 || hq_off + hq > 16) return false;
        return load_proj_slice(
            layer_idx, DENSE_PROJ_ATTN_Q,
            static_cast<size_t>(512 * hq_off), static_cast<size_t>(512 * hq),
            0, 2048, dst_q, dst_rs
        );
    }

    // Full-Attn k_proj: [256*hkv, 2048]
    bool load_attn_k(
        int layer_idx, int hkv_off, int hkv,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (hkv_off < 0 || hkv <= 0 || hkv_off + hkv > 2) return false;
        return load_proj_slice(
            layer_idx, DENSE_PROJ_ATTN_K,
            static_cast<size_t>(256 * hkv_off), static_cast<size_t>(256 * hkv),
            0, 2048, dst_q, dst_rs
        );
    }

    // Full-Attn v_proj: [256*hkv, 2048]
    bool load_attn_v(
        int layer_idx, int hkv_off, int hkv,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (hkv_off < 0 || hkv <= 0 || hkv_off + hkv > 2) return false;
        return load_proj_slice(
            layer_idx, DENSE_PROJ_ATTN_V,
            static_cast<size_t>(256 * hkv_off), static_cast<size_t>(256 * hkv),
            0, 2048, dst_q, dst_rs
        );
    }

    // Fused Full-Attn k+v [256*hkv, 256*hkv] -> ideal for auto_mixed when Q=K5 and K,V=K6!
    bool load_attn_kv_fused(
        int layer_idx, int hkv_off, int hkv,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (!can_fuse_attn_kv(layer_idx)) return false;
        if (!load_attn_k(layer_idx, hkv_off, hkv, dst_q, dst_rs)) return false;
        const size_t k_rows = static_cast<size_t>(256 * hkv);
        const uint32_t kb = hdr_.projs[layer_idx][1].bits_x2;
        const size_t u4_per_n32 = (2048ull >> 4) * static_cast<size_t>(2u * kb);
        uint4*  vq = dst_q  ? (dst_q  + (k_rows >> 5) * u4_per_n32) : nullptr;
        __half* vr = dst_rs ? (dst_rs + k_rows) : nullptr;
        return load_attn_v(layer_idx, hkv_off, hkv, vq, vr);
    }

    // Fused Full-Attn q+k+v [512*hq, 256*hkv, 256*hkv] -> succeeds iff bits_x2(Q)==bits_x2(K)==bits_x2(V)!
    bool load_attn_qkv_fused(
        int layer_idx, int hq_off, int hq, int hkv_off, int hkv,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (!can_fuse_attn_qkv(layer_idx)) return false;
        if (!load_attn_q(layer_idx, hq_off, hq, dst_q, dst_rs)) return false;
        const size_t q_rows = static_cast<size_t>(512 * hq);
        const uint32_t kb = hdr_.projs[layer_idx][0].bits_x2;
        const size_t u4_per_n32 = (2048ull >> 4) * static_cast<size_t>(2u * kb);
        uint4*  kvq = dst_q  ? (dst_q  + (q_rows >> 5) * u4_per_n32) : nullptr;
        __half* kvr = dst_rs ? (dst_rs + q_rows) : nullptr;
        return load_attn_kv_fused(layer_idx, hkv_off, hkv, kvq, kvr);
    }

    // Full-Attn o_proj: [2048, 256*hq] (Had-64 aligned: 256 cols = 4 Had-64 blks per Q head!)
    bool load_attn_o(
        int layer_idx, int hq_off, int hq,
        uint4* dst_q, __half* dst_rs
    ) const {
        if (hq_off < 0 || hq <= 0 || hq_off + hq > 16) return false;
        return load_proj_slice(
            layer_idx, DENSE_PROJ_ATTN_O,
            0, 2048,
            static_cast<size_t>(256 * hq_off), static_cast<size_t>(256 * hq),
            dst_q, dst_rs
        );
    }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    QtipDenseFileHdr hdr_{};
};

} // namespace q36_qtip
