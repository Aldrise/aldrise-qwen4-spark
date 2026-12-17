// Zero-Repack mmap Loader for Offline Calibrated Qwen4-35B-A3B Hyper-Connections QTIP
// (L=16, V=2, HYB-2048 1-KB SMEM LUT + Had-64 + Pure r16 — Exact `dense_qtip_tc_k` GPU Layout!)
//
// Covers ALL 162 Hyper-Connections matrices (339.74M params):
//   - 40 decoder layers (block 0..39):
//       Slot 0: HC_PROJ_ATTN_DOWN  [ 256, 8192]  layers.{l}.attn_hyper_connection.input_mix_weight_down.weight
//       Slot 1: HC_PROJ_ATTN_UP    [8192,  256]  layers.{l}.attn_hyper_connection.input_mix_weight_up.weight
//       Slot 2: HC_PROJ_MLP_DOWN   [ 256, 8192]  layers.{l}.mlp_hyper_connection.input_mix_weight_down.weight
//       Slot 3: HC_PROJ_MLP_UP     [8192,  256]  layers.{l}.mlp_hyper_connection.input_mix_weight_up.weight
//   - Final hyper_connection_mixer (block 40):
//       Slot 0: HC_PROJ_FINAL_DOWN [ 256, 8192]  hyper_connection_mixer.input_mix_weight_down.weight
//       Slot 1: HC_PROJ_FINAL_UP   [8192,  256]  hyper_connection_mixer.input_mix_weight_up.weight
//       Slot 2..3: unused (HC_PROJ_NONE)
//
// Exact GPU Tile Layout per projection [N, K] (100% identical to dense_qtip_loader.h & dense_qtip_tc_k!):
//   W_q:  [N/32, K/16, 2 * BITS_X2] uint4
//   W_rs: [N]                       __half (pure per-row FP16 scale)
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace q4_hc_qtip {

static inline void hc_qtip_drop_mapped_pages(const void* ptr, size_t len) {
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

static inline void hc_qtip_fadvise_drop_all(int fd) {
#if defined(__linux__)
    if (fd >= 0) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
    (void)fd;
#endif
}

static constexpr uint64_t QTIP_HC_MAGIC   = 0x5134484351544901ULL; // "Q4HCQTI\x01"
static constexpr uint32_t QTIP_HC_VERSION = 1u;

enum QtipHcProjKind : uint32_t {
    HC_PROJ_NONE       = 0u,
    HC_PROJ_ATTN_DOWN  = 1u,
    HC_PROJ_ATTN_UP    = 2u,
    HC_PROJ_MLP_DOWN   = 3u,
    HC_PROJ_MLP_UP     = 4u,
    HC_PROJ_FINAL_DOWN = 5u,
    HC_PROJ_FINAL_UP   = 6u,
};

enum QtipHcModeId : uint32_t {
    HC_MODE_CUSTOM = 0u,
    HC_MODE_ALL_K6 = 1u,
    HC_MODE_ALL_K5 = 2u,
    HC_MODE_MIXED  = 3u,
};

// Identical 32-byte entry layout to q36_qtip::QtipDenseProjEntry!
struct alignas(8) QtipHcProjEntry {
    uint64_t byte_offset;   // 16-byte aligned byte offset from start of file
    uint64_t byte_size;     // exact payload bytes = q_bytes + rs_bytes (0 if unused)
    uint32_t kind;          // QtipHcProjKind (0..6)
    uint32_t rows_N;        // 256 (down) or 8192 (up)
    uint32_t cols_K;        // 8192 (down) or 256 (up)
    uint32_t bits_x2;       // 4 (2.0b), 5 (2.5b), 6 (3.0b), 7 (3.5b), or 0 if unused
};
static_assert(sizeof(QtipHcProjEntry) == 32, "QtipHcProjEntry must be 32 bytes");

struct alignas(8) QtipHcFileHdr {
    uint64_t magic;                // QTIP_HC_MAGIC
    uint32_t version;              // 1
    uint32_t num_layers;           // 40
    uint32_t num_blocks;           // 41 (0..39 layers + 40=final_hc)
    uint32_t hc_count;             // 4
    uint32_t hc_hidden;            // 8192
    uint32_t hc_lowrank;           // 256
    uint32_t had_size;             // 64
    uint32_t lut_mode;             // 1 = HYB-2048
    uint32_t flags;                // bit0=1: LSB-first zero-init SHF.R, bit1=0: pure r16
    uint32_t mode_id;              // QtipHcModeId (1=all_k6, 2=all_k5, 3=mixed)
    uint64_t reserved[2];          // 0 (fixed header = 64 bytes)
    uint32_t lut_hyb2048[256];     // exact 1-KB canonical HYB-2048 packed __half2 LUT
    QtipHcProjEntry projs[41][4];  // 164 * 32 = 5,248 bytes
};
static_assert(sizeof(QtipHcFileHdr) == 64 + 1024 + 41 * 4 * 32,
              "QtipHcFileHdr size mismatch (expected 6336 bytes)");

class MappedHcQtipStore {
public:
    static constexpr size_t NUM_LAYERS = 40;
    static constexpr size_t NUM_BLOCKS = 41;
    static constexpr size_t MAX_SLOTS  = 4;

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

    ~MappedHcQtipStore() { close_file(); }

    bool open_file(const char* path) {
        close_file();
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(QtipHcFileHdr)) {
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

        if (hdr_.magic != QTIP_HC_MAGIC ||
            hdr_.version != QTIP_HC_VERSION ||
            hdr_.num_layers != NUM_LAYERS ||
            hdr_.num_blocks != NUM_BLOCKS ||
            hdr_.hc_count != 4u ||
            hdr_.hc_hidden != 8192u ||
            hdr_.hc_lowrank != 256u ||
            hdr_.had_size != 64u ||
            hdr_.lut_mode != 1u ||
            (hdr_.flags & 1u) == 0u) {
            close_file();
            return false;
        }

        for (int b = 0; b < static_cast<int>(NUM_BLOCKS); ++b) {
            const bool is_final = (b == 40);
            const uint32_t exp_kind[4] = {
                is_final ? static_cast<uint32_t>(HC_PROJ_FINAL_DOWN) : static_cast<uint32_t>(HC_PROJ_ATTN_DOWN),
                is_final ? static_cast<uint32_t>(HC_PROJ_FINAL_UP)   : static_cast<uint32_t>(HC_PROJ_ATTN_UP),
                is_final ? static_cast<uint32_t>(HC_PROJ_NONE)       : static_cast<uint32_t>(HC_PROJ_MLP_DOWN),
                is_final ? static_cast<uint32_t>(HC_PROJ_NONE)       : static_cast<uint32_t>(HC_PROJ_MLP_UP),
            };
            const uint32_t exp_N[4] = {256u, 8192u, is_final ? 0u : 256u, is_final ? 0u : 8192u};
            const uint32_t exp_K[4] = {8192u, 256u, is_final ? 0u : 8192u, is_final ? 0u : 256u};
            for (int s = 0; s < 4; ++s) {
                const auto& e = hdr_.projs[b][s];
                if (e.kind != exp_kind[s] || e.rows_N != exp_N[s] || e.cols_K != exp_K[s]) {
                    close_file();
                    return false;
                }
                if (e.kind == HC_PROJ_NONE) {
                    if (e.byte_size != 0 || e.bits_x2 != 0) { close_file(); return false; }
                    continue;
                }
                if (e.bits_x2 < 4u || e.bits_x2 > 7u) { close_file(); return false; }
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
            hc_qtip_drop_mapped_pages(base_, size_);
            ::munmap(const_cast<uint8_t*>(base_), size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            hc_qtip_fadvise_drop_all(fd_);
            ::close(fd_);
            fd_ = -1;
        }
        size_ = 0;
    }

    const QtipHcFileHdr& header() const { return hdr_; }
    const uint32_t* lut_hyb2048() const { return hdr_.lut_hyb2048; }

    const QtipHcProjEntry* proj_entry(int block_idx, int slot) const {
        if (!base_ || block_idx < 0 || block_idx >= static_cast<int>(NUM_BLOCKS) || slot < 0 || slot >= 4) return nullptr;
        const auto& e = hdr_.projs[block_idx][slot];
        return (e.kind != HC_PROJ_NONE) ? &e : nullptr;
    }

    uint32_t proj_bits_x2(int block_idx, int slot) const {
        const auto* e = proj_entry(block_idx, slot);
        return e ? e->bits_x2 : 0u;
    }

    bool load_proj(int block_idx, int slot, uint4* dst_q, __half* dst_rs) const {
        const auto* e = proj_entry(block_idx, slot);
        if (!e) return false;
        const size_t q_bytes = expected_proj_q_bytes(e->rows_N, e->cols_K, e->bits_x2);
        const size_t rs_bytes = expected_proj_rs_bytes(e->rows_N);
        const uint8_t* p = base_ + e->byte_offset;
        if (dst_q) std::memcpy(dst_q, p, q_bytes);
        if (dst_rs) std::memcpy(dst_rs, p + q_bytes, rs_bytes);
        if (dst_q) hc_qtip_drop_mapped_pages(p, q_bytes);
        if (dst_rs) hc_qtip_drop_mapped_pages(p + q_bytes, rs_bytes);
        return true;
    }

    // Convenience wrappers (layer 0..39 for attn/mlp; final mixer at block 40)
    bool load_attn_down(int l, uint4* q, __half* rs) const { return load_proj(l, 0, q, rs); }
    bool load_attn_up  (int l, uint4* q, __half* rs) const { return load_proj(l, 1, q, rs); }
    bool load_mlp_down (int l, uint4* q, __half* rs) const { return load_proj(l, 2, q, rs); }
    bool load_mlp_up   (int l, uint4* q, __half* rs) const { return load_proj(l, 3, q, rs); }
    bool load_final_down(uint4* q, __half* rs)       const { return load_proj(40, 0, q, rs); }
    bool load_final_up  (uint4* q, __half* rs)       const { return load_proj(40, 1, q, rs); }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    QtipHcFileHdr hdr_{};
};

} // namespace q4_hc_qtip
