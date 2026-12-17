// Zero-Repack Multi-TP (TP=1, TP=2, TP=3) mmap Loader for Offline Calibrated
// QTIP L=16, V=2, HYB-2048 (1-KB SMEM LUT) + Had-64 MoE Checkpoints (W13 & W2)
//
// Supports heterogeneous per-layer bitrates (BITS_X2 in {4=2.0b, 5=2.5b, 6=3.0b, 7=3.5b})
// and pure per-row FP16 scaling (r16: ZERO inner-loop scale loads/muls!).
//
// Exact TP Sliceability (Zero Repacking, Pure memcpy!):
//   - W13 (gate_up_proj): slices along n_blk = I_o/16 .. (I_o+I_r)/16
//       TP=1: I_r=512 (32 blks)
//       TP=2: I_r=256 (16+16 blks)
//       TP=3: I_r=176/176/160 (11+11+10 blks) OR 192/160/160 (12+10+10 blks) OR 192/192/128 (12+12+8 blks)
//       Layout per expert e:
//         W13_q:  [256, n_blks=32, 128(k16), 2*BITS_X2] uint4  (tile0=gate[16x16], tile1=up[16x16])
//         W13_rs: [256, n_blks=32, 32]                  __half (0..15=gate row_sc, 16..31=up row_sc)
//   - W2  (down_proj): slices along k16 = I_o/16 .. (I_o+I_r)/16 (Had-64 requires I_o, I_r % 64 == 0!)
//       TP=1: I_r=512 (32 k16 = 8 Had-64)
//       TP=2: I_r=256 (16+16 k16 = 4+4 Had-64)
//       TP=3: I_r=192/192/128 (12+12+8 k16 = 3+3+2 Had-64)
//       Layout per expert e:
//         W2_q:   [256, 64(h_blk), 32(k16), 2*BITS_X2] uint4  (tile0=rows 0..15, tile1=rows 16..31)
//         W2_rs:  [256, 2048]                          __half (per-row FP16 scale, multiplied ONCE in epilogue)
#pragma once
#include "per_expert_qtip.cuh"

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace q36_qtip {

static constexpr uint64_t QTIP_MOE_MAGIC = 0x5133365154495001ULL; // "Q36QTIP\x01"
static constexpr uint32_t QTIP_MOE_VERSION = 1;
static constexpr uint32_t QTIP_KIND_W13 = 1;
static constexpr uint32_t QTIP_KIND_W2  = 2;

struct alignas(8) QtipLayerEntry {
    uint64_t byte_offset;    // byte offset from start of file to layer payload
    uint64_t byte_size;      // total bytes of this layer payload (routed + shared)
    uint32_t bits_x2;        // 4 (2.0b), 5 (2.5b), 6 (3.0b), 7 (3.5b)
    uint32_t flags;          // bit0=1: Had-64, bit1=0: r16 pure per-row FP16
};
static_assert(sizeof(QtipLayerEntry) == 24, "QtipLayerEntry must be 24 bytes");

struct alignas(8) QtipMoeFileHdr {
    uint64_t magic;                // QTIP_MOE_MAGIC
    uint32_t version;              // 1
    uint32_t kind;                 // QTIP_KIND_W13 (1) or QTIP_KIND_W2 (2)
    uint32_t num_layers;           // 40
    uint32_t num_routed;           // 256
    uint32_t num_shared;           // 1
    uint32_t moe_I;                // 512
    uint32_t hidden_size;          // 2048
    uint32_t had_size;             // 64
    uint32_t lut_mode;             // 1 = HYB-2048 (256-entry upper-tri __half2 + 2 signs + swap)
    uint32_t flags;                // bit0=1: LSB-first zero-init SHF.R layout
    uint64_t reserved[2];          // 0 (fixed header = 64 bytes)
    uint32_t lut_hyb2048[256];     // exact 1-KB canonical HYB-2048 packed __half2 LUT!
    QtipLayerEntry layers[40];     // per-layer offset/size/bits_x2 table (960 bytes)
};
static_assert(sizeof(QtipMoeFileHdr) == 64 + 1024 + 960, "QtipMoeFileHdr size mismatch (expected 2048 bytes)");

class MappedQtipMoeStore {
public:
    ~MappedQtipMoeStore() { close_file(); }

    bool open_file(const char* path, uint32_t expected_kind, bool require_floor25b = false, bool allow_v2 = false) {
        close_file();
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(QtipMoeFileHdr))) {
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
        ::madvise(const_cast<uint8_t*>(base_), size_, MADV_SEQUENTIAL);
        std::memcpy(&hdr_, base_, sizeof(hdr_));
        if (is_indexed()) {
            if (allow_v2 && per_expert_qtip::validate(hdr_, base_, size_, expected_kind)) return true;
            close_file();
            return false;
        }
        if (hdr_.magic != QTIP_MOE_MAGIC || hdr_.version != QTIP_MOE_VERSION ||
            hdr_.kind != expected_kind || hdr_.num_layers != 40 || hdr_.num_routed != 256) {
            close_file();
            return false;
        }
        for (uint32_t l = 0; l < hdr_.num_layers; ++l) {
            const auto& e = hdr_.layers[l];
            if (e.bits_x2 < 3 || e.bits_x2 > 7) {
                close_file();
                return false;
            }
            // V7 WT16 RCO-Safe-Floor25b quality gate: no layer may fall to the
            // 2.0-bit (bits_x2==4) trellis rung on the certified trunk.
            if (require_floor25b && e.bits_x2 < 5) {
                fprintf(stderr, "[qtip-moe] FATAL: %s layer %u is %.2f-bit < 2.5-bit RCO-Safe-Floor25b minimum\n",
                        path, l, static_cast<double>(e.bits_x2) * 0.5);
                close_file();
                return false;
            }
            const size_t min_bytes = (expected_kind == QTIP_KIND_W13)
                ? expected_w13_layer_bytes(e.bits_x2)
                : expected_w2_layer_bytes(e.bits_x2);
            if (e.byte_size < min_bytes || e.byte_offset + e.byte_size > size_) {
                close_file();
                return false;
            }
        }
        return true;
    }

    static constexpr size_t expected_w13_layer_bytes(uint32_t bits_x2) {
        const size_t u4_pair = static_cast<size_t>(2u * bits_x2);
        const size_t q_bytes  = 257ull * 32ull * 128ull * u4_pair * sizeof(uint4);
        const size_t rs_bytes = 257ull * 32ull * 32ull * sizeof(__half);
        return q_bytes + rs_bytes;
    }

    static constexpr size_t expected_w2_layer_bytes(uint32_t bits_x2) {
        const size_t u4_pair = static_cast<size_t>(2u * bits_x2);
        const size_t q_bytes  = 257ull * 64ull * 32ull * u4_pair * sizeof(uint4);
        const size_t rs_bytes = 257ull * 2048ull * sizeof(__half);
        return q_bytes + rs_bytes;
    }

    void close_file() {
        if (base_) { ::munmap(const_cast<uint8_t*>(base_), size_); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        size_ = 0;
    }

    bool is_indexed() const { return hdr_.version == per_expert_qtip::version; }
    size_t routed_size_u4(int l, size_t v1_size, int moe_inter = 512) const {
        return is_indexed() ? per_expert_qtip::routed_slice_u4(hdr_, l, moe_inter) : v1_size;
    }

    uint32_t layer_bits_x2(int layer_idx) const {
        return (layer_idx >= 0 && layer_idx < 40) ? hdr_.layers[layer_idx].bits_x2 : 0u;
    }

    const uint32_t* lut_hyb2048() const { return hdr_.lut_hyb2048; }
    const QtipMoeFileHdr& header() const { return hdr_; }

    // Load W13 layer slice [I_o .. I_o + I_r) directly into host buffers (TP=1/2/3 zero-repack!):
    //   dst_routed_q:  [256, n_blks, 128, 2 * bits_x2] uint4
    //   dst_routed_rs: [256, n_blks, 32]               __half
    //   dst_shared_q:  [n_blks, 128, 2 * bits_x2]      uint4  (optional)
    //   dst_shared_rs: [n_blks, 32]                    __half (optional)
    bool load_w13_layer_slice(
        int layer_idx, int I_o, int I_r,
        uint4* dst_routed_q, __half* dst_routed_rs,
        uint4* dst_shared_q = nullptr, __half* dst_shared_rs = nullptr
    ) const {
        if (!base_ || hdr_.kind != QTIP_KIND_W13 || layer_idx < 0 || layer_idx >= 40) return false;
        if ((I_o & 15) != 0 || (I_r & 15) != 0 || I_o < 0 || I_o + I_r > 512) return false;

        if (is_indexed()) return per_expert_qtip::copy_tp1(hdr_, base_, layer_idx, I_o, I_r,
                    dst_routed_q, dst_routed_rs, dst_shared_q, dst_shared_rs);
        const auto& ent = hdr_.layers[layer_idx];
        const size_t u4_pair = static_cast<size_t>(2u * ent.bits_x2);
        const size_t q_per_blk = 128ull * u4_pair;        // uint4s per n_blk
        constexpr size_t RS_PER_BLK = 32ull;              // __halfs per n_blk
        constexpr size_t N_BLKS_FULL = 32ull;
        const size_t blk_o = static_cast<size_t>(I_o >> 4);
        const size_t n_blks = static_cast<size_t>(I_r >> 4);

        const uint8_t* p = base_ + ent.byte_offset;
        const uint4*  src_rq  = reinterpret_cast<const uint4*>(p);  p += 256ull * N_BLKS_FULL * q_per_blk * sizeof(uint4);
        const __half* src_rrs = reinterpret_cast<const __half*>(p); p += 256ull * N_BLKS_FULL * RS_PER_BLK * sizeof(__half);
        const uint4*  src_sq  = reinterpret_cast<const uint4*>(p);  p += N_BLKS_FULL * q_per_blk * sizeof(uint4);
        const __half* src_srs = reinterpret_cast<const __half*>(p);

        if (n_blks == N_BLKS_FULL && blk_o == 0) {
            std::memcpy(dst_routed_q,  src_rq,  256ull * N_BLKS_FULL * q_per_blk * sizeof(uint4));
            std::memcpy(dst_routed_rs, src_rrs, 256ull * N_BLKS_FULL * RS_PER_BLK * sizeof(__half));
        } else {
            for (size_t e = 0; e < 256; ++e) {
                std::memcpy(dst_routed_q + e * n_blks * q_per_blk,
                            src_rq + (e * N_BLKS_FULL + blk_o) * q_per_blk,
                            n_blks * q_per_blk * sizeof(uint4));
                std::memcpy(dst_routed_rs + e * n_blks * RS_PER_BLK,
                            src_rrs + (e * N_BLKS_FULL + blk_o) * RS_PER_BLK,
                            n_blks * RS_PER_BLK * sizeof(__half));
            }
        }
        if (dst_shared_q)  std::memcpy(dst_shared_q,  src_sq  + blk_o * q_per_blk,  n_blks * q_per_blk  * sizeof(uint4));
        if (dst_shared_rs) std::memcpy(dst_shared_rs, src_srs + blk_o * RS_PER_BLK, n_blks * RS_PER_BLK * sizeof(__half));
        return true;
    }

    // Load W2 layer slice [I_o .. I_o + I_r) directly into host buffers (TP=1/2/3 Had-64 aligned!):
    //   dst_routed_q:  [256, 64(h_blk), G_DOWN, 2 * bits_x2] uint4
    //   dst_routed_rs: [256, 2048]                           __half
    //   dst_shared_q:  [64(h_blk), G_DOWN, 2 * bits_x2]      uint4  (optional)
    //   dst_shared_rs: [2048]                                __half (optional)
    bool load_w2_layer_slice(
        int layer_idx, int I_o, int I_r,
        uint4* dst_routed_q, __half* dst_routed_rs,
        uint4* dst_shared_q = nullptr, __half* dst_shared_rs = nullptr
    ) const {
        if (!base_ || hdr_.kind != QTIP_KIND_W2 || layer_idx < 0 || layer_idx >= 40) return false;
        if ((I_o & 63) != 0 || (I_r & 63) != 0 || I_o < 0 || I_o + I_r > 512) return false;

        if (is_indexed()) return per_expert_qtip::copy_tp1(hdr_, base_, layer_idx, I_o, I_r,
                    dst_routed_q, dst_routed_rs, dst_shared_q, dst_shared_rs);
        const auto& ent = hdr_.layers[layer_idx];
        const size_t u4_pair = static_cast<size_t>(2u * ent.bits_x2);
        constexpr size_t G_FULL = 32ull;
        const size_t g_o = static_cast<size_t>(I_o >> 4);
        const size_t g_down = static_cast<size_t>(I_r >> 4);

        const uint8_t* p = base_ + ent.byte_offset;
        const uint4*  src_rq  = reinterpret_cast<const uint4*>(p);  p += 256ull * 64ull * G_FULL * u4_pair * sizeof(uint4);
        const __half* src_rrs = reinterpret_cast<const __half*>(p); p += 256ull * 2048ull * sizeof(__half);
        const uint4*  src_sq  = reinterpret_cast<const uint4*>(p);  p += 64ull * G_FULL * u4_pair * sizeof(uint4);
        const __half* src_srs = reinterpret_cast<const __half*>(p);

        if (g_down == G_FULL && g_o == 0) {
            std::memcpy(dst_routed_q, src_rq, 256ull * 64ull * G_FULL * u4_pair * sizeof(uint4));
        } else {
            for (size_t eh = 0; eh < 256ull * 64ull; ++eh) {
                std::memcpy(dst_routed_q + eh * g_down * u4_pair,
                            src_rq + (eh * G_FULL + g_o) * u4_pair,
                            g_down * u4_pair * sizeof(uint4));
            }
        }
        std::memcpy(dst_routed_rs, src_rrs, 256ull * 2048ull * sizeof(__half));

        if (dst_shared_q) {
            if (g_down == G_FULL && g_o == 0) {
                std::memcpy(dst_shared_q, src_sq, 64ull * G_FULL * u4_pair * sizeof(uint4));
            } else {
                for (size_t hb = 0; hb < 64ull; ++hb) {
                    std::memcpy(dst_shared_q + hb * g_down * u4_pair,
                                src_sq + (hb * G_FULL + g_o) * u4_pair,
                                g_down * u4_pair * sizeof(uint4));
                }
            }
        }
        if (dst_shared_rs) std::memcpy(dst_shared_rs, src_srs, 2048ull * sizeof(__half));
        return true;
    }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    QtipMoeFileHdr hdr_{};
};

} // namespace q36_qtip
