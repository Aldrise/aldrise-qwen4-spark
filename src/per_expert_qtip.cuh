// SPDX-License-Identifier: Apache-2.0
// Wave 22 TP1. Keep the existing layer table and shared K7 payload.
// Each routed Q slab starts with 256 little-endian 32-bit descriptors.
// Bits 2:0 hold K, bits 31:3 hold the offset in uint4s after this table.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace per_expert_qtip {
constexpr unsigned version = 2, experts = 256, index_bytes = experts * sizeof(uint32_t);
constexpr unsigned dispatch_tag = 8; // internal template selector ONLY, never a bitwidth
constexpr size_t unit(unsigned kind) { return kind == 1 ? 8192 : 4096; } // uint4 per K
constexpr size_t rs(unsigned kind) { return kind == 1 ? 2048 : 4096; }   // bytes per expert

template<class Header>
inline size_t routed_u4(const Header& h, unsigned l) {
    return (h.layers[l].byte_size - 257 * rs(h.kind)) / sizeof(uint4) - 7 * unit(h.kind);
}

template<class Header>
inline size_t routed_slice_u4(const Header& h, unsigned l, int width) {
    const size_t full = routed_u4(h, l);
    if (width == 512) return full;
    const size_t index_u4 = index_bytes / sizeof(uint4);
    if (width <= 0) return index_u4;
    const size_t payload_u4 = full - index_u4;
    return index_u4 + (payload_u4 / 32) * static_cast<size_t>(width >> 4);
}

// Check every extent before reading the index or scales. Header is QtipMoeFileHdr
// from qtip_moe_loader.h. The caller retains its mmap and validates the LUT.
template<class Header>
inline bool validate(const Header& h, const uint8_t* base, size_t bytes, unsigned kind) {
    static_assert(sizeof(Header) == 2048 && sizeof(uint4) == 16);
    if (!base || bytes < sizeof(h) || h.magic != 0x5133365154495001ULL ||
        h.version != version || (kind != 1 && kind != 2) || h.kind != kind ||
        h.num_layers != 40 || h.num_routed != experts || h.num_shared != 1 ||
        h.moe_I != 512 || h.hidden_size != 2048 || h.had_size != 64 ||
        h.lut_mode != 1 || h.flags != 1 || h.reserved[0] || h.reserved[1]) return false;
    size_t pos = sizeof(h);
    for (unsigned l = 0; l < 40; ++l) {
        const auto& a = h.layers[l];
        if (a.byte_offset != pos || a.byte_size < index_bytes || a.byte_size > bytes-pos ||
            a.bits_x2 != 7 || a.flags != 1) return false;
        const auto* p = base + pos;
        uint32_t off = 0, counts[3] = {};
        for (unsigned e = 0; e < experts; ++e) {
            uint32_t d;
            std::memcpy(&d, p + 4*e, 4);
            const unsigned k = d & 7u;
            if (k < 5 || (d >> 3) != off) return false;
            ++counts[k-5];
            off += unit(kind)*k;
        }
        if (a.byte_size != index_bytes + (off + 7*unit(kind))*sizeof(uint4) + 257*rs(kind)) return false;
        const auto* scales = p + index_bytes + off*sizeof(uint4);
        for (unsigned e = 0; e <= experts; ++e) {
            const auto* q = scales + e*rs(kind) + (e == experts ? 7*unit(kind)*sizeof(uint4) : 0);
            for (unsigned i = 0; i < rs(kind); i += 2) {
                uint16_t b;
                std::memcpy(&b, q+i, 2);
                if (!b || b >= 0x7c00u) return false; // positive, finite half
            }
        }
        std::fprintf(stderr,"[W22_INDEX] kind=%u layer=%u K5=%u K6=%u K7=%u routed_u4=%u\n",
                     kind,l,counts[0],counts[1],counts[2],off);
        pos += a.byte_size;
    }
    return pos == bytes;
}

template<class Header>
inline bool copy_tp1(const Header& h, const uint8_t* base, int l, int start, int width,
                     void* rq, void* rr, void* sq, void* sr) {
    if (l < 0 || l >= 40 || !rq || !rr) return false;
    const auto* p = base + h.layers[l].byte_offset;
    const unsigned kind = h.kind;
    const size_t index_u4 = index_bytes / sizeof(uint4);
    const size_t full_q_u4 = routed_u4(h, l);
    const size_t q = full_q_u4 * sizeof(uint4), r = rs(kind), s = 7 * unit(kind) * sizeof(uint4);
    if (start == 0 && width == 512) {
        std::memcpy(rq, p, q);
        std::memcpy(rr, p+q, 256*r);
        if (sq) std::memcpy(sq, p+q+256*r, s);
        if (sr) std::memcpy(sr, p+q+256*r+s, r);
        return true;
    }
    if (start < 0 || width <= 0 || start + width > 512) return false;
    if ((start & 15) != 0 || (width & 15) != 0) return false;
    if (kind == 2 && ((start & 63) != 0 || (width & 63) != 0)) return false;
    if (kind != 1 && kind != 2) return false;

    const uint4* src_routed = reinterpret_cast<const uint4*>(p) + index_u4;
    const uint4* shared_q_src = reinterpret_cast<const uint4*>(p + q + 256 * r);
    const uint8_t* rr_src = p + q;
    const uint8_t* shared_rs_src = p + q + 256 * r + s;
    uint32_t* dst_desc = reinterpret_cast<uint32_t*>(rq);
    uint4* dst_q = reinterpret_cast<uint4*>(rq) + index_u4;
    const size_t blk_o = static_cast<size_t>(start >> 4);
    const size_t n_blks = static_cast<size_t>(width >> 4);
    uint32_t dst_off = 0;
    for (unsigned e = 0; e < experts; ++e) {
        uint32_t d;
        std::memcpy(&d, p + 4 * e, 4);
        const unsigned k = d & 7u;
        const size_t src_off = static_cast<size_t>(d >> 3);
        uint4* dst_e = dst_q + dst_off;
        if (kind == 1) {
            const size_t slice_unit = n_blks * 256ull;
            std::memcpy(dst_e,
                        src_routed + src_off + blk_o * 256ull * k,
                        n_blks * 256ull * k * sizeof(uint4));
            std::memcpy(reinterpret_cast<__half*>(rr) + e * n_blks * 32ull,
                        reinterpret_cast<const __half*>(rr_src) + e * 1024ull + blk_o * 32ull,
                        n_blks * 32ull * sizeof(__half));
            dst_desc[e] = (dst_off << 3) | k;
            dst_off += static_cast<uint32_t>(slice_unit * k);
        } else {
            const size_t slice_unit = 64ull * n_blks * 2ull;
            const uint4* src_e = src_routed + src_off;
            for (size_t hb = 0; hb < 64ull; ++hb) {
                std::memcpy(dst_e + hb * n_blks * 2ull * k,
                            src_e + (hb * 32ull + blk_o) * 2ull * k,
                            n_blks * 2ull * k * sizeof(uint4));
            }
            dst_desc[e] = (dst_off << 3) | k;
            dst_off += static_cast<uint32_t>(slice_unit * k);
        }
    }
    if (kind == 1) {
        if (sq) std::memcpy(sq, shared_q_src + blk_o * 256ull * 7ull, n_blks * 256ull * 7ull * sizeof(uint4));
        if (sr) std::memcpy(sr, reinterpret_cast<const __half*>(shared_rs_src) + blk_o * 32ull, n_blks * 32ull * sizeof(__half));
    } else {
        std::memcpy(rr, rr_src, 256ull * 2048ull * sizeof(__half));
        if (sq) {
            uint4* dsq = reinterpret_cast<uint4*>(sq);
            for (size_t hb = 0; hb < 64ull; ++hb) {
                std::memcpy(dsq + hb * n_blks * 14ull,
                            shared_q_src + (hb * 32ull + blk_o) * 14ull,
                            n_blks * 14ull * sizeof(uint4));
            }
        }
        if (sr) std::memcpy(sr, shared_rs_src, 2048ull * sizeof(__half));
    }
    return true;
}

#ifdef __CUDACC__
template<unsigned K> struct Width { static constexpr int value = K; };

// Call only after active-list bounds checks and the router's PDL wait.
// The entire CTA observes the same e. One branch outside the trellis loops.
template<int Tag, class F>
__device__ __forceinline__ void dispatch(const uint4* slab, int e, int static_stride, F&& run) {
    if constexpr (Tag == dispatch_tag) {
        const uint32_t d = reinterpret_cast<const uint32_t*>(slab)[e];
        const uint4* q = slab + index_bytes/sizeof(uint4) + (d >> 3);
        switch (d & 7u) {
            case 5: run(Width<5>{}, q); break;
            case 6: run(Width<6>{}, q); break;
            case 7: run(Width<7>{}, q); break;
            default: __trap();
        }
    } else {
        static_assert(Tag >= 3 && Tag <= 7);
        run(Width<Tag>{}, slab + int64_t(e)*static_stride*Tag);
    }
}
#endif
} // namespace per_expert_qtip
