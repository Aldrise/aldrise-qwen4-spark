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

namespace per_expert_qtip {
constexpr unsigned version = 2, experts = 256, index_bytes = experts * sizeof(uint32_t);
constexpr unsigned dispatch_tag = 8; // internal template selector ONLY, never a bitwidth
constexpr size_t unit(unsigned kind) { return kind == 1 ? 8192 : 4096; } // uint4 per K
constexpr size_t rs(unsigned kind) { return kind == 1 ? 2048 : 4096; }   // bytes per expert

template<class Header>
inline size_t routed_u4(const Header& h, unsigned l) {
    return (h.layers[l].byte_size - 257 * rs(h.kind)) / sizeof(uint4) - 7 * unit(h.kind);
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
    if (start || width != 512 || l < 0 || l >= 40 || !rq || !rr) return false;
    const auto* p = base + h.layers[l].byte_offset;
    const size_t q = routed_u4(h, l)*sizeof(uint4), r = rs(h.kind), s = 7*unit(h.kind)*sizeof(uint4);
    std::memcpy(rq, p, q);
    std::memcpy(rr, p+q, 256*r);
    if (sq) std::memcpy(sq, p+q+256*r, s);
    if (sr) std::memcpy(sr, p+q+256*r+s, r);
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
