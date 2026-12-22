// Q4 Elastic VMM KV Allocator
//
// Reserves one contiguous virtual address range per KV buffer (K and V) via the
// CUDA Driver API VMM (cuMemAddressReserve), then lazily backs only the virtual
// 2 MiB pages that actually contain live tokens with physical allocations
// (cuMemCreate + cuMemMap + cuMemSetAccess).
//
// The virtual layout is intentionally IDENTICAL to the historical cudaMalloc
// layout used by the attention kernels:
//
//     [SB, num_attn_slots, max_ctx, attn_kv_dim]
//
// so no kernel / offset arithmetic changes are required.  Per (slot, layer)
// slice the stride is max_ctx * attn_kv_dim * elem_bytes; a slot is
// num_attn_slots * that.  The page bitmap is global per buffer because a 2 MiB
// page may straddle a layer (or even a slot) boundary.
//
// This header is self-contained so tests/test_vmm_kv.cu can exercise the exact
// same allocator used by src/q4_engine.cu.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct Q4ElasticVmmKv {
    bool        active      = false;
    int         device      = 0;
    int         sb          = 0;
    int         n_layers    = 0;
    int         max_ctx     = 0;
    int         kv_dim      = 0;
    size_t      elem_bytes  = 1;
    size_t      row_bytes   = 0;   // kv_dim * elem_bytes
    size_t      layer_bytes = 0;   // max_ctx * row_bytes
    size_t      slot_bytes  = 0;   // n_layers * layer_bytes
    size_t      total_bytes = 0;   // sb * slot_bytes (exact, unaligned)
    size_t      reserve_bytes = 0; // round_up(total_bytes, gran)
    size_t      gran        = 2ull * 1024 * 1024;
    size_t      n_pages     = 0;

    CUdeviceptr va_k = 0;
    CUdeviceptr va_v = 0;
    std::vector<CUmemGenericAllocationHandle> h_k;
    std::vector<CUmemGenericAllocationHandle> h_v;
    std::vector<uint8_t> mapped_k;
    std::vector<uint8_t> mapped_v;
    std::vector<int>     mapped_pos; // per-slot mapped token prefix

    CUmemAllocationProp prop{};
    CUmemAccessDesc     access{};
    cudaStream_t        zero_stream = nullptr;

    static size_t align_up(size_t x, size_t a) { return ((x + a - 1) / a) * a; }

    static void log_cu(const char* what, CUresult r) {
        const char* name = "?";
        const char* text = "?";
        cuGetErrorName(r, &name);
        cuGetErrorString(r, &text);
        std::fprintf(stderr, "[q4_vmm] %s failed: %s (%s)\n", what, name, text);
    }

    size_t mapped_bytes_one(const std::vector<uint8_t>& m) const {
        size_t n = 0;
        for (uint8_t b : m) n += (b ? 1u : 0u);
        return n * gran;
    }
    size_t mapped_bytes() const {
        return mapped_bytes_one(mapped_k) + mapped_bytes_one(mapped_v);
    }
    size_t virtual_bytes() const { return 2ull * total_bytes; }

    int mapped_tokens(int slot_id) const {
        if (slot_id < 0 || slot_id >= static_cast<int>(mapped_pos.size())) return 0;
        return mapped_pos[static_cast<size_t>(slot_id)];
    }

    bool init(int dev, int num_slots, int num_layers, int ctx, int dim, size_t elem,
              cudaStream_t stream, int initial_slots = 1, int initial_tokens = 16384) {
        destroy();
        if (num_slots <= 0 || num_layers <= 0 || ctx <= 0 || dim <= 0) return false;

        CUresult r = cuInit(0);
        if (r != CUDA_SUCCESS) { log_cu("cuInit", r); return false; }

        device     = dev;
        sb         = num_slots;
        n_layers   = num_layers;
        max_ctx    = ctx;
        kv_dim     = dim;
        elem_bytes = elem;
        zero_stream = stream;
        row_bytes   = static_cast<size_t>(kv_dim) * elem_bytes;
        layer_bytes = static_cast<size_t>(max_ctx) * row_bytes;
        slot_bytes  = static_cast<size_t>(n_layers) * layer_bytes;
        total_bytes = static_cast<size_t>(sb) * slot_bytes;

        CUmemAllocationProp p{};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.id = device;
        r = cuMemGetAllocationGranularity(&gran, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (r != CUDA_SUCCESS) { log_cu("cuMemGetAllocationGranularity", r); destroy(); return false; }

        reserve_bytes = align_up(total_bytes, gran);
        n_pages = reserve_bytes / gran;
        prop = p;
        access = CUmemAccessDesc{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        r = cuMemAddressReserve(&va_k, reserve_bytes, 0, 0, 0);
        if (r != CUDA_SUCCESS) { log_cu("cuMemAddressReserve(K)", r); destroy(); return false; }
        r = cuMemAddressReserve(&va_v, reserve_bytes, 0, 0, 0);
        if (r != CUDA_SUCCESS) { log_cu("cuMemAddressReserve(V)", r); destroy(); return false; }

        h_k.assign(n_pages, 0);
        h_v.assign(n_pages, 0);
        mapped_k.assign(n_pages, 0);
        mapped_v.assign(n_pages, 0);
        mapped_pos.assign(static_cast<size_t>(sb), 0);

        active = true;
        const int n_init = std::max(0, std::min(initial_slots, sb));
        const int tok_init = std::min(max_ctx, std::max(0, initial_tokens));
        for (int s = 0; s < n_init; ++s) {
            if (!ensure_slot_pos_mapped(s, tok_init)) { destroy(); return false; }
        }
        return true;
    }

    bool map_page(CUdeviceptr base, std::vector<CUmemGenericAllocationHandle>& handles,
                  std::vector<uint8_t>& mapped, size_t p, const char* tag) {
        CUmemGenericAllocationHandle h = 0;
        CUresult r = cuMemCreate(&h, gran, &prop, 0);
        if (r != CUDA_SUCCESS) { log_cu("cuMemCreate", r); return false; }
        r = cuMemMap(base + static_cast<CUdeviceptr>(p * gran), gran, 0, h, 0);
        if (r != CUDA_SUCCESS) { log_cu("cuMemMap", r); cuMemRelease(h); return false; }
        r = cuMemSetAccess(base + static_cast<CUdeviceptr>(p * gran), gran, &access, 1);
        if (r != CUDA_SUCCESS) {
            log_cu("cuMemSetAccess", r);
            cuMemUnmap(base + static_cast<CUdeviceptr>(p * gran), gran);
            cuMemRelease(h);
            return false;
        }
        handles[p] = h;
        mapped[p] = 1;
        if (zero_stream) {
            r = cuMemsetD8Async(base + static_cast<CUdeviceptr>(p * gran), 0, gran,
                                reinterpret_cast<CUstream>(zero_stream));
        } else {
            r = cuMemsetD8(base + static_cast<CUdeviceptr>(p * gran), 0, gran);
        }
        if (r != CUDA_SUCCESS) {
            log_cu("cuMemsetD8(page zero)", r);
            cuMemUnmap(base + static_cast<CUdeviceptr>(p * gran), gran);
            cuMemRelease(h);
            handles[p] = 0;
            mapped[p] = 0;
            (void)tag;
            return false;
        }
        return true;
    }

    // Map every 2 MiB page that covers tokens [0, end_pos) for all
    // (slot, attn_layer) slices.  Host-only O(num_layers + new_pages) fast path
    // when the slot prefix is already mapped.
    bool ensure_slot_pos_mapped(int slot_id, int end_pos) {
        if (!active) return true;
        if (slot_id < 0 || slot_id >= sb) return false;
        // Match the engine's startup policy: a touched slot always keeps at
        // least the first 16K tokens resident (avoids page-map churn for short
        // utility prompts and lets reset_kv_slot memset a stable prefix).
        const int floor_pos = std::min(max_ctx, 16384);
        end_pos = std::min(max_ctx, std::max(end_pos, floor_pos));
        if (end_pos <= mapped_pos[static_cast<size_t>(slot_id)]) return true;
        if (end_pos <= 0) return true;

        const size_t slot_off = static_cast<size_t>(slot_id) * slot_bytes;
        for (int a = 0; a < n_layers; ++a) {
            const size_t off0 = slot_off + static_cast<size_t>(a) * layer_bytes;
            const size_t off1 = off0 + static_cast<size_t>(end_pos) * row_bytes;
            const size_t p0 = off0 / gran;
            const size_t p1 = (off1 - 1) / gran;
            for (size_t p = p0; p <= p1; ++p) {
                if (!mapped_k[p] && !map_page(va_k, h_k, mapped_k, p, "K")) return false;
                if (!mapped_v[p] && !map_page(va_v, h_v, mapped_v, p, "V")) return false;
            }
        }
        mapped_pos[static_cast<size_t>(slot_id)] = end_pos;
        return true;
    }

    // Give back the physical pages of one slot beyond keep_pos (never below the
    // 16K floor of ensure_slot_pos_mapped).  A page is released only when it
    // lies wholly inside this slot's slice of one layer and wholly at or after
    // keep_pos, so no other (slot, layer) slice and no kept token can lose its
    // backing.  The virtual range stays reserved: the kernels' offsets do not
    // change, and ensure_slot_pos_mapped maps fresh zeroed pages on the next
    // growth.  The caller must make sure no work in flight touches the slot
    // beyond keep_pos (synchronize the device first).  Returns bytes released.
    size_t trim_slot(int slot_id, int keep_pos) {
        if (!active || slot_id < 0 || slot_id >= sb) return 0;
        const int floor_pos = std::min(max_ctx, 16384);
        keep_pos = std::min(max_ctx, std::max(keep_pos, floor_pos));
        const int cur = mapped_pos[static_cast<size_t>(slot_id)];
        if (cur <= keep_pos) return 0;
        size_t freed = 0;
        const size_t slot_off = static_cast<size_t>(slot_id) * slot_bytes;
        for (int a = 0; a < n_layers; ++a) {
            const size_t off0 = slot_off + static_cast<size_t>(a) * layer_bytes;
            const size_t keep_end = off0 + static_cast<size_t>(keep_pos) * row_bytes;
            const size_t slice_end = off0 + layer_bytes;
            const size_t used_end = off0 + static_cast<size_t>(cur) * row_bytes;
            const size_t p_lo = (keep_end + gran - 1) / gran;      // first page wholly at/after keep_pos
            const size_t p_hi = std::min(slice_end / gran,          // pages wholly inside the slice
                                         (used_end + gran - 1) / gran);
            for (size_t p = p_lo; p < p_hi && p < n_pages; ++p) {
                freed += release_page(va_k, h_k, mapped_k, p, "K");
                freed += release_page(va_v, h_v, mapped_v, p, "V");
            }
        }
        mapped_pos[static_cast<size_t>(slot_id)] = keep_pos;
        return freed;
    }

    // One page of trim_slot.  Returns the bytes given back.  A page whose
    // unmap fails stays mapped with its handle (still backed, so a later
    // growth skips it instead of mapping over it; destroy() unmaps it) and is
    // zeroed like a fresh page, on the same stream as map_page.  A handle
    // whose release fails after the unmap is leaked, not counted.
    size_t release_page(CUdeviceptr base, std::vector<CUmemGenericAllocationHandle>& handles,
                        std::vector<uint8_t>& mapped, size_t p, const char* tag) {
        if (!mapped[p]) return 0;
        const CUdeviceptr va = base + static_cast<CUdeviceptr>(p * gran);
        CUresult r = cuMemUnmap(va, gran);
        if (r != CUDA_SUCCESS) {
            std::fprintf(stderr, "[q4_vmm] %s page %zu stays mapped: ", tag, p);
            log_cu("cuMemUnmap", r);
            r = zero_stream ? cuMemsetD8Async(va, 0, gran, reinterpret_cast<CUstream>(zero_stream))
                            : cuMemsetD8(va, 0, gran);
            if (r != CUDA_SUCCESS) log_cu("cuMemsetD8(kept page)", r);
            return 0;
        }
        mapped[p] = 0;
        const CUmemGenericAllocationHandle h = handles[p];
        handles[p] = 0;
        r = cuMemRelease(h);
        if (r != CUDA_SUCCESS) {
            std::fprintf(stderr, "[q4_vmm] %s page %zu unmapped, handle leaked: ", tag, p);
            log_cu("cuMemRelease", r);
            return 0;
        }
        return gran;
    }

    // Unmap a slot's pages beyond the 16K floor that ensure_slot_pos_mapped() always keeps.
    // Delegates to trim_slot(slot_id, 0) so callers inherit boundary clamping and cuMem error safety.
    size_t release_slot(int slot_id) { return trim_slot(slot_id, 0); }

    void* k_ptr() const { return reinterpret_cast<void*>(va_k); }
    void* v_ptr() const { return reinterpret_cast<void*>(va_v); }

    void destroy() {
        if (va_k || va_v) {
            for (size_t p = 0; p < n_pages; ++p) {
                if (va_k && p < mapped_k.size() && mapped_k[p]) {
                    cuMemUnmap(va_k + static_cast<CUdeviceptr>(p * gran), gran);
                }
                if (va_v && p < mapped_v.size() && mapped_v[p]) {
                    cuMemUnmap(va_v + static_cast<CUdeviceptr>(p * gran), gran);
                }
            }
            for (size_t p = 0; p < n_pages; ++p) {
                if (p < h_k.size() && h_k[p]) cuMemRelease(h_k[p]);
                if (p < h_v.size() && h_v[p]) cuMemRelease(h_v[p]);
            }
            if (va_k) cuMemAddressFree(va_k, reserve_bytes);
            if (va_v) cuMemAddressFree(va_v, reserve_bytes);
        }
        active = false;
        va_k = va_v = 0;
        h_k.clear(); h_v.clear();
        mapped_k.clear(); mapped_v.clear();
        mapped_pos.clear();
        n_pages = 0;
        total_bytes = reserve_bytes = slot_bytes = layer_bytes = row_bytes = 0;
    }
};
