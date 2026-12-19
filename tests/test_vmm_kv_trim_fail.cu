// Q4ElasticVmmKv::trim_slot when the driver refuses.  A page whose cuMemUnmap
// fails stays mapped and backed, so a later growth must not map over it; a page
// whose cuMemRelease fails after the unmap is not counted as released.  The
// two driver calls are wrapped before the header is included, which injects
// one failure of each without changing the allocator.
//
//   nvcc -std=c++17 -O2 -gencode arch=compute_121a,code=sm_121a -Isrc \
//        tests/test_vmm_kv_trim_fail.cu -o build/test_vmm_kv_trim_fail -lcuda
//   build/test_vmm_kv_trim_fail [tokens=100000] [keep=20000]
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static CUdeviceptr g_fail_unmap_va = 0;              // this unmap fails, the mapping stays
static CUmemGenericAllocationHandle g_fail_release = 0; // this release fails, the handle stays allocated
static int g_unmap_failed = 0, g_release_failed = 0;

static CUresult wrap_unmap(CUdeviceptr va, size_t n) {
    if (g_fail_unmap_va && va == g_fail_unmap_va) { ++g_unmap_failed; return CUDA_ERROR_INVALID_VALUE; }
    return cuMemUnmap(va, n);
}
static CUresult wrap_release(CUmemGenericAllocationHandle h) {
    if (g_fail_release && h == g_fail_release) { ++g_release_failed; return CUDA_ERROR_INVALID_VALUE; }
    return cuMemRelease(h);
}

#define cuMemUnmap wrap_unmap
#define cuMemRelease wrap_release
#include "../src/q4_elastic_vmm_kv.h"
#undef cuMemUnmap
#undef cuMemRelease

static int g_fail = 0;
#define EXPECT(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++g_fail; } } while (0)
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d %s (fatal)\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static bool row_is(const Q4ElasticVmmKv& kv, const uint8_t* p, uint8_t want) {
    std::vector<uint8_t> row(kv.row_bytes);
    if (cudaMemcpy(row.data(), p, kv.row_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (uint8_t b : row) if (b != want) return false;
    return true;
}

int main(int argc, char** argv) {
    const int tokens = argc > 1 ? std::atoi(argv[1]) : 100000;
    const int keep   = argc > 2 ? std::atoi(argv[2]) : 20000;
    const int ctx = 1048576, layers = 10, dim = 512, slot = 1;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    cudaStream_t st;
    CHECK(cudaStreamCreate(&st) == cudaSuccess);
    Q4ElasticVmmKv kv;
    CHECK(kv.init(0, 3, layers, ctx, dim, 1, st, 1, 16384));
    CHECK(kv.ensure_slot_pos_mapped(slot, tokens));
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);

    uint8_t* k = static_cast<uint8_t*>(kv.k_ptr());
    uint8_t* v = static_cast<uint8_t*>(kv.v_ptr());
    auto slice = [&](uint8_t* base, int a) { return base + slot * kv.slot_bytes + static_cast<size_t>(a) * kv.layer_bytes; };
    for (int a = 0; a < layers; ++a) {
        for (uint8_t* base : {k, v}) {
            CHECK(cudaMemset(slice(base, a), 0x5A, static_cast<size_t>(keep) * kv.row_bytes) == cudaSuccess);
            CHECK(cudaMemset(slice(base, a) + static_cast<size_t>(keep) * kv.row_bytes, 0x77,
                             static_cast<size_t>(tokens - keep) * kv.row_bytes) == cudaSuccess);
        }
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    // The first page wholly past keep in layer 0 of K fails to unmap; one page
    // of V in layer 1 fails to release.
    const size_t off_k = slot * kv.slot_bytes + static_cast<size_t>(keep) * kv.row_bytes;
    const size_t p_stuck = (off_k + kv.gran - 1) / kv.gran;
    const size_t off_v = slot * kv.slot_bytes + kv.layer_bytes + static_cast<size_t>(keep) * kv.row_bytes;
    const size_t p_leak = (off_v + kv.gran - 1) / kv.gran + 2;
    CHECK(kv.mapped_k[p_stuck] && kv.mapped_v[p_leak]);
    g_fail_unmap_va = kv.va_k + static_cast<CUdeviceptr>(p_stuck * kv.gran);
    g_fail_release = kv.h_v[p_leak];
    const int stuck_row = static_cast<int>((p_stuck * kv.gran - slot * kv.slot_bytes) / kv.row_bytes);  // token in layer 0

    const size_t before = kv.mapped_bytes();
    const size_t freed = kv.trim_slot(slot, keep);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    const size_t after = kv.mapped_bytes();
    std::printf("[trim_fail] trim_slot(%d, %d): returned %zu B, mapped %zu -> %zu B (%zu pages), unmap failed %d, release failed %d\n",
                slot, keep, freed, before, after, (before - after) / kv.gran, g_unmap_failed, g_release_failed);
    EXPECT(g_unmap_failed == 1 && g_release_failed == 1);
    // Counted: what went back to the driver.  Not the page still mapped, not the leaked handle.
    EXPECT(freed + kv.gran == before - after);
    EXPECT(kv.mapped_k[p_stuck] == 1 && kv.h_k[p_stuck] != 0);
    EXPECT(kv.mapped_v[p_leak] == 0 && kv.h_v[p_leak] == 0);
    EXPECT(kv.mapped_tokens(slot) == keep);
    // The page that stayed reads like a fresh one.
    EXPECT(row_is(kv, slice(k, 0) + static_cast<size_t>(stuck_row) * kv.row_bytes, 0));

    // Growth again must work: the page that stayed is not mapped over.
    g_fail_unmap_va = 0;
    g_fail_release = 0;
    const bool grown = kv.ensure_slot_pos_mapped(slot, tokens);
    EXPECT(grown);
    if (grown) {
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        for (int a = 0; a < layers; ++a) {
            for (uint8_t* base : {k, v}) {
                EXPECT(row_is(kv, slice(base, a) + static_cast<size_t>(keep - 1) * kv.row_bytes, 0x5A));
                EXPECT(row_is(kv, slice(base, a) + static_cast<size_t>(tokens - 1) * kv.row_bytes, 0));
            }
        }
        EXPECT(row_is(kv, slice(k, 0) + static_cast<size_t>(stuck_row) * kv.row_bytes, 0));
        EXPECT(kv.mapped_tokens(slot) == tokens);
    }
    kv.destroy();
    if (g_fail) {
        std::printf("[trim_fail] FAIL (%d)\n", g_fail);
        return 1;
    }
    std::printf("[trim_fail] PASS\n");
    return 0;
}
