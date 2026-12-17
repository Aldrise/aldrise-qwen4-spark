// Unit test for Q4ElasticVmmKv::release_slot().
//
// Build and run:  make test
//
// For two geometries (2 MiB-aligned slices, and slices whose pages straddle layer and
// slot boundaries) it checks that releasing one slot:
//   - frees memory and drops the slot's mapped prefix to the 16K floor,
//   - leaves every byte of the other slots, and of the slot's own floor, intact,
//   - lets the slot be mapped and written again afterwards,
// and that releasing an unmapped, floor-only or out-of-range slot is a no-op.
#include "q4_elastic_vmm_kv.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);       \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define CUDA_OK(call)                                                       \
    do {                                                                    \
        cudaError_t e_ = (call);                                            \
        if (e_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                \
                         cudaGetErrorString(e_), __FILE__, __LINE__);       \
            std::exit(2);                                                   \
        }                                                                   \
    } while (0)

static uint8_t* slice(const Q4ElasticVmmKv& kv, void* base, int slot, int layer, int tok) {
    return static_cast<uint8_t*>(base) + static_cast<size_t>(slot) * kv.slot_bytes +
           static_cast<size_t>(layer) * kv.layer_bytes + static_cast<size_t>(tok) * kv.row_bytes;
}

// Fill tokens [0, n) of every layer of a slot, in both K and V.
static void fill(const Q4ElasticVmmKv& kv, int slot, int n, int value) {
    for (int a = 0; a < kv.n_layers; ++a) {
        CUDA_OK(cudaMemset(slice(kv, kv.k_ptr(), slot, a, 0), value, static_cast<size_t>(n) * kv.row_bytes));
        CUDA_OK(cudaMemset(slice(kv, kv.v_ptr(), slot, a, 0), value, static_cast<size_t>(n) * kv.row_bytes));
    }
}

// True when tokens [0, n) of every layer of a slot hold `value`, in both K and V.
static bool holds(const Q4ElasticVmmKv& kv, int slot, int n, uint8_t value) {
    std::vector<uint8_t> h(static_cast<size_t>(n) * kv.row_bytes);
    for (int a = 0; a < kv.n_layers; ++a) {
        for (void* base : {kv.k_ptr(), kv.v_ptr()}) {
            CUDA_OK(cudaMemcpy(h.data(), slice(kv, base, slot, a, 0), h.size(), cudaMemcpyDeviceToHost));
            for (uint8_t b : h) if (b != value) return false;
        }
    }
    return true;
}

static void run_case(const char* name, int ctx, int dim) {
    const int slots = 3, layers = 2, floor_tok = 16384, deep = ctx - 1000;
    Q4ElasticVmmKv kv;
    if (!kv.init(0, slots, layers, ctx, dim, 1, nullptr, /*initial_slots=*/0)) {
        std::fprintf(stderr, "FAIL %s: init\n", name);
        ++g_failures;
        return;
    }
    std::printf("[%s] ctx=%d dim=%d layer_bytes=%zu (page-aligned: %s)\n", name, ctx, dim, kv.layer_bytes,
                kv.layer_bytes % kv.gran == 0 ? "yes" : "no");

    // No-ops: out of range, never mapped.
    CHECK(kv.release_slot(-1) == 0 && kv.release_slot(slots) == 0, "%s: out-of-range release freed memory", name);
    CHECK(kv.release_slot(1) == 0, "%s: releasing an unmapped slot freed memory", name);

    for (int s = 0; s < slots; ++s) CHECK(kv.ensure_slot_pos_mapped(s, deep), "%s: map slot %d", name, s);
    fill(kv, 0, deep, 0xA0);
    fill(kv, 1, deep, 0xA1);
    fill(kv, 2, deep, 0xA2);
    CUDA_OK(cudaDeviceSynchronize());

    const size_t before = kv.mapped_bytes();
    const size_t freed = kv.release_slot(1);
    CHECK(freed > 0, "%s: release freed nothing", name);
    CHECK(kv.mapped_bytes() == before - freed, "%s: mapped_bytes %zu != %zu - %zu", name, kv.mapped_bytes(), before, freed);
    CHECK(kv.mapped_tokens(1) == floor_tok, "%s: mapped_tokens(1) = %d, want %d", name, kv.mapped_tokens(1), floor_tok);
    CHECK(kv.mapped_tokens(0) == deep && kv.mapped_tokens(2) == deep, "%s: neighbours' mapped_tokens changed", name);

    // Neighbouring slots and slot 1's floor are untouched (would fault or differ if a shared page went).
    CHECK(holds(kv, 0, deep, 0xA0), "%s: slot 0 data changed", name);
    CHECK(holds(kv, 2, deep, 0xA2), "%s: slot 2 data changed", name);
    CHECK(holds(kv, 1, floor_tok, 0xA1), "%s: slot 1 floor data changed", name);

    // A second release, at the floor, is a no-op.
    CHECK(kv.release_slot(1) == 0, "%s: second release freed memory", name);

    // The slot maps and works again.
    CHECK(kv.ensure_slot_pos_mapped(1, deep), "%s: remap slot 1", name);
    CHECK(kv.mapped_bytes() == before, "%s: remap mapped %zu, want %zu", name, kv.mapped_bytes(), before);
    fill(kv, 1, deep, 0xB1);
    CUDA_OK(cudaDeviceSynchronize());
    CHECK(holds(kv, 1, deep, 0xB1), "%s: slot 1 not writable after remap", name);
    CHECK(holds(kv, 0, deep, 0xA0) && holds(kv, 2, deep, 0xA2), "%s: neighbours changed by remap", name);

    kv.destroy();
}

int main() {
    CUDA_OK(cudaSetDevice(0));
    CUDA_OK(cudaFree(nullptr));  // create the primary context the driver-API calls use
    run_case("aligned", 65536, 512);    // 32 MiB slices: pages never straddle
    run_case("straddle", 50000, 520);   // 26,000,000-byte slices: pages straddle layers and slots
    if (g_failures) {
        std::printf("test_vmm_kv_release: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("test_vmm_kv_release: PASS\n");
    return 0;
}
