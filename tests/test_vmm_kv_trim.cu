// Q4ElasticVmmKv::trim_slot: data below keep_pos survives, pages past it are
// unmapped and released, a later growth maps fresh zeroed pages, and the
// process gives the memory back to the system (printed, not asserted: on GB10
// MemAvailable and nvidia-smi are the evidence, not the allocator's counters).
//
//   nvcc -std=c++17 -O2 -gencode arch=compute_121a,code=sm_121a -Isrc \
//        tests/test_vmm_kv_trim.cu -o build/test_vmm_kv_trim -lcuda
//   build/test_vmm_kv_trim [tokens=1000000] [keep=20000] [hold_s=3]
#include "../src/q4_elastic_vmm_kv.h"

#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static long mem_available_kb() {
    std::ifstream f("/proc/meminfo");
    std::string k;
    long v = 0;
    std::string unit;
    while (f >> k >> v >> unit) {
        if (k == "MemAvailable:") return v;
    }
    return -1;
}

static void report(const char* what, const Q4ElasticVmmKv& kv, int hold_s) {
    std::this_thread::sleep_for(std::chrono::seconds(hold_s));
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::printf("[trim] %-28s mapped=%8.1f MiB  MemAvailable=%8ld MiB  cudaMemGetInfo.free=%8.1f MiB  pid=%d\n",
                what, kv.mapped_bytes() / 1048576.0, mem_available_kb() / 1024, free_b / 1048576.0, (int)getpid());
    std::fflush(stdout);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

int main(int argc, char** argv) {
    const int tokens = argc > 1 ? std::atoi(argv[1]) : 1000000;
    const int keep   = argc > 2 ? std::atoi(argv[2]) : 20000;
    const int hold_s = argc > 3 ? std::atoi(argv[3]) : 3;
    const int ctx = 1048576, layers = 10, dim = 512;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    cudaStream_t st;
    CHECK(cudaStreamCreate(&st) == cudaSuccess);
    Q4ElasticVmmKv kv;
    report("before init", kv, hold_s);
    CHECK(kv.init(0, 3, layers, ctx, dim, 1, st, 1, 16384));
    report("after init (slot 0 @16K)", kv, hold_s);

    CHECK(kv.ensure_slot_pos_mapped(1, tokens));
    CHECK(cudaStreamSynchronize(st) == cudaSuccess);
    // A marker in every layer of slot 1: 0x5A below keep, 0x77 above it.
    uint8_t* k = static_cast<uint8_t*>(kv.k_ptr());
    for (int a = 0; a < layers; ++a) {
        uint8_t* base = k + kv.slot_bytes + static_cast<size_t>(a) * kv.layer_bytes;
        CHECK(cudaMemset(base, 0x5A, static_cast<size_t>(keep) * kv.row_bytes) == cudaSuccess);
        CHECK(cudaMemset(base + static_cast<size_t>(keep) * kv.row_bytes, 0x77,
                         static_cast<size_t>(tokens - keep) * kv.row_bytes) == cudaSuccess);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    report("slot 1 grown", kv, hold_s);

    const size_t freed = kv.trim_slot(1, keep);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::printf("[trim] trim_slot(1, %d) released %.1f MiB, mapped_tokens(1)=%d\n",
                keep, freed / 1048576.0, kv.mapped_tokens(1));
    CHECK(freed > 0);
    CHECK(kv.mapped_tokens(1) == keep);
    report("slot 1 trimmed", kv, hold_s);

    // Kept data intact (last kept row of every layer), slot 0 untouched.
    std::vector<uint8_t> row(kv.row_bytes);
    for (int a = 0; a < layers; ++a) {
        uint8_t* base = k + kv.slot_bytes + static_cast<size_t>(a) * kv.layer_bytes;
        CHECK(cudaMemcpy(row.data(), base + static_cast<size_t>(keep - 1) * kv.row_bytes, kv.row_bytes,
                         cudaMemcpyDeviceToHost) == cudaSuccess);
        for (uint8_t b : row) CHECK(b == 0x5A);
    }
    CHECK(kv.mapped_tokens(0) == 16384);

    // Growth again: fresh pages are zero, not the old 0x77.
    CHECK(kv.ensure_slot_pos_mapped(1, tokens));
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    for (int a = 0; a < layers; ++a) {
        uint8_t* base = k + kv.slot_bytes + static_cast<size_t>(a) * kv.layer_bytes;
        CHECK(cudaMemcpy(row.data(), base + static_cast<size_t>(tokens - 1) * kv.row_bytes, kv.row_bytes,
                         cudaMemcpyDeviceToHost) == cudaSuccess);
        for (uint8_t b : row) CHECK(b == 0);
    }
    report("slot 1 grown again", kv, hold_s);

    // The floor holds: trimming to 0 keeps the first 16K tokens.
    kv.trim_slot(1, 0);
    CHECK(kv.mapped_tokens(1) == 16384);
    CHECK(kv.trim_slot(2, 0) == 0); // never touched
    report("slot 1 trimmed to floor", kv, hold_s);

    kv.destroy();
    report("after destroy", kv, hold_s);
    std::printf("[trim] PASS\n");
    return 0;
}
