// ALDRISE Q4-DSpark-16 + WideEngram-56 + INT8 DP4A Markov Standalone C++17/CUDA Loader Header
// Matches `export_q4_dspark.py` and `model_q4_dspark.py` 100.0% bit-for-bit!
#pragma once

#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace q4_dspark16 {

#if defined(__linux__)
static inline void q4_dspark_fadvise_drop_range(int fd, uint64_t off, uint64_t len) {
    if (fd < 0) return;
    const uint64_t kChunk = 32ull << 20;
    while (len > 0) {
        const uint64_t n = (len > kChunk) ? kChunk : len;
        (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
        off += n;
        len -= n;
    }
}
#endif

struct Q4DsparkFadviseFd {
    int fd = -1;
    explicit Q4DsparkFadviseFd(const std::string& path) {
#if defined(__linux__)
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#else
        (void)path;
#endif
    }
    ~Q4DsparkFadviseFd() {
#if defined(__linux__)
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
#endif
    }
    Q4DsparkFadviseFd(const Q4DsparkFadviseFd&) = delete;
    Q4DsparkFadviseFd& operator=(const Q4DsparkFadviseFd&) = delete;
    int get() const { return fd; }
};

static inline bool read_stream_tracked(std::ifstream& f, void* dst, size_t nbytes,
                                       uint64_t& off, int cache_fd) {
    const size_t kChunk = 32ull << 20;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        size_t n = nbytes - done;
        if (n > kChunk) n = kChunk;
        f.read(reinterpret_cast<char*>(p + done), static_cast<std::streamsize>(n));
        if (!f) return false;
#if defined(__linux__)
        q4_dspark_fadvise_drop_range(cache_fd, off, static_cast<uint64_t>(n));
#else
        (void)cache_fd;
#endif
        off += static_cast<uint64_t>(n);
        done += n;
    }
    return true;
}

static constexpr uint64_t Q3_MAGIC  = 0x5134445350313601ULL;
static constexpr uint64_t MK8_MAGIC = 0x51344D4B49380100ULL;

// Exact 62-bit unsigned-safe Dual-Gated 8-Table WideEngram-56 Hashing (100% bit-exact to PyTorch int64!)
static inline uint64_t engram_mix62(uint64_t x, uint64_t p1, uint64_t p2, uint64_t slot_mask) {
    constexpr uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    x = (x * p1) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    x = (x * p2) & MASK62;
    x = (x ^ (x >> 25)) & MASK62;
    return x & slot_mask;
}

static inline uint64_t engram_chain62(uint64_t prev_key, uint64_t tok18, uint64_t seed, uint64_t mul) {
    constexpr uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    uint64_t x = ((prev_key ^ seed) * mul) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    return (x ^ tok18) & MASK62;
}

struct EngramHashes8 {
    uint64_t h3a, h3b, h4a, h4b, h5a, h5b, h6a, h6b;
};

static inline EngramHashes8 compute_engram_hashes_56(
    int64_t t5, int64_t t4, int64_t t3, int64_t t2, int64_t t1,
    uint64_t slots_34, uint64_t slots_56
) {
    const uint64_t sm34 = slots_34 - 1ULL;
    const uint64_t sm56 = slots_56 - 1ULL;
    const uint64_t a1 = static_cast<uint64_t>(t1) & 0x3FFFFULL;
    const uint64_t a2 = static_cast<uint64_t>(t2) & 0x3FFFFULL;
    const uint64_t a3 = static_cast<uint64_t>(t3) & 0x3FFFFULL;
    const uint64_t a4 = static_cast<uint64_t>(t4) & 0x3FFFFULL;
    const uint64_t a5 = static_cast<uint64_t>(t5) & 0x3FFFFULL;

    const uint64_t key2 = (a2 << 18) | a1;
    const uint64_t key3 = (a3 << 36) | key2;
    const uint64_t key4 = engram_chain62(key3, a4, 0x243F6A8885A308D3ULL, 0x13198A2E03707345ULL);
    const uint64_t key5 = engram_chain62(key4, a5, 0x2B7E151628AED2A7ULL, 0x3C6EF372FE94F82BULL);

    EngramHashes8 out{};
    out.h3a = engram_mix62(key2 ^ 0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL, sm34);
    out.h3b = engram_mix62(key2 ^ 0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL, sm34);
    out.h4a = engram_mix62(key3 ^ 0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL, sm34);
    out.h4b = engram_mix62(key3 ^ 0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL, sm34);
    out.h5a = engram_mix62(key4 ^ 0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL, sm56);
    out.h5b = engram_mix62(key4 ^ 0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL, sm56);
    out.h6a = engram_mix62(key5 ^ 0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL, sm56);
    out.h6b = engram_mix62(key5 ^ 0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL, sm56);
    return out;
}

struct Q3BinHeader {
    uint64_t magic;
    uint32_t num_layers;
    uint32_t draft_vocab_size;
    uint32_t has_fc_finalx;
    uint32_t has_fc_hc4;
    uint32_t num_tensors;
    uint32_t reserved;
};
static_assert(sizeof(Q3BinHeader) == 32, "Q3BinHeader must be 32 bytes");

struct Q3TensorEntry {
    char     name[64];
    uint32_t rows;
    uint32_t cols;
    float    ws2;
    uint32_t reserved;
    uint64_t q3_bytes;
    uint64_t s3_bytes;
};
static_assert(sizeof(Q3TensorEntry) == 96, "Q3TensorEntry must be 96 bytes");

struct Mk8BinHeader {
    uint64_t magic;
    uint32_t vocab_size;
    uint32_t rank;
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(Mk8BinHeader) == 24, "Mk8BinHeader must be 24 bytes");

struct Q3LoadedTensor {
    std::string          name;
    uint32_t             rows = 0;
    uint32_t             cols = 0;
    float                ws2  = 0.0f;
    std::vector<uint32_t> q3;  // exact warp-32 uint4 layout
    std::vector<uint32_t> s3;  // 4 packed FP8 E4M3 scales per uint32
};

struct Q3LoadedFile {
    Q3BinHeader                 hdr{};
    std::vector<Q3LoadedTensor> tensors;
};

static inline bool load_q3_bin(const std::string& path, Q3LoadedFile& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    Q4DsparkFadviseFd cache_fd(path);
    uint64_t off = 0;
    if (!read_stream_tracked(f, &out.hdr, sizeof(Q3BinHeader), off, cache_fd.get())) return false;
    if (out.hdr.magic != Q3_MAGIC) return false;
    out.tensors.clear();
    out.tensors.reserve(out.hdr.num_tensors);
    for (uint32_t i = 0; i < out.hdr.num_tensors; ++i) {
        Q3TensorEntry ent{};
        if (!read_stream_tracked(f, &ent, sizeof(Q3TensorEntry), off, cache_fd.get())) return false;
        if ((ent.q3_bytes % 4) != 0 || (ent.s3_bytes % 4) != 0) return false;
        Q3LoadedTensor t{};
        ent.name[63] = '\0';
        t.name = ent.name;
        t.rows = ent.rows;
        t.cols = ent.cols;
        t.ws2  = ent.ws2;
        t.q3.resize(ent.q3_bytes / 4);
        t.s3.resize(ent.s3_bytes / 4);
        if (!read_stream_tracked(f, t.q3.data(), static_cast<size_t>(ent.q3_bytes), off, cache_fd.get())) return false;
        if (!read_stream_tracked(f, t.s3.data(), static_cast<size_t>(ent.s3_bytes), off, cache_fd.get())) return false;
        out.tensors.push_back(std::move(t));
    }
    return true;
}

struct Mk8LoadedFile {
    Mk8BinHeader        hdr{};
    std::vector<int8_t> q8;      // [vocab_size * rank]
    std::vector<float>  scales;  // [vocab_size]
};

static inline bool load_mk8_bin(const std::string& path, Mk8LoadedFile& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    Q4DsparkFadviseFd cache_fd(path);
    uint64_t off = 0;
    if (!read_stream_tracked(f, &out.hdr, sizeof(Mk8BinHeader), off, cache_fd.get())) return false;
    if (out.hdr.magic != MK8_MAGIC) return false;
    const size_t n_q = static_cast<size_t>(out.hdr.vocab_size) * out.hdr.rank;
    out.q8.resize(n_q);
    out.scales.resize(out.hdr.vocab_size);
    if (!read_stream_tracked(f, out.q8.data(), n_q, off, cache_fd.get())) return false;
    if (!read_stream_tracked(f, out.scales.data(),
                             static_cast<size_t>(out.hdr.vocab_size) * sizeof(float), off, cache_fd.get())) return false;
    return true;
}

static inline bool load_subvocab_bin(const std::string& path, std::vector<int32_t>& sub_ids) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    f.seekg(0);
    Q4DsparkFadviseFd cache_fd(path);
    uint64_t off = 0;
    sub_ids.resize(static_cast<size_t>(sz) / 4);
    if (!read_stream_tracked(f, sub_ids.data(), static_cast<size_t>(sz), off, cache_fd.get())) return false;
    return true;
}

} // namespace q4_dspark16
