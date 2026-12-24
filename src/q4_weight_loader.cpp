// ALDRISE Engine Q4 — Zero-Copy mmap Safetensors Weight Loader Implementation (TP=1)
// Loads RadixArk/Qwen4-35B-A3B-NVFP4 (+ BF16/FP8 dense modes, 128-shard FP8 PLE, 1-bit Hot-Vocab lm_head)
// and RadixArk/Qwen4-35B-A3B-Dflash2 (5L GQA-8 SWA-2048, BF16/FP8/NVFP4/3-bit).

#include "q4_weight_loader.h"
#include "q4_selective_keep_out.h"
#include "q4_lm_cert_pca32_format.h"
#include "include/dense_qtip_loader.h"
#include "qtip_moe_loader.h"
#include "include/q4_hc_qtip_loader.h"
#include "include/q4_ple_4bit_format.h"
#include "include/q4_dspark16_loader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

namespace q4_eng {

namespace {

static inline size_t wl_page_size() {
    static const size_t ps = []() -> size_t {
#if defined(__linux__)
        const long v = ::sysconf(_SC_PAGESIZE);
        return (v > 0) ? static_cast<size_t>(v) : 4096u;
#else
        return 4096u;
#endif
    }();
    return ps;
}

static inline void wl_drop_mapped_pages(const void* ptr, size_t len) {
#if defined(__linux__)
    if (!ptr || len == 0) return;
    const size_t page = wl_page_size();
    const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = a & ~(static_cast<uintptr_t>(page) - 1u);
    const uintptr_t end = (a + len + page - 1u) & ~(static_cast<uintptr_t>(page) - 1u);
    (void)::madvise(reinterpret_cast<void*>(start), static_cast<size_t>(end - start), MADV_DONTNEED);
#else
    (void)ptr;
    (void)len;
#endif
}

static inline void wl_fadvise_drop_range(int fd, uint64_t off, uint64_t len) {
#if defined(__linux__)
    if (fd < 0 || len == 0) return;
    const uint64_t kChunk = 32ull << 20;
    while (len > 0) {
        const uint64_t n = (len > kChunk) ? kChunk : len;
        (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
        off += n;
        len -= n;
    }
#else
    (void)fd;
    (void)off;
    (void)len;
#endif
}

static inline void wl_fadvise_drop_all(int fd) {
#if defined(__linux__)
    if (fd >= 0) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
    (void)fd;
#endif
}

class WlFadviseFd {
public:
    WlFadviseFd() = default;
    explicit WlFadviseFd(const std::string& path) { attach(path); }
    ~WlFadviseFd() { close(); }
    WlFadviseFd(const WlFadviseFd&) = delete;
    WlFadviseFd& operator=(const WlFadviseFd&) = delete;

    void attach(const std::string& path) {
        close();
#if defined(__linux__)
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#else
        (void)path;
#endif
    }

    void close() {
#if defined(__linux__)
        if (fd_ >= 0) {
            (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd_);
        }
#endif
        fd_ = -1;
    }

    int fd() const { return fd_; }

private:
    int fd_ = -1;
};

static bool wl_ifstream_read_tracked(std::ifstream& f, void* dst, size_t nbytes,
                                     uint64_t& off, int fd) {
    const size_t kChunk = 32ull << 20;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        size_t n = nbytes - done;
        if (n > kChunk) n = kChunk;
        f.read(reinterpret_cast<char*>(p + done), static_cast<std::streamsize>(n));
        if (!f) return false;
        wl_fadvise_drop_range(fd, off, static_cast<uint64_t>(n));
        off += static_cast<uint64_t>(n);
        done += n;
    }
    return true;
}

static size_t wl_fread_drop_cache(void* ptr, size_t size, size_t nmemb, FILE* stream) {
    if (size == 0 || nmemb == 0) return 0;
#if defined(__linux__)
    const off_t base_off = ::ftello(stream);
    const int fd = (base_off >= 0 && stream != nullptr) ? ::fileno(stream) : -1;
    const size_t kChunkBytes = 32ull << 20;
    size_t max_items = kChunkBytes / size;
    if (max_items == 0) max_items = 1;
    uint8_t* dst = static_cast<uint8_t*>(ptr);
    size_t total = 0;
    while (total < nmemb) {
        size_t want = nmemb - total;
        if (want > max_items) want = max_items;
        const size_t got = ::fread(dst + total * size, size, want, stream);
        if (got > 0 && fd >= 0 && base_off >= 0) {
            const uint64_t chunk_off = static_cast<uint64_t>(base_off) + static_cast<uint64_t>(total * size);
            const uint64_t chunk_len = static_cast<uint64_t>(got * size);
            wl_fadvise_drop_range(fd, chunk_off, chunk_len);
        }
        total += got;
        if (got < want) break;
    }
    return total;
#else
    return ::fread(ptr, size, nmemb, stream);
#endif
}

static void wl_fclose_drop_cache(FILE* fp) {
    if (!fp) return;
#if defined(__linux__)
    const int fd = ::fileno(fp);
    if (fd >= 0) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::fclose(fp);
}

// Create the writable loader cache directory (running UID) and report failures
// instead of silently dropping every cache write.
static bool wl_ensure_cache_dir(const std::string& dir) {
    if (dir.empty()) return true;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec && !std::filesystem::is_directory(dir)) {
        fprintf(stderr, "[q4_weight_loader] WARNING: cannot create cache dir '%s': %s (cache writes disabled)\n",
                dir.c_str(), ec.message().c_str());
        return false;
    }
    return true;
}

#define WL_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[q4_weight_loader] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return false; \
    } \
} while (0)

static inline float bf16_to_f32_host(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rn_host(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline uint8_t f32_to_fp8_e4m3_host(float x) {
    if (std::isnan(x)) return 0x7Fu;
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 0.0009765625f) return sign;
    if (ax < 0.015625f) {
        int m = static_cast<int>(lrintf(ax * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int exp = 0;
    float mant = frexpf(ax, &exp);
    int e_unbiased = exp - 1;
    float scaled = (mant * 2.0f - 1.0f) * 8.0f;
    int m = static_cast<int>(lrintf(scaled));
    if (m == 8) { m = 0; e_unbiased += 1; }
    int e_biased = e_unbiased + 7;
    if (e_biased >= 15 && m >= 7) return static_cast<uint8_t>(sign | 0x7Eu);
    if (e_biased < 1) return sign;
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e_biased) << 3) | static_cast<uint8_t>(m & 7));
}

static inline float fp8_e4m3_to_f32_host(uint8_t b) {
    int sign = (b & 0x80u) ? -1 : 1;
    int exp = (b >> 3) & 0xFu;
    int mant = b & 0x7u;
    if (exp == 15 && mant == 7) return 0.0f;
    if (exp == 0) return sign * (static_cast<float>(mant) / 512.0f);
    return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
}

static inline uint8_t f32_to_fp4_e2m1_nibble(float x) {
    uint8_t s = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t code;
    if      (a <= 0.25f) code = 0u;
    else if (a <  0.75f) code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a <  1.75f) code = 3u;
    else if (a <= 2.50f) code = 4u;
    else if (a <  3.50f) code = 5u;
    else if (a <= 5.00f) code = 6u;
    else                 code = 7u;
    return static_cast<uint8_t>(s | code);
}

template <typename Fn>
static void parallel_for(int count, int num_threads, Fn&& fn) {
    int nt = std::max(1, std::min(num_threads, count));
    if (nt <= 1) {
        for (int i = 0; i < count; ++i) fn(i);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([t, nt, count, &fn]() {
            for (int i = t; i < count; i += nt) fn(i);
        });
    }
    for (auto& w : workers) w.join();
}

static inline int pf_nvfp4_direct_bf16_mode() {
    static const int s = []() {
        const char* e = std::getenv("Q4_PF_NVFP4_DIRECT_BF16");
        return e ? std::atoi(e) : 0;
    }();
    return s;
}

static inline int pf_nvfp4_mask_loader() {
    static const int s = []() {
        const char* e = std::getenv("Q4_PF_NVFP4_MASK");
        return e ? std::atoi(e) : 1;
    }();
    return s;
}

static inline int pf_w17_qkv_loader() {
    static const int s = []() {
        const char* e = std::getenv("Q4_W17_QKV");
        return e ? std::atoi(e) : 0;
    }();
    return s;
}

static inline int pf_hc_nvfp4_loader() {
    static const int s = []() {
        const char* e = std::getenv("Q4_PF_HC_NVFP4");
        return e ? std::atoi(e) : 0;
    }();
    return s;
}

static inline size_t lt_nvfp4_sf_offset_host(int row, int col, int padded_cols) {
    const size_t tile = static_cast<size_t>(row / 128) * (padded_cols / 4) + (col / 4);
    return tile * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (col % 4);
}

static inline size_t lt_nvfp4_scale_bytes_host(int rows, int K) {
    const int padded_rows = (rows + 127) & ~127;
    const int padded_cols = ((K >> 4) + 3) & ~3;
    return static_cast<size_t>(padded_rows) * padded_cols;
}

// W16_PF: Direct-from-BF16 cuBLASLt VEC16_UE4M3 NVFP4 quantizer (zero BF16->FP8->NVFP4 double quant!).
// mode=1: exact absmax/6.0; mode>=2: 7-point 1D MSE-optimal UE4M3 block scale search per 16-elem group.
static void quantize_bf16_to_lt_nvfp4_rows_mt(
    const uint16_t* src_bf16, int rows, int K, int row_off, float row_scale,
    uint8_t* dst_q, uint8_t* dst_s, int num_threads, int mode) {
    static constexpr float E2M1_MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    static constexpr float MSE_MULTS[7] = {0.68f, 0.78f, 0.86f, 0.93f, 1.00f, 1.08f, 1.18f};
    const int ng = K >> 4;
    const int pc = (ng + 3) & ~3;
    const size_t q_row_stride = static_cast<size_t>(K >> 1);
    parallel_for(rows, num_threads, [&](int r) {
        const int gr = row_off + r;
        const uint16_t* rp = src_bf16 + static_cast<size_t>(r) * K;
        uint8_t* qp_row = dst_q + static_cast<size_t>(gr) * q_row_stride;
        float v[16];
        for (int g = 0; g < ng; ++g) {
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const float x = bf16_to_f32_host(rp[(g << 4) + j]) * row_scale;
                v[j] = x;
                amax = std::max(amax, fabsf(x));
            }
            const float raw = std::min(std::max(amax * (1.0f / 6.0f), 1e-12f), 448.0f);
            uint8_t best_sb = f32_to_fp8_e4m3_host(raw);
            if (mode >= 2 && amax > 1e-12f) {
                float best_err = 1e30f;
                uint8_t prev_sb = 255u;
                for (int m = 0; m < 7; ++m) {
                    const float cand_raw = std::min(std::max(raw * MSE_MULTS[m], 1e-12f), 448.0f);
                    const uint8_t sb = f32_to_fp8_e4m3_host(cand_raw);
                    if (m > 0 && sb == prev_sb) continue;
                    prev_sb = sb;
                    const float sf = fp8_e4m3_to_f32_host(sb);
                    if (sf <= 0.0f) continue;
                    const float inv = 1.0f / sf;
                    float err = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t nib = f32_to_fp4_e2m1_nibble(v[j] * inv);
                        const float mag = E2M1_MAG[nib & 7u];
                        const float dq = ((nib & 8u) ? -mag : mag) * sf;
                        const float d = v[j] - dq;
                        err += d * d;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_sb = sb;
                    }
                }
            }
            dst_s[lt_nvfp4_sf_offset_host(gr, g, pc)] = best_sb;
            const float sf = fp8_e4m3_to_f32_host(best_sb);
            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
            uint8_t* qp = qp_row + (g << 3);
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = f32_to_fp4_e2m1_nibble(v[2 * j] * inv);
                const uint8_t hi = f32_to_fp4_e2m1_nibble(v[2 * j + 1] * inv);
                qp[j] = static_cast<uint8_t>((hi << 4) | lo);
            }
        }
    });
}

// W17_PF: Direct-from-BF16 K64Block NVFP4 packer for w17_nvf4_k128_k (exact same 7-pt MSE search!).
static void quantize_bf16_to_w17_k64_rows_mt(
    const uint16_t* src_bf16, int rows, int K, int row_off, int total_rows, float row_scale,
    Q4W17K64Block* dst_blks, int num_threads, int mode) {
    static constexpr float E2M1_MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    static constexpr float MSE_MULTS[7] = {0.68f, 0.78f, 0.86f, 0.93f, 1.00f, 1.08f, 1.18f};
    const int n_blks = total_rows >> 5;
    const int k64_n  = K >> 6;
    parallel_for(rows, num_threads, [&](int r) {
        const int gr = row_off + r;
        const int nb = gr >> 5;
        const int nl = gr & 31;
        const uint16_t* rp = src_bf16 + static_cast<size_t>(r) * K;
        float v[16];
        for (int k64 = 0; k64 < k64_n; ++k64) {
            Q4W17K64Block& blk = dst_blks[static_cast<size_t>(k64) * n_blks + nb];
            uint32_t s4 = 0u;
            uint8_t* q0 = reinterpret_cast<uint8_t*>(&blk.wq0[nl]);
            uint8_t* q1 = reinterpret_cast<uint8_t*>(&blk.wq1[nl]);
            for (int g = 0; g < 4; ++g) {
                const int k0 = (k64 << 6) + (g << 4);
                float amax = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const float x = bf16_to_f32_host(rp[k0 + j]) * row_scale;
                    v[j] = x;
                    amax = std::max(amax, fabsf(x));
                }
                const float raw = std::min(std::max(amax * (1.0f / 6.0f), 1e-12f), 448.0f);
                uint8_t best_sb = f32_to_fp8_e4m3_host(raw);
                if (mode >= 2 && amax > 1e-12f) {
                    float best_err = 1e30f;
                    uint8_t prev_sb = 255u;
                    for (int m = 0; m < 7; ++m) {
                        const float cand_raw = std::min(std::max(raw * MSE_MULTS[m], 1e-12f), 448.0f);
                        const uint8_t sb = f32_to_fp8_e4m3_host(cand_raw);
                        if (m > 0 && sb == prev_sb) continue;
                        prev_sb = sb;
                        const float sf = fp8_e4m3_to_f32_host(sb);
                        if (sf <= 0.0f) continue;
                        const float inv = 1.0f / sf;
                        float err = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            const uint8_t nib = f32_to_fp4_e2m1_nibble(v[j] * inv);
                            const float mag = E2M1_MAG[nib & 7u];
                            const float dq = ((nib & 8u) ? -mag : mag) * sf;
                            const float d = v[j] - dq;
                            err += d * d;
                        }
                        if (err < best_err) { best_err = err; best_sb = sb; }
                    }
                }
                s4 |= static_cast<uint32_t>(best_sb) << (g * 8);
                const float sf = fp8_e4m3_to_f32_host(best_sb);
                const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                uint8_t* dst = (g < 2) ? (q0 + (g << 3)) : (q1 + ((g - 2) << 3));
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = f32_to_fp4_e2m1_nibble(v[2 * j] * inv);
                    const uint8_t hi = f32_to_fp4_e2m1_nibble(v[2 * j + 1] * inv);
                    dst[j] = static_cast<uint8_t>((hi << 4) | lo);
                }
            }
            blk.ws[nl] = s4;
        }
    });
}

// ============================================================================
// Zero-Copy mmap Safetensors Reader
// ============================================================================

struct TensorEntry {
    int shard_idx = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    size_t offset_start = 0;
    size_t offset_end = 0;
};

struct MappedShard {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t file_size = 0;
    size_t data_base = 0;
};

class SafetensorsStore {
public:
    std::vector<MappedShard> shards;
    std::unordered_map<std::string, TensorEntry> tensors;

    ~SafetensorsStore() { close_all(); }

    void close_all() {
        for (auto& s : shards) {
            if (s.base && s.base != MAP_FAILED) {
                wl_drop_mapped_pages(s.base, s.file_size);
                munmap(s.base, s.file_size);
            }
            if (s.fd >= 0) {
                wl_fadvise_drop_all(s.fd);
                close(s.fd);
            }
        }
        shards.clear();
        tensors.clear();
    }

    void drop_cache_soft() {
        for (auto& s : shards) {
            if (s.base && s.base != MAP_FAILED) wl_drop_mapped_pages(s.base, s.file_size);
            if (s.fd >= 0) wl_fadvise_drop_all(s.fd);
        }
    }

    void drop_tensor_cache(const TensorEntry& e) {
        if (e.shard_idx < 0 || e.shard_idx >= static_cast<int>(shards.size())) return;
        auto& s = shards[static_cast<size_t>(e.shard_idx)];
        if (!s.base || s.base == MAP_FAILED) return;
        if (e.offset_end <= e.offset_start) return;
        const size_t len = e.offset_end - e.offset_start;
        const size_t file_off = s.data_base + e.offset_start;
        if (file_off >= s.file_size || len > s.file_size - file_off) return;
        wl_drop_mapped_pages(s.base + file_off, len);
        if (s.fd >= 0) wl_fadvise_drop_range(s.fd, static_cast<uint64_t>(file_off), static_cast<uint64_t>(len));
    }

    bool open_dir(const std::string& dir) {
        std::vector<std::string> files;
        std::string idx_path = dir + "/model.safetensors.index.json";
        struct stat st{};
        if (stat(idx_path.c_str(), &st) == 0) {
            std::ifstream ifs(idx_path);
            if (!ifs) { fprintf(stderr, "[q4_weight_loader] failed to open %s\n", idx_path.c_str()); return false; }
            std::stringstream ss;
            ss << ifs.rdbuf();
            std::string json = ss.str();
            std::unordered_map<std::string, bool> seen;
            size_t pos = json.find("\"weight_map\"");
            if (pos == std::string::npos) pos = 0;
            while (pos < json.size()) {
                size_t q1 = json.find('"', pos);
                if (q1 == std::string::npos) break;
                size_t q2 = json.find('"', q1 + 1);
                if (q2 == std::string::npos) break;
                std::string tok = json.substr(q1 + 1, q2 - q1 - 1);
                if (tok.size() > 12 && tok.compare(tok.size() - 12, 12, ".safetensors") == 0) {
                    if (!seen[tok]) {
                        seen[tok] = true;
                        files.push_back(dir + "/" + tok);
                    }
                }
                pos = q2 + 1;
            }
            std::sort(files.begin(), files.end());
        } else {
            std::string single = dir + "/model.safetensors";
            if (stat(single.c_str(), &st) == 0) {
                files.push_back(single);
            } else {
                fprintf(stderr, "[q4_weight_loader] no safetensors found in %s\n", dir.c_str());
                return false;
            }
        }
        if (files.empty()) {
            fprintf(stderr, "[q4_weight_loader] empty safetensors file list in %s\n", dir.c_str());
            return false;
        }
        for (const auto& f : files) {
            if (!map_shard(f)) return false;
        }
        return true;
    }

    const TensorEntry* get(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    const uint8_t* data_ptr(const TensorEntry& e) const {
        return shards[e.shard_idx].base + shards[e.shard_idx].data_base + e.offset_start;
    }

    float read_scalar_f32(const std::string& name, float def_val = 1.0f) const {
        const TensorEntry* e = get(name);
        if (!e) return def_val;
        const uint8_t* p = data_ptr(*e);
        if (e->dtype == "F32") { float v; memcpy(&v, p, 4); return v; }
        if (e->dtype == "BF16") { uint16_t u; memcpy(&u, p, 2); return bf16_to_f32_host(u); }
        return def_val;
    }

private:
    static void skip_ws(const char* s, size_t n, size_t& i) {
        while (i < n && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    static bool parse_string(const char* s, size_t n, size_t& i, std::string& out) {
        skip_ws(s, n, i);
        if (i >= n || s[i] != '"') return false;
        ++i;
        size_t start = i;
        out.clear();
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) {
                out.append(s + start, i - start);
                ++i;
                out.push_back(s[i]);
                ++i;
                start = i;
            } else {
                ++i;
            }
        }
        if (i >= n) return false;
        out.append(s + start, i - start);
        ++i;
        return true;
    }
    static bool parse_int64(const char* s, size_t n, size_t& i, int64_t& out) {
        skip_ws(s, n, i);
        if (i >= n) return false;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        int64_t v = 0;
        while (i < n && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; }
        out = neg ? -v : v;
        return true;
    }
    static void skip_value(const char* s, size_t n, size_t& i) {
        skip_ws(s, n, i);
        if (i >= n) return;
        if (s[i] == '"') { std::string d; parse_string(s, n, i, d); }
        else if (s[i] == '{') {
            int depth = 1; ++i;
            while (i < n && depth > 0) {
                if (s[i] == '"') { std::string d; parse_string(s, n, i, d); continue; }
                if (s[i] == '{') depth++; else if (s[i] == '}') depth--;
                ++i;
            }
        } else if (s[i] == '[') {
            int depth = 1; ++i;
            while (i < n && depth > 0) {
                if (s[i] == '"') { std::string d; parse_string(s, n, i, d); continue; }
                if (s[i] == '[') depth++; else if (s[i] == ']') depth--;
                ++i;
            }
        } else {
            while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        }
    }

    bool map_shard(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { perror(path.c_str()); return false; }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); return false; }
        void* p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { perror("mmap"); close(fd); return false; }
        madvise(p, static_cast<size_t>(st.st_size), MADV_SEQUENTIAL);

        uint64_t hdr_len = 0;
        memcpy(&hdr_len, p, sizeof(uint64_t));
        if (8 + hdr_len > static_cast<size_t>(st.st_size)) {
            wl_drop_mapped_pages(p, static_cast<size_t>(st.st_size));
            munmap(p, static_cast<size_t>(st.st_size));
            wl_fadvise_drop_all(fd);
            close(fd);
            return false;
        }
        int sidx = static_cast<int>(shards.size());
        shards.push_back(MappedShard{fd, reinterpret_cast<uint8_t*>(p), static_cast<size_t>(st.st_size), 8 + static_cast<size_t>(hdr_len)});

        const char* hdr = reinterpret_cast<const char*>(p) + 8;
        size_t n = static_cast<size_t>(hdr_len);
        size_t i = 0;
        skip_ws(hdr, n, i);
        if (i >= n || hdr[i] != '{') return false;
        ++i;

        std::string key, field;
        while (i < n) {
            skip_ws(hdr, n, i);
            if (i >= n || hdr[i] == '}') break;
            if (hdr[i] == ',') { ++i; continue; }
            if (!parse_string(hdr, n, i, key)) return false;
            skip_ws(hdr, n, i);
            if (i >= n || hdr[i] != ':') return false;
            ++i;
            if (key == "__metadata__") { skip_value(hdr, n, i); continue; }
            skip_ws(hdr, n, i);
            if (i >= n || hdr[i] != '{') return false;
            ++i;
            TensorEntry te;
            te.shard_idx = sidx;
            while (i < n) {
                skip_ws(hdr, n, i);
                if (i >= n || hdr[i] == '}') { ++i; break; }
                if (hdr[i] == ',') { ++i; continue; }
                if (!parse_string(hdr, n, i, field)) return false;
                skip_ws(hdr, n, i);
                if (i >= n || hdr[i] != ':') return false;
                ++i;
                if (field == "dtype") {
                    if (!parse_string(hdr, n, i, te.dtype)) return false;
                } else if (field == "shape") {
                    skip_ws(hdr, n, i);
                    if (i >= n || hdr[i] != '[') return false;
                    ++i;
                    while (i < n) {
                        skip_ws(hdr, n, i);
                        if (i >= n || hdr[i] == ']') { ++i; break; }
                        if (hdr[i] == ',') { ++i; continue; }
                        int64_t dim = 0;
                        if (!parse_int64(hdr, n, i, dim)) return false;
                        te.shape.push_back(dim);
                    }
                } else if (field == "data_offsets") {
                    skip_ws(hdr, n, i);
                    if (i >= n || hdr[i] != '[') return false;
                    ++i;
                    int64_t o0 = 0, o1 = 0;
                    if (!parse_int64(hdr, n, i, o0)) return false;
                    skip_ws(hdr, n, i);
                    if (i < n && hdr[i] == ',') ++i;
                    if (!parse_int64(hdr, n, i, o1)) return false;
                    skip_ws(hdr, n, i);
                    if (i < n && hdr[i] == ']') ++i;
                    te.offset_start = static_cast<size_t>(o0);
                    te.offset_end = static_cast<size_t>(o1);
                } else {
                    skip_value(hdr, n, i);
                }
            }
            tensors.emplace(std::move(key), std::move(te));
        }
        return true;
    }
};

// ============================================================================
// GPU Upload & Packing Helpers
// ============================================================================

static bool gpu_copy_bounced(void* dst, const void* host_src, size_t nb) {
    if (nb == 0) return true;
    // Why: on GB10 (driver 620.73.04) cudaMemcpy from a file-backed mmap is serviced by UVM/HMM GPU
    // faults and crawls (~5 MB/s) for pages not in the page cache. Bounce through anonymous memory.
    const size_t chunk = static_cast<size_t>(64) << 20;
    std::vector<uint8_t> bounce(std::min(chunk, nb));
    const uint8_t* src = static_cast<const uint8_t*>(host_src);
    uint8_t* gpu = reinterpret_cast<uint8_t*>(dst);
    for (size_t off = 0; off < nb; off += chunk) {
        const size_t n = std::min(chunk, nb - off);
        std::memcpy(bounce.data(), src + off, n);
        WL_CUDA_CHECK(cudaMemcpy(gpu + off, bounce.data(), n, cudaMemcpyHostToDevice));
    }
    return true;
}

template <typename T>
static bool gpu_alloc_copy(T** dst, const void* host_src, size_t count, size_t& total_bytes) {
    size_t nb = count * sizeof(T);
    WL_CUDA_CHECK(cudaMalloc(dst, nb));
    if (!gpu_copy_bounced(*dst, host_src, nb)) return false;
    total_bytes += nb;
    return true;
}

static float compute_bf16_fp8_scale_mt(const uint16_t* src, int rows, int cols, int num_threads) {
    std::vector<float> rmax(rows, 0.0f);
    parallel_for(rows, num_threads, [&](int r) {
        const uint16_t* rp = src + static_cast<size_t>(r) * cols;
        float m = 0.0f;
        for (int c = 0; c < cols; ++c) m = std::max(m, fabsf(bf16_to_f32_host(rp[c])));
        rmax[r] = m;
    });
    float amax = 0.0f;
    for (float v : rmax) amax = std::max(amax, v);
    return std::max(amax / 448.0f, 1e-12f);
}

static void quantize_bf16_to_fp8_with_scale_mt(
    const uint16_t* src, int rows, int cols, float scale, uint8_t* dst, int num_threads
) {
    const float inv = 1.0f / scale;
    parallel_for(rows, num_threads, [&](int r) {
        const uint16_t* rp = src + static_cast<size_t>(r) * cols;
        uint8_t* dp = dst + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) dp[c] = f32_to_fp8_e4m3_host(bf16_to_f32_host(rp[c]) * inv);
    });
}

static float quantize_bf16_to_fp8_host_mt(const uint16_t* src, int rows, int cols, uint8_t* dst, int num_threads) {
    const float scale = compute_bf16_fp8_scale_mt(src, rows, cols, num_threads);
    quantize_bf16_to_fp8_with_scale_mt(src, rows, cols, scale, dst, num_threads);
    return scale;
}

static float compute_bf16_nvfp4_ws2_mt(const uint16_t* src, int rows, int cols, int num_threads) {
    return std::max(compute_bf16_fp8_scale_mt(src, rows, cols, num_threads) / 6.0f, 1e-12f);
}

static void repack_nvfp4_to_warp32_u4(
    const uint8_t* src_q, const uint8_t* src_s,
    int K_full, int row_start, int num_rows, int k_start, int K_out,
    int dst_row_offset, bool paired_half_warp, int half_lane_offset,
    uint4* dst_q, uint16_t* dst_s
) {
    const int k_full_bytes = K_full >> 1;
    const int k_full_grps  = K_full >> 4;
    const int g_start = k_start >> 4;
    const int gp_out  = K_out >> 5;
    for (int r = 0; r < num_rows; ++r) {
        const int sr = row_start + r;
        int n_blk, lane;
        if (paired_half_warp) {
            n_blk = r >> 4;
            lane  = half_lane_offset + (r & 15);
        } else {
            const int dr = dst_row_offset + r;
            n_blk = dr >> 5;
            lane  = dr & 31;
        }
        const uint8_t* rq = src_q + static_cast<size_t>(sr) * k_full_bytes + (g_start << 3);
        const uint8_t* rs = src_s + static_cast<size_t>(sr) * k_full_grps + g_start;
        for (int gp = 0; gp < gp_out; ++gp) {
            uint4 packed;
            memcpy(&packed, rq + (gp << 4), 16);
            uint16_t sp = static_cast<uint16_t>(rs[2 * gp]) | (static_cast<uint16_t>(rs[2 * gp + 1]) << 8);
            const size_t dst_idx = (static_cast<size_t>(n_blk) * gp_out + gp) * 32 + lane;
            dst_q[dst_idx] = packed;
            dst_s[dst_idx] = sp;
        }
    }
}

static float quantize_bf16_to_warp32_nvfp4_u4(
    const uint16_t* src_bf16, int K_full,
    int row_start, int num_rows, int k_start, int K_out,
    int dst_row_offset, bool paired_half_warp, int half_lane_offset,
    uint4* dst_q, uint16_t* dst_s, int num_threads = 1, float fixed_ws2 = 0.0f
) {
    float ws2 = fixed_ws2;
    if (ws2 <= 0.0f) {
        float amax = 0.0f;
        if (num_threads > 1 && num_rows >= 64) {
            std::vector<float> r_amax(num_rows, 0.0f);
            parallel_for(num_rows, num_threads, [&](int r) {
                const uint16_t* row = src_bf16 + static_cast<size_t>(row_start + r) * K_full + k_start;
                float m = 0.0f;
                for (int k = 0; k < K_out; ++k) m = std::max(m, fabsf(bf16_to_f32_host(row[k])));
                r_amax[r] = m;
            });
            for (float m : r_amax) amax = std::max(amax, m);
        } else {
            for (int r = 0; r < num_rows; ++r) {
                const uint16_t* row = src_bf16 + static_cast<size_t>(row_start + r) * K_full + k_start;
                for (int k = 0; k < K_out; ++k) amax = std::max(amax, fabsf(bf16_to_f32_host(row[k])));
            }
        }
        ws2 = std::max(amax / (6.0f * 448.0f), 1e-12f);
    }
    const int gp_out = K_out >> 5;
    auto do_row = [&](int r) {
        const uint16_t* row = src_bf16 + static_cast<size_t>(row_start + r) * K_full + k_start;
        int n_blk, lane;
        if (paired_half_warp) { n_blk = r >> 4; lane = half_lane_offset + (r & 15); }
        else { const int dr = dst_row_offset + r; n_blk = dr >> 5; lane = dr & 31; }
        for (int gp = 0; gp < gp_out; ++gp) {
            uint32_t words[4] = {0, 0, 0, 0};
            uint8_t sc[2] = {0, 0};
            for (int sub = 0; sub < 2; ++sub) {
                const int g = gp * 2 + sub;
                float vals[16];
                float g_amax = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    vals[j] = bf16_to_f32_host(row[g * 16 + j]);
                    g_amax = std::max(g_amax, fabsf(vals[j]));
                }
                uint8_t s_fp8 = f32_to_fp8_e4m3_host(g_amax / (6.0f * ws2));
                sc[sub] = s_fp8;
                float eff_s = fp8_e4m3_to_f32_host(s_fp8) * ws2;
                float inv = (eff_s > 1e-20f) ? (1.0f / eff_s) : 0.0f;
                uint32_t w0 = 0, w1 = 0;
                for (int j = 0; j < 8; ++j) w0 |= static_cast<uint32_t>(f32_to_fp4_e2m1_nibble(vals[j] * inv)) << (j * 4);
                for (int j = 0; j < 8; ++j) w1 |= static_cast<uint32_t>(f32_to_fp4_e2m1_nibble(vals[j + 8] * inv)) << (j * 4);
                words[sub * 2 + 0] = w0;
                words[sub * 2 + 1] = w1;
            }
            const size_t dst_idx = (static_cast<size_t>(n_blk) * gp_out + gp) * 32 + lane;
            dst_q[dst_idx] = make_uint4(words[0], words[1], words[2], words[3]);
            dst_s[dst_idx] = static_cast<uint16_t>(sc[0]) | (static_cast<uint16_t>(sc[1]) << 8);
        }
    };
    if (num_threads > 1 && num_rows >= 64) parallel_for(num_rows, num_threads, do_row);
    else for (int r = 0; r < num_rows; ++r) do_row(r);
    return ws2;
}

static inline void had32_host(float v[32]) {
    for (int s = 1; s < 32; s <<= 1) {
        for (int i = 0; i < 32; i += (s << 1)) {
            for (int j = 0; j < s; ++j) {
                float a = v[i + j], b = v[i + j + s];
                v[i + j]     = a + b;
                v[i + j + s] = a - b;
            }
        }
    }
    const float inv = 0.17677669529663688f;
    for (int i = 0; i < 32; ++i) v[i] *= inv;
}

static constexpr float LM3_MAG[4] = {0.24509f, 0.75601f, 1.34391f, 2.15195f};
static inline uint32_t f32_to_u3_lm(float x, float& deq_out) {
    const uint32_t sgn = (x < 0.0f) ? 4u : 0u;
    const float a = fabsf(x);
    uint32_t mag;
    if      (a < 0.50055f) mag = 0u;
    else if (a < 1.04996f) mag = 1u;
    else if (a < 1.74793f) mag = 2u;
    else                   mag = 3u;
    deq_out = sgn ? -LM3_MAG[mag] : LM3_MAG[mag];
    return sgn | mag;
}

static inline uint8_t quantize_group_3bit_lm_mse32(const float* vp, float ws2, uint32_t q_out[32]) {
    float g_amax = 0.0f;
    for (int j = 0; j < 32; ++j) g_amax = std::max(g_amax, fabsf(vp[j]));
    if (g_amax <= 1e-20f) {
        for (int j = 0; j < 32; ++j) q_out[j] = 0u;
        return 0u;
    }
    static constexpr float MULTS[9] = {0.55f, 0.65f, 0.74f, 0.82f, 0.90f, 0.96f, 1.02f, 1.10f, 1.20f};
    const float base_s = g_amax / (2.15195f * ws2);
    float best_err = 1e30f;
    uint8_t best_sfp8 = f32_to_fp8_e4m3_host(base_s);
    uint8_t prev_sfp8 = 255u;
    for (int m = 0; m < 9; ++m) {
        uint8_t s_fp8 = f32_to_fp8_e4m3_host(base_s * MULTS[m]);
        if (m > 0 && s_fp8 == prev_sfp8) continue;
        prev_sfp8 = s_fp8;
        float eff_s = fp8_e4m3_to_f32_host(s_fp8) * ws2;
        if (eff_s <= 1e-20f) continue;
        float inv = 1.0f / eff_s;
        float err = 0.0f;
        uint32_t qc[32];
        for (int j = 0; j < 32; ++j) {
            float dq = 0.0f;
            qc[j] = f32_to_u3_lm(vp[j] * inv, dq);
            float d = vp[j] - dq * eff_s;
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_sfp8 = s_fp8;
            for (int j = 0; j < 32; ++j) q_out[j] = qc[j];
        }
    }
    return best_sfp8;
}

static inline void pack_32x3bit(const uint32_t q[32], uint32_t& w0, uint32_t& w1, uint32_t& w2) {
    uint32_t a = 0, b = 0, c = 0;
    for (int j = 0; j < 10; ++j) {
        a |= (q[j]      & 7u) << (3 * j);
        b |= (q[10 + j] & 7u) << (3 * j);
        c |= (q[20 + j] & 7u) << (3 * j);
    }
    a |= (q[30] & 3u) << 30;
    b |= (q[31] & 3u) << 30;
    c |= ((q[30] >> 2) & 1u) << 30;
    c |= ((q[31] >> 2) & 1u) << 31;
    w0 = a; w1 = b; w2 = c;
}

static float quantize_bf16_to_warp32_3bit_had32(
    const uint16_t* src_bf16, int K_full, int row_start, int num_rows, int k_start, int K_out,
    int dst_row_offset, bool paired_half, int half_lane_offset,
    uint4* dst_q3, uint32_t* dst_s3, int num_threads = 16
) {
    const int n_grp32 = K_out >> 5;
    const int n_sg128 = K_out >> 7;
    std::vector<float> row_amax(num_rows, 0.0f);
    parallel_for(num_rows, num_threads, [&](int r) {
        const uint16_t* row = src_bf16 + static_cast<size_t>(row_start + r) * K_full + k_start;
        float am = 0.0f;
        for (int g = 0; g < n_grp32; ++g) {
            float v[32];
            for (int j = 0; j < 32; ++j) v[j] = bf16_to_f32_host(row[g * 32 + j]);
            had32_host(v);
            for (int j = 0; j < 32; ++j) am = std::max(am, fabsf(v[j]));
        }
        row_amax[r] = am;
    });
    float amax = 0.0f;
    for (float v : row_amax) amax = std::max(amax, v);
    const float ws2 = std::max(amax / (2.15195f * 448.0f), 1e-12f);

    parallel_for(num_rows, num_threads, [&](int r) {
        const uint16_t* row = src_bf16 + static_cast<size_t>(row_start + r) * K_full + k_start;
        const int n_blk = paired_half ? (r >> 4) : ((dst_row_offset + r) >> 5);
        const int lane  = paired_half ? (half_lane_offset + (r & 15)) : ((dst_row_offset + r) & 31);
        for (int sg = 0; sg < n_sg128; ++sg) {
            uint32_t words[12];
            uint32_t sc_pack = 0;
            for (int g4 = 0; g4 < 4; ++g4) {
                float v[32];
                for (int j = 0; j < 32; ++j) v[j] = bf16_to_f32_host(row[(sg * 4 + g4) * 32 + j]);
                had32_host(v);
                uint32_t q[32];
                uint8_t s_fp8 = quantize_group_3bit_lm_mse32(v, ws2, q);
                sc_pack |= static_cast<uint32_t>(s_fp8) << (8 * g4);
                pack_32x3bit(q, words[g4 * 3 + 0], words[g4 * 3 + 1], words[g4 * 3 + 2]);
            }
            const size_t q_base = (static_cast<size_t>(n_blk) * n_sg128 + sg) * 3 * 32;
            dst_q3[q_base + 0 * 32 + lane] = make_uint4(words[0], words[1], words[2],  words[3]);
            dst_q3[q_base + 1 * 32 + lane] = make_uint4(words[4], words[5], words[6],  words[7]);
            dst_q3[q_base + 2 * 32 + lane] = make_uint4(words[8], words[9], words[10], words[11]);
            dst_s3[(static_cast<size_t>(n_blk) * n_sg128 + sg) * 32 + lane] = sc_pack;
        }
    });
    return ws2;
}

static void quantize_bf16_to_warp32_1bit_had32(
    const uint16_t* src_bf16, int K_full, int row_start, int num_rows, int k_start, int K_out,
    uint4* dst_q1, __half* dst_rs1, int num_threads = 16
) {
    const int n_sg128 = K_out >> 7;
    parallel_for(num_rows, num_threads, [&](int r) {
        const uint16_t* row = src_bf16 + static_cast<size_t>(row_start + r) * K_full + k_start;
        const int n_blk = r >> 5;
        const int lane  = r & 31;
        float sum_sq = 0.0f;
        float sum_abs = 0.0f;
        for (int sg = 0; sg < n_sg128; ++sg) {
            uint32_t words[4];
            for (int g4 = 0; g4 < 4; ++g4) {
                float v[32];
                for (int j = 0; j < 32; ++j) v[j] = bf16_to_f32_host(row[(sg * 4 + g4) * 32 + j]);
                had32_host(v);
                uint32_t bits = 0u;
                for (int j = 0; j < 32; ++j) {
                    const float x = v[j];
                    sum_sq  += x * x;
                    sum_abs += fabsf(x);
                    if (x < 0.0f) bits |= (1u << j);
                }
                words[g4] = bits;
            }
            const size_t q_idx = (static_cast<size_t>(n_blk) * n_sg128 + sg) * 32 + lane;
            dst_q1[q_idx] = make_uint4(words[0], words[1], words[2], words[3]);
        }
        const float rs = (sum_abs > 1e-12f) ? (sum_sq / sum_abs) : 0.0f;
        dst_rs1[r] = __float2half(rs);
    });
}

static bool load_hyper_conn(
    const SafetensorsStore& store, const std::string& pfx, bool has_combine,
    DenseMode dmode, int num_threads, HyperConnWeights& hc, size_t& total_bytes,
    const q4_hc_qtip::MappedHcQtipStore* hc_qtip = nullptr, int qtip_blk = -1, int qtip_dn_slot = -1, int qtip_up_slot = -1
) {
    hc.has_combine = has_combine;
    const auto* t_norm = store.get(pfx + "hc_norm.weight");
    const auto* t_dn   = store.get(pfx + "input_mix_weight_down.weight");
    const auto* t_up   = store.get(pfx + "input_mix_weight_up.weight");
    const auto* t_inj  = has_combine ? store.get(pfx + "block_inject_weight.weight") : nullptr;
    if (!t_norm || !t_dn || !t_up || (has_combine && !t_inj)) {
        fprintf(stderr, "[q4_weight_loader] missing hyper_connection tensors under %s\n", pfx.c_str());
        return false;
    }
    if (!gpu_alloc_copy(&hc.hc_norm_w, store.data_ptr(*t_norm), Q4Plan::HC_HIDDEN, total_bytes)) return false;
    if (has_combine) {
        if (!gpu_alloc_copy(&hc.w_inj, store.data_ptr(*t_inj), static_cast<size_t>(Q4Plan::HC_COUNT) * Q4Plan::HC_HIDDEN, total_bytes)) return false;
    }
    const uint16_t* dn_bf = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_dn));
    const uint16_t* up_bf = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_up));
    const bool use_hc_qtip = (hc_qtip != nullptr && qtip_blk >= 0);
    if (dmode == DenseMode::BF16) {
        if (!gpu_alloc_copy(&hc.w_down, dn_bf, static_cast<size_t>(Q4Plan::HC_LOWRANK) * Q4Plan::HC_HIDDEN, total_bytes)) return false;
        if (!gpu_alloc_copy(&hc.w_up,   up_bf, static_cast<size_t>(Q4Plan::HC_HIDDEN) * Q4Plan::HC_LOWRANK, total_bytes)) return false;
    } else {
        std::vector<uint8_t> f_dn(static_cast<size_t>(Q4Plan::HC_LOWRANK) * Q4Plan::HC_HIDDEN);
        std::vector<uint8_t> f_up(static_cast<size_t>(Q4Plan::HC_HIDDEN) * Q4Plan::HC_LOWRANK);
        hc.ws_down = quantize_bf16_to_fp8_host_mt(dn_bf, Q4Plan::HC_LOWRANK, Q4Plan::HC_HIDDEN, f_dn.data(), num_threads);
        hc.ws_up   = quantize_bf16_to_fp8_host_mt(up_bf, Q4Plan::HC_HIDDEN, Q4Plan::HC_LOWRANK, f_up.data(), num_threads);
        if (!gpu_alloc_copy(&hc.w_down_fp8, f_dn.data(), f_dn.size(), total_bytes)) return false;
        if (!gpu_alloc_copy(&hc.w_up_fp8,   f_up.data(), f_up.size(), total_bytes)) return false;
        if (pf_nvfp4_direct_bf16_mode() > 0 && pf_hc_nvfp4_loader() > 0) {
            std::vector<uint8_t> lt_q(static_cast<size_t>(Q4Plan::HC_LOWRANK) * (Q4Plan::HC_HIDDEN >> 1));
            std::vector<uint8_t> lt_s(lt_nvfp4_scale_bytes_host(Q4Plan::HC_LOWRANK, Q4Plan::HC_HIDDEN), 0u);
            quantize_bf16_to_lt_nvfp4_rows_mt(dn_bf, Q4Plan::HC_LOWRANK, Q4Plan::HC_HIDDEN, 0, 1.0f,
                                              lt_q.data(), lt_s.data(), num_threads, pf_nvfp4_direct_bf16_mode());
            if (!gpu_alloc_copy(&hc.w_down_lt_q, lt_q.data(), lt_q.size(), total_bytes)) return false;
            if (!gpu_alloc_copy(&hc.w_down_lt_s, lt_s.data(), lt_s.size(), total_bytes)) return false;
        }
        if (dmode == DenseMode::NVFP4 && !use_hc_qtip) {
            const size_t dn_n = static_cast<size_t>(Q4Plan::HC_LOWRANK / 32) * (Q4Plan::HC_HIDDEN / 32) * 32;
            const size_t up_n = static_cast<size_t>(Q4Plan::HC_HIDDEN / 32) * (Q4Plan::HC_LOWRANK / 32) * 32;
            std::vector<uint4> q_dn(dn_n), q_up(up_n);
            std::vector<uint16_t> s_dn(dn_n), s_up(up_n);
            hc.ws2_down = quantize_bf16_to_warp32_nvfp4_u4(dn_bf, Q4Plan::HC_HIDDEN, 0, Q4Plan::HC_LOWRANK, 0, Q4Plan::HC_HIDDEN, 0, false, 0, q_dn.data(), s_dn.data(), num_threads);
            hc.ws2_up   = quantize_bf16_to_warp32_nvfp4_u4(up_bf, Q4Plan::HC_LOWRANK, 0, Q4Plan::HC_HIDDEN, 0, Q4Plan::HC_LOWRANK, 0, false, 0, q_up.data(), s_up.data(), num_threads);
            if (!gpu_alloc_copy(&hc.w_down_q, q_dn.data(), q_dn.size(), total_bytes)) return false;
            if (!gpu_alloc_copy(&hc.w_down_s, s_dn.data(), s_dn.size(), total_bytes)) return false;
            if (!gpu_alloc_copy(&hc.w_up_q,   q_up.data(), q_up.size(), total_bytes)) return false;
            if (!gpu_alloc_copy(&hc.w_up_s,   s_up.data(), s_up.size(), total_bytes)) return false;
        }
    }
    if (use_hc_qtip) {
        const uint32_t kb_dn = hc_qtip->proj_bits_x2(qtip_blk, qtip_dn_slot);
        const uint32_t kb_up = hc_qtip->proj_bits_x2(qtip_blk, qtip_up_slot);
        if (kb_dn < 4 || kb_up < 4) return false;
        std::vector<uint4>  q_dn(q4_hc_qtip::MappedHcQtipStore::expected_proj_q_u4s(Q4Plan::HC_LOWRANK, Q4Plan::HC_HIDDEN, kb_dn));
        std::vector<__half> rs_dn(Q4Plan::HC_LOWRANK);
        std::vector<uint4>  q_up(q4_hc_qtip::MappedHcQtipStore::expected_proj_q_u4s(Q4Plan::HC_HIDDEN, Q4Plan::HC_LOWRANK, kb_up));
        std::vector<__half> rs_up(Q4Plan::HC_HIDDEN);
        if (!hc_qtip->load_proj(qtip_blk, qtip_dn_slot, q_dn.data(), rs_dn.data()) ||
            !hc_qtip->load_proj(qtip_blk, qtip_up_slot, q_up.data(), rs_up.data())) return false;
        hc.w6_hc = (kb_dn==7 && kb_up==7) ? w6hc::mode() : 0;
        if (hc.w6_hc) {
            w6hc::convert(q_dn,hc_qtip->lut_hyb2048(),8192,hc.w6_hc);
            w6hc::convert(q_up,hc_qtip->lut_hyb2048(),256,hc.w6_hc);
            if (qtip_blk==40) fprintf(stderr,"[W6_HC] mode=%d K7 replacement per matrix=%zu bytes\n",
                                      hc.w6_hc,q_dn.size()*sizeof(uint4));
        }
        if (!gpu_alloc_copy(&hc.w_down_qtip_q,  q_dn.data(),  q_dn.size(),  total_bytes)) return false;
        if (!gpu_alloc_copy(&hc.w_down_qtip_rs, rs_dn.data(), rs_dn.size(), total_bytes)) return false;
        if (!gpu_alloc_copy(&hc.w_up_qtip_q,    q_up.data(),  q_up.size(),  total_bytes)) return false;
        if (!gpu_alloc_copy(&hc.w_up_qtip_rs,   rs_up.data(), rs_up.size(), total_bytes)) return false;
        hc.w_down_qtip_bits = static_cast<int>(kb_dn);
        hc.w_up_qtip_bits   = static_cast<int>(kb_up);
    }
    return true;
}

static void free_hc(HyperConnWeights& hc) {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(hc.hc_norm_w); f(hc.w_down); f(hc.w_up); f(hc.w_inj);
    f(hc.w_down_fp8); f(hc.w_up_fp8);
    f(hc.w_down_q); f(hc.w_down_s); f(hc.w_up_q); f(hc.w_up_s);
    f(hc.w_down_lt_q); f(hc.w_down_lt_s);
    f(hc.w_down_qtip_q); f(hc.w_down_qtip_rs); f(hc.w_up_qtip_q); f(hc.w_up_qtip_rs);
    hc.w6_hc = 0; hc.w_down_qtip_bits = 0; hc.w_up_qtip_bits = 0;
}

static uint64_t fnv1a_bytes(const void* data, size_t nbytes) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static bool parse_json_int_field(const std::string& json, const std::string& key, int& out_val) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    size_t colon = json.find(':', pos + needle.size());
    if (colon == std::string::npos) return false;
    size_t i = colon + 1;
    while (i < json.size() && (json[i] == ' ' || json[i] == '\n' || json[i] == '\r' || json[i] == '\t')) ++i;
    if (i >= json.size() || (json[i] != '-' && (json[i] < '0' || json[i] > '9'))) return false;
    out_val = std::stoi(json.substr(i));
    return true;
}

} // anonymous namespace

// ============================================================================
// Free Methods
// ============================================================================

void TargetModelWeights::free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(embed_tokens);
    free_hc(final_hc);
    f(ple.ngram_fp8); f(ple.ngram_bf16);
    f(ple.ngram_q4); f(ple.ngram_q4_rs); f(ple.d_ngram_lut16);
    ple.table_is_4bit = false;
    f(ple.d_layer_multipliers); f(ple.d_head_vocab_sizes); f(ple.d_head_offsets);
    f(ple.key_proj); f(ple.value_proj); f(ple.kv_proj_q); f(ple.kv_proj_s); f(ple.kv_proj_fp8); f(ple.kv_proj_pf_fp8);
    f(ple.norm_key); f(ple.norm_query); f(ple.norm_conv); f(ple.conv_w);
    ple.loaded = false;

    f(lm_head_bf16); has_lm_head_bf16 = false;
    f(lm_head_fp8);
    f(lm_head_q); f(lm_head_s);
    f(lm_cert_v_bf16); f(lm_cert_c_bf16); f(lm_cert_c_fp8); f(lm_cert_c_sc_f32); f(lm_cert_r_f32); f(lm_cert_r_fp8_f32);
    has_lm_cert_pca32 = false;
    f(lm_head_q3_hot); f(lm_head_s3_hot);
    f(lm_head_q1); f(lm_head_rs1);
    f(lm_head_hot_ids); f(lm_head_cold_ids);
    lm_head_hot_rows = 0;

    for (int l = 0; l < Q4Plan::NUM_LAYERS; ++l) {
        auto& ly = layers[l];
        free_hc(ly.attn_hc);
        free_hc(ly.mlp_hc);
        f(ly.gdn_w_qkvz_bf16); f(ly.gdn_w_out_bf16);
        f(ly.gdn_w_qkvz_fp8);  f(ly.gdn_w_out_fp8);
        f(ly.gdn_w_qkvz_q);    f(ly.gdn_w_qkvz_s);
        f(ly.gdn_w_out_q);     f(ly.gdn_w_out_s);
        f(ly.gdn_w_qkvz_lt_q); f(ly.gdn_w_qkvz_lt_s);
        f(ly.gdn_w_out_lt_q);  f(ly.gdn_w_out_lt_s);
        f(ly.gdn_w_qkvz_w17);
        f(ly.gdn_w_ba); f(ly.gdn_w_ba_fp8); f(ly.gdn_w_ba_row_sc); f(ly.gdn_conv_w); f(ly.gdn_neg_A); f(ly.gdn_dt_bias); f(ly.gdn_norm_w);
        f(ly.attn_w_qkv_bf16); f(ly.attn_w_o_bf16);
        f(ly.attn_w_qkv_fp8);  f(ly.attn_w_o_fp8);
        f(ly.attn_w_qkv_q);    f(ly.attn_w_qkv_s);
        f(ly.attn_w_o_q);      f(ly.attn_w_o_s);
        f(ly.attn_w_qkv_lt_q); f(ly.attn_w_qkv_lt_s);
        f(ly.attn_w_o_lt_q);   f(ly.attn_w_o_lt_s);
        f(ly.attn_w_qkv_w17);
        f(ly.attn_q_norm_w); f(ly.attn_k_norm_w);
        f(ly.qsa_w_qk); f(ly.qsa_w_qk_fp8); f(ly.qsa_q_norm_w); f(ly.qsa_k_norm_w);
        f(ly.w_router_shg);
        f(ly.w_router_fp8);
        f(ly.w_router_row_sc);
        f(ly.sh_w13_bf16); f(ly.sh_w2_bf16);
        f(ly.sh_w13_fp8);  f(ly.sh_w2_fp8);
        f(ly.sh_w13_q); f(ly.sh_w13_s); f(ly.sh_w2_q4); f(ly.sh_w2_s4);
        f(ly.moe_w13_q); f(ly.moe_w13_s); f(ly.moe_w13_ws2);
        f(ly.moe_w2_q4); f(ly.moe_w2_s4); f(ly.moe_w2_ws2);
        f(ly.gdn_w_qkvz_qtip_q); f(ly.gdn_w_qkvz_qtip_rs);
        f(ly.gdn_w_qkv_qtip_q);  f(ly.gdn_w_qkv_qtip_rs);
        f(ly.gdn_w_z_qtip_q);    f(ly.gdn_w_z_qtip_rs);
        f(ly.gdn_w_out_qtip_q);  f(ly.gdn_w_out_qtip_rs);
        f(ly.attn_w_qkv_qtip_q); f(ly.attn_w_qkv_qtip_rs);
        f(ly.attn_w_q_qtip_q);   f(ly.attn_w_q_qtip_rs);
        f(ly.attn_w_kv_qtip_q);  f(ly.attn_w_kv_qtip_rs);
        f(ly.attn_w_k_qtip_q);   f(ly.attn_w_k_qtip_rs);
        f(ly.attn_w_v_qtip_q);   f(ly.attn_w_v_qtip_rs);
        f(ly.attn_w_o_qtip_q);   f(ly.attn_w_o_qtip_rs);
        f(ly.moe_w13_qtip_q); f(ly.moe_w13_qtip_rs);
        f(ly.sh_w13_qtip_q);  f(ly.sh_w13_qtip_rs);
        f(ly.moe_w2_qtip_q);  f(ly.moe_w2_qtip_rs);
        f(ly.sh_w2_qtip_q);   f(ly.sh_w2_qtip_rs);
        ly.use_w13_qtip = false; ly.use_w2_qtip = false;
        f(ly.moe_w13_tail_qtip_q); f(ly.moe_w13_tail_qtip_rs);
        f(ly.moe_w2_tail_qtip_q);  f(ly.moe_w2_tail_qtip_rs);
        ly.use_tail_w13_qtip = false; ly.use_tail_w2_qtip = false;
        f(ly.moe_w13_2bit_q); f(ly.moe_w13_2bit_s);
        f(ly.moe_w2_2bit_q);  f(ly.moe_w2_2bit_s);
        ly.use_moe_2bit = false; ly.moe_2bit_g64 = false;
    }
    f(qtip_lut_hyb2048);
    f(moe_2bit_lut16);
    has_dense_qtip = false; has_hc_qtip = false; dense_qtip_mode_id = 0;
    has_moe_qtip_w13 = false; has_moe_qtip_w2 = false;
    has_moe_tail_qtip_w13 = false; has_moe_tail_qtip_w2 = false;
    has_moe_2bit = false; moe_2bit_g64 = false;
    total_gpu_bytes = 0;
}

void DrafterModelWeights::free_all() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(sel_hidden_proj); f(sel_pred_cb); f(sel_succ_cb);
    f(fc_w); f(fc_w_fp8); f(fc_w_q); f(fc_w_s); f(fc_w_q3); f(fc_w_s3);
    f(hidden_norm_w); f(norm_w);
    f(d_sub_ids); f(fc_hc4_w); f(fc_hc4_q3); f(fc_hc4_s3);
    f(all_kv_q3); f(all_kv_s3); f(all_kv_ws2_3b);
    f(lm32k_q); f(lm32k_s); f(lm32k_fp8); f(sel_succ_i8); f(sel_succ_fp8); f(sel_succ_sc);
    for (int i = 0; i < 8; ++i) f(eng_tables[i]);
    f(eng_q_proj); f(eng_k_proj); f(eng_q_proj_56); f(eng_k_proj_56);
    f(ptr_bridge); f(ptr_bridge_norm);
    f(macro_lengths); f(macro_first); f(macro_prev); f(macro_tokens);
    f(macro_ctx_keys); f(macro_ctx_idiom); f(macro_ctx_prec);
    f(macro_w1h); f(macro_b1h); f(macro_w1t); f(macro_w1p);
    f(macro_w1d); f(macro_w1c); f(macro_w1r); f(macro_w2);
    is_dspark16 = false; has_engram56 = false; has_pointer_bridge = false; has_macro_forge = false;
    draft_vocab_size = 0; macro_num_idioms = 0; macro_num_ctx = 0;
    for (int d = 0; d < Q4Plan::DRAFT_NUM_LAYERS; ++d) {
        auto& ly = layers[d];
        f(ly.input_ln_w); f(ly.post_attn_ln_w); f(ly.q_norm_w); f(ly.k_norm_w);
        f(ly.w_qkv); f(ly.w_o); f(ly.w_gate_up); f(ly.w_down);
        f(ly.w_qkv_fp8); f(ly.w_o_fp8); f(ly.w_gu_fp8); f(ly.w_dn_fp8);
        f(ly.w_qkv_q); f(ly.w_qkv_s); f(ly.w_o_q); f(ly.w_o_s);
        f(ly.w_gu_q); f(ly.w_gu_s); f(ly.w_dn_q); f(ly.w_dn_s);
        f(ly.w_qkv_q3); f(ly.w_qkv_s3); f(ly.w_o_q3); f(ly.w_o_s3);
        f(ly.w_gu_q3); f(ly.w_gu_s3); f(ly.w_dn_q3); f(ly.w_dn_s3);
        f(ly.attn_conv_base); f(ly.attn_conv_proj); f(ly.mlp_conv_base); f(ly.mlp_conv_proj);
    }
    loaded = false;
    total_gpu_bytes = 0;
}

// ============================================================================
// Target Qwen4-35B-A3B Loader (TP=1)
// ============================================================================

bool load_target_weights(const std::string& model_dir, const LoadOptions& opts, TargetModelWeights& out) {
    auto t0 = std::chrono::steady_clock::now();
    out.free_all();
    if (opts.tp_size < 1 || opts.tp_size > 4) {
        fprintf(stderr, "[q4_weight_loader] FATAL: unsupported tp_size=%d (expected 1..4)\n", opts.tp_size);
        return false;
    }
    if (opts.rank < 0 || opts.rank >= opts.tp_size) {
        fprintf(stderr, "[q4_weight_loader] FATAL: invalid rank=%d for tp_size=%d\n", opts.rank, opts.tp_size);
        return false;
    }
    out.dims = Q4RankDims::make(opts.tp_size, opts.rank);
    const Q4RankDims d = out.dims;
    out.dense_mode = opts.dense_mode;

    SafetensorsStore store;
    if (!store.open_dir(model_dir)) return false;

    const std::string lm_pfx = store.get("model.language_model.embed_tokens.weight")
        ? "model.language_model."
        : "model.";

    if (opts.verbose) {
        const char* dm_str = (opts.dense_mode == DenseMode::BF16) ? "BF16 (exact)"
                           : ((opts.dense_mode == DenseMode::FP8) ? "FP8 (fast)" : "NVFP4 (ultra-fast)");
        fprintf(stderr, "[q4_weight_loader] Loading Qwen4-35B-A3B from %s (tp=%d, rank=%d, prefix=%s, dense=%s, lm_1bit=%d)...\n",
                model_dir.c_str(), d.tp_size, d.rank, lm_pfx.c_str(), dm_str, opts.lm_pass1_1bit ? 1 : 0);
    }

    // 0. Open optional Stage 3C --hc-qtip store BEFORE final_hc so all 162 HC matrices load QTIP directly!
    const bool use_hc_qtip = !opts.hc_qtip_path.empty();
    q4_hc_qtip::MappedHcQtipStore hc_qtip_store;
    const uint32_t* qtip_lut_host = nullptr;
    if (use_hc_qtip) {
        if (!hc_qtip_store.open_file(opts.hc_qtip_path.c_str())) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --hc-qtip: %s\n", opts.hc_qtip_path.c_str());
            return false;
        }
        qtip_lut_host = hc_qtip_store.lut_hyb2048();
        out.has_hc_qtip = true;
        if (opts.verbose) {
            fprintf(stderr, "[q4_weight_loader] Opened --hc-qtip (162 matrices, mode=%u): %s\n",
                    hc_qtip_store.header().mode_id, opts.hc_qtip_path.c_str());
        }
    }

    // 1. Embeddings & Final Hyper-Connection Mixer
    const auto* te_emb = store.get(lm_pfx + "embed_tokens.weight");
    if (!te_emb || te_emb->dtype != "BF16") {
        fprintf(stderr, "[q4_weight_loader] missing BF16 embed_tokens\n");
        return false;
    }
    if (!gpu_alloc_copy(&out.embed_tokens, store.data_ptr(*te_emb),
                        static_cast<size_t>(Q4Plan::VOCAB_SIZE) * Q4Plan::HIDDEN_SIZE, out.total_gpu_bytes)) return false;
    store.drop_tensor_cache(*te_emb);

    if (!load_hyper_conn(store, lm_pfx + "hyper_connection_mixer.", false, opts.dense_mode, opts.num_threads,
                         out.final_hc, out.total_gpu_bytes,
                         use_hc_qtip ? &hc_qtip_store : nullptr, 40, 0, 1)) return false;

    // 2. Exact BF16 lm_head (+ optional fast Pass-1: 1-bit Hot-Vocab or NVFP4; row-sharded by vocab_local on TP=2!)
    const auto* te_lm = store.get("lm_head.weight");
    if (!te_lm || te_lm->dtype != "BF16") {
        fprintf(stderr, "[q4_weight_loader] missing BF16 lm_head.weight\n");
        return false;
    }
    const uint16_t* lm_bf_src = reinterpret_cast<const uint16_t*>(store.data_ptr(*te_lm));
    const uint16_t* lm_bf_loc = lm_bf_src + static_cast<size_t>(d.vocab_off) * Q4Plan::HIDDEN_SIZE;
    if (!gpu_alloc_copy(&out.lm_head_bf16, lm_bf_loc,
                        static_cast<size_t>(d.vocab_local) * Q4Plan::HIDDEN_SIZE, out.total_gpu_bytes)) return false;
    out.has_lm_head_bf16 = true;
    {
        std::vector<uint8_t> f_lm(static_cast<size_t>(d.vocab_local) * Q4Plan::HIDDEN_SIZE);
        out.lm_head_fp8_s = compute_bf16_fp8_scale_mt(lm_bf_src, Q4Plan::VOCAB_SIZE, Q4Plan::HIDDEN_SIZE, opts.num_threads);
        quantize_bf16_to_fp8_with_scale_mt(lm_bf_loc, d.vocab_local, Q4Plan::HIDDEN_SIZE, out.lm_head_fp8_s, f_lm.data(), opts.num_threads);
        if (!gpu_alloc_copy(&out.lm_head_fp8, f_lm.data(), f_lm.size(), out.total_gpu_bytes)) return false;
    }

    const uint64_t lm_fp64 = fnv1a_bytes(lm_bf_src, 8192);
    if (opts.lm_pass1_1bit) {
        struct Lm1CacheHdr { uint64_t magic; uint64_t lm_fp64; uint64_t hot_hash; int32_t V; int32_t hot_total; };
        static constexpr uint64_t LM1_MAGIC = 0x51344C4D314202ULL;
        wl_ensure_cache_dir(opts.cache_dir);
        const std::string lm1_path = (d.tp_size == 1)
            ? (opts.cache_dir + "/q4_lm1bit_tp1.bin")
            : (opts.cache_dir + "/q4_lm1bit_tp" + std::to_string(d.tp_size) + "_r" + std::to_string(d.rank) + ".bin");

        std::vector<int32_t> freq_hot;
        std::string hv_path = opts.lm_hot_vocab_path;
        if (hv_path.empty()) {
            const char* env_m = std::getenv("ALDRISE_MODEL_DIR");
            std::vector<std::string> cands;
            if (env_m && env_m[0]) cands.push_back(std::string(env_m) + "/vocab_q4_32768_hot.bin");
            cands.push_back(model_dir + "/vocab_q4_32768_hot.bin");
            cands.push_back(model_dir + "/../vocab_q4_32768_hot.bin");
            cands.push_back("/q4/quant_cal/vocab_q4_32768_hot.bin");
            cands.push_back("./quant_cal/vocab_q4_32768_hot.bin");
            cands.push_back("./vocab_q4_32768_hot.bin");
            cands.push_back("./vocab_hot_32768.bin");
            for (const auto& cp : cands) {
                struct stat hst{};
                if (stat(cp.c_str(), &hst) == 0 && S_ISREG(hst.st_mode) && hst.st_size >= 4) { hv_path = cp; break; }
            }
        }
        if (!hv_path.empty()) {
            std::fprintf(stderr, "[q4_weight_loader] lm1bit hot-vocab: %s\n", hv_path.c_str());
            std::ifstream hfs(hv_path, std::ios::binary | std::ios::ate);
            if (hfs) {
                const size_t sz = static_cast<size_t>(hfs.tellg());
                hfs.seekg(0, std::ios::beg);
                if (sz >= 4 && (sz % sizeof(int32_t) == 0)) {
                    freq_hot.resize(sz / sizeof(int32_t));
                    WlFadviseFd hv_fadv(hv_path);
                    uint64_t hv_off = 0;
                    if (!wl_ifstream_read_tracked(hfs, freq_hot.data(), sz, hv_off, hv_fadv.fd())) freq_hot.clear();
                }
            }
        }
        if (freq_hot.empty()) {
            std::fprintf(stderr, "[q4_weight_loader] WARNING: lm1bit hot-vocab file not found, using 0..32767 + pinned XML/tool-call IDs\n");
            freq_hot.resize(32768);
            for (int i = 0; i < 32768; ++i) freq_hot[i] = i;
        }

        const int v_lo = d.vocab_off;
        const int v_hi = d.vocab_off + d.vocab_local;
        std::vector<uint8_t> is_hot(Q4Plan::VOCAB_SIZE, 0);
        std::vector<int32_t> hot_ordered;
        hot_ordered.reserve(34000);
        for (int32_t gid : freq_hot) {
            if (gid >= v_lo && gid < v_hi && !is_hot[gid]) {
                is_hot[gid] = 1;
                hot_ordered.push_back(gid);
            }
        }
        static constexpr int32_t kPinnedToolToks[] = {
            1, 11, 14, 25, 27, 28, 29, 58, 60, 90, 92,
            198, 271, 510, 1628, 15229, 15449, 15704, 79114,
            248058, 248059, 248068, 248069
        };
        for (int32_t gid : kPinnedToolToks) {
            if (gid >= v_lo && gid < v_hi && !is_hot[gid]) {
                is_hot[gid] = 1;
                hot_ordered.push_back(gid);
            }
        }
        for (int32_t gid = Q4Plan::VOCAB_SIZE - 384; gid < Q4Plan::VOCAB_SIZE; ++gid) {
            if (gid >= v_lo && gid < v_hi && !is_hot[gid]) {
                is_hot[gid] = 1;
                hot_ordered.push_back(gid);
            }
        }
        const int hot_pad_target = std::min(d.vocab_local, std::max(128, ((static_cast<int>(hot_ordered.size()) + 127) / 128) * 128));
        for (int gid = v_lo; gid < v_hi && static_cast<int>(hot_ordered.size()) < hot_pad_target; ++gid) {
            if (!is_hot[gid]) { is_hot[gid] = 1; hot_ordered.push_back(gid); }
        }
        const int hot_total = static_cast<int>(hot_ordered.size());
        const int cold_rows = d.vocab_local - hot_total;

        std::vector<int32_t> h_hot_ids(hot_total);
        const int hot_tiles = hot_total / 128;
        for (int idx = 0; idx < hot_total; ++idx) {
            h_hot_ids[(idx % hot_tiles) * 128 + (idx / hot_tiles)] = hot_ordered[idx];
        }
        std::vector<int32_t> h_cold_ids;
        h_cold_ids.reserve(cold_rows);
        for (int gid = v_lo; gid < v_hi; ++gid) {
            if (!is_hot[gid]) h_cold_ids.push_back(gid);
        }
        const uint64_t hot_hash = fnv1a_bytes(h_hot_ids.data(), h_hot_ids.size() * sizeof(int32_t));

        const size_t q3h_cnt = static_cast<size_t>(hot_total / 32) * 16 * 3 * 32;
        const size_t s3h_cnt = static_cast<size_t>(hot_total / 32) * 16 * 32;
        const size_t q1_cnt  = static_cast<size_t>(cold_rows / 32) * 16 * 32;
        const size_t rs1_cnt = static_cast<size_t>(cold_rows);
        const size_t expect_sz = sizeof(Lm1CacheHdr) + sizeof(float)
                               + static_cast<size_t>(hot_total) * sizeof(int32_t)
                               + static_cast<size_t>(cold_rows) * sizeof(int32_t)
                               + q3h_cnt * sizeof(uint4) + s3h_cnt * sizeof(uint32_t)
                               + q1_cnt  * sizeof(uint4) + rs1_cnt * sizeof(__half);
        std::vector<uint4>    h_lm_q3h(q3h_cnt);
        std::vector<uint32_t> h_lm_s3h(s3h_cnt);
        std::vector<uint4>    h_lm_q1(q1_cnt);
        std::vector<__half>   h_lm_rs1(rs1_cnt);
        out.lm_head_hot_rows = hot_total;

        bool hit = false;
        struct stat st{};
        if (stat(lm1_path.c_str(), &st) == 0 && static_cast<size_t>(st.st_size) == expect_sz) {
            std::ifstream ifs(lm1_path, std::ios::binary);
            WlFadviseFd lm1_fadv(lm1_path);
            uint64_t lm1_off = 0;
            Lm1CacheHdr hdr{};
            if (wl_ifstream_read_tracked(ifs, &hdr, sizeof(hdr), lm1_off, lm1_fadv.fd()) &&
                hdr.magic == LM1_MAGIC && hdr.lm_fp64 == lm_fp64 && hdr.hot_hash == hot_hash &&
                hdr.V == d.vocab_local && hdr.hot_total == hot_total) {
                const bool rd_ok =
                    wl_ifstream_read_tracked(ifs, &out.lm_head_ws2_3b_hot, sizeof(float), lm1_off, lm1_fadv.fd()) &&
                    wl_ifstream_read_tracked(ifs, h_hot_ids.data(),  static_cast<size_t>(hot_total) * sizeof(int32_t), lm1_off, lm1_fadv.fd()) &&
                    wl_ifstream_read_tracked(ifs, h_cold_ids.data(), static_cast<size_t>(cold_rows) * sizeof(int32_t), lm1_off, lm1_fadv.fd()) &&
                    wl_ifstream_read_tracked(ifs, h_lm_q3h.data(),   q3h_cnt * sizeof(uint4), lm1_off, lm1_fadv.fd()) &&
                    wl_ifstream_read_tracked(ifs, h_lm_s3h.data(),   s3h_cnt * sizeof(uint32_t), lm1_off, lm1_fadv.fd()) &&
                    wl_ifstream_read_tracked(ifs, h_lm_q1.data(),    q1_cnt  * sizeof(uint4), lm1_off, lm1_fadv.fd()) &&
                    wl_ifstream_read_tracked(ifs, h_lm_rs1.data(),   rs1_cnt * sizeof(__half), lm1_off, lm1_fadv.fd());
                if (rd_ok && ifs.good()) {
                    hit = true;
                    if (opts.verbose) fprintf(stderr, "[q4_weight_loader] HIT 1-bit Hot-Vocab Pass-1 lm_head cache: %s\n", lm1_path.c_str());
                }
            }
        }
        if (!hit) {
            if (opts.verbose) fprintf(stderr, "[q4_weight_loader] Building 1-bit Hot-Vocab Pass-1 lm_head (%d hot + %d cold)...\n", hot_total, cold_rows);
            std::vector<uint16_t> hot_bf(static_cast<size_t>(hot_total) * 2048);
            parallel_for(hot_total, opts.num_threads, [&](int r) {
                memcpy(hot_bf.data() + static_cast<size_t>(r) * 2048,
                       lm_bf_src + static_cast<size_t>(h_hot_ids[r]) * 2048, 2048 * sizeof(uint16_t));
            });
            out.lm_head_ws2_3b_hot = quantize_bf16_to_warp32_3bit_had32(
                hot_bf.data(), 2048, 0, hot_total, 0, 2048, 0, false, 0,
                h_lm_q3h.data(), h_lm_s3h.data(), opts.num_threads);

            std::vector<uint16_t> cold_bf(static_cast<size_t>(cold_rows) * 2048);
            parallel_for(cold_rows, opts.num_threads, [&](int r) {
                memcpy(cold_bf.data() + static_cast<size_t>(r) * 2048,
                       lm_bf_src + static_cast<size_t>(h_cold_ids[r]) * 2048, 2048 * sizeof(uint16_t));
            });
            quantize_bf16_to_warp32_1bit_had32(
                cold_bf.data(), 2048, 0, cold_rows, 0, 2048,
                h_lm_q1.data(), h_lm_rs1.data(), opts.num_threads);

            std::ofstream ofs(lm1_path + ".tmp", std::ios::binary | std::ios::trunc);
            if (ofs) {
                Lm1CacheHdr hdr{LM1_MAGIC, lm_fp64, hot_hash, d.vocab_local, hot_total};
                ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
                ofs.write(reinterpret_cast<const char*>(&out.lm_head_ws2_3b_hot), sizeof(float));
                ofs.write(reinterpret_cast<const char*>(h_hot_ids.data()),  static_cast<size_t>(hot_total) * sizeof(int32_t));
                ofs.write(reinterpret_cast<const char*>(h_cold_ids.data()), static_cast<size_t>(cold_rows) * sizeof(int32_t));
                ofs.write(reinterpret_cast<const char*>(h_lm_q3h.data()),   q3h_cnt * sizeof(uint4));
                ofs.write(reinterpret_cast<const char*>(h_lm_s3h.data()),   s3h_cnt * sizeof(uint32_t));
                ofs.write(reinterpret_cast<const char*>(h_lm_q1.data()),    q1_cnt  * sizeof(uint4));
                ofs.write(reinterpret_cast<const char*>(h_lm_rs1.data()),   rs1_cnt * sizeof(__half));
                ofs.flush();
                if (ofs.good()) { ofs.close(); rename((lm1_path + ".tmp").c_str(), lm1_path.c_str()); }
                else { fprintf(stderr, "[q4_weight_loader] WARNING: failed writing LM 1-bit cache %s\n", lm1_path.c_str()); }
            } else {
                fprintf(stderr, "[q4_weight_loader] WARNING: cannot open LM 1-bit cache %s for writing\n", (lm1_path + ".tmp").c_str());
            }
        }
        if (!gpu_alloc_copy(&out.lm_head_q3_hot,   h_lm_q3h.data(),   h_lm_q3h.size(),   out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&out.lm_head_s3_hot,   h_lm_s3h.data(),   h_lm_s3h.size(),   out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&out.lm_head_hot_ids,  h_hot_ids.data(),  h_hot_ids.size(),  out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&out.lm_head_q1,       h_lm_q1.data(),    h_lm_q1.size(),    out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&out.lm_head_rs1,      h_lm_rs1.data(),   h_lm_rs1.size(),   out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&out.lm_head_cold_ids, h_cold_ids.data(), h_cold_ids.size(), out.total_gpu_bytes)) return false;
    }
    if ((!opts.lm_pass1_1bit && opts.lm_pass1_nvfp4) || !opts.lm_cert_pca32_path.empty()) {
        const size_t lm_cnt = static_cast<size_t>(d.vocab_local / 32) * 64 * 32;
        std::vector<uint4> h_q(lm_cnt);
        std::vector<uint16_t> h_s(lm_cnt);
        const float g_ws2 = compute_bf16_nvfp4_ws2_mt(lm_bf_src, Q4Plan::VOCAB_SIZE, 2048, opts.num_threads);
        out.lm_head_ws2 = quantize_bf16_to_warp32_nvfp4_u4(
            lm_bf_src, 2048, d.vocab_off, d.vocab_local, 0, 2048, 0, false, 0, h_q.data(), h_s.data(), opts.num_threads, g_ws2);
        if (!gpu_alloc_copy(&out.lm_head_q, h_q.data(), h_q.size(), out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&out.lm_head_s, h_s.data(), h_s.size(), out.total_gpu_bytes)) return false;

        if (!opts.lm_cert_pca32_path.empty()) {
            q4_lm_cert::MappedQ4LmCertPca32Store cert_store;
            if (!cert_store.open_file(opts.lm_cert_pca32_path.c_str(), lm_fp64)) {
                fprintf(stderr, "[q4_weight_loader] FATAL: failed to open or validate LM cert PCA-32 '%s' (expected lm_fp64=0x%016llx)\n",
                        opts.lm_cert_pca32_path.c_str(), static_cast<unsigned long long>(lm_fp64));
                return false;
            }
            const auto& ch = cert_store.header();
            if (static_cast<int>(ch.vocab_size) != Q4Plan::VOCAB_SIZE || std::fabs(ch.nvfp4_ws2 - out.lm_head_ws2) > 1e-4f) {
                fprintf(stderr, "[q4_weight_loader] FATAL: LM cert PCA-32 header mismatch (V=%u vs %d, ws2=%.8f vs %.8f)\n",
                        ch.vocab_size, Q4Plan::VOCAB_SIZE, ch.nvfp4_ws2, out.lm_head_ws2);
                return false;
            }
            const auto* v_ptr = reinterpret_cast<const __nv_bfloat16*>(cert_store.v_bf16_ptr());
            const auto* c_ptr = reinterpret_cast<const __nv_bfloat16*>(cert_store.c_bf16_ptr(static_cast<size_t>(d.vocab_off)));
            const float* r_ptr = cert_store.r_f32_ptr(static_cast<size_t>(d.vocab_off));
            if (!v_ptr || !c_ptr || !r_ptr) return false;
            const size_t rk = static_cast<size_t>(ch.rank);
            if (!gpu_alloc_copy(&out.lm_cert_v_bf16, v_ptr, static_cast<size_t>(2048) * rk, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&out.lm_cert_c_bf16, c_ptr, static_cast<size_t>(d.vocab_local) * rk, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&out.lm_cert_r_f32,  r_ptr, static_cast<size_t>(d.vocab_local), out.total_gpu_bytes)) return false;
            {
                const uint16_t* c_u16 = reinterpret_cast<const uint16_t*>(c_ptr);
                std::vector<uint8_t> h_c_fp8(static_cast<size_t>(d.vocab_local) * rk);
                std::vector<float>   h_c_sc(static_cast<size_t>(d.vocab_local), 0.0f);
                std::vector<float>   h_r_fp8(static_cast<size_t>(d.vocab_local), 0.0f);
                parallel_for(d.vocab_local, opts.num_threads, [&](int j) {
                    const uint16_t* row_bf = c_u16 + static_cast<size_t>(j) * rk;
                    float amax = 0.0f;
                    double c_norm_sq = 0.0;
                    for (size_t k = 0; k < rk; ++k) {
                        const float v = bf16_to_f32_host(row_bf[k]);
                        const float av = std::fabs(v);
                        if (av > amax) amax = av;
                        c_norm_sq += static_cast<double>(v) * static_cast<double>(v);
                    }
                    const float sc = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
                    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    uint8_t* dst_q = h_c_fp8.data() + static_cast<size_t>(j) * rk;
                    double err_sq = 0.0;
                    for (size_t k = 0; k < rk; ++k) {
                        const float v = bf16_to_f32_host(row_bf[k]);
                        const uint8_t q8 = (sc > 0.0f) ? f32_to_fp8_e4m3_host(v * inv_sc) : 0u;
                        dst_q[k] = q8;
                        const double v_hat = static_cast<double>(sc) * static_cast<double>(fp8_e4m3_to_f32_host(q8));
                        const double diff = static_cast<double>(v) - v_hat;
                        err_sq += diff * diff;
                    }
                    h_c_sc[j] = sc;
                    // Outward-rounded Cauchy-Schwarz certificate radius including exact FP8 row residual + normalized FP16 (u / ||h||) MMA slack:
                    // |C_bf16[j] * u - ||h|| * (sc * C_fp8[j]) * half(u / ||h||)| <= (||err||_2 + ||C_hat||_2 * 2^-11 * sqrt(rk)) * ||h||_2
                    const double err_norm = std::sqrt(err_sq);
                    const double c_hat_norm = std::sqrt(c_norm_sq) + err_norm;
                    const double fp16_u_l2_bound = 0.00048828125 * std::sqrt(static_cast<double>(rk)) * 1.05;
                    const double delta_fp8 = (err_norm + c_hat_norm * fp16_u_l2_bound) * 1.005;
                    h_r_fp8[j] = static_cast<float>(static_cast<double>(r_ptr[j]) + delta_fp8) * 1.0001f;
                });
                if (!gpu_alloc_copy(&out.lm_cert_c_fp8,     h_c_fp8.data(), h_c_fp8.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&out.lm_cert_c_sc_f32,  h_c_sc.data(),  h_c_sc.size(),  out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&out.lm_cert_r_fp8_f32, h_r_fp8.data(), h_r_fp8.size(), out.total_gpu_bytes)) return false;
            }
            out.has_lm_cert_pca32 = true;
            out.lm_cert_rank = static_cast<int>(ch.rank);
            if (opts.verbose) {
                fprintf(stderr, "[q4_weight_loader] Loaded Certified PCA-%u LM-Head (%s, FP8-TC ready): rank=%u safety=%.4f ws2=%.8f\n",
                        ch.rank, opts.lm_cert_pca32_path.c_str(), ch.rank, ch.safety_mult, ch.nvfp4_ws2);
            }
        }
    }

    store.drop_tensor_cache(*te_lm);

    // 3. Layer-1 PLE N-gram Embedding (128 FP8 shards -> one contiguous 20.48 GB GPU buffer!)
    {
        const std::string ppfx = lm_pfx + "layers.1.ple.";
        const auto* t_kp = store.get(ppfx + "key_proj.weight");
        const auto* t_vp = store.get(ppfx + "value_proj.weight");
        const auto* t_nk = store.get(ppfx + "norm_key.weight");
        const auto* t_nq = store.get(ppfx + "norm_query.weight");
        const auto* t_nc = store.get(ppfx + "norm_conv.weight");
        const auto* t_cw = store.get(ppfx + "conv1d.weight");
        const auto* t_lm_mul = store.get(ppfx + "ple_embedding.layer_multipliers");
        const auto* t_hv_sz  = store.get(ppfx + "ple_embedding.ngram_heads_vocab_sizes");
        const auto* t_hv_off = store.get(ppfx + "ple_embedding.ngram_heads_offsets");
        if (!t_kp || !t_vp || !t_nk || !t_nq || !t_nc || !t_cw || !t_lm_mul || !t_hv_sz || !t_hv_off) {
            fprintf(stderr, "[q4_weight_loader] missing Layer-1 PLE tensors!\n");
            return false;
        }
        auto& ple = out.ple;
        memcpy(ple.h_layer_multipliers, store.data_ptr(*t_lm_mul), 3 * sizeof(int64_t));
        memcpy(ple.h_head_vocab_sizes,  store.data_ptr(*t_hv_sz),  16 * sizeof(int64_t));
        memcpy(ple.h_head_offsets,      store.data_ptr(*t_hv_off), 16 * sizeof(int64_t));
        if (!gpu_alloc_copy(&ple.d_layer_multipliers, ple.h_layer_multipliers, 3, out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ple.d_head_vocab_sizes,  ple.h_head_vocab_sizes, 16, out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ple.d_head_offsets,      ple.h_head_offsets,     16, out.total_gpu_bytes)) return false;

        if (!gpu_alloc_copy(&ple.key_proj,   store.data_ptr(*t_kp), static_cast<size_t>(Q4Plan::HC_HIDDEN) * Q4Plan::PLE_EMBED_DIM, out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ple.value_proj, store.data_ptr(*t_vp), static_cast<size_t>(Q4Plan::HIDDEN_SIZE) * Q4Plan::PLE_EMBED_DIM, out.total_gpu_bytes)) return false;
        if (opts.dense_mode == DenseMode::FP8 && opts.dense_qtip_path.empty()) {
            // V5.8: Fused FP8 [10240, 2048] (key_proj[8192] || value_proj[2048]) for pure FP8 decode!
            const size_t n_k = static_cast<size_t>(Q4Plan::HC_HIDDEN) * Q4Plan::PLE_EMBED_DIM;
            const size_t n_v = static_cast<size_t>(Q4Plan::HIDDEN_SIZE) * Q4Plan::PLE_EMBED_DIM;
            std::vector<uint8_t> h_fp8(n_k + n_v);
            ple.kv_proj_fp8_ws[0] = quantize_bf16_to_fp8_host_mt(
                reinterpret_cast<const uint16_t*>(store.data_ptr(*t_kp)),
                Q4Plan::HC_HIDDEN, Q4Plan::PLE_EMBED_DIM, h_fp8.data(), opts.num_threads);
            ple.kv_proj_fp8_ws[1] = quantize_bf16_to_fp8_host_mt(
                reinterpret_cast<const uint16_t*>(store.data_ptr(*t_vp)),
                Q4Plan::HIDDEN_SIZE, Q4Plan::PLE_EMBED_DIM, h_fp8.data() + n_k, opts.num_threads);
            if (!gpu_alloc_copy(&ple.kv_proj_fp8, h_fp8.data(), h_fp8.size(), out.total_gpu_bytes)) return false;
        } else if (opts.dense_mode == DenseMode::FP8) {
            // W17_PF: Prefill-only FP8 PLE projection when --dense-qtip is active (leaves decode untouched!)
            const size_t n_k = static_cast<size_t>(Q4Plan::HC_HIDDEN) * Q4Plan::PLE_EMBED_DIM;
            const size_t n_v = static_cast<size_t>(Q4Plan::HIDDEN_SIZE) * Q4Plan::PLE_EMBED_DIM;
            std::vector<uint8_t> h_fp8(n_k + n_v);
            ple.kv_proj_pf_fp8_ws[0] = quantize_bf16_to_fp8_host_mt(
                reinterpret_cast<const uint16_t*>(store.data_ptr(*t_kp)),
                Q4Plan::HC_HIDDEN, Q4Plan::PLE_EMBED_DIM, h_fp8.data(), opts.num_threads);
            ple.kv_proj_pf_fp8_ws[1] = quantize_bf16_to_fp8_host_mt(
                reinterpret_cast<const uint16_t*>(store.data_ptr(*t_vp)),
                Q4Plan::HIDDEN_SIZE, Q4Plan::PLE_EMBED_DIM, h_fp8.data() + n_k, opts.num_threads);
            if (!gpu_alloc_copy(&ple.kv_proj_pf_fp8, h_fp8.data(), h_fp8.size(), out.total_gpu_bytes)) return false;
        }
        if (opts.dense_mode != DenseMode::BF16 || !opts.dense_qtip_path.empty()) {
            // Stage 3A: Fused NVFP4 [10240, 2048] (key_proj[8192] || value_proj[2048], 11.8 MB vs 42 MB BF16 -> -0.16 ms/step!)
            const size_t n_k = static_cast<size_t>(Q4Plan::HC_HIDDEN / 32) * (Q4Plan::PLE_EMBED_DIM / 32) * 32;
            const size_t n_v = static_cast<size_t>(Q4Plan::HIDDEN_SIZE / 32) * (Q4Plan::PLE_EMBED_DIM / 32) * 32;
            std::vector<uint4> h_q(n_k + n_v);
            std::vector<uint16_t> h_s(n_k + n_v);
            ple.kv_proj_ws2[0] = quantize_bf16_to_warp32_nvfp4_u4(
                reinterpret_cast<const uint16_t*>(store.data_ptr(*t_kp)), Q4Plan::PLE_EMBED_DIM,
                0, Q4Plan::HC_HIDDEN, 0, Q4Plan::PLE_EMBED_DIM, 0, false, 0,
                h_q.data(), h_s.data(), opts.num_threads);
            ple.kv_proj_ws2[1] = quantize_bf16_to_warp32_nvfp4_u4(
                reinterpret_cast<const uint16_t*>(store.data_ptr(*t_vp)), Q4Plan::PLE_EMBED_DIM,
                0, Q4Plan::HIDDEN_SIZE, 0, Q4Plan::PLE_EMBED_DIM, 0, false, 0,
                h_q.data() + n_k, h_s.data() + n_k, opts.num_threads);
            if (!gpu_alloc_copy(&ple.kv_proj_q, h_q.data(), h_q.size(), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ple.kv_proj_s, h_s.data(), h_s.size(), out.total_gpu_bytes)) return false;
        }
        if (!gpu_alloc_copy(&ple.norm_key,   store.data_ptr(*t_nk), Q4Plan::HC_HIDDEN, out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ple.norm_query, store.data_ptr(*t_nq), Q4Plan::HC_HIDDEN, out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ple.norm_conv,  store.data_ptr(*t_nc), Q4Plan::HC_HIDDEN, out.total_gpu_bytes)) return false;

        // Transpose conv1d.weight [8192, 1, 4] -> [4, 8192]
        const uint16_t* scw = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_cw));
        std::vector<uint16_t> h_pcw(4ull * Q4Plan::HC_HIDDEN);
        for (int c = 0; c < Q4Plan::HC_HIDDEN; ++c) {
            for (int tap = 0; tap < 4; ++tap) h_pcw[static_cast<size_t>(tap) * Q4Plan::HC_HIDDEN + c] = scw[static_cast<size_t>(c) * 4 + tap];
        }
        if (!gpu_alloc_copy(&ple.conv_w, h_pcw.data(), h_pcw.size(), out.total_gpu_bytes)) return false;

        ple.ngram_scale = store.read_scalar_f32(ppfx + "ple_embedding.ngram_embedding.weight_scale", 1.0f);
        if (!opts.ple_4bit_path.empty() && !opts.skip_ple_table) {
            // Stage 3C: 4-bit Gaussian Lloyd-Max PLE Table (9.686 GiB = -9.39 GiB VRAM, post-PLE cos=0.999447!)
            q4_ple::MappedQ4Ple4BitStore p4;
            if (!p4.open_file(opts.ple_4bit_path.c_str())) {
                fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --ple-4bit: %s\n", opts.ple_4bit_path.c_str());
                return false;
            }
            ple.table_is_4bit = true;
            ple.table_is_bf16 = false;
            ple.total_rows = static_cast<int64_t>(p4.header().n_rows);
            ple.ngram_q4_scale_mult = p4.header().row_scale_mult;
            if (!gpu_alloc_copy(&ple.d_ngram_lut16, p4.lut16(), 16, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ple.ngram_q4, p4.packed_codes_ptr(), p4.packed_codes_bytes(), out.total_gpu_bytes)) return false;
            if (p4.header().has_row_scales) {
                if (!gpu_alloc_copy(&ple.ngram_q4_rs, p4.row_scales_fp8_ptr(), p4.row_scales_bytes(), out.total_gpu_bytes)) return false;
            }
            if (opts.verbose) {
                const double gib = static_cast<double>(p4.packed_codes_bytes() + p4.row_scales_bytes()) / (1024.0 * 1024.0 * 1024.0);
                fprintf(stderr, "[q4_weight_loader] Loaded Stage 3C Layer-1 PLE 4-bit table: %lld rows x 64B (%.3f GiB, row_scales=%u, mult=%.6g): %s\n",
                        static_cast<long long>(ple.total_rows), gib, p4.header().has_row_scales,
                        ple.ngram_q4_scale_mult, opts.ple_4bit_path.c_str());
            }
        } else if (!opts.skip_ple_table) {
            // Detect total rows & shard dtype across all shard_0..shard_N
            int num_shards = 0;
            int64_t total_rows = 0;
            std::string shard_dtype;
            for (int s = 0; s < 1024; ++s) {
                const auto* ts = store.get(ppfx + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight");
                if (!ts) break;
                if (s == 0) shard_dtype = ts->dtype;
                total_rows += ts->shape[0];
                num_shards++;
            }
            if (num_shards == 0) {
                fprintf(stderr, "[q4_weight_loader] missing PLE ngram_embedding shards!\n");
                return false;
            }
            ple.total_rows = total_rows;
            if (shard_dtype == "F8_E4M3") {
                ple.table_is_bf16 = false;
                const size_t total_nb = static_cast<size_t>(total_rows) * Q4Plan::PLE_HEAD_DIM;
                WL_CUDA_CHECK(cudaMalloc(&ple.ngram_fp8, total_nb));
                out.total_gpu_bytes += total_nb;
                int64_t row_off = 0;
                for (int s = 0; s < num_shards; ++s) {
                    const auto* ts = store.get(ppfx + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight");
                    const size_t nb = static_cast<size_t>(ts->shape[0]) * Q4Plan::PLE_HEAD_DIM;
                    if (!gpu_copy_bounced(ple.ngram_fp8 + static_cast<size_t>(row_off) * Q4Plan::PLE_HEAD_DIM,
                                          store.data_ptr(*ts), nb)) return false;
                    store.drop_tensor_cache(*ts);
                    row_off += ts->shape[0];
                }
                if (opts.verbose) {
                    fprintf(stderr, "[q4_weight_loader] Loaded Layer-1 PLE FP8 table: %d shards, %lld rows x 128 (%.2f GiB, scale=%.10g)\n",
                            num_shards, static_cast<long long>(total_rows),
                            static_cast<double>(total_nb) / (1024.0 * 1024.0 * 1024.0), ple.ngram_scale);
                }
            } else if (shard_dtype == "BF16") {
                ple.table_is_bf16 = true;
                const size_t total_nb = static_cast<size_t>(total_rows) * Q4Plan::PLE_HEAD_DIM * sizeof(__nv_bfloat16);
                WL_CUDA_CHECK(cudaMalloc(&ple.ngram_bf16, total_nb));
                out.total_gpu_bytes += total_nb;
                int64_t row_off = 0;
                for (int s = 0; s < num_shards; ++s) {
                    const auto* ts = store.get(ppfx + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight");
                    const size_t nb = static_cast<size_t>(ts->shape[0]) * Q4Plan::PLE_HEAD_DIM * sizeof(__nv_bfloat16);
                    if (!gpu_copy_bounced(ple.ngram_bf16 + static_cast<size_t>(row_off) * Q4Plan::PLE_HEAD_DIM,
                                          store.data_ptr(*ts), nb)) return false;
                    store.drop_tensor_cache(*ts);
                    row_off += ts->shape[0];
                }
            } else {
                fprintf(stderr, "[q4_weight_loader] unsupported PLE shard dtype: %s\n", shard_dtype.c_str());
                return false;
            }
        }
        ple.loaded = true;
    }

    // 3B. Open optional Offline Calibrated QTIP L=16 HYB-2048 + Had-64 Checkpoints (Dense, MoE W13, MoE W2)
    const bool use_dense_qtip = !opts.dense_qtip_path.empty();
    const bool use_qtip_w13   = !opts.moe_qtip_w13_path.empty();
    const bool use_qtip_w2    = !opts.moe_qtip_w2_path.empty();
    const bool use_sh_qtip_w13_override = !opts.moe_shared_qtip_w13_path.empty();
    const bool use_tail_qtip_w13 = !opts.moe_tail_qtip_w13_path.empty();
    const bool use_tail_qtip_w2  = !opts.moe_tail_qtip_w2_path.empty();
    const bool use_moe_2bit   = !opts.moe_2bit_path.empty();
    const bool use_lod_patch  = !opts.lod_patch_path.empty();
    q36_qtip::MappedDenseQtipStore dense_qtip_store;
    q36_qtip::MappedQtipMoeStore   qtip_w13_store;
    q36_qtip::MappedQtipMoeStore   qtip_sh_w13_store;
    q36_qtip::MappedQtipMoeStore   qtip_w2_store;
    q36_qtip::MappedQtipMoeStore   qtip_tail_w13_store;
    q36_qtip::MappedQtipMoeStore   qtip_tail_w2_store;

    FILE* fp_lod_patch = nullptr;
    struct LodPatchHeader {
        uint64_t magic;
        uint32_t version, num_layers;
        uint8_t  skip_routed[40];
        uint8_t  flags[8];
    } lod_hdr{};
    if (use_lod_patch) {
        fp_lod_patch = std::fopen(opts.lod_patch_path.c_str(), "rb");
        if (!fp_lod_patch) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --lod-patch: %s\n", opts.lod_patch_path.c_str());
            return false;
        }
        if (wl_fread_drop_cache(&lod_hdr, sizeof(lod_hdr), 1, fp_lod_patch) != 1 ||
            lod_hdr.magic != 0x51344C4F44505443ULL || lod_hdr.num_layers != Q4Plan::NUM_LAYERS) {
            fprintf(stderr, "[q4_weight_loader] FATAL: invalid --lod-patch header in %s\n", opts.lod_patch_path.c_str());
            wl_fclose_drop_cache(fp_lod_patch);
            return false;
        }
        int n_skip = 0;
        for (int i = 0; i < Q4Plan::NUM_LAYERS; ++i) n_skip += (lod_hdr.skip_routed[i] != 0);
        if (opts.verbose) {
            fprintf(stderr, "[q4_weight_loader] Opened --lod-patch (skip_routed=%d/40 layers, flags=[%u,%u,%u]): %s\n",
                    n_skip, lod_hdr.flags[0], lod_hdr.flags[1], lod_hdr.flags[2], opts.lod_patch_path.c_str());
        }
    }

    FILE* fp_moe_2bit = nullptr;
    uint32_t moe_2bit_gran = 0;
    if (use_moe_2bit) {
        fp_moe_2bit = std::fopen(opts.moe_2bit_path.c_str(), "rb");
        if (!fp_moe_2bit) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --moe-2bit: %s\n", opts.moe_2bit_path.c_str());
            return false;
        }
        struct Moe2BitHeader {
            uint64_t magic;
            uint32_t version, num_layers, num_experts, hidden, inter, granularity;
            float    lut4[4];
            uint32_t reserved[4];
        } hdr{};
        if (wl_fread_drop_cache(&hdr, sizeof(hdr), 1, fp_moe_2bit) != 1 || hdr.magic != 0x51344C4D32424954ULL ||
            hdr.num_layers != Q4Plan::NUM_LAYERS || hdr.num_experts != 256 || hdr.hidden != 2048 || hdr.inter != 512) {
            fprintf(stderr, "[q4_weight_loader] FATAL: invalid --moe-2bit header in %s\n", opts.moe_2bit_path.c_str());
            wl_fclose_drop_cache(fp_moe_2bit);
            return false;
        }
        moe_2bit_gran = hdr.granularity;
        out.has_moe_2bit = true;
        out.moe_2bit_g64 = (moe_2bit_gran == 64);
        uint32_t h_lut16[16];
        for (int idx = 0; idx < 16; ++idx) {
            __half2 h2 = __floats2half2_rn(hdr.lut4[idx & 3], hdr.lut4[(idx >> 2) & 3]);
            std::memcpy(&h_lut16[idx], &h2, 4);
        }
        if (!gpu_alloc_copy(&out.moe_2bit_lut16, h_lut16, 16, out.total_gpu_bytes)) {
            wl_fclose_drop_cache(fp_moe_2bit);
            return false;
        }
        if (opts.verbose) {
            fprintf(stderr, "[q4_weight_loader] Opened --moe-2bit (gran=%u, lut=[%.4f,%.4f,%.4f,%.4f]): %s\n",
                    moe_2bit_gran, hdr.lut4[0], hdr.lut4[1], hdr.lut4[2], hdr.lut4[3], opts.moe_2bit_path.c_str());
        }
    }

    if (use_dense_qtip) {
        if (!dense_qtip_store.open_file(opts.dense_qtip_path.c_str())) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --dense-qtip: %s\n", opts.dense_qtip_path.c_str());
            return false;
        }
        if (qtip_lut_host && std::memcmp(qtip_lut_host, dense_qtip_store.lut_hyb2048(), 256 * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "[q4_weight_loader] FATAL: HYB-2048 LUT mismatch between --hc-qtip and --dense-qtip!\n");
            return false;
        }
        qtip_lut_host = dense_qtip_store.lut_hyb2048();
        out.has_dense_qtip = true;
        out.dense_qtip_mode_id = dense_qtip_store.header().mode_id;
        if (opts.verbose) {
            const char* mstr = (out.dense_qtip_mode_id == q36_qtip::DENSE_MODE_ALL_K6) ? "all_k6"
                             : ((out.dense_qtip_mode_id == q36_qtip::DENSE_MODE_AUTO_MIXED) ? "auto_mixed" : "custom");
            fprintf(stderr, "[q4_weight_loader] Opened --dense-qtip (%s): %s\n", mstr, opts.dense_qtip_path.c_str());
        }
    }
    if (use_qtip_w13) {
        if (!qtip_w13_store.open_file(opts.moe_qtip_w13_path.c_str(), q36_qtip::QTIP_KIND_W13, opts.moe_qtip_safe25b, true)) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --moe-qtip-w13: %s\n", opts.moe_qtip_w13_path.c_str());
            return false;
        }
        if (qtip_lut_host && std::memcmp(qtip_lut_host, qtip_w13_store.lut_hyb2048(), 256 * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "[q4_weight_loader] FATAL: HYB-2048 LUT mismatch between --dense-qtip and --moe-qtip-w13!\n");
            return false;
        }
        qtip_lut_host = qtip_w13_store.lut_hyb2048();
        out.has_moe_qtip_w13 = true;
        if (opts.verbose) fprintf(stderr, "[q4_weight_loader] Opened --moe-qtip-w13: %s\n", opts.moe_qtip_w13_path.c_str());
    }
    if (use_sh_qtip_w13_override) {
        if (!qtip_sh_w13_store.open_file(opts.moe_shared_qtip_w13_path.c_str(), q36_qtip::QTIP_KIND_W13, opts.moe_qtip_safe25b)) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --moe-shared-qtip-w13: %s\n", opts.moe_shared_qtip_w13_path.c_str());
            return false;
        }
        if (qtip_lut_host && std::memcmp(qtip_lut_host, qtip_sh_w13_store.lut_hyb2048(), 256 * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "[q4_weight_loader] FATAL: HYB-2048 LUT mismatch with --moe-shared-qtip-w13!\n");
            return false;
        }
        qtip_lut_host = qtip_sh_w13_store.lut_hyb2048();
        if (opts.verbose) fprintf(stderr, "[q4_weight_loader] Opened --moe-shared-qtip-w13 (Shared-Expert W13 Override): %s\n", opts.moe_shared_qtip_w13_path.c_str());
    }
    if (use_qtip_w2) {
        if (!qtip_w2_store.open_file(opts.moe_qtip_w2_path.c_str(), q36_qtip::QTIP_KIND_W2, opts.moe_qtip_safe25b, true)) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --moe-qtip-w2: %s\n", opts.moe_qtip_w2_path.c_str());
            return false;
        }
        if (qtip_lut_host && std::memcmp(qtip_lut_host, qtip_w2_store.lut_hyb2048(), 256 * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "[q4_weight_loader] FATAL: HYB-2048 LUT mismatch with --moe-qtip-w2!\n");
            return false;
        }
        qtip_lut_host = qtip_w2_store.lut_hyb2048();
        out.has_moe_qtip_w2 = true;
        if (opts.verbose) fprintf(stderr, "[q4_weight_loader] Opened --moe-qtip-w2: %s\n", opts.moe_qtip_w2_path.c_str());
    }
    if (use_tail_qtip_w13) {
        if (!qtip_tail_w13_store.open_file(opts.moe_tail_qtip_w13_path.c_str(), q36_qtip::QTIP_KIND_W13, opts.moe_qtip_safe25b)) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --moe-tail-qtip-w13: %s\n", opts.moe_tail_qtip_w13_path.c_str());
            return false;
        }
        if (qtip_lut_host && std::memcmp(qtip_lut_host, qtip_tail_w13_store.lut_hyb2048(), 256 * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "[q4_weight_loader] FATAL: HYB-2048 LUT mismatch with --moe-tail-qtip-w13!\n");
            return false;
        }
        qtip_lut_host = qtip_tail_w13_store.lut_hyb2048();
        out.has_moe_tail_qtip_w13 = true;
        if (opts.verbose) fprintf(stderr, "[q4_weight_loader] Opened --moe-tail-qtip-w13 (Multi-Copy Mipmap): %s\n", opts.moe_tail_qtip_w13_path.c_str());
    }
    if (use_tail_qtip_w2) {
        if (!qtip_tail_w2_store.open_file(opts.moe_tail_qtip_w2_path.c_str(), q36_qtip::QTIP_KIND_W2, opts.moe_qtip_safe25b)) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to open --moe-tail-qtip-w2: %s\n", opts.moe_tail_qtip_w2_path.c_str());
            return false;
        }
        if (qtip_lut_host && std::memcmp(qtip_lut_host, qtip_tail_w2_store.lut_hyb2048(), 256 * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "[q4_weight_loader] FATAL: HYB-2048 LUT mismatch with --moe-tail-qtip-w2!\n");
            return false;
        }
        qtip_lut_host = qtip_tail_w2_store.lut_hyb2048();
        out.has_moe_tail_qtip_w2 = true;
        if (opts.verbose) fprintf(stderr, "[q4_weight_loader] Opened --moe-tail-qtip-w2 (Multi-Copy Mipmap): %s\n", opts.moe_tail_qtip_w2_path.c_str());
    }
    if (qtip_lut_host) {
        if (!gpu_alloc_copy(&out.qtip_lut_hyb2048, qtip_lut_host, 256, out.total_gpu_bytes)) return false;
    }

    // 4. All 40 Decoder Layers (Symmetric TP=1 / TP=2 Sharding!)
    const int n_blks = d.moe_n_blks; // 32 (TP=1) or 16 (TP=2)
    const size_t e13_elems = static_cast<size_t>(n_blks) * 64 * 32;
    const size_t e2_elems  = static_cast<size_t>(64) * (n_blks / 2) * 32;

    for (int layer = 0; layer < Q4Plan::NUM_LAYERS; ++layer) {
        auto& ly = out.layers[layer];
        ly.is_full_attn = Q4Plan::is_full_attn_layer(layer);
        const std::string pfx = lm_pfx + "layers." + std::to_string(layer) + ".";

        if (!load_hyper_conn(store, pfx + "attn_hyper_connection.", true, opts.dense_mode, opts.num_threads, ly.attn_hc, out.total_gpu_bytes,
                             use_hc_qtip ? &hc_qtip_store : nullptr, layer, 0, 1)) return false;
        if (!load_hyper_conn(store, pfx + "mlp_hyper_connection.",  true, opts.dense_mode, opts.num_threads, ly.mlp_hc,  out.total_gpu_bytes,
                             use_hc_qtip ? &hc_qtip_store : nullptr, layer, 2, 3)) return false;

        if (!ly.is_full_attn) {
            const auto* t_qkv = store.get(pfx + "linear_attn.in_proj_qkv.weight");
            const auto* t_z   = store.get(pfx + "linear_attn.in_proj_z.weight");
            const auto* t_out = store.get(pfx + "linear_attn.out_proj.weight");
            const auto* t_b   = store.get(pfx + "linear_attn.in_proj_b.weight");
            const auto* t_a   = store.get(pfx + "linear_attn.in_proj_a.weight");
            const auto* t_cw  = store.get(pfx + "linear_attn.conv1d.weight");
            const auto* t_A   = store.get(pfx + "linear_attn.A_log");
            const auto* t_dt  = store.get(pfx + "linear_attn.dt_bias");
            const auto* t_gn  = store.get(pfx + "linear_attn.norm.weight");
            if (!t_qkv || !t_z || !t_out || !t_b || !t_a || !t_cw || !t_A || !t_dt || !t_gn) {
                fprintf(stderr, "[q4_weight_loader] layer %d missing GDN tensors\n", layer);
                return false;
            }
            const uint16_t* sqkv = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_qkv));
            const uint16_t* sz   = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_z));
            const uint16_t* sout = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_out));

            const int q_rows_loc = d.gdn_hk * 128;
            const int v_rows_loc = d.gdn_hv * 128;
            const int q_row_off  = d.gdn_hk_off * 128;
            const int k_row_off  = Q4Plan::GDN_HK * 128 + d.gdn_hk_off * 128;
            const int v_row_off  = 2 * Q4Plan::GDN_HK * 128 + d.gdn_hv_off * 128;
            const int z_row_off  = d.gdn_hv_off * 128;

            std::vector<uint16_t> h_qkvz(static_cast<size_t>(d.gdn_qkvz_dim) * 2048);
            uint16_t* sqkv_loc = h_qkvz.data();
            uint16_t* sz_loc   = h_qkvz.data() + static_cast<size_t>(d.gdn_qkv_dim) * 2048;
            memcpy(sqkv_loc,                                  sqkv + static_cast<size_t>(q_row_off) * 2048, static_cast<size_t>(q_rows_loc) * 2048 * 2);
            memcpy(sqkv_loc + static_cast<size_t>(q_rows_loc) * 2048, sqkv + static_cast<size_t>(k_row_off) * 2048, static_cast<size_t>(q_rows_loc) * 2048 * 2);
            memcpy(sqkv_loc + static_cast<size_t>(2 * q_rows_loc) * 2048, sqkv + static_cast<size_t>(v_row_off) * 2048, static_cast<size_t>(v_rows_loc) * 2048 * 2);
            memcpy(sz_loc, sz + static_cast<size_t>(z_row_off) * 2048, static_cast<size_t>(d.gdn_z_dim) * 2048 * 2);

            std::vector<uint16_t> h_out_loc(2048ull * d.gdn_z_dim);
            parallel_for(2048, opts.num_threads, [&](int r) {
                memcpy(h_out_loc.data() + static_cast<size_t>(r) * d.gdn_z_dim,
                       sout + static_cast<size_t>(r) * Q4Plan::GDN_Z_DIM + z_row_off,
                       static_cast<size_t>(d.gdn_z_dim) * sizeof(uint16_t));
            });

            if (opts.dense_mode == DenseMode::BF16) {
                if (!gpu_alloc_copy(&ly.gdn_w_qkvz_bf16, h_qkvz.data(), h_qkvz.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.gdn_w_out_bf16, h_out_loc.data(), h_out_loc.size(), out.total_gpu_bytes)) return false;
            } else {
                std::vector<uint8_t> fqkvz(h_qkvz.size()), fout(h_out_loc.size());
                ly.gdn_ws_qkv = compute_bf16_fp8_scale_mt(sqkv, Q4Plan::GDN_QKV_DIM, 2048, opts.num_threads);
                ly.gdn_ws_z   = compute_bf16_fp8_scale_mt(sz,   Q4Plan::GDN_Z_DIM,   2048, opts.num_threads);
                ly.gdn_ws_out = compute_bf16_fp8_scale_mt(sout, 2048, Q4Plan::GDN_Z_DIM, opts.num_threads);
                quantize_bf16_to_fp8_with_scale_mt(sqkv_loc, d.gdn_qkv_dim, 2048, ly.gdn_ws_qkv, fqkvz.data(), opts.num_threads);
                quantize_bf16_to_fp8_with_scale_mt(sz_loc,   d.gdn_z_dim,   2048, ly.gdn_ws_z,   fqkvz.data() + static_cast<size_t>(d.gdn_qkv_dim) * 2048, opts.num_threads);
                quantize_bf16_to_fp8_with_scale_mt(h_out_loc.data(), 2048, d.gdn_z_dim, ly.gdn_ws_out, fout.data(), opts.num_threads);
                if (!gpu_alloc_copy(&ly.gdn_w_qkvz_fp8, fqkvz.data(), fqkvz.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.gdn_w_out_fp8,  fout.data(),  fout.size(),  out.total_gpu_bytes)) return false;
                if (pf_nvfp4_direct_bf16_mode() > 0 || pf_w17_qkv_loader() > 0) {
                    const int dmode_lt = std::max(1, pf_nvfp4_direct_bf16_mode());
                    const int pmask = pf_nvfp4_mask_loader();
                    const int w17m = pf_w17_qkv_loader();
                    const float z_ratio = (ly.gdn_ws_z > 0.0f) ? (ly.gdn_ws_qkv / ly.gdn_ws_z) : 1.0f;
                    if ((pmask & 1) && w17m > 0 && (d.gdn_qkvz_dim & 127) == 0) {
                        std::vector<Q4W17K64Block> w17_qkvz(static_cast<size_t>(2048 >> 6) * (d.gdn_qkvz_dim >> 5));
                        std::memset(w17_qkvz.data(), 0, w17_qkvz.size() * sizeof(Q4W17K64Block));
                        quantize_bf16_to_w17_k64_rows_mt(sqkv_loc, d.gdn_qkv_dim, 2048, 0, d.gdn_qkvz_dim, 1.0f,
                                                         w17_qkvz.data(), opts.num_threads, dmode_lt);
                        quantize_bf16_to_w17_k64_rows_mt(sz_loc, d.gdn_z_dim, 2048, d.gdn_qkv_dim, d.gdn_qkvz_dim, z_ratio,
                                                         w17_qkvz.data(), opts.num_threads, dmode_lt);
                        if (!gpu_alloc_copy(&ly.gdn_w_qkvz_w17, w17_qkvz.data(), w17_qkvz.size(), out.total_gpu_bytes)) return false;
                    } else if ((pmask & 1) && pf_nvfp4_direct_bf16_mode() > 0) {
                        std::vector<uint8_t> lt_qkvz_q(static_cast<size_t>(d.gdn_qkvz_dim) * 1024);
                        std::vector<uint8_t> lt_qkvz_s(lt_nvfp4_scale_bytes_host(d.gdn_qkvz_dim, 2048), 0u);
                        quantize_bf16_to_lt_nvfp4_rows_mt(sqkv_loc, d.gdn_qkv_dim, 2048, 0, 1.0f,
                                                          lt_qkvz_q.data(), lt_qkvz_s.data(), opts.num_threads, dmode_lt);
                        quantize_bf16_to_lt_nvfp4_rows_mt(sz_loc, d.gdn_z_dim, 2048, d.gdn_qkv_dim, z_ratio,
                                                          lt_qkvz_q.data(), lt_qkvz_s.data(), opts.num_threads, dmode_lt);
                        if (!gpu_alloc_copy(&ly.gdn_w_qkvz_lt_q, lt_qkvz_q.data(), lt_qkvz_q.size(), out.total_gpu_bytes)) return false;
                        if (!gpu_alloc_copy(&ly.gdn_w_qkvz_lt_s, lt_qkvz_s.data(), lt_qkvz_s.size(), out.total_gpu_bytes)) return false;
                    }
                    if ((pmask & 2) && pf_nvfp4_direct_bf16_mode() > 0) {
                        std::vector<uint8_t> lt_out_q(2048ull * (d.gdn_z_dim >> 1));
                        std::vector<uint8_t> lt_out_s(lt_nvfp4_scale_bytes_host(2048, d.gdn_z_dim), 0u);
                        quantize_bf16_to_lt_nvfp4_rows_mt(h_out_loc.data(), 2048, d.gdn_z_dim, 0, 1.0f,
                                                          lt_out_q.data(), lt_out_s.data(), opts.num_threads, dmode_lt);
                        if (!gpu_alloc_copy(&ly.gdn_w_out_lt_q, lt_out_q.data(), lt_out_q.size(), out.total_gpu_bytes)) return false;
                        if (!gpu_alloc_copy(&ly.gdn_w_out_lt_s, lt_out_s.data(), lt_out_s.size(), out.total_gpu_bytes)) return false;
                    }
                }
                if (opts.dense_mode == DenseMode::NVFP4 && !use_dense_qtip) {
                    const size_t qkvz_n = static_cast<size_t>(d.gdn_qkvz_dim / 32) * 64 * 32;
                    const size_t out_n  = static_cast<size_t>(64) * (d.gdn_z_dim / 32) * 32;
                    std::vector<uint4> q_qkvz(qkvz_n), q_out(out_n);
                    std::vector<uint16_t> s_qkvz(qkvz_n), s_out(out_n);
                    const float ws2_qkv = compute_bf16_nvfp4_ws2_mt(sqkv, Q4Plan::GDN_QKV_DIM, 2048, opts.num_threads);
                    const float ws2_z   = compute_bf16_nvfp4_ws2_mt(sz,   Q4Plan::GDN_Z_DIM,   2048, opts.num_threads);
                    const float ws2_out = compute_bf16_nvfp4_ws2_mt(sout, 2048, Q4Plan::GDN_Z_DIM, opts.num_threads);
                    ly.gdn_qkvz_ws2[0] = quantize_bf16_to_warp32_nvfp4_u4(sqkv_loc, 2048, 0, d.gdn_qkv_dim, 0, 2048, 0, false, 0, q_qkvz.data(), s_qkvz.data(), opts.num_threads, ws2_qkv);
                    ly.gdn_qkvz_ws2[1] = quantize_bf16_to_warp32_nvfp4_u4(sz_loc,   2048, 0, d.gdn_z_dim,   0, 2048, d.gdn_qkv_dim, false, 0, q_qkvz.data(), s_qkvz.data(), opts.num_threads, ws2_z);
                    ly.gdn_out_ws2     = quantize_bf16_to_warp32_nvfp4_u4(h_out_loc.data(), d.gdn_z_dim, 0, 2048, 0, d.gdn_z_dim, 0, false, 0, q_out.data(), s_out.data(), opts.num_threads, ws2_out);
                    if (!gpu_alloc_copy(&ly.gdn_w_qkvz_q, q_qkvz.data(), q_qkvz.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_qkvz_s, s_qkvz.data(), s_qkvz.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_out_q,  q_out.data(),  q_out.size(),  out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_out_s,  s_out.data(),  s_out.size(),  out.total_gpu_bytes)) return false;
                }
            }
            if (use_dense_qtip) {
                const size_t qkv_dim = d.gdn_qkv_dim, z_dim = d.gdn_z_dim;
                if (dense_qtip_store.can_fuse_gdn_qkvz(layer)) {
                    const uint32_t kb = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_GDN_QKV);
                    std::vector<uint4> q_buf(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(qkv_dim + z_dim, 2048, kb));
                    std::vector<__half> rs_buf(qkv_dim + z_dim);
                    if (!dense_qtip_store.load_gdn_qkvz_fused(layer, d.gdn_hk_off, d.gdn_hk, d.gdn_hv_off, d.gdn_hv, q_buf.data(), rs_buf.data())) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_qkvz_qtip_q, q_buf.data(), q_buf.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_qkvz_qtip_rs, rs_buf.data(), rs_buf.size(), out.total_gpu_bytes)) return false;
                    ly.gdn_qkvz_qtip_bits = static_cast<int>(kb);
                    ly.gdn_qtip_fused_qkvz = true;
                } else {
                    const uint32_t kb_qkv = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_GDN_QKV);
                    const uint32_t kb_z   = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_GDN_Z);
                    std::vector<uint4> q_qkv(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(qkv_dim, 2048, kb_qkv));
                    std::vector<__half> rs_qkv(qkv_dim);
                    std::vector<uint4> q_z(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(z_dim, 2048, kb_z));
                    std::vector<__half> rs_z(z_dim);
                    if (!dense_qtip_store.load_gdn_qkv(layer, d.gdn_hk_off, d.gdn_hk, d.gdn_hv_off, d.gdn_hv, q_qkv.data(), rs_qkv.data()) ||
                        !dense_qtip_store.load_gdn_z(layer, d.gdn_hv_off, d.gdn_hv, q_z.data(), rs_z.data())) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_qkv_qtip_q, q_qkv.data(), q_qkv.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_qkv_qtip_rs, rs_qkv.data(), rs_qkv.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_z_qtip_q, q_z.data(), q_z.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_z_qtip_rs, rs_z.data(), rs_z.size(), out.total_gpu_bytes)) return false;
                    ly.gdn_qkv_qtip_bits = static_cast<int>(kb_qkv);
                    ly.gdn_z_qtip_bits = static_cast<int>(kb_z);
                }
                static const int s_env_keep_out_gdn = []() {
                    const char* e = getenv("Q4_QTIP_KEEP_OUT");
                    return e ? atoi(e) : 0;
                }();
                const int raw_keep_out_gdn = (opts.dense_qtip_keep_out > 0) ? opts.dense_qtip_keep_out : s_env_keep_out_gdn;
                const auto& sel_ko_gdn = q4_selective_keep_out_policy();
                if (layer == 0) sel_ko_gdn.log_summary(Q4Plan::NUM_LAYERS, raw_keep_out_gdn);
                const int eff_keep_out_gdn = sel_ko_gdn.resolve_layer(layer, Q4Plan::NUM_LAYERS, false, raw_keep_out_gdn);
                auto upload_w8g32_gdn = [&]() -> bool {
                    if (z_dim != 4096) return gpu_alloc_copy(&ly.gdn_w_out_bf16, h_out_loc.data(), h_out_loc.size(), out.total_gpu_bytes);
                    std::vector<int8_t> q8(2048ull * 4096ull);
                    std::vector<uint16_t> sc(2048ull * 128ull);
                    parallel_for(2048, opts.num_threads, [&](int r) {
                        const uint16_t* row = h_out_loc.data() + static_cast<size_t>(r) * 4096ull;
                        int8_t* qr = q8.data() + static_cast<size_t>(r) * 4096ull;
                        uint16_t* sr = sc.data() + static_cast<size_t>(r) * 128ull;
                        for (int g = 0; g < 128; ++g) {
                            float amax = 0.0f;
                            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(bf16_to_f32_host(row[g * 32 + i])));
                            const uint16_t sb = f32_to_bf16_rn_host(amax / 127.0f);
                            sr[g] = sb;
                            const float sf = bf16_to_f32_host(sb);
                            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                            for (int i = 0; i < 32; ++i) {
                                int qi = static_cast<int>(std::lrintf(bf16_to_f32_host(row[g * 32 + i]) * inv));
                                qr[g * 32 + i] = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
                            }
                        }
                    });
                    return gpu_alloc_copy(&ly.gdn_w_out_w8g32, q8.data(), q8.size(), out.total_gpu_bytes) &&
                           gpu_alloc_copy(&ly.gdn_w_out_w8g32_sc, sc.data(), sc.size(), out.total_gpu_bytes);
                };
                static const bool w11_k7_override=[] {
                    const char* e=std::getenv("Q4_W11_GDN_K7_OVERRIDE");
                    return e && std::atoi(e)==1;
                }();
                const bool w11_k7_model=eff_keep_out_gdn==2 && w11_k7_override;
                if (w11_k7_model && layer==0)
                    std::fprintf(stderr,"[W11 GDN] explicit model override: keep-out 2 replaces FP8 GDN outputs with K7, attention remains FP8\n");
                if (eff_keep_out_gdn < 2 || w11_k7_model) {
                    const uint32_t kb_o = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_GDN_OUT);
                    if (w11_k7_model && kb_o!=7) {
                        std::fprintf(stderr,"[W11 GDN] expected K7 GDN weights, layer=%d bits_x2=%u\n",layer,kb_o);
                        return false;
                    }
                    std::vector<uint4> q_o(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(2048, z_dim, kb_o));
                    std::vector<__half> rs_o(2048);
                    if (!dense_qtip_store.load_gdn_out(layer, d.gdn_hv_off, d.gdn_hv, q_o.data(), rs_o.data())) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_out_qtip_q, q_o.data(), q_o.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.gdn_w_out_qtip_rs, rs_o.data(), rs_o.size(), out.total_gpu_bytes)) return false;
                    ly.gdn_out_qtip_bits = static_cast<int>(kb_o);
                } else if (eff_keep_out_gdn == 3 && ly.gdn_w_out_bf16 == nullptr) {
                    if (!gpu_alloc_copy(&ly.gdn_w_out_bf16, h_out_loc.data(), h_out_loc.size(), out.total_gpu_bytes)) return false;
                } else if (eff_keep_out_gdn >= 4 && ly.gdn_w_out_w8g32 == nullptr) {
                    if (!upload_w8g32_gdn()) return false;
                }
            } else {
                static const int s_env_keep_out_gdn_nq = []() {
                    const char* e = getenv("Q4_QTIP_KEEP_OUT");
                    return e ? atoi(e) : 0;
                }();
                const int eff_keep_out_gdn = (opts.dense_qtip_keep_out > 0) ? opts.dense_qtip_keep_out : s_env_keep_out_gdn_nq;
                if (eff_keep_out_gdn == 3 && ly.gdn_w_out_bf16 == nullptr) {
                    if (!gpu_alloc_copy(&ly.gdn_w_out_bf16, h_out_loc.data(), h_out_loc.size(), out.total_gpu_bytes)) return false;
                }
            }

            const uint16_t* sb_ptr = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_b));
            const uint16_t* sa_ptr = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_a));
            std::vector<uint16_t> h_ba(static_cast<size_t>(d.gdn_ba_stride) * 2048);
            memcpy(h_ba.data(),                                     sb_ptr + static_cast<size_t>(d.gdn_hv_off) * 2048, static_cast<size_t>(d.gdn_hv) * 2048 * 2);
            memcpy(h_ba.data() + static_cast<size_t>(d.gdn_hv) * 2048, sa_ptr + static_cast<size_t>(d.gdn_hv_off) * 2048, static_cast<size_t>(d.gdn_hv) * 2048 * 2);
            if (!gpu_alloc_copy(&ly.gdn_w_ba, h_ba.data(), h_ba.size(), out.total_gpu_bytes)) return false;
            if (d.gdn_ba_stride == 64) {
                std::vector<uint8_t> h_ba_fp8(64ull * 2048, 0);
                std::vector<float>   h_ba_sc(64, 0.0f);
                for (int r = 0; r < 64; ++r) {
                    const uint16_t* rp = h_ba.data() + static_cast<size_t>(r) * 2048;
                    float am = 0.0f;
                    for (int k = 0; k < 2048; ++k) am = std::max(am, fabsf(bf16_to_f32_host(rp[k])));
                    const float inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
                    h_ba_sc[r] = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 0.0f;
                    uint8_t* dp = h_ba_fp8.data() + static_cast<size_t>(r) * 2048;
                    for (int k = 0; k < 2048; ++k) dp[k] = f32_to_fp8_e4m3_host(bf16_to_f32_host(rp[k]) * inv);
                }
                if (!gpu_alloc_copy(&ly.gdn_w_ba_fp8, h_ba_fp8.data(), h_ba_fp8.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.gdn_w_ba_row_sc, h_ba_sc.data(), h_ba_sc.size(), out.total_gpu_bytes)) return false;
            }

            const uint16_t* scw = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_cw));
            std::vector<uint16_t> h_cw(4ull * d.gdn_qkv_dim);
            for (int c = 0; c < d.gdn_qkv_dim; ++c) {
                const int gc = (c < q_rows_loc)
                    ? (q_row_off + c)
                    : ((c < 2 * q_rows_loc) ? (k_row_off + (c - q_rows_loc)) : (v_row_off + (c - 2 * q_rows_loc)));
                for (int tap = 0; tap < 4; ++tap) {
                    h_cw[static_cast<size_t>(tap) * d.gdn_qkv_dim + c] = scw[static_cast<size_t>(gc) * 4 + tap];
                }
            }
            if (!gpu_alloc_copy(&ly.gdn_conv_w, h_cw.data(), h_cw.size(), out.total_gpu_bytes)) return false;

            std::vector<float> h_neg_A(d.gdn_hv);
            if (t_A->dtype == "F32") {
                const float* pa = reinterpret_cast<const float*>(store.data_ptr(*t_A)) + d.gdn_hv_off;
                for (int i = 0; i < d.gdn_hv; ++i) h_neg_A[i] = -expf(pa[i]);
            } else {
                const uint16_t* pa = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_A)) + d.gdn_hv_off;
                for (int i = 0; i < d.gdn_hv; ++i) h_neg_A[i] = -expf(bf16_to_f32_host(pa[i]));
            }
            const uint16_t* pdt = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_dt)) + d.gdn_hv_off;
            if (!gpu_alloc_copy(&ly.gdn_neg_A,   h_neg_A.data(), d.gdn_hv, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.gdn_dt_bias, pdt,            d.gdn_hv, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.gdn_norm_w,  store.data_ptr(*t_gn), 128, out.total_gpu_bytes)) return false;
        } else {
            const auto* t_q   = store.get(pfx + "self_attn.q_proj.weight");
            const auto* t_k   = store.get(pfx + "self_attn.k_proj.weight");
            const auto* t_v   = store.get(pfx + "self_attn.v_proj.weight");
            const auto* t_o   = store.get(pfx + "self_attn.o_proj.weight");
            const auto* t_qn  = store.get(pfx + "self_attn.q_norm.weight");
            const auto* t_kn  = store.get(pfx + "self_attn.k_norm.weight");
            const auto* t_iqk = store.get(pfx + "self_attn.indexer.index_qk_proj.weight");
            const auto* t_iqn = store.get(pfx + "self_attn.indexer.q_layernorm.weight");
            const auto* t_ikn = store.get(pfx + "self_attn.indexer.k_layernorm.weight");
            if (!t_q || !t_k || !t_v || !t_o || !t_qn || !t_kn || !t_iqk || !t_iqn || !t_ikn) {
                fprintf(stderr, "[q4_weight_loader] layer %d missing Full-Attn / QSA tensors\n", layer);
                return false;
            }
            const uint16_t* sq = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_q));
            const uint16_t* sk = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_k));
            const uint16_t* sv = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_v));
            const uint16_t* so = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_o));

            const uint16_t* sq_loc = sq + static_cast<size_t>(d.attn_hq_off * 512) * 2048;
            const uint16_t* sk_loc = sk + static_cast<size_t>(d.attn_hkv_off * 256) * 2048;
            const uint16_t* sv_loc = sv + static_cast<size_t>(d.attn_hkv_off * 256) * 2048;
            const int tot_qkv = d.attn_qkv_dim;
            std::vector<uint16_t> h_qkv(static_cast<size_t>(tot_qkv) * 2048);
            memcpy(h_qkv.data(), sq_loc, static_cast<size_t>(d.attn_qgate_dim) * 2048 * 2);
            memcpy(h_qkv.data() + static_cast<size_t>(d.attn_qgate_dim) * 2048, sk_loc, static_cast<size_t>(d.attn_kv_dim) * 2048 * 2);
            memcpy(h_qkv.data() + static_cast<size_t>(d.attn_qgate_dim + d.attn_kv_dim) * 2048, sv_loc, static_cast<size_t>(d.attn_kv_dim) * 2048 * 2);

            std::vector<uint16_t> h_o_loc(2048ull * d.attn_o_in_dim);
            parallel_for(2048, opts.num_threads, [&](int r) {
                memcpy(h_o_loc.data() + static_cast<size_t>(r) * d.attn_o_in_dim,
                       so + static_cast<size_t>(r) * Q4Plan::ATTN_O_IN_DIM + d.attn_hq_off * 256,
                       static_cast<size_t>(d.attn_o_in_dim) * sizeof(uint16_t));
            });

            if (opts.dense_mode == DenseMode::BF16) {
                if (!gpu_alloc_copy(&ly.attn_w_qkv_bf16, h_qkv.data(), h_qkv.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.attn_w_o_bf16,   h_o_loc.data(), h_o_loc.size(), out.total_gpu_bytes)) return false;
            } else {
                std::vector<uint8_t> fqkv(h_qkv.size()), fo(h_o_loc.size());
                ly.attn_ws_q = compute_bf16_fp8_scale_mt(sq, Q4Plan::ATTN_QGATE_DIM, 2048, opts.num_threads);
                ly.attn_ws_k = compute_bf16_fp8_scale_mt(sk, Q4Plan::ATTN_KV_DIM,    2048, opts.num_threads);
                ly.attn_ws_v = compute_bf16_fp8_scale_mt(sv, Q4Plan::ATTN_KV_DIM,    2048, opts.num_threads);
                ly.attn_ws_o = compute_bf16_fp8_scale_mt(so, 2048, Q4Plan::ATTN_O_IN_DIM, opts.num_threads);
                quantize_bf16_to_fp8_with_scale_mt(sq_loc, d.attn_qgate_dim, 2048, ly.attn_ws_q, fqkv.data(), opts.num_threads);
                quantize_bf16_to_fp8_with_scale_mt(sk_loc, d.attn_kv_dim,    2048, ly.attn_ws_k, fqkv.data() + static_cast<size_t>(d.attn_qgate_dim) * 2048, opts.num_threads);
                quantize_bf16_to_fp8_with_scale_mt(sv_loc, d.attn_kv_dim,    2048, ly.attn_ws_v, fqkv.data() + static_cast<size_t>(d.attn_qgate_dim + d.attn_kv_dim) * 2048, opts.num_threads);
                quantize_bf16_to_fp8_with_scale_mt(h_o_loc.data(), 2048, d.attn_o_in_dim, ly.attn_ws_o, fo.data(), opts.num_threads);
                if (!gpu_alloc_copy(&ly.attn_w_qkv_fp8, fqkv.data(), fqkv.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.attn_w_o_fp8,   fo.data(),   fo.size(),   out.total_gpu_bytes)) return false;
                if (pf_nvfp4_direct_bf16_mode() > 0 || pf_w17_qkv_loader() > 0) {
                    const int dmode_lt = std::max(1, pf_nvfp4_direct_bf16_mode());
                    const int pmask = pf_nvfp4_mask_loader();
                    const int w17m = pf_w17_qkv_loader();
                    const float k_ratio = (ly.attn_ws_k > 0.0f) ? (ly.attn_ws_q / ly.attn_ws_k) : 1.0f;
                    const float v_ratio = (ly.attn_ws_v > 0.0f) ? (ly.attn_ws_q / ly.attn_ws_v) : 1.0f;
                    if ((pmask & 4) && w17m > 0 && (tot_qkv & 127) == 0) {
                        std::vector<Q4W17K64Block> w17_qkv(static_cast<size_t>(2048 >> 6) * (tot_qkv >> 5));
                        std::memset(w17_qkv.data(), 0, w17_qkv.size() * sizeof(Q4W17K64Block));
                        quantize_bf16_to_w17_k64_rows_mt(sq_loc, d.attn_qgate_dim, 2048, 0, tot_qkv, 1.0f,
                                                         w17_qkv.data(), opts.num_threads, dmode_lt);
                        quantize_bf16_to_w17_k64_rows_mt(sk_loc, d.attn_kv_dim, 2048, d.attn_qgate_dim, tot_qkv, k_ratio,
                                                         w17_qkv.data(), opts.num_threads, dmode_lt);
                        quantize_bf16_to_w17_k64_rows_mt(sv_loc, d.attn_kv_dim, 2048, d.attn_qgate_dim + d.attn_kv_dim, tot_qkv, v_ratio,
                                                         w17_qkv.data(), opts.num_threads, dmode_lt);
                        if (!gpu_alloc_copy(&ly.attn_w_qkv_w17, w17_qkv.data(), w17_qkv.size(), out.total_gpu_bytes)) return false;
                    } else if ((pmask & 4) && pf_nvfp4_direct_bf16_mode() > 0) {
                        std::vector<uint8_t> lt_qkv_q(static_cast<size_t>(tot_qkv) * 1024);
                        std::vector<uint8_t> lt_qkv_s(lt_nvfp4_scale_bytes_host(tot_qkv, 2048), 0u);
                        quantize_bf16_to_lt_nvfp4_rows_mt(sq_loc, d.attn_qgate_dim, 2048, 0, 1.0f,
                                                          lt_qkv_q.data(), lt_qkv_s.data(), opts.num_threads, dmode_lt);
                        quantize_bf16_to_lt_nvfp4_rows_mt(sk_loc, d.attn_kv_dim, 2048, d.attn_qgate_dim, k_ratio,
                                                          lt_qkv_q.data(), lt_qkv_s.data(), opts.num_threads, dmode_lt);
                        quantize_bf16_to_lt_nvfp4_rows_mt(sv_loc, d.attn_kv_dim, 2048, d.attn_qgate_dim + d.attn_kv_dim, v_ratio,
                                                          lt_qkv_q.data(), lt_qkv_s.data(), opts.num_threads, dmode_lt);
                        if (!gpu_alloc_copy(&ly.attn_w_qkv_lt_q, lt_qkv_q.data(), lt_qkv_q.size(), out.total_gpu_bytes)) return false;
                        if (!gpu_alloc_copy(&ly.attn_w_qkv_lt_s, lt_qkv_s.data(), lt_qkv_s.size(), out.total_gpu_bytes)) return false;
                    }
                    if ((pmask & 8) && pf_nvfp4_direct_bf16_mode() > 0) {
                        std::vector<uint8_t> lt_o_q(2048ull * (d.attn_o_in_dim >> 1));
                        std::vector<uint8_t> lt_o_s(lt_nvfp4_scale_bytes_host(2048, d.attn_o_in_dim), 0u);
                        quantize_bf16_to_lt_nvfp4_rows_mt(h_o_loc.data(), 2048, d.attn_o_in_dim, 0, 1.0f,
                                                          lt_o_q.data(), lt_o_s.data(), opts.num_threads, dmode_lt);
                        if (!gpu_alloc_copy(&ly.attn_w_o_lt_q, lt_o_q.data(), lt_o_q.size(), out.total_gpu_bytes)) return false;
                        if (!gpu_alloc_copy(&ly.attn_w_o_lt_s, lt_o_s.data(), lt_o_s.size(), out.total_gpu_bytes)) return false;
                    }
                }
                if (opts.dense_mode == DenseMode::NVFP4 && !use_dense_qtip) {
                    const size_t qkv_n = static_cast<size_t>(tot_qkv / 32) * 64 * 32;
                    const size_t o_n   = static_cast<size_t>(64) * (d.attn_o_in_dim / 32) * 32;
                    std::vector<uint4> q_qkv(qkv_n), q_o(o_n);
                    std::vector<uint16_t> s_qkv(qkv_n), s_o(o_n);
                    const float ws2_q = compute_bf16_nvfp4_ws2_mt(sq, Q4Plan::ATTN_QGATE_DIM, 2048, opts.num_threads);
                    const float ws2_k = compute_bf16_nvfp4_ws2_mt(sk, Q4Plan::ATTN_KV_DIM,    2048, opts.num_threads);
                    const float ws2_v = compute_bf16_nvfp4_ws2_mt(sv, Q4Plan::ATTN_KV_DIM,    2048, opts.num_threads);
                    const float ws2_o = compute_bf16_nvfp4_ws2_mt(so, 2048, Q4Plan::ATTN_O_IN_DIM, opts.num_threads);
                    ly.attn_qkv_ws2[0] = quantize_bf16_to_warp32_nvfp4_u4(sq_loc, 2048, 0, d.attn_qgate_dim, 0, 2048, 0, false, 0, q_qkv.data(), s_qkv.data(), opts.num_threads, ws2_q);
                    ly.attn_qkv_ws2[1] = quantize_bf16_to_warp32_nvfp4_u4(sk_loc, 2048, 0, d.attn_kv_dim,    0, 2048, d.attn_qgate_dim, false, 0, q_qkv.data(), s_qkv.data(), opts.num_threads, ws2_k);
                    ly.attn_qkv_ws2[2] = quantize_bf16_to_warp32_nvfp4_u4(sv_loc, 2048, 0, d.attn_kv_dim,    0, 2048, d.attn_qgate_dim + d.attn_kv_dim, false, 0, q_qkv.data(), s_qkv.data(), opts.num_threads, ws2_v);
                    ly.attn_o_ws2      = quantize_bf16_to_warp32_nvfp4_u4(h_o_loc.data(), d.attn_o_in_dim, 0, 2048, 0, d.attn_o_in_dim, 0, false, 0, q_o.data(), s_o.data(), opts.num_threads, ws2_o);
                    if (!gpu_alloc_copy(&ly.attn_w_qkv_q, q_qkv.data(), q_qkv.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.attn_w_qkv_s, s_qkv.data(), s_qkv.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.attn_w_o_q,   q_o.data(),   q_o.size(),   out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.attn_w_o_s,   s_o.data(),   s_o.size(),   out.total_gpu_bytes)) return false;
                }
            }
            if (use_dense_qtip) {
                const size_t q_dim = d.attn_qgate_dim, kv_dim = d.attn_kv_dim;
                if (dense_qtip_store.can_fuse_attn_qkv(layer)) {
                    const uint32_t kb = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_ATTN_Q);
                    std::vector<uint4> q_buf(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(tot_qkv, 2048, kb));
                    std::vector<__half> rs_buf(tot_qkv);
                    if (!dense_qtip_store.load_attn_qkv_fused(layer, d.attn_hq_off, d.attn_hq, d.attn_hkv_off, d.attn_hkv, q_buf.data(), rs_buf.data())) return false;
                    if (!gpu_alloc_copy(&ly.attn_w_qkv_qtip_q, q_buf.data(), q_buf.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.attn_w_qkv_qtip_rs, rs_buf.data(), rs_buf.size(), out.total_gpu_bytes)) return false;
                    ly.attn_qkv_qtip_bits = static_cast<int>(kb);
                    ly.attn_qtip_fused_qkv = true;
                } else {
                    const uint32_t kb_q = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_ATTN_Q);
                    std::vector<uint4> q_q(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(q_dim, 2048, kb_q));
                    std::vector<__half> rs_q(q_dim);
                    if (!dense_qtip_store.load_attn_q(layer, d.attn_hq_off, d.attn_hq, q_q.data(), rs_q.data())) return false;
                    if (!gpu_alloc_copy(&ly.attn_w_q_qtip_q, q_q.data(), q_q.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.attn_w_q_qtip_rs, rs_q.data(), rs_q.size(), out.total_gpu_bytes)) return false;
                    ly.attn_q_qtip_bits = static_cast<int>(kb_q);
                    if (dense_qtip_store.can_fuse_attn_kv(layer)) {
                        const uint32_t kb_kv = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_ATTN_K);
                        std::vector<uint4> q_kv(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(2 * kv_dim, 2048, kb_kv));
                        std::vector<__half> rs_kv(2 * kv_dim);
                        if (!dense_qtip_store.load_attn_kv_fused(layer, d.attn_hkv_off, d.attn_hkv, q_kv.data(), rs_kv.data())) return false;
                        if (!gpu_alloc_copy(&ly.attn_w_kv_qtip_q, q_kv.data(), q_kv.size(), out.total_gpu_bytes)) return false;
                        if (!gpu_alloc_copy(&ly.attn_w_kv_qtip_rs, rs_kv.data(), rs_kv.size(), out.total_gpu_bytes)) return false;
                        ly.attn_kv_qtip_bits = static_cast<int>(kb_kv);
                        ly.attn_qtip_fused_kv = true;
                    } else {
                        const uint32_t kb_k = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_ATTN_K);
                        const uint32_t kb_v = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_ATTN_V);
                        std::vector<uint4> q_k(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(kv_dim, 2048, kb_k));
                        std::vector<__half> rs_k(kv_dim);
                        std::vector<uint4> q_v(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(kv_dim, 2048, kb_v));
                        std::vector<__half> rs_v(kv_dim);
                        if (!dense_qtip_store.load_attn_k(layer, d.attn_hkv_off, d.attn_hkv, q_k.data(), rs_k.data()) ||
                            !dense_qtip_store.load_attn_v(layer, d.attn_hkv_off, d.attn_hkv, q_v.data(), rs_v.data())) return false;
                        if (!gpu_alloc_copy(&ly.attn_w_k_qtip_q, q_k.data(), q_k.size(), out.total_gpu_bytes)) return false;
                        if (!gpu_alloc_copy(&ly.attn_w_k_qtip_rs, rs_k.data(), rs_k.size(), out.total_gpu_bytes)) return false;
                        if (!gpu_alloc_copy(&ly.attn_w_v_qtip_q, q_v.data(), q_v.size(), out.total_gpu_bytes)) return false;
                        if (!gpu_alloc_copy(&ly.attn_w_v_qtip_rs, rs_v.data(), rs_v.size(), out.total_gpu_bytes)) return false;
                        ly.attn_k_qtip_bits = static_cast<int>(kb_k);
                        ly.attn_v_qtip_bits = static_cast<int>(kb_v);
                    }
                }
                static const int s_env_keep_out_attn = []() {
                    const char* e = getenv("Q4_QTIP_KEEP_OUT");
                    return e ? atoi(e) : 0;
                }();
                const int raw_keep_out_attn = (opts.dense_qtip_keep_out > 0) ? opts.dense_qtip_keep_out : s_env_keep_out_attn;
                const int eff_keep_out_attn = q4_selective_keep_out_policy().resolve_layer(layer, Q4Plan::NUM_LAYERS, true, raw_keep_out_attn);
                auto upload_w8g32_attn = [&]() -> bool {
                    if (d.attn_o_in_dim != 4096) return gpu_alloc_copy(&ly.attn_w_o_bf16, h_o_loc.data(), h_o_loc.size(), out.total_gpu_bytes);
                    std::vector<int8_t> q8(2048ull * 4096ull);
                    std::vector<uint16_t> sc(2048ull * 128ull);
                    parallel_for(2048, opts.num_threads, [&](int r) {
                        const uint16_t* row = h_o_loc.data() + static_cast<size_t>(r) * 4096ull;
                        int8_t* qr = q8.data() + static_cast<size_t>(r) * 4096ull;
                        uint16_t* sr = sc.data() + static_cast<size_t>(r) * 128ull;
                        for (int g = 0; g < 128; ++g) {
                            float amax = 0.0f;
                            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(bf16_to_f32_host(row[g * 32 + i])));
                            const uint16_t sb = f32_to_bf16_rn_host(amax / 127.0f);
                            sr[g] = sb;
                            const float sf = bf16_to_f32_host(sb);
                            const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                            for (int i = 0; i < 32; ++i) {
                                int qi = static_cast<int>(std::lrintf(bf16_to_f32_host(row[g * 32 + i]) * inv));
                                qr[g * 32 + i] = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
                            }
                        }
                    });
                    return gpu_alloc_copy(&ly.attn_w_o_w8g32, q8.data(), q8.size(), out.total_gpu_bytes) &&
                           gpu_alloc_copy(&ly.attn_w_o_w8g32_sc, sc.data(), sc.size(), out.total_gpu_bytes);
                };
                if (eff_keep_out_attn < 1) {
                    const uint32_t kb_o = dense_qtip_store.proj_bits_x2(layer, q36_qtip::DENSE_PROJ_ATTN_O);
                    std::vector<uint4> q_o(q36_qtip::MappedDenseQtipStore::expected_proj_q_u4s(2048, d.attn_o_in_dim, kb_o));
                    std::vector<__half> rs_o(2048);
                    if (!dense_qtip_store.load_attn_o(layer, d.attn_hq_off, d.attn_hq, q_o.data(), rs_o.data())) return false;
                    if (!gpu_alloc_copy(&ly.attn_w_o_qtip_q, q_o.data(), q_o.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.attn_w_o_qtip_rs, rs_o.data(), rs_o.size(), out.total_gpu_bytes)) return false;
                    ly.attn_o_qtip_bits = static_cast<int>(kb_o);
                } else if ((eff_keep_out_attn == 3 || eff_keep_out_attn == 4) && ly.attn_w_o_bf16 == nullptr) {
                    if (!gpu_alloc_copy(&ly.attn_w_o_bf16, h_o_loc.data(), h_o_loc.size(), out.total_gpu_bytes)) return false;
                } else if (eff_keep_out_attn >= 5 && ly.attn_w_o_w8g32 == nullptr) {
                    if (!upload_w8g32_attn()) return false;
                }
            } else {
                static const int s_env_keep_out_attn_nq = []() {
                    const char* e = getenv("Q4_QTIP_KEEP_OUT");
                    return e ? atoi(e) : 0;
                }();
                const int eff_keep_out_attn = (opts.dense_qtip_keep_out > 0) ? opts.dense_qtip_keep_out : s_env_keep_out_attn_nq;
                if ((eff_keep_out_attn == 3 || eff_keep_out_attn == 4) && ly.attn_w_o_bf16 == nullptr) {
                    if (!gpu_alloc_copy(&ly.attn_w_o_bf16, h_o_loc.data(), h_o_loc.size(), out.total_gpu_bytes)) return false;
                }
            }
            if (!gpu_alloc_copy(&ly.attn_q_norm_w, store.data_ptr(*t_qn),  256, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.attn_k_norm_w, store.data_ptr(*t_kn),  256, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.qsa_w_qk,      store.data_ptr(*t_iqk), static_cast<size_t>(Q4Plan::QSA_QK_DIM) * 2048, out.total_gpu_bytes)) return false;
            {
                std::vector<uint8_t> h_iqk_fp8(static_cast<size_t>(Q4Plan::QSA_QK_DIM) * 2048);
                ly.qsa_w_qk_fp8_s = quantize_bf16_to_fp8_host_mt(
                    reinterpret_cast<const uint16_t*>(store.data_ptr(*t_iqk)),
                    Q4Plan::QSA_QK_DIM, 2048, h_iqk_fp8.data(), opts.num_threads);
                if (!gpu_alloc_copy(&ly.qsa_w_qk_fp8, h_iqk_fp8.data(), h_iqk_fp8.size(), out.total_gpu_bytes)) return false;
            }
            if (!gpu_alloc_copy(&ly.qsa_q_norm_w,  store.data_ptr(*t_iqn), Q4Plan::QSA_HEAD_DIM, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.qsa_k_norm_w,  store.data_ptr(*t_ikn), Q4Plan::QSA_HEAD_DIM, out.total_gpu_bytes)) return false;
        }

        // Optional ALDRISE-LOD per-layer patch (Chunk-LOD folded shared LoRA / distilled routers / Depth-LOD Half-MoE skip!)
        struct LodLayerMeta {
            float   moe_scale;
            float   sh_scale;
            uint8_t has_router;
            uint8_t has_sh_gate;
            uint8_t has_sh_mlp;
            uint8_t pad;
        } lod_lm{1.0f, 1.0f, 0, 0, 0, 0};
        std::vector<uint16_t> h_lod_rt, h_lod_sg, h_lod_sh_g, h_lod_sh_u, h_lod_sh_d;
        if (use_lod_patch) {
            if (wl_fread_drop_cache(&lod_lm, sizeof(lod_lm), 1, fp_lod_patch) != 1) {
                fprintf(stderr, "[q4_weight_loader] FATAL: short read on --lod-patch layer %d meta!\n", layer);
                wl_fclose_drop_cache(fp_lod_patch);
                return false;
            }
            ly.skip_routed_moe = (lod_hdr.skip_routed[layer] != 0);
            ly.moe_out_scale   = lod_lm.moe_scale;
            if (lod_lm.has_router) {
                h_lod_rt.resize(256ull * 2048);
                if (wl_fread_drop_cache(h_lod_rt.data(), 2, h_lod_rt.size(), fp_lod_patch) != h_lod_rt.size()) { wl_fclose_drop_cache(fp_lod_patch); return false; }
            }
            if (lod_lm.has_sh_gate) {
                h_lod_sg.resize(2048);
                if (wl_fread_drop_cache(h_lod_sg.data(), 2, h_lod_sg.size(), fp_lod_patch) != h_lod_sg.size()) { wl_fclose_drop_cache(fp_lod_patch); return false; }
            }
            if (lod_lm.has_sh_mlp) {
                h_lod_sh_g.resize(512ull * 2048);
                h_lod_sh_u.resize(512ull * 2048);
                h_lod_sh_d.resize(2048ull * 512);
                if (wl_fread_drop_cache(h_lod_sh_g.data(), 2, h_lod_sh_g.size(), fp_lod_patch) != h_lod_sh_g.size() ||
                    wl_fread_drop_cache(h_lod_sh_u.data(), 2, h_lod_sh_u.size(), fp_lod_patch) != h_lod_sh_u.size() ||
                    wl_fread_drop_cache(h_lod_sh_d.data(), 2, h_lod_sh_d.size(), fp_lod_patch) != h_lod_sh_d.size()) {
                    wl_fclose_drop_cache(fp_lod_patch);
                    return false;
                }
            }
        }

        // Router [256, 2048] + Shared Expert Gate [1, 2048] padded to [272, 2048] BF16
        {
            const auto* t_rt = store.get(pfx + "mlp.gate.weight");
            const auto* t_sg = store.get(pfx + "mlp.shared_expert_gate.weight");
            if (!t_rt || !t_sg) return false;
            std::vector<uint16_t> h_rsg(272ull * 2048, 0);
            memcpy(h_rsg.data(), lod_lm.has_router ? static_cast<const void*>(h_lod_rt.data()) : store.data_ptr(*t_rt), 256ull * 2048 * 2);
            memcpy(h_rsg.data() + 256ull * 2048, lod_lm.has_sh_gate ? static_cast<const void*>(h_lod_sg.data()) : store.data_ptr(*t_sg), 2048 * 2);
            if (!gpu_alloc_copy(&ly.w_router_shg, h_rsg.data(), h_rsg.size(), out.total_gpu_bytes)) return false;
            // W17_PF: Per-row FP8 E4M3 router [264, 2048] + per-row FP32 scales [264] for fused w17_rte64_fp8_topk_k
            std::vector<uint8_t> h_rfp8(264ull * 2048, 0);
            std::vector<float>   h_rsc(264, 0.0f);
            for (int r = 0; r < 257; ++r) {
                const uint16_t* rp = h_rsg.data() + static_cast<size_t>(r) * 2048;
                float am = 0.0f;
                for (int k = 0; k < 2048; ++k) am = std::max(am, fabsf(bf16_to_f32_host(rp[k])));
                const float inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
                h_rsc[r] = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 0.0f;
                uint8_t* dp = h_rfp8.data() + static_cast<size_t>(r) * 2048;
                for (int k = 0; k < 2048; ++k) dp[k] = f32_to_fp8_e4m3_host(bf16_to_f32_host(rp[k]) * inv);
            }
            if (!gpu_alloc_copy(&ly.w_router_fp8, h_rfp8.data(), h_rfp8.size(), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_router_row_sc, h_rsc.data(), h_rsc.size(), out.total_gpu_bytes)) return false;
        }

        // Shared Expert (Exact BF16 in BF16 mode unless QTIP W13/W2 active; V5.8 FP8-Dense keeps Shared Expert in 8-bit FP8 unless Q4_QTIP_SHARED=1!)
        static const int s_qtip_sh_env = []() { const char* e = getenv("Q4_QTIP_SHARED"); return e ? atoi(e) : -1; }();
        const bool sh_prefer_fp8 = (opts.dense_mode == DenseMode::FP8 && (s_qtip_sh_env == 0 || (s_qtip_sh_env < 0 && !use_dense_qtip)));
        const bool sh_use_folded = (lod_lm.has_sh_mlp != 0) || ly.skip_routed_moe;
        const bool sh_skip_qtip  = sh_use_folded || sh_prefer_fp8;
        const bool sh_need_nvfp4_w13 = (sh_skip_qtip || !use_qtip_w13) && (opts.dense_mode != DenseMode::BF16 || use_qtip_w2 || sh_use_folded);
        const bool sh_need_nvfp4_w2  = (sh_skip_qtip || !use_qtip_w2)  && (opts.dense_mode != DenseMode::BF16 || use_qtip_w13 || sh_use_folded);
        const bool sh_need_bf16      = !sh_use_folded && !use_qtip_w13 && !use_qtip_w2 && (opts.dense_mode == DenseMode::BF16);
        const bool sh_need_fp8       = (opts.dense_mode != DenseMode::BF16) || use_qtip_w13 || use_qtip_w2 || sh_use_folded;
        if (sh_need_bf16 || sh_need_nvfp4_w13 || sh_need_nvfp4_w2 || sh_need_fp8) {
            const auto* t_sg = store.get(pfx + "mlp.shared_expert.gate_proj.weight");
            const auto* t_su = store.get(pfx + "mlp.shared_expert.up_proj.weight");
            const auto* t_sd = store.get(pfx + "mlp.shared_expert.down_proj.weight");
            if (!t_sg || !t_su || !t_sd) return false;
            const uint16_t* sg = lod_lm.has_sh_mlp ? h_lod_sh_g.data() : reinterpret_cast<const uint16_t*>(store.data_ptr(*t_sg));
            const uint16_t* su = lod_lm.has_sh_mlp ? h_lod_sh_u.data() : reinterpret_cast<const uint16_t*>(store.data_ptr(*t_su));
            const uint16_t* sd = lod_lm.has_sh_mlp ? h_lod_sh_d.data() : reinterpret_cast<const uint16_t*>(store.data_ptr(*t_sd));

            const uint16_t* sg_loc = sg + static_cast<size_t>(d.shared_inter_off) * 2048;
            const uint16_t* su_loc = su + static_cast<size_t>(d.shared_inter_off) * 2048;
            std::vector<uint16_t> h_sd_loc(2048ull * d.shared_inter);
            parallel_for(2048, opts.num_threads, [&](int r) {
                memcpy(h_sd_loc.data() + static_cast<size_t>(r) * d.shared_inter,
                       sd + static_cast<size_t>(r) * Q4Plan::SHARED_INTERMEDIATE + d.shared_inter_off,
                       static_cast<size_t>(d.shared_inter) * sizeof(uint16_t));
            });

            if (sh_need_bf16 || sh_need_fp8) {
                std::vector<uint16_t> h_sh13_loc(static_cast<size_t>(2 * d.shared_inter) * 2048);
                memcpy(h_sh13_loc.data(), sg_loc, static_cast<size_t>(d.shared_inter) * 2048 * 2);
                memcpy(h_sh13_loc.data() + static_cast<size_t>(d.shared_inter) * 2048, su_loc, static_cast<size_t>(d.shared_inter) * 2048 * 2);
                if (sh_need_bf16) {
                    if (!gpu_alloc_copy(&ly.sh_w13_bf16, h_sh13_loc.data(), h_sh13_loc.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.sh_w2_bf16,  h_sd_loc.data(),   h_sd_loc.size(),   out.total_gpu_bytes)) return false;
                }
                if (sh_need_fp8) {
                    const float sc_g = compute_bf16_fp8_scale_mt(sg, Q4Plan::SHARED_INTERMEDIATE, 2048, opts.num_threads);
                    const float sc_u = compute_bf16_fp8_scale_mt(su, Q4Plan::SHARED_INTERMEDIATE, 2048, opts.num_threads);
                    ly.sh_w13_fp8_s  = std::max(sc_g, sc_u);
                    ly.sh_w2_fp8_s   = compute_bf16_fp8_scale_mt(sd, 2048, Q4Plan::SHARED_INTERMEDIATE, opts.num_threads);
                    std::vector<uint8_t> f_sh13(h_sh13_loc.size());
                    std::vector<uint8_t> f_sh2(h_sd_loc.size());
                    quantize_bf16_to_fp8_with_scale_mt(h_sh13_loc.data(), 2 * d.shared_inter, 2048, ly.sh_w13_fp8_s, f_sh13.data(), opts.num_threads);
                    quantize_bf16_to_fp8_with_scale_mt(h_sd_loc.data(), 2048, d.shared_inter, ly.sh_w2_fp8_s, f_sh2.data(), opts.num_threads);
                    if (!gpu_alloc_copy(&ly.sh_w13_fp8, f_sh13.data(), f_sh13.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.sh_w2_fp8,  f_sh2.data(),  f_sh2.size(),  out.total_gpu_bytes)) return false;
                }
            }
            if (sh_need_nvfp4_w13) {
                std::vector<uint4>    h_sh13_q(e13_elems);
                std::vector<uint16_t> h_sh13_s(e13_elems);
                const float g_ws2 = compute_bf16_nvfp4_ws2_mt(sg, Q4Plan::SHARED_INTERMEDIATE, 2048, opts.num_threads);
                const float u_ws2 = compute_bf16_nvfp4_ws2_mt(su, Q4Plan::SHARED_INTERMEDIATE, 2048, opts.num_threads);
                ly.sh_w13_ws2[0] = quantize_bf16_to_warp32_nvfp4_u4(sg, 2048, d.shared_inter_off, d.shared_inter, 0, 2048, 0, true, 0,  h_sh13_q.data(), h_sh13_s.data(), opts.num_threads, g_ws2);
                ly.sh_w13_ws2[1] = quantize_bf16_to_warp32_nvfp4_u4(su, 2048, d.shared_inter_off, d.shared_inter, 0, 2048, 0, true, 16, h_sh13_q.data(), h_sh13_s.data(), opts.num_threads, u_ws2);
                if (!gpu_alloc_copy(&ly.sh_w13_q, h_sh13_q.data(), h_sh13_q.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.sh_w13_s, h_sh13_s.data(), h_sh13_s.size(), out.total_gpu_bytes)) return false;
            }
            if (sh_need_nvfp4_w2) {
                std::vector<uint4>    h_sh2_q4(e2_elems);
                std::vector<uint16_t> h_sh2_s4(e2_elems);
                const float d_ws2 = compute_bf16_nvfp4_ws2_mt(sd, 2048, Q4Plan::SHARED_INTERMEDIATE, opts.num_threads);
                ly.sh_w2_ws2 = quantize_bf16_to_warp32_nvfp4_u4(sd, Q4Plan::SHARED_INTERMEDIATE, 0, 2048, d.shared_inter_off, d.shared_inter, 0, false, 0, h_sh2_q4.data(), h_sh2_s4.data(), opts.num_threads, d_ws2);
                if (!gpu_alloc_copy(&ly.sh_w2_q4, h_sh2_q4.data(), h_sh2_q4.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.sh_w2_s4, h_sh2_s4.data(), h_sh2_s4.size(), out.total_gpu_bytes)) return false;
            }
        }

        // Routed + Shared MoE QTIP W13 (if --moe-qtip-w13 provided and layer not skipped by Half-MoE!)
        if (use_qtip_w13 && !ly.skip_routed_moe) {
            const uint32_t kb = qtip_w13_store.layer_bits_x2(layer);
            ly.indexed_w13 = qtip_w13_store.is_indexed();
            const size_t rq_cnt = qtip_w13_store.routed_size_u4(layer, 256ull * n_blks * 128ull * static_cast<size_t>(2u * kb), d.moe_inter);
            const size_t rrs_cnt = 256ull * n_blks * 32ull;
            const size_t sq_cnt = static_cast<size_t>(n_blks) * 128ull * static_cast<size_t>(2u * kb);
            const size_t srs_cnt = static_cast<size_t>(n_blks) * 32ull;
            std::vector<uint4>  h_rq(rq_cnt), h_sq(sq_cnt);
            std::vector<__half> h_rrs(rrs_cnt), h_srs(srs_cnt);
            if (!qtip_w13_store.load_w13_layer_slice(layer, d.moe_inter_off, d.moe_inter, h_rq.data(), h_rrs.data(), h_sq.data(), h_srs.data())) {
                fprintf(stderr, "[q4_weight_loader] FATAL: qtip_w13 load_w13_layer_slice(%d) failed!\n", layer);
                return false;
            }
            if (!gpu_alloc_copy(&ly.moe_w13_qtip_q,  h_rq.data(),  h_rq.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.moe_w13_qtip_rs, h_rrs.data(), h_rrs.size(), out.total_gpu_bytes)) return false;
            if (!sh_skip_qtip) {
                if (use_sh_qtip_w13_override) {
                    const uint32_t sh_kb = qtip_sh_w13_store.layer_bits_x2(layer);
                    const size_t ov_rq_cnt = 256ull * n_blks * 128ull * static_cast<size_t>(2u * sh_kb);
                    const size_t ov_rrs_cnt = 256ull * n_blks * 32ull;
                    const size_t ov_sq_cnt = static_cast<size_t>(n_blks) * 128ull * static_cast<size_t>(2u * sh_kb);
                    const size_t ov_srs_cnt = static_cast<size_t>(n_blks) * 32ull;
                    std::vector<uint4>  ov_rq(ov_rq_cnt), ov_sq(ov_sq_cnt);
                    std::vector<__half> ov_rrs(ov_rrs_cnt), ov_srs(ov_srs_cnt);
                    if (!qtip_sh_w13_store.load_w13_layer_slice(layer, d.moe_inter_off, d.moe_inter, ov_rq.data(), ov_rrs.data(), ov_sq.data(), ov_srs.data())) {
                        fprintf(stderr, "[q4_weight_loader] FATAL: qtip_sh_w13 load_w13_layer_slice(%d) failed!\n", layer);
                        return false;
                    }
                    if (!gpu_alloc_copy(&ly.sh_w13_qtip_q,  ov_sq.data(),  ov_sq.size(),  out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.sh_w13_qtip_rs, ov_srs.data(), ov_srs.size(), out.total_gpu_bytes)) return false;
                    ly.qtip_sh_w13_bits_x2 = static_cast<int>(sh_kb);
                } else {
                    if (!gpu_alloc_copy(&ly.sh_w13_qtip_q,  h_sq.data(),  h_sq.size(),  out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&ly.sh_w13_qtip_rs, h_srs.data(), h_srs.size(), out.total_gpu_bytes)) return false;
                    ly.qtip_sh_w13_bits_x2 = static_cast<int>(kb);
                }
            }
            ly.use_w13_qtip = true;
            ly.qtip_w13_bits_x2 = static_cast<int>(kb);
        }

        // Routed + Shared MoE QTIP W2 (if --moe-qtip-w2 provided and layer not skipped by Half-MoE!)
        if (use_qtip_w2 && !ly.skip_routed_moe) {
            const uint32_t kb = qtip_w2_store.layer_bits_x2(layer);
            const size_t g_down = d.moe_inter >> 4; // 32 (TP=1) or 16 (TP=2)
            ly.indexed_w2 = qtip_w2_store.is_indexed();
            const size_t rq_cnt = qtip_w2_store.routed_size_u4(layer, 256ull * 64ull * g_down * static_cast<size_t>(2u * kb), d.moe_inter);
            const size_t rrs_cnt = 256ull * 2048ull;
            const size_t sq_cnt = 64ull * g_down * static_cast<size_t>(2u * kb);
            const size_t srs_cnt = 2048ull;
            std::vector<uint4>  h_rq(rq_cnt), h_sq(sq_cnt);
            std::vector<__half> h_rrs(rrs_cnt), h_srs(srs_cnt);
            if (!qtip_w2_store.load_w2_layer_slice(layer, d.moe_inter_off, d.moe_inter, h_rq.data(), h_rrs.data(), h_sq.data(), h_srs.data())) {
                fprintf(stderr, "[q4_weight_loader] FATAL: qtip_w2 load_w2_layer_slice(%d) failed!\n", layer);
                return false;
            }
            if (!gpu_alloc_copy(&ly.moe_w2_qtip_q,  h_rq.data(),  h_rq.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.moe_w2_qtip_rs, h_rrs.data(), h_rrs.size(), out.total_gpu_bytes)) return false;
            if (!sh_skip_qtip) {
                if (!gpu_alloc_copy(&ly.sh_w2_qtip_q,   h_sq.data(),  h_sq.size(),  out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.sh_w2_qtip_rs,  h_srs.data(), h_srs.size(), out.total_gpu_bytes)) return false;
            }
            ly.use_w2_qtip = true;
            ly.qtip_w2_bits_x2 = static_cast<int>(kb);
        }

        // Multi-Copy Viterbi QTIP Tail Mipmap W13 (MIP-1 2.66b or MIP-2 Trellis 2.01b for Anisotropic Tail!)
        if (use_tail_qtip_w13 && !ly.skip_routed_moe) {
            const uint32_t kb = qtip_tail_w13_store.layer_bits_x2(layer);
            const size_t rq_cnt = 256ull * n_blks * 128ull * static_cast<size_t>(2u * kb);
            const size_t rrs_cnt = 256ull * n_blks * 32ull;
            const size_t sq_cnt = static_cast<size_t>(n_blks) * 128ull * static_cast<size_t>(2u * kb);
            const size_t srs_cnt = static_cast<size_t>(n_blks) * 32ull;
            std::vector<uint4>  h_rq(rq_cnt), h_sq(sq_cnt);
            std::vector<__half> h_rrs(rrs_cnt), h_srs(srs_cnt);
            if (!qtip_tail_w13_store.load_w13_layer_slice(layer, d.moe_inter_off, d.moe_inter, h_rq.data(), h_rrs.data(), h_sq.data(), h_srs.data())) {
                fprintf(stderr, "[q4_weight_loader] FATAL: qtip_tail_w13 load_w13_layer_slice(%d) failed!\n", layer);
                return false;
            }
            if (!gpu_alloc_copy(&ly.moe_w13_tail_qtip_q,  h_rq.data(),  h_rq.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.moe_w13_tail_qtip_rs, h_rrs.data(), h_rrs.size(), out.total_gpu_bytes)) return false;
            ly.use_tail_w13_qtip = true;
            ly.qtip_tail_w13_bits_x2 = static_cast<int>(kb);
        }

        // Multi-Copy Viterbi QTIP Tail Mipmap W2 (MIP-1 2.68b or MIP-2 Trellis 2.03b for Anisotropic Tail!)
        if (use_tail_qtip_w2 && !ly.skip_routed_moe) {
            const uint32_t kb = qtip_tail_w2_store.layer_bits_x2(layer);
            const size_t g_down = d.moe_inter >> 4; // 32 (TP=1) or 16 (TP=2)
            const size_t rq_cnt = 256ull * 64ull * g_down * static_cast<size_t>(2u * kb);
            const size_t rrs_cnt = 256ull * 2048ull;
            const size_t sq_cnt = 64ull * g_down * static_cast<size_t>(2u * kb);
            const size_t srs_cnt = 2048ull;
            std::vector<uint4>  h_rq(rq_cnt), h_sq(sq_cnt);
            std::vector<__half> h_rrs(rrs_cnt), h_srs(srs_cnt);
            if (!qtip_tail_w2_store.load_w2_layer_slice(layer, d.moe_inter_off, d.moe_inter, h_rq.data(), h_rrs.data(), h_sq.data(), h_srs.data())) {
                fprintf(stderr, "[q4_weight_loader] FATAL: qtip_tail_w2 load_w2_layer_slice(%d) failed!\n", layer);
                return false;
            }
            if (!gpu_alloc_copy(&ly.moe_w2_tail_qtip_q,  h_rq.data(),  h_rq.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.moe_w2_tail_qtip_rs, h_rrs.data(), h_rrs.size(), out.total_gpu_bytes)) return false;
            ly.use_tail_w2_qtip = true;
            ly.qtip_tail_w2_bits_x2 = static_cast<int>(kb);
        }

        // ALDRISE-LOD Bit-LOD: Packed 2.0-Bit Lloyd-Max Had-64 Routed MoE (supports TP=1 & TP=2 sharding!)
        if (use_moe_2bit) {
            const size_t w13_q_cnt = 256ull * 32ull * 32ull * 32ull; // uint4s (134,217,728 B)
            const size_t w13_s_cnt = (moe_2bit_gran == 64) ? (256ull * 32ull * 32ull * 32ull) : (256ull * 32ull * 32ull);
            const size_t w2_q_cnt  = 256ull * 64ull * 8ull * 32ull;  // uint4s (67,108,864 B)
            const size_t w2_s_cnt  = (moe_2bit_gran == 64) ? (256ull * 64ull * 8ull * 32ull) : (256ull * 64ull * 32ull);
            if (ly.skip_routed_moe) {
                const off_t skip_bytes = static_cast<off_t>(w13_q_cnt * sizeof(uint4) + w13_s_cnt * sizeof(__half) +
                                                            w2_q_cnt * sizeof(uint4) + w2_s_cnt * sizeof(__half));
                if (fseeko(fp_moe_2bit, skip_bytes, SEEK_CUR) != 0) {
                    fprintf(stderr, "[q4_weight_loader] FATAL: fseeko failed on --moe-2bit skipped layer %d!\n", layer);
                    wl_fclose_drop_cache(fp_moe_2bit);
                    if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch);
                    return false;
                }
            } else {
                std::vector<uint4>  h_w13q(w13_q_cnt), h_w2q(w2_q_cnt);
                std::vector<__half> h_w13s(w13_s_cnt), h_w2s(w2_s_cnt);
                if (wl_fread_drop_cache(h_w13q.data(), sizeof(uint4),  w13_q_cnt, fp_moe_2bit) != w13_q_cnt ||
                    wl_fread_drop_cache(h_w13s.data(), sizeof(__half), w13_s_cnt, fp_moe_2bit) != w13_s_cnt ||
                    wl_fread_drop_cache(h_w2q.data(),  sizeof(uint4),  w2_q_cnt,  fp_moe_2bit) != w2_q_cnt  ||
                    wl_fread_drop_cache(h_w2s.data(),  sizeof(__half), w2_s_cnt,  fp_moe_2bit) != w2_s_cnt) {
                    fprintf(stderr, "[q4_weight_loader] FATAL: short read on --moe-2bit layer %d!\n", layer);
                    wl_fclose_drop_cache(fp_moe_2bit);
                    if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch);
                    return false;
                }
                if (d.tp_size > 1) {
                    const size_t nb_loc = static_cast<size_t>(d.moe_n_blks);
                    const size_t nb_off = static_cast<size_t>(d.moe_inter_off >> 4);
                    const size_t q13_per_nb = 32ull * 32ull;
                    const size_t s13_per_nb = (moe_2bit_gran == 64) ? (32ull * 32ull) : 32ull;
                    const size_t kb_loc = static_cast<size_t>(d.moe_inter >> 6);
                    const size_t kb_off = static_cast<size_t>(d.moe_inter_off >> 6);
                    std::vector<uint4>  loc_w13q(256ull * nb_loc * q13_per_nb);
                    std::vector<__half> loc_w13s(256ull * nb_loc * s13_per_nb);
                    std::vector<uint4>  loc_w2q(256ull * 64ull * kb_loc * 32ull);
                    for (size_t e = 0; e < 256ull; ++e) {
                        std::memcpy(loc_w13q.data() + e * nb_loc * q13_per_nb,
                                    h_w13q.data() + (e * 32ull + nb_off) * q13_per_nb,
                                    nb_loc * q13_per_nb * sizeof(uint4));
                        std::memcpy(loc_w13s.data() + e * nb_loc * s13_per_nb,
                                    h_w13s.data() + (e * 32ull + nb_off) * s13_per_nb,
                                    nb_loc * s13_per_nb * sizeof(__half));
                        for (size_t hb = 0; hb < 64ull; ++hb) {
                            std::memcpy(loc_w2q.data() + ((e * 64ull + hb) * kb_loc) * 32ull,
                                        h_w2q.data() + ((e * 64ull + hb) * 8ull + kb_off) * 32ull,
                                        kb_loc * 32ull * sizeof(uint4));
                        }
                    }
                    if (!gpu_alloc_copy(&ly.moe_w13_2bit_q, loc_w13q.data(), loc_w13q.size(), out.total_gpu_bytes)) { wl_fclose_drop_cache(fp_moe_2bit); if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch); return false; }
                    if (!gpu_alloc_copy(&ly.moe_w13_2bit_s, loc_w13s.data(), loc_w13s.size(), out.total_gpu_bytes)) { wl_fclose_drop_cache(fp_moe_2bit); if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch); return false; }
                    if (!gpu_alloc_copy(&ly.moe_w2_2bit_q,  loc_w2q.data(),  loc_w2q.size(),  out.total_gpu_bytes)) { wl_fclose_drop_cache(fp_moe_2bit); if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch); return false; }
                    if (moe_2bit_gran == 64) {
                        std::vector<__half> loc_w2s(256ull * 64ull * kb_loc * 32ull);
                        for (size_t eh = 0; eh < 256ull * 64ull; ++eh) {
                            std::memcpy(loc_w2s.data() + (eh * kb_loc) * 32ull,
                                        h_w2s.data() + (eh * 8ull + kb_off) * 32ull,
                                        kb_loc * 32ull * sizeof(__half));
                        }
                        if (!gpu_alloc_copy(&ly.moe_w2_2bit_s, loc_w2s.data(), loc_w2s.size(), out.total_gpu_bytes)) { wl_fclose_drop_cache(fp_moe_2bit); if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch); return false; }
                    } else {
                        if (!gpu_alloc_copy(&ly.moe_w2_2bit_s, h_w2s.data(), w2_s_cnt, out.total_gpu_bytes)) { wl_fclose_drop_cache(fp_moe_2bit); if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch); return false; }
                    }
                } else {
                    if (!gpu_alloc_copy(&ly.moe_w13_2bit_q, h_w13q.data(), w13_q_cnt, out.total_gpu_bytes)) { wl_fclose_drop_cache(fp_moe_2bit); if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch); return false; }
                    if (!gpu_alloc_copy(&ly.moe_w13_2bit_s, h_w13s.data(), w13_s_cnt, out.total_gpu_bytes)) { wl_fclose_drop_cache(fp_moe_2bit); if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch); return false; }
                    if (!gpu_alloc_copy(&ly.moe_w2_2bit_q,  h_w2q.data(),  w2_q_cnt,  out.total_gpu_bytes)) { wl_fclose_drop_cache(fp_moe_2bit); if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch); return false; }
                    if (!gpu_alloc_copy(&ly.moe_w2_2bit_s,  h_w2s.data(),  w2_s_cnt,  out.total_gpu_bytes)) { wl_fclose_drop_cache(fp_moe_2bit); if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch); return false; }
                }
                ly.use_moe_2bit = true;
                ly.moe_2bit_g64 = (moe_2bit_gran == 64);
            }
        }

        // Routed MoE: 256 Experts in Native NVFP4 Paired Half-Warp uint4 (skipping W13/W2 halves replaced by QTIP, 2-bit, or Half-MoE, unless --disagg-nvfp4-prefill keeps NVFP4 in RAM for mxf4nvf4 prefill!)
        static const bool s_env_disagg_nvfp4 = []() { const char* e = getenv("Q4_LOAD_DISAGG_NVFP4"); return e && atoi(e) != 0; }();
        const bool keep_nvfp4_pf  = opts.disagg_nvfp4_prefill || s_env_disagg_nvfp4;
        const bool skip_nvfp4_w13 = (!keep_nvfp4_pf && (use_qtip_w13 || use_moe_2bit)) || ly.skip_routed_moe;
        const bool skip_nvfp4_w2  = (!keep_nvfp4_pf && (use_qtip_w2  || use_moe_2bit)) || ly.skip_routed_moe;
        if (!skip_nvfp4_w13 || !skip_nvfp4_w2) {
            std::vector<uint4>    h_w13_q(skip_nvfp4_w13 ? 0 : (256ull * e13_elems));
            std::vector<uint16_t> h_w13_s(skip_nvfp4_w13 ? 0 : (256ull * e13_elems));
            std::vector<float>    h_w13_ws2(skip_nvfp4_w13 ? 0 : (256ull * 2));
            std::vector<uint4>    h_w2_q4(skip_nvfp4_w2 ? 0 : (256ull * e2_elems));
            std::vector<uint16_t> h_w2_s4(skip_nvfp4_w2 ? 0 : (256ull * e2_elems));
            std::vector<float>    h_w2_ws2(skip_nvfp4_w2 ? 0 : 256ull);

            bool ok_moe = true;
            parallel_for(256, opts.num_threads, [&](int e) {
                const std::string epfx = pfx + "mlp.experts." + std::to_string(e) + ".";
                if (!skip_nvfp4_w13) {
                    const auto* tg = store.get(epfx + "gate_proj.weight");
                    const auto* tu = store.get(epfx + "up_proj.weight");
                    if (!tg || !tu) { ok_moe = false; return; }
                    if (tg->dtype == "U8") {
                        const auto* tgs = store.get(epfx + "gate_proj.weight_scale");
                        const auto* tus = store.get(epfx + "up_proj.weight_scale");
                        if (!tgs || !tus) { ok_moe = false; return; }
                        repack_nvfp4_to_warp32_u4(store.data_ptr(*tg), store.data_ptr(*tgs), 2048, d.moe_inter_off, d.moe_inter, 0, 2048, 0, true, 0,
                                                  h_w13_q.data() + static_cast<size_t>(e) * e13_elems,
                                                  h_w13_s.data() + static_cast<size_t>(e) * e13_elems);
                        repack_nvfp4_to_warp32_u4(store.data_ptr(*tu), store.data_ptr(*tus), 2048, d.moe_inter_off, d.moe_inter, 0, 2048, 0, true, 16,
                                                  h_w13_q.data() + static_cast<size_t>(e) * e13_elems,
                                                  h_w13_s.data() + static_cast<size_t>(e) * e13_elems);
                        h_w13_ws2[e * 2 + 0] = store.read_scalar_f32(epfx + "gate_proj.weight_scale_2", 1.0f);
                        h_w13_ws2[e * 2 + 1] = store.read_scalar_f32(epfx + "up_proj.weight_scale_2", 1.0f);
                    } else {
                        const uint16_t* bg = reinterpret_cast<const uint16_t*>(store.data_ptr(*tg));
                        const uint16_t* bu = reinterpret_cast<const uint16_t*>(store.data_ptr(*tu));
                        const float g_ws2 = compute_bf16_nvfp4_ws2_mt(bg, Q4Plan::MOE_INTERMEDIATE, 2048, 1);
                        const float u_ws2 = compute_bf16_nvfp4_ws2_mt(bu, Q4Plan::MOE_INTERMEDIATE, 2048, 1);
                        h_w13_ws2[e * 2 + 0] = quantize_bf16_to_warp32_nvfp4_u4(bg, 2048, d.moe_inter_off, d.moe_inter, 0, 2048, 0, true, 0,
                                                                                 h_w13_q.data() + static_cast<size_t>(e) * e13_elems,
                                                                                 h_w13_s.data() + static_cast<size_t>(e) * e13_elems, 1, g_ws2);
                        h_w13_ws2[e * 2 + 1] = quantize_bf16_to_warp32_nvfp4_u4(bu, 2048, d.moe_inter_off, d.moe_inter, 0, 2048, 0, true, 16,
                                                                                 h_w13_q.data() + static_cast<size_t>(e) * e13_elems,
                                                                                 h_w13_s.data() + static_cast<size_t>(e) * e13_elems, 1, u_ws2);
                    }
                }
                if (!skip_nvfp4_w2) {
                    const auto* td = store.get(epfx + "down_proj.weight");
                    if (!td) { ok_moe = false; return; }
                    if (td->dtype == "U8") {
                        const auto* tds = store.get(epfx + "down_proj.weight_scale");
                        if (!tds) { ok_moe = false; return; }
                        repack_nvfp4_to_warp32_u4(store.data_ptr(*td), store.data_ptr(*tds), Q4Plan::MOE_INTERMEDIATE, 0, 2048, d.moe_inter_off, d.moe_inter, 0, false, 0,
                                                  h_w2_q4.data() + static_cast<size_t>(e) * e2_elems,
                                                  h_w2_s4.data() + static_cast<size_t>(e) * e2_elems);
                        h_w2_ws2[e] = store.read_scalar_f32(epfx + "down_proj.weight_scale_2", 1.0f);
                    } else {
                        const uint16_t* bd = reinterpret_cast<const uint16_t*>(store.data_ptr(*td));
                        const float d_ws2 = compute_bf16_nvfp4_ws2_mt(bd, 2048, Q4Plan::MOE_INTERMEDIATE, 1);
                        h_w2_ws2[e] = quantize_bf16_to_warp32_nvfp4_u4(bd, Q4Plan::MOE_INTERMEDIATE, 0, 2048, d.moe_inter_off, d.moe_inter, 0, false, 0,
                                                                       h_w2_q4.data() + static_cast<size_t>(e) * e2_elems,
                                                                       h_w2_s4.data() + static_cast<size_t>(e) * e2_elems, 1, d_ws2);
                    }
                }
            });
            if (!ok_moe) {
                fprintf(stderr, "[q4_weight_loader] layer %d missing MoE expert tensors\n", layer);
                if (fp_moe_2bit) wl_fclose_drop_cache(fp_moe_2bit);
    if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch);
                return false;
            }
            if (!skip_nvfp4_w13) {
                if (!gpu_alloc_copy(&ly.moe_w13_q,   h_w13_q.data(),   h_w13_q.size(),   out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.moe_w13_s,   h_w13_s.data(),   h_w13_s.size(),   out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.moe_w13_ws2, h_w13_ws2.data(), h_w13_ws2.size(), out.total_gpu_bytes)) return false;
            }
            if (!skip_nvfp4_w2) {
                if (!gpu_alloc_copy(&ly.moe_w2_q4,   h_w2_q4.data(),   h_w2_q4.size(),   out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.moe_w2_s4,   h_w2_s4.data(),   h_w2_s4.size(),   out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&ly.moe_w2_ws2,  h_w2_ws2.data(),  h_w2_ws2.size(),  out.total_gpu_bytes)) return false;
            }
        }
        store.drop_cache_soft();
    }
    if (fp_moe_2bit) wl_fclose_drop_cache(fp_moe_2bit);
    if (fp_lod_patch) wl_fclose_drop_cache(fp_lod_patch);

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    if (opts.verbose) {
        fprintf(stderr, "[q4_weight_loader] Loaded Qwen4-35B-A3B target: %.2f GiB GPU in %.2fs\n",
                static_cast<double>(out.total_gpu_bytes) / (1024.0 * 1024.0 * 1024.0), dt);
    }
    return true;
}

// ============================================================================
// 5L GQA-8 DFlash2 Drafter Loader (RadixArk/Qwen4-35B-A3B-Dflash2)
// ============================================================================

bool load_drafter_weights(const std::string& drafter_dir, DrafterModelWeights& out,
                          bool verbose, int quant_mode, const std::string& cache_dir, int num_threads) {
    auto t0 = std::chrono::steady_clock::now();
    out.free_all();

    SafetensorsStore store;
    if (!store.open_dir(drafter_dir)) return false;

    const auto* t_fc = store.get("fc.weight");
    const auto* t_hn = store.get("hidden_norm.weight");
    const auto* t_nm = store.get("norm.weight");
    const auto* t_sel_hp = store.get("candidate_selector.hidden_projection.weight");
    const auto* t_sel_pc = store.get("candidate_selector.predecessor_codebook");
    if (!t_sel_pc) t_sel_pc = store.get("candidate_selector.predecessor_codebook.weight");
    const auto* t_sel_sc = store.get("candidate_selector.successor_codebook");
    if (!t_sel_sc) t_sel_sc = store.get("candidate_selector.successor_codebook.weight");
    if (!t_fc || !t_hn || !t_nm || !t_sel_hp || !t_sel_pc || !t_sel_sc) {
        fprintf(stderr, "[q4_weight_loader] drafter missing DFlash2 tensors in %s\n", drafter_dir.c_str());
        return false;
    }

    // Parse config.json
    {
        std::ifstream cfs(drafter_dir + "/config.json");
        if (cfs) {
            std::stringstream ss; ss << cfs.rdbuf();
            std::string json = ss.str();
            parse_json_int_field(json, "block_size",       out.block_size);
            parse_json_int_field(json, "sliding_window",   out.sliding_window);
            parse_json_int_field(json, "mask_token_id",    out.mask_token_id);
            parse_json_int_field(json, "selector_rank",    out.selector_rank);
            parse_json_int_field(json, "selector_top_k",   out.selector_top_k);
            parse_json_int_field(json, "conv_group_size",  out.conv_group_size);
            parse_json_int_field(json, "conv_kernel_size", out.conv_kernel_size);
            for (int d = 0; d < Q4Plan::DRAFT_NUM_LAYERS; ++d) {
                out.layer_sliding_window[d] = out.sliding_window;
                out.layer_causal[d] = true;
            }
        }
    }

    const int fc_in = static_cast<int>(t_fc->shape[1]);
    if (fc_in != Q4Plan::DRAFT_FC_IN_DIM) {
        fprintf(stderr, "[q4_weight_loader] DFlash2 fc.weight K=%d (expected %d)\n", fc_in, Q4Plan::DRAFT_FC_IN_DIM);
        return false;
    }

    wl_ensure_cache_dir(cache_dir);
    const uint64_t fc_fp64 = fnv1a_bytes(store.data_ptr(*t_fc), 4096);
    struct Dr3CacheHdr { uint64_t magic; uint64_t fc_fp64; int32_t num_layers; int32_t fc_in; };
    static constexpr uint64_t DR3_MAGIC = 0x51344446323301ULL;
    const std::string dr3_path = cache_dir + "/q4_dr3bit_dflash2.bin";
    std::ifstream ifs_dr3;
    WlFadviseFd dr3_fadv;
    uint64_t dr3_off = 0;
    std::ofstream ofs_dr3;
    bool dr3_hit = false;
    if (quant_mode == 3) {
        struct stat st{};
        if (stat(dr3_path.c_str(), &st) == 0 && static_cast<size_t>(st.st_size) > sizeof(Dr3CacheHdr)) {
            ifs_dr3.open(dr3_path, std::ios::binary);
            dr3_fadv.attach(dr3_path);
            Dr3CacheHdr hdr{};
            if (wl_ifstream_read_tracked(ifs_dr3, &hdr, sizeof(hdr), dr3_off, dr3_fadv.fd()) &&
                hdr.magic == DR3_MAGIC && hdr.fc_fp64 == fc_fp64 &&
                hdr.num_layers == Q4Plan::DRAFT_NUM_LAYERS && hdr.fc_in == Q4Plan::DRAFT_FC_IN_DIM) {
                dr3_hit = true;
                if (verbose) fprintf(stderr, "[q4_weight_loader] HIT 3-bit DFlash2 cache: %s\n", dr3_path.c_str());
            } else {
                ifs_dr3.close();
                dr3_fadv.close();
            }
        }
        if (!dr3_hit) {
            ofs_dr3.open(dr3_path + ".tmp", std::ios::binary | std::ios::trunc);
            if (ofs_dr3) {
                Dr3CacheHdr hdr{DR3_MAGIC, fc_fp64, Q4Plan::DRAFT_NUM_LAYERS, Q4Plan::DRAFT_FC_IN_DIM};
                ofs_dr3.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            }
        }
    }

    const uint16_t* fc_src = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_fc));
    if (!gpu_alloc_copy(&out.fc_w, fc_src, 2048ull * Q4Plan::DRAFT_FC_IN_DIM, out.total_gpu_bytes)) return false;
    if (quant_mode == 3) {
        const size_t n_sg = Q4Plan::DRAFT_FC_IN_DIM / 128; // 80
        const size_t q3_n = 64ull * n_sg * 3 * 32;
        const size_t s3_n = 64ull * n_sg * 32;
        std::vector<uint4> q(q3_n); std::vector<uint32_t> s(s3_n);
        if (dr3_hit) {
            (void)wl_ifstream_read_tracked(ifs_dr3, &out.fc_w_ws2_3b, sizeof(float), dr3_off, dr3_fadv.fd());
            (void)wl_ifstream_read_tracked(ifs_dr3, q.data(), q3_n * sizeof(uint4), dr3_off, dr3_fadv.fd());
            (void)wl_ifstream_read_tracked(ifs_dr3, s.data(), s3_n * sizeof(uint32_t), dr3_off, dr3_fadv.fd());
        } else {
            out.fc_w_ws2_3b = quantize_bf16_to_warp32_3bit_had32(fc_src, Q4Plan::DRAFT_FC_IN_DIM, 0, 2048, 0, Q4Plan::DRAFT_FC_IN_DIM, 0, false, 0, q.data(), s.data(), num_threads);
            if (ofs_dr3) {
                ofs_dr3.write(reinterpret_cast<const char*>(&out.fc_w_ws2_3b), sizeof(float));
                ofs_dr3.write(reinterpret_cast<const char*>(q.data()), q3_n * sizeof(uint4));
                ofs_dr3.write(reinterpret_cast<const char*>(s.data()), s3_n * sizeof(uint32_t));
            }
        }
        if (!gpu_alloc_copy(&out.fc_w_q3, q.data(), q.size(), out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&out.fc_w_s3, s.data(), s.size(), out.total_gpu_bytes)) return false;
    } else if (quant_mode == 1) {
        const size_t q_n = 64ull * (Q4Plan::DRAFT_FC_IN_DIM / 32) * 32;
        std::vector<uint4> q(q_n); std::vector<uint16_t> s(q_n);
        out.fc_w_ws2 = quantize_bf16_to_warp32_nvfp4_u4(fc_src, Q4Plan::DRAFT_FC_IN_DIM, 0, 2048, 0, Q4Plan::DRAFT_FC_IN_DIM, 0, false, 0, q.data(), s.data(), num_threads);
        if (!gpu_alloc_copy(&out.fc_w_q, q.data(), q.size(), out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&out.fc_w_s, s.data(), s.size(), out.total_gpu_bytes)) return false;
    } else if (quant_mode == 2) {
        std::vector<uint8_t> f_fc(2048ull * Q4Plan::DRAFT_FC_IN_DIM);
        out.fc_w_fp8_s = quantize_bf16_to_fp8_host_mt(fc_src, 2048, Q4Plan::DRAFT_FC_IN_DIM, f_fc.data(), num_threads);
        if (!gpu_alloc_copy(&out.fc_w_fp8, f_fc.data(), f_fc.size(), out.total_gpu_bytes)) return false;
    }

    if (!gpu_alloc_copy(&out.hidden_norm_w, store.data_ptr(*t_hn), 2048, out.total_gpu_bytes)) return false;
    if (!gpu_alloc_copy(&out.norm_w,        store.data_ptr(*t_nm), 2048, out.total_gpu_bytes)) return false;

    out.weights_nvfp4 = (quant_mode == 1);
    out.weights_fp8   = (quant_mode == 2);
    out.weights_3bit  = (quant_mode == 3);

    for (int d = 0; d < Q4Plan::DRAFT_NUM_LAYERS; ++d) {
        auto& ly = out.layers[d];
        const std::string pfx = "layers." + std::to_string(d) + ".";
        const auto* t_iln = store.get(pfx + "input_layernorm.weight");
        const auto* t_pln = store.get(pfx + "post_attention_layernorm.weight");
        const auto* t_qn  = store.get(pfx + "self_attn.q_norm.weight");
        const auto* t_kn  = store.get(pfx + "self_attn.k_norm.weight");
        const auto* t_q   = store.get(pfx + "self_attn.q_proj.weight");
        const auto* t_k   = store.get(pfx + "self_attn.k_proj.weight");
        const auto* t_v   = store.get(pfx + "self_attn.v_proj.weight");
        const auto* t_o   = store.get(pfx + "self_attn.o_proj.weight");
        const auto* t_g   = store.get(pfx + "mlp.gate_proj.weight");
        const auto* t_u   = store.get(pfx + "mlp.up_proj.weight");
        const auto* t_dn  = store.get(pfx + "mlp.down_proj.weight");
        const auto* t_acb = store.get(pfx + "attention_conv.base_kernel");
        const auto* t_acp = store.get(pfx + "attention_conv.kernel_projection.weight");
        const auto* t_mcb = store.get(pfx + "mlp_conv.base_kernel");
        const auto* t_mcp = store.get(pfx + "mlp_conv.kernel_projection.weight");
        if (!t_iln || !t_pln || !t_qn || !t_kn || !t_q || !t_k || !t_v || !t_o || !t_g || !t_u || !t_dn || !t_acb || !t_acp || !t_mcb || !t_mcp) {
            fprintf(stderr, "[q4_weight_loader] DFlash2 layer %d missing tensors\n", d);
            return false;
        }
        if (!gpu_alloc_copy(&ly.input_ln_w,     store.data_ptr(*t_iln), 2048, out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ly.post_attn_ln_w, store.data_ptr(*t_pln), 2048, out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ly.q_norm_w,       store.data_ptr(*t_qn),  128,  out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ly.k_norm_w,       store.data_ptr(*t_kn),  128,  out.total_gpu_bytes)) return false;

        std::vector<uint16_t> h_qkv(static_cast<size_t>(Q4Plan::DRAFT_QKV_DIM) * 2048);
        memcpy(h_qkv.data(), store.data_ptr(*t_q), 2048ull * 2048 * 2);
        memcpy(h_qkv.data() + 2048ull * 2048, store.data_ptr(*t_k), 256ull * 2048 * 2);
        memcpy(h_qkv.data() + 2304ull * 2048, store.data_ptr(*t_v), 256ull * 2048 * 2);
        if (!gpu_alloc_copy(&ly.w_qkv, h_qkv.data(), h_qkv.size(), out.total_gpu_bytes)) return false;

        const uint16_t* h_o  = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_o));
        const uint16_t* h_dn = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_dn));
        std::vector<uint16_t> h_gu(static_cast<size_t>(2 * Q4Plan::DRAFT_INTERMEDIATE) * 2048);
        memcpy(h_gu.data(), store.data_ptr(*t_g), static_cast<size_t>(Q4Plan::DRAFT_INTERMEDIATE) * 2048 * 2);
        memcpy(h_gu.data() + static_cast<size_t>(Q4Plan::DRAFT_INTERMEDIATE) * 2048, store.data_ptr(*t_u), static_cast<size_t>(Q4Plan::DRAFT_INTERMEDIATE) * 2048 * 2);

        if (quant_mode == 3) {
            const size_t qkv_q3 = static_cast<size_t>(Q4Plan::DRAFT_QKV_DIM / 32) * 16 * 3 * 32;
            const size_t qkv_s3 = static_cast<size_t>(Q4Plan::DRAFT_QKV_DIM / 32) * 16 * 32;
            const size_t o_q3   = 64ull * 16 * 3 * 32;
            const size_t o_s3   = 64ull * 16 * 32;
            const size_t gu_q3  = static_cast<size_t>((2 * Q4Plan::DRAFT_INTERMEDIATE) / 32) * 16 * 3 * 32;
            const size_t gu_s3  = static_cast<size_t>((2 * Q4Plan::DRAFT_INTERMEDIATE) / 32) * 16 * 32;
            const size_t dn_q3  = 64ull * (Q4Plan::DRAFT_INTERMEDIATE / 128) * 3 * 32;
            const size_t dn_s3  = 64ull * (Q4Plan::DRAFT_INTERMEDIATE / 128) * 32;
            std::vector<uint4> q_qkv(qkv_q3), q_o(o_q3), q_gu(gu_q3), q_dn(dn_q3);
            std::vector<uint32_t> s_qkv(qkv_s3), s_o(o_s3), s_gu(gu_s3), s_dn(dn_s3);
            if (dr3_hit) {
                (void)wl_ifstream_read_tracked(ifs_dr3, &ly.w_qkv_ws2_3b, sizeof(float), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, q_qkv.data(), qkv_q3 * sizeof(uint4), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, s_qkv.data(), qkv_s3 * sizeof(uint32_t), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, &ly.w_o_ws2_3b, sizeof(float), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, q_o.data(), o_q3 * sizeof(uint4), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, s_o.data(), o_s3 * sizeof(uint32_t), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, ly.w_gu_ws2_3b, 2 * sizeof(float), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, q_gu.data(), gu_q3 * sizeof(uint4), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, s_gu.data(), gu_s3 * sizeof(uint32_t), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, &ly.w_dn_ws2_3b, sizeof(float), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, q_dn.data(), dn_q3 * sizeof(uint4), dr3_off, dr3_fadv.fd());
                (void)wl_ifstream_read_tracked(ifs_dr3, s_dn.data(), dn_s3 * sizeof(uint32_t), dr3_off, dr3_fadv.fd());
            } else {
                ly.w_qkv_ws2_3b   = quantize_bf16_to_warp32_3bit_had32(h_qkv.data(), 2048, 0, Q4Plan::DRAFT_QKV_DIM, 0, 2048, 0, false, 0, q_qkv.data(), s_qkv.data(), num_threads);
                ly.w_o_ws2_3b     = quantize_bf16_to_warp32_3bit_had32(h_o, 2048, 0, 2048, 0, 2048, 0, false, 0, q_o.data(), s_o.data(), num_threads);
                ly.w_gu_ws2_3b[0] = quantize_bf16_to_warp32_3bit_had32(h_gu.data(), 2048, 0, Q4Plan::DRAFT_INTERMEDIATE, 0, 2048, 0, false, 0, q_gu.data(), s_gu.data(), num_threads);
                ly.w_gu_ws2_3b[1] = quantize_bf16_to_warp32_3bit_had32(h_gu.data(), 2048, Q4Plan::DRAFT_INTERMEDIATE, Q4Plan::DRAFT_INTERMEDIATE, 0, 2048, Q4Plan::DRAFT_INTERMEDIATE, false, 0, q_gu.data(), s_gu.data(), num_threads);
                ly.w_dn_ws2_3b    = quantize_bf16_to_warp32_3bit_had32(h_dn, Q4Plan::DRAFT_INTERMEDIATE, 0, 2048, 0, Q4Plan::DRAFT_INTERMEDIATE, 0, false, 0, q_dn.data(), s_dn.data(), num_threads);
                if (ofs_dr3) {
                    ofs_dr3.write(reinterpret_cast<const char*>(&ly.w_qkv_ws2_3b), sizeof(float));
                    ofs_dr3.write(reinterpret_cast<const char*>(q_qkv.data()), qkv_q3 * sizeof(uint4));
                    ofs_dr3.write(reinterpret_cast<const char*>(s_qkv.data()), qkv_s3 * sizeof(uint32_t));
                    ofs_dr3.write(reinterpret_cast<const char*>(&ly.w_o_ws2_3b), sizeof(float));
                    ofs_dr3.write(reinterpret_cast<const char*>(q_o.data()), o_q3 * sizeof(uint4));
                    ofs_dr3.write(reinterpret_cast<const char*>(s_o.data()), o_s3 * sizeof(uint32_t));
                    ofs_dr3.write(reinterpret_cast<const char*>(ly.w_gu_ws2_3b), 2 * sizeof(float));
                    ofs_dr3.write(reinterpret_cast<const char*>(q_gu.data()), gu_q3 * sizeof(uint4));
                    ofs_dr3.write(reinterpret_cast<const char*>(s_gu.data()), gu_s3 * sizeof(uint32_t));
                    ofs_dr3.write(reinterpret_cast<const char*>(&ly.w_dn_ws2_3b), sizeof(float));
                    ofs_dr3.write(reinterpret_cast<const char*>(q_dn.data()), dn_q3 * sizeof(uint4));
                    ofs_dr3.write(reinterpret_cast<const char*>(s_dn.data()), dn_s3 * sizeof(uint32_t));
                }
            }
            if (!gpu_alloc_copy(&ly.w_qkv_q3, q_qkv.data(), q_qkv.size(), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_qkv_s3, s_qkv.data(), s_qkv.size(), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_o_q3,   q_o.data(),   q_o.size(),   out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_o_s3,   s_o.data(),   s_o.size(),   out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_gu_q3,  q_gu.data(),  q_gu.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_gu_s3,  s_gu.data(),  s_gu.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_dn_q3,  q_dn.data(),  q_dn.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_dn_s3,  s_dn.data(),  s_dn.size(),  out.total_gpu_bytes)) return false;
        } else if (quant_mode == 1) {
            std::vector<uint4> q_qkv(static_cast<size_t>(Q4Plan::DRAFT_QKV_DIM / 32) * 64 * 32);
            std::vector<uint16_t> s_qkv(q_qkv.size());
            ly.w_qkv_ws2 = quantize_bf16_to_warp32_nvfp4_u4(h_qkv.data(), 2048, 0, Q4Plan::DRAFT_QKV_DIM, 0, 2048, 0, false, 0, q_qkv.data(), s_qkv.data(), num_threads);
            if (!gpu_alloc_copy(&ly.w_qkv_q, q_qkv.data(), q_qkv.size(), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_qkv_s, s_qkv.data(), s_qkv.size(), out.total_gpu_bytes)) return false;

            std::vector<uint4> q_o(64ull * 64 * 32); std::vector<uint16_t> s_o(q_o.size());
            ly.w_o_ws2 = quantize_bf16_to_warp32_nvfp4_u4(h_o, 2048, 0, 2048, 0, 2048, 0, false, 0, q_o.data(), s_o.data(), num_threads);
            if (!gpu_alloc_copy(&ly.w_o_q, q_o.data(), q_o.size(), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_o_s, s_o.data(), s_o.size(), out.total_gpu_bytes)) return false;

            std::vector<uint4> q_gu(static_cast<size_t>((2 * Q4Plan::DRAFT_INTERMEDIATE) / 32) * 64 * 32);
            std::vector<uint16_t> s_gu(q_gu.size());
            ly.w_gu_ws2[0] = quantize_bf16_to_warp32_nvfp4_u4(h_gu.data(), 2048, 0, Q4Plan::DRAFT_INTERMEDIATE, 0, 2048, 0, false, 0, q_gu.data(), s_gu.data(), num_threads);
            ly.w_gu_ws2[1] = quantize_bf16_to_warp32_nvfp4_u4(h_gu.data(), 2048, Q4Plan::DRAFT_INTERMEDIATE, Q4Plan::DRAFT_INTERMEDIATE, 0, 2048, Q4Plan::DRAFT_INTERMEDIATE, false, 0, q_gu.data(), s_gu.data(), num_threads);
            if (!gpu_alloc_copy(&ly.w_gu_q, q_gu.data(), q_gu.size(), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_gu_s, s_gu.data(), s_gu.size(), out.total_gpu_bytes)) return false;

            std::vector<uint4> q_dn(64ull * (Q4Plan::DRAFT_INTERMEDIATE / 32) * 32);
            std::vector<uint16_t> s_dn(q_dn.size());
            ly.w_dn_ws2 = quantize_bf16_to_warp32_nvfp4_u4(h_dn, Q4Plan::DRAFT_INTERMEDIATE, 0, 2048, 0, Q4Plan::DRAFT_INTERMEDIATE, 0, false, 0, q_dn.data(), s_dn.data(), num_threads);
            if (!gpu_alloc_copy(&ly.w_dn_q, q_dn.data(), q_dn.size(), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_dn_s, s_dn.data(), s_dn.size(), out.total_gpu_bytes)) return false;
        } else if (quant_mode == 2) {
            std::vector<uint8_t> fq(h_qkv.size()), fo(2048ull * 2048), fgu(h_gu.size()), fdn(2048ull * Q4Plan::DRAFT_INTERMEDIATE);
            ly.w_qkv_fp8_s = quantize_bf16_to_fp8_host_mt(h_qkv.data(), Q4Plan::DRAFT_QKV_DIM, 2048, fq.data(), num_threads);
            ly.w_o_fp8_s   = quantize_bf16_to_fp8_host_mt(h_o, 2048, 2048, fo.data(), num_threads);
            ly.w_gu_fp8_s  = quantize_bf16_to_fp8_host_mt(h_gu.data(), 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048, fgu.data(), num_threads);
            ly.w_dn_fp8_s  = quantize_bf16_to_fp8_host_mt(h_dn, 2048, Q4Plan::DRAFT_INTERMEDIATE, fdn.data(), num_threads);
            if (!gpu_alloc_copy(&ly.w_qkv_fp8, fq.data(),  fq.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_o_fp8,   fo.data(),  fo.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_gu_fp8,  fgu.data(), fgu.size(), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_dn_fp8,  fdn.data(), fdn.size(), out.total_gpu_bytes)) return false;
        } else {
            if (!gpu_alloc_copy(&ly.w_o,       h_o,         2048ull * 2048, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_gate_up, h_gu.data(), h_gu.size(),    out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_down,    h_dn,        2048ull * Q4Plan::DRAFT_INTERMEDIATE, out.total_gpu_bytes)) return false;
        }

        if (!gpu_alloc_copy(&ly.attn_conv_base, store.data_ptr(*t_acb), 2ull * 2 * 2048, out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ly.attn_conv_proj, store.data_ptr(*t_acp), 512ull * 2048,   out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ly.mlp_conv_base,  store.data_ptr(*t_mcb), 2ull * 2 * 2048, out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&ly.mlp_conv_proj,  store.data_ptr(*t_mcp), 512ull * 2048,   out.total_gpu_bytes)) return false;
        store.drop_cache_soft();
    }

    if (dr3_hit) {
        ifs_dr3.close();
        dr3_fadv.close();
    }
    if (ofs_dr3) {
        ofs_dr3.flush();
        if (ofs_dr3.good()) { ofs_dr3.close(); rename((dr3_path + ".tmp").c_str(), dr3_path.c_str()); }
    }

    const int sr = static_cast<int>(t_sel_hp->shape[0]);
    out.selector_rank = sr;
    if (!gpu_alloc_copy(&out.sel_hidden_proj, store.data_ptr(*t_sel_hp), static_cast<size_t>(sr) * 2048, out.total_gpu_bytes)) return false;
    if (!gpu_alloc_copy(&out.sel_pred_cb,     store.data_ptr(*t_sel_pc), static_cast<size_t>(Q4Plan::VOCAB_SIZE) * sr, out.total_gpu_bytes)) return false;
    if (!gpu_alloc_copy(&out.sel_succ_cb,     store.data_ptr(*t_sel_sc), static_cast<size_t>(Q4Plan::VOCAB_SIZE) * sr, out.total_gpu_bytes)) return false;
    store.drop_cache_soft();

    out.loaded = true;
    out.is_dflash2 = true;
    auto t1 = std::chrono::steady_clock::now();
    if (verbose) {
        fprintf(stderr, "[q4_weight_loader] Loaded 5L GQA-8 DFlash2 (block=%d, swa=%d, qmode=%d): %.2f MiB GPU in %.2fs\n",
                out.block_size, out.sliding_window, quant_mode,
                static_cast<double>(out.total_gpu_bytes) / (1024.0 * 1024.0),
                std::chrono::duration<double>(t1 - t0).count());
    }
    return true;
}

// ============================================================================
// Stage 3C: ALDRISE Q4-DSpark-16 + WideEngram-56 + INT8 DP4A Markov Loader!
//   - 3-bit Had-32 Backbone + fc + fc_hc4 (from q4_dspark16_3bit_had32.bin)
//   - NVFP4 32K lm_head (35.6 MB, 20.47 dB SQNR -> +0.105 AL over 3-bit lm_head!)
//   - INT8 DP4A Markov sel_succ_cb (8.52 MB from q4_dspark16_markov_int8.bin)
//   - 8-Table 512K WideEngram-56 + Convs + Norms (from model.safetensors)
// ============================================================================
bool load_dspark16_weights(const std::string& dspark_dir, DrafterModelWeights& out, bool verbose, int num_threads, const std::string& base_model_dir, const DrafterModelWeights* share) {
    auto t0 = std::chrono::steady_clock::now();
    if (share) {
        // WT-29 specialist slot: alias the fully-loaded primary weights (frozen
        // Engram tables, prefill projections, norms, lm_head, ...).  Only the
        // q3_had32 backbone + INT8 Markov codebook below are re-allocated.
        out = *share;
        out.total_gpu_bytes = 0;
    } else {
        out.free_all();
    }
    out.dspark_src_dir = dspark_dir;

    // 1. Parse config.json
    std::string cfg_txt;
    {
        std::ifstream cf(dspark_dir + "/config.json");
        if (cf) cfg_txt.assign((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    }
    int v = 0;
    if (parse_json_int_field(cfg_txt, "num_hidden_layers", v)) out.num_layers = v;
    if (parse_json_int_field(cfg_txt, "block_size", v))        out.block_size = v;
    if (parse_json_int_field(cfg_txt, "mask_token_id", v))     out.mask_token_id = v;
    if (parse_json_int_field(cfg_txt, "sliding_window", v))    out.sliding_window = v;
    if (!share && parse_json_int_field(cfg_txt, "draft_vocab_size", v)) out.draft_vocab_size = v;
    if (parse_json_int_field(cfg_txt, "selector_rank", v))     out.selector_rank = v;
    if (parse_json_int_field(cfg_txt, "engram_slots", v))      out.engram_slots_34 = v;
    if (parse_json_int_field(cfg_txt, "engram_slots_56", v))   out.engram_slots_56 = v;
    if (parse_json_int_field(cfg_txt, "engram_gate_dim", v))   out.engram_gate_dim = v;
    if (parse_json_int_field(cfg_txt, "photon_sink_pins", v))  out.photon_sink_pins = v;
    for (int d = 0; d < Q4Plan::DRAFT_NUM_LAYERS; ++d) {
        out.layer_sliding_window[d] = out.sliding_window;
        out.layer_causal[d] = true; // Q4-DSpark-16 is causal across all 5 layers!
    }

    std::vector<int32_t> sub_ids;
    int base_mk_vsub = 0;
    SafetensorsStore tgt_store_ext;
    decltype(tgt_store_ext.get("lm_head.weight")) tgt_lm_meta = nullptr;
    // 2. Load sub-vocab mapping per specialist (supports mixing native 98,304-row v15 with 32,768-row specialists in --dspark-pool!).
    {
        std::string vpath;
        int cfg_vsub = 0;
        if (parse_json_int_field(cfg_txt, "draft_vocab_size", cfg_vsub) && cfg_vsub > 0) {
            vpath = dspark_dir + "/vocab_q4_dspark_" + std::to_string(cfg_vsub) + ".bin";
            std::ifstream vf(vpath);
            if (!vf) {
                std::string alt = dspark_dir + "/vocab_q4_dspark_32768.bin";
                fprintf(stderr, "[q4_weight_loader] WARN: %s missing; falling back to %s\n", vpath.c_str(), alt.c_str());
                vpath = alt;
            }
        } else {
            vpath = dspark_dir + "/vocab_q4_dspark_32768.bin";
        }
        if (!q4_dspark16::load_subvocab_bin(vpath, sub_ids)) {
            fprintf(stderr, "[q4_weight_loader] FATAL: failed to load %s\n", vpath.c_str());
            return false;
        }
    }
    base_mk_vsub = static_cast<int>(sub_ids.size());
    out.markov_vocab_size = base_mk_vsub;

    static const int s_ext_vocab_req = []() {
        const char* e = getenv("Q4_DSPARK_VOCAB");
        return e ? atoi(e) : 98304;
    }();
    const int want_vsub = ((std::max(base_mk_vsub, std::min(131072, s_ext_vocab_req)) + 255) / 256) * 256;
    if (want_vsub > base_mk_vsub && !base_model_dir.empty() && tgt_store_ext.open_dir(base_model_dir)) {
        tgt_lm_meta = tgt_store_ext.get("lm_head.weight");
        if (tgt_lm_meta && tgt_lm_meta->dtype == "BF16") {
            std::vector<uint8_t> in_sub(Q4Plan::VOCAB_SIZE, 0);
            for (int32_t id : sub_ids) {
                if (id >= 0 && id < Q4Plan::VOCAB_SIZE) in_sub[id] = 1;
            }
            sub_ids.reserve(want_vsub);
            for (int32_t tid = 0; tid < 248000 && static_cast<int>(sub_ids.size()) < want_vsub; ++tid) {
                if (!in_sub[tid]) sub_ids.push_back(tid);
            }
        } else {
            tgt_lm_meta = nullptr;
        }
    }
    out.draft_vocab_size = static_cast<int>(sub_ids.size());
    if (!gpu_alloc_copy(&out.d_sub_ids, sub_ids.data(), sub_ids.size(), out.total_gpu_bytes)) return false;

    // 3. Load 3-bit Had-32 Backbone + fc + fc_hc4 (skipping 3-bit lm_head in favor of NVFP4 32K lm_head!)
    q4_dspark16::Q3LoadedFile q3f{};
    if (!q4_dspark16::load_q3_bin(dspark_dir + "/q4_dspark16_3bit_had32.bin", q3f)) {
        fprintf(stderr, "[q4_weight_loader] FATAL: failed to load %s/q4_dspark16_3bit_had32.bin\n", dspark_dir.c_str());
        return false;
    }
    std::unordered_map<std::string, const q4_dspark16::Q3LoadedTensor*> q3m;
    for (const auto& t : q3f.tensors) q3m[t.name] = &t;

    // WT-29: compare against slot-0 q3 tensors and alias bit-identical ones (e.g.
    // prose shares 26/28 with the unified v10 checkpoint) so a 4-specialist pool
    // stays within the +450 MiB VRAM budget.
    q4_dspark16::Q3LoadedFile q3s{};
    std::unordered_map<std::string, const q4_dspark16::Q3LoadedTensor*> q3sm;
    const bool have_share_q3 = share && !share->dspark_src_dir.empty() && share->dspark_src_dir != dspark_dir &&
        q4_dspark16::load_q3_bin(share->dspark_src_dir + "/q4_dspark16_3bit_had32.bin", q3s);
    if (have_share_q3) for (const auto& t : q3s.tensors) q3sm[t.name] = &t;

    auto share_q3_same = [&](const std::string& name) -> bool {
        if (!have_share_q3) return false;
        auto a = q3m.find(name), b = q3sm.find(name);
        return a != q3m.end() && b != q3sm.end() &&
               a->second->q3 == b->second->q3 && a->second->s3 == b->second->s3;
    };

    auto upload_q3 = [&](const std::string& name, uint4** dq, uint32_t** ds, float& ws2,
                         uint4* shared_q = nullptr, uint32_t* shared_s = nullptr) -> bool {
        auto it = q3m.find(name);
        if (it == q3m.end()) {
            fprintf(stderr, "[q4_weight_loader] FATAL: missing %s in q4_dspark16_3bit_had32.bin\n", name.c_str());
            return false;
        }
        const auto* t = it->second;
        ws2 = t->ws2;
        if (shared_q && shared_s && share_q3_same(name)) {
            *dq = shared_q;
            *ds = shared_s;
            return true;
        }
        if (!gpu_alloc_copy(dq, t->q3.data(), (t->q3.size() * 4) / sizeof(uint4), out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(ds, t->s3.data(), t->s3.size(), out.total_gpu_bytes)) return false;
        return true;
    };

    if (!upload_q3("fc.weight", &out.fc_w_q3, &out.fc_w_s3, out.fc_w_ws2_3b,
                   share ? share->fc_w_q3 : nullptr, share ? share->fc_w_s3 : nullptr)) return false;
    if (q3m.count("fc_hc4.weight")) {
        if (!upload_q3("fc_hc4.weight", &out.fc_hc4_q3, &out.fc_hc4_s3, out.fc_hc4_ws2_3b,
                       share ? share->fc_hc4_q3 : nullptr, share ? share->fc_hc4_s3 : nullptr)) return false;
    }
    for (int d = 0; d < Q4Plan::DRAFT_NUM_LAYERS; ++d) {
        auto& ly = out.layers[d];
        const std::string pfx = "layers." + std::to_string(d) + ".";
        if (!upload_q3(pfx + "self_attn.qkv_proj.weight", &ly.w_qkv_q3, &ly.w_qkv_s3, ly.w_qkv_ws2_3b,
                       share ? share->layers[d].w_qkv_q3 : nullptr, share ? share->layers[d].w_qkv_s3 : nullptr)) return false;
        if (!upload_q3(pfx + "self_attn.o_proj.weight",   &ly.w_o_q3,   &ly.w_o_s3,   ly.w_o_ws2_3b,
                       share ? share->layers[d].w_o_q3 : nullptr, share ? share->layers[d].w_o_s3 : nullptr))   return false;
        if (!upload_q3(pfx + "mlp.down_proj.weight",      &ly.w_dn_q3,  &ly.w_dn_s3,  ly.w_dn_ws2_3b,
                       share ? share->layers[d].w_dn_q3 : nullptr, share ? share->layers[d].w_dn_s3 : nullptr))  return false;

        // Concatenate gate_proj + up_proj into fused w_gu_q3/w_gu_s3 with w_gu_ws2_3b[2]!
        auto it_g = q3m.find(pfx + "mlp.gate_proj.weight");
        auto it_u = q3m.find(pfx + "mlp.up_proj.weight");
        if (it_g == q3m.end() || it_u == q3m.end()) {
            fprintf(stderr, "[q4_weight_loader] FATAL: missing gate/up 3-bit for layer %d\n", d);
            return false;
        }
        ly.w_gu_ws2_3b[0] = it_g->second->ws2;
        ly.w_gu_ws2_3b[1] = it_u->second->ws2;
        const bool gu_shared = share && share->layers[d].w_gu_q3 != nullptr &&
            share_q3_same(pfx + "mlp.gate_proj.weight") && share_q3_same(pfx + "mlp.up_proj.weight");
        if (gu_shared) {
            ly.w_gu_q3 = share->layers[d].w_gu_q3;
            ly.w_gu_s3 = share->layers[d].w_gu_s3;
        } else {
            std::vector<uint32_t> q_gu(it_g->second->q3.size() + it_u->second->q3.size());
            std::vector<uint32_t> s_gu(it_g->second->s3.size() + it_u->second->s3.size());
            memcpy(q_gu.data(), it_g->second->q3.data(), it_g->second->q3.size() * 4);
            memcpy(q_gu.data() + it_g->second->q3.size(), it_u->second->q3.data(), it_u->second->q3.size() * 4);
            memcpy(s_gu.data(), it_g->second->s3.data(), it_g->second->s3.size() * 4);
            memcpy(s_gu.data() + it_g->second->s3.size(), it_u->second->s3.data(), it_u->second->s3.size() * 4);
            if (!gpu_alloc_copy(&ly.w_gu_q3, q_gu.data(), (q_gu.size() * 4) / sizeof(uint4), out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_gu_s3, s_gu.data(), s_gu.size(), out.total_gpu_bytes)) return false;
        }
    }

    // WT-9 Track A1: pack the 5 layers' KV-only [512, 2048] 3-bit slices into one
    // contiguous [2560, 2048] matrix (rows dl*512 .. dl*512+511) so store_ctx_kv can
    // run a single dense GEMM instead of 5 sequential ones.  Bit-identical layout:
    // each source KV slice = n_blk 64..79 of w_qkv_q3 (16 blocks x 16 supergroups).
    {
        constexpr int DL = Q4Plan::DRAFT_NUM_LAYERS;
        bool all_kv_shared = (share != nullptr && share->all_kv_q3 != nullptr && share->all_kv_s3 != nullptr && share->all_kv_ws2_3b != nullptr);
        for (int d = 0; all_kv_shared && d < DL; ++d) {
            if (!share_q3_same("layers." + std::to_string(d) + ".self_attn.qkv_proj.weight")) all_kv_shared = false;
        }
        if (all_kv_shared) {
            out.all_kv_q3     = share->all_kv_q3;
            out.all_kv_s3     = share->all_kv_s3;
            out.all_kv_ws2_3b = share->all_kv_ws2_3b;
        } else {
            const size_t q_blk_u4  = 16ull * 3 * 32;   // uint4 per 32-row block
            const size_t s_blk_u32 = 16ull * 32;       // uint32 per 32-row block
            const size_t kv_blk_start = 2048ull / 32;  // first KV row block (64)
            constexpr size_t kv_blk_cnt = 512 / 32;    // 16 blocks per layer
            std::vector<uint4>    h_q(DL * kv_blk_cnt * q_blk_u4);
            std::vector<uint32_t> h_s(DL * kv_blk_cnt * s_blk_u32);
            std::vector<float>    h_ws(DL * kv_blk_cnt);
            bool pack_ok = true;
            for (int d = 0; d < DL; ++d) {
                auto it = q3m.find("layers." + std::to_string(d) + ".self_attn.qkv_proj.weight");
                if (it == q3m.end()) { pack_ok = false; break; }
                const auto* t = it->second;
                const uint4* srcq = reinterpret_cast<const uint4*>(t->q3.data());
                const uint32_t* srcs = t->s3.data();
                memcpy(h_q.data() + static_cast<size_t>(d) * kv_blk_cnt * q_blk_u4,
                       srcq + kv_blk_start * q_blk_u4, kv_blk_cnt * q_blk_u4 * sizeof(uint4));
                memcpy(h_s.data() + static_cast<size_t>(d) * kv_blk_cnt * s_blk_u32,
                       srcs + kv_blk_start * s_blk_u32, kv_blk_cnt * s_blk_u32 * sizeof(uint32_t));
                for (size_t b = 0; b < kv_blk_cnt; ++b)
                    h_ws[static_cast<size_t>(d) * kv_blk_cnt + b] = out.layers[d].w_qkv_ws2_3b;
            }
            if (pack_ok) {
                if (!gpu_alloc_copy(&out.all_kv_q3, h_q.data(), h_q.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&out.all_kv_s3, h_s.data(), h_s.size(), out.total_gpu_bytes)) return false;
                if (!gpu_alloc_copy(&out.all_kv_ws2_3b, h_ws.data(), h_ws.size(), out.total_gpu_bytes)) return false;
            } else {
                fprintf(stderr, "[q4_weight_loader] WARN: 5L KV pack unavailable (missing qkv q3 tensors)\n");
            }
        }
    }

    // 4. Load INT8 DP4A Markov sel_succ_cb [32768, 256] + FP32 row scales (8.52 MB!)
    q4_dspark16::Mk8LoadedFile mk8{};
    if (!q4_dspark16::load_mk8_bin(dspark_dir + "/q4_dspark16_markov_int8.bin", mk8)) {
        fprintf(stderr, "[q4_weight_loader] FATAL: failed to load %s/q4_dspark16_markov_int8.bin\n", dspark_dir.c_str());
        return false;
    }
    if (mk8.hdr.vocab_size != static_cast<uint32_t>(base_mk_vsub) || mk8.hdr.rank != 256) return false;
    out.selector_rank = static_cast<int>(mk8.hdr.rank);
    if (!gpu_alloc_copy(&out.sel_succ_i8, mk8.q8.data(), mk8.q8.size(), out.total_gpu_bytes)) return false;
    if (!gpu_alloc_copy(&out.sel_succ_sc, mk8.scales.data(), mk8.scales.size(), out.total_gpu_bytes)) return false;
    {
        std::vector<uint8_t> f_mk(mk8.q8.size());
        parallel_for(static_cast<int>(mk8.scales.size()), num_threads, [&](int r) {
            const int8_t* src = mk8.q8.data() + static_cast<size_t>(r) * out.selector_rank;
            uint8_t* dst      = f_mk.data()   + static_cast<size_t>(r) * out.selector_rank;
            for (int c = 0; c < out.selector_rank; ++c) {
                dst[c] = f32_to_fp8_e4m3_host(static_cast<float>(src[c]));
            }
        });
        if (!gpu_alloc_copy(&out.sel_succ_fp8, f_mk.data(), f_mk.size(), out.total_gpu_bytes)) return false;
    }

    // 5. Open model.safetensors for BF16 prefill projections, norms, convs, NVFP4 32K lm_head, Markov, and WideEngram-56!
    // V8 Fix: When `share != nullptr` (--dspark-pool), byte-compare against `share->dspark_src_dir/model.safetensors`:
    // alias byte-identical tensors (e.g. 2.0 GiB frozen WideEngram-56 tables) at 0 VRAM cost, while authentically
    // uploading any QAT-modified head/conv/norm/Markov tensors (preventing cross-checkpoint subspace mismatch!).
    {
    SafetensorsStore store, share_store;
    if (!store.open_dir(dspark_dir)) return false;
    const bool have_share_st = share && !share->dspark_src_dir.empty() &&
                               share->dspark_src_dir != dspark_dir && share_store.open_dir(share->dspark_src_dir);
    auto st_same = [&](const char* name) -> bool {
        if (!share) return false;
        if (share->dspark_src_dir == dspark_dir) return true;
        if (!have_share_st) return false;
        const auto* a = store.get(name);
        const auto* b = share_store.get(name);
        if (!a || !b) return false;
        const size_t nb_a = a->offset_end - a->offset_start;
        const size_t nb_b = b->offset_end - b->offset_start;
        if (nb_a != nb_b) return false;
        return memcmp(store.data_ptr(*a), share_store.data_ptr(*b), nb_a) == 0;
    };

    const auto* t_fc = store.get("fc.weight");
    const auto* t_hc4 = store.get("fc_hc4.weight");
    const auto* t_hn = store.get("hidden_norm.weight");
    const auto* t_nm = store.get("norm.weight");
    const auto* t_lm = store.get("lm_head.weight");
    const auto* t_shp = store.get("sel_hidden_proj.weight");
    const auto* t_spc = store.get("sel_pred_cb.weight");
    if (!t_fc || !t_hn || !t_nm || !t_lm || !t_shp || !t_spc) {
        fprintf(stderr, "[q4_weight_loader] FATAL: missing core tensors in %s/model.safetensors\n", dspark_dir.c_str());
        return false;
    }
    if (!st_same("fc.weight")) {
        if (!gpu_alloc_copy(&out.fc_w, store.data_ptr(*t_fc), 2048ull * Q4Plan::DRAFT_FC_IN_DIM, out.total_gpu_bytes)) return false;
    }
    if (t_hc4 && !st_same("fc_hc4.weight")) {
        if (!gpu_alloc_copy(&out.fc_hc4_w, store.data_ptr(*t_hc4), 2048ull * Q4Plan::HC_HIDDEN, out.total_gpu_bytes)) return false;
    }
    if (!st_same("hidden_norm.weight")) {
        if (!gpu_alloc_copy(&out.hidden_norm_w, store.data_ptr(*t_hn), 2048, out.total_gpu_bytes)) return false;
    }
    if (!st_same("norm.weight")) {
        if (!gpu_alloc_copy(&out.norm_w, store.data_ptr(*t_nm), 2048, out.total_gpu_bytes)) return false;
    }
    if (!st_same("sel_hidden_proj.weight")) {
        if (!gpu_alloc_copy(&out.sel_hidden_proj, store.data_ptr(*t_shp), static_cast<size_t>(out.selector_rank) * 2048, out.total_gpu_bytes)) return false;
    }
    if (!st_same("sel_pred_cb.weight")) {
        if (!gpu_alloc_copy(&out.sel_pred_cb, store.data_ptr(*t_spc), static_cast<size_t>(Q4Plan::VOCAB_SIZE) * out.selector_rank, out.total_gpu_bytes)) return false;
    }

    // V7 Track 4A: optional learned full-vocab pointer bridge (identity-initialized square projector).
    if (!share) {
        const auto* t_bridge = store.get("ptr_bridge.weight");
        const auto* t_bnorm  = store.get("ptr_bridge_norm.weight");
        if (t_bridge && t_bnorm && t_bridge->shape.size() == 2 && t_bridge->shape[0] == 2048 && t_bridge->shape[1] == 2048) {
            if (!gpu_alloc_copy(&out.ptr_bridge, store.data_ptr(*t_bridge), 2048ull * 2048, out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&out.ptr_bridge_norm, store.data_ptr(*t_bnorm), 2048, out.total_gpu_bytes)) return false;
            out.has_pointer_bridge = true;
            out.pointer_bridge_dim = 2048;
        }
    }

    // Quantize Vsub lm_head [Vsub, 2048] BF16 -> warp-32 NVFP4 u4 (+71.2 MB at 96K -> 100% prose vocab coverage!)
    // Keep lm32k_fp8 at [base_mk_vsub, 2048] so B=2..64 batched Tensor-Core drafter has zero extra overhead!
    if (!st_same("lm_head.weight")) {
        const int Vsub = out.draft_vocab_size;
        const uint16_t* base_lm_ptr = reinterpret_cast<const uint16_t*>(store.data_ptr(*t_lm));
        std::vector<uint16_t> h_ext_lm;
        const uint16_t* q_src_ptr = base_lm_ptr;
        if (Vsub > base_mk_vsub && tgt_lm_meta != nullptr && static_cast<int>(sub_ids.size()) >= Vsub) {
            const uint16_t* tgt_lm_ptr = reinterpret_cast<const uint16_t*>(tgt_store_ext.data_ptr(*tgt_lm_meta));
            h_ext_lm.resize(static_cast<size_t>(Vsub) * 2048);
            memcpy(h_ext_lm.data(), base_lm_ptr, static_cast<size_t>(base_mk_vsub) * 2048 * sizeof(uint16_t));
            parallel_for(Vsub - base_mk_vsub, num_threads, [&](int idx) {
                const int r = base_mk_vsub + idx;
                const int32_t fid = sub_ids[r];
                memcpy(h_ext_lm.data() + static_cast<size_t>(r) * 2048,
                       tgt_lm_ptr + static_cast<size_t>(fid) * 2048,
                       2048 * sizeof(uint16_t));
            });
            q_src_ptr = h_ext_lm.data();
        }
        const size_t n_u4 = static_cast<size_t>(Vsub / 32) * (2048 / 32) * 32;
        std::vector<uint4> h_q(n_u4);
        std::vector<uint16_t> h_s(n_u4);
        out.lm32k_ws2 = quantize_bf16_to_warp32_nvfp4_u4(
            q_src_ptr, 2048,
            0, Vsub, 0, 2048, 0, false, 0, h_q.data(), h_s.data(), num_threads);
        if (!gpu_alloc_copy(&out.lm32k_q, h_q.data(), h_q.size(), out.total_gpu_bytes)) return false;
        if (!gpu_alloc_copy(&out.lm32k_s, h_s.data(), h_s.size(), out.total_gpu_bytes)) return false;
        if (!share) {
            std::vector<uint8_t> f_lm32(static_cast<size_t>(base_mk_vsub) * 2048);
            out.lm32k_fp8_s = quantize_bf16_to_fp8_host_mt(
                base_lm_ptr, base_mk_vsub, 2048, f_lm32.data(), num_threads);
            if (!gpu_alloc_copy(&out.lm32k_fp8, f_lm32.data(), f_lm32.size(), out.total_gpu_bytes)) return false;
        }
    }
    tgt_store_ext.drop_cache_soft();

    // Per-layer norms, convs, BF16 w_qkv (store_ctx_kv) + FP8 5L backbone (fast B=64 cuBLASLt TC!)
    for (int d = 0; d < Q4Plan::DRAFT_NUM_LAYERS; ++d) {
        auto& ly = out.layers[d];
        const std::string pfx = "layers." + std::to_string(d) + ".";
        const auto* t_iln = store.get(pfx + "input_layernorm.weight");
        const auto* t_pln = store.get(pfx + "post_attention_layernorm.weight");
        const auto* t_qn  = store.get(pfx + "self_attn.q_norm.weight");
        const auto* t_kn  = store.get(pfx + "self_attn.k_norm.weight");
        const auto* t_q   = store.get(pfx + "self_attn.q_proj.weight");
        const auto* t_k   = store.get(pfx + "self_attn.k_proj.weight");
        const auto* t_v   = store.get(pfx + "self_attn.v_proj.weight");
        const auto* t_o   = store.get(pfx + "self_attn.o_proj.weight");
        const auto* t_gp  = store.get(pfx + "mlp.gate_proj.weight");
        const auto* t_up  = store.get(pfx + "mlp.up_proj.weight");
        const auto* t_dn  = store.get(pfx + "mlp.down_proj.weight");
        const auto* t_acb = store.get(pfx + "attention_conv.base_kernel");
        const auto* t_acp = store.get(pfx + "attention_conv.kernel_projection.weight");
        const auto* t_mcb = store.get(pfx + "mlp_conv.base_kernel");
        const auto* t_mcp = store.get(pfx + "mlp_conv.kernel_projection.weight");
        if (!t_iln || !t_pln || !t_qn || !t_kn || !t_q || !t_k || !t_v || !t_o || !t_gp || !t_up || !t_dn || !t_acb || !t_acp || !t_mcb || !t_mcp) {
            fprintf(stderr, "[q4_weight_loader] FATAL: missing layer %d tensors in dspark16 safetensors\n", d);
            return false;
        }
        if (!st_same((pfx + "input_layernorm.weight").c_str()))
            if (!gpu_alloc_copy(&ly.input_ln_w, store.data_ptr(*t_iln), 2048, out.total_gpu_bytes)) return false;
        if (!st_same((pfx + "post_attention_layernorm.weight").c_str()))
            if (!gpu_alloc_copy(&ly.post_attn_ln_w, store.data_ptr(*t_pln), 2048, out.total_gpu_bytes)) return false;
        if (!st_same((pfx + "self_attn.q_norm.weight").c_str()))
            if (!gpu_alloc_copy(&ly.q_norm_w, store.data_ptr(*t_qn), 128, out.total_gpu_bytes)) return false;
        if (!st_same((pfx + "self_attn.k_norm.weight").c_str()))
            if (!gpu_alloc_copy(&ly.k_norm_w, store.data_ptr(*t_kn), 128, out.total_gpu_bytes)) return false;

        const bool qkv_same = st_same((pfx + "self_attn.q_proj.weight").c_str()) &&
                              st_same((pfx + "self_attn.k_proj.weight").c_str()) &&
                              st_same((pfx + "self_attn.v_proj.weight").c_str());
        if (!qkv_same) {
            std::vector<uint16_t> h_qkv(static_cast<size_t>(Q4Plan::DRAFT_QKV_DIM) * 2048);
            memcpy(h_qkv.data(),                                 store.data_ptr(*t_q), 2048ull * 2048 * 2);
            memcpy(h_qkv.data() + 2048ull * 2048,                store.data_ptr(*t_k),  256ull * 2048 * 2);
            memcpy(h_qkv.data() + (2048ull + 256ull) * 2048,     store.data_ptr(*t_v),  256ull * 2048 * 2);
            if (!gpu_alloc_copy(&ly.w_qkv, h_qkv.data(), h_qkv.size(), out.total_gpu_bytes)) return false;
            if (!share) {
                std::vector<uint8_t> fqkv(static_cast<size_t>(Q4Plan::DRAFT_QKV_DIM) * 2048);
                ly.w_qkv_fp8_s = quantize_bf16_to_fp8_host_mt(h_qkv.data(), Q4Plan::DRAFT_QKV_DIM, 2048, fqkv.data(), num_threads);
                if (!gpu_alloc_copy(&ly.w_qkv_fp8, fqkv.data(), fqkv.size(), out.total_gpu_bytes)) return false;
            }
        }
        if (!share) {
            std::vector<uint8_t> fo(2048ull * 2048);
            std::vector<uint16_t> h_gu(static_cast<size_t>(2 * Q4Plan::DRAFT_INTERMEDIATE) * 2048);
            memcpy(h_gu.data(), store.data_ptr(*t_gp), static_cast<size_t>(Q4Plan::DRAFT_INTERMEDIATE) * 2048 * 2);
            memcpy(h_gu.data() + static_cast<size_t>(Q4Plan::DRAFT_INTERMEDIATE) * 2048,
                   store.data_ptr(*t_up), static_cast<size_t>(Q4Plan::DRAFT_INTERMEDIATE) * 2048 * 2);
            std::vector<uint8_t> fgu(h_gu.size());
            std::vector<uint8_t> fdn(2048ull * Q4Plan::DRAFT_INTERMEDIATE);
            ly.w_o_fp8_s   = quantize_bf16_to_fp8_host_mt(reinterpret_cast<const uint16_t*>(store.data_ptr(*t_o)), 2048, 2048, fo.data(), num_threads);
            ly.w_gu_fp8_s  = quantize_bf16_to_fp8_host_mt(h_gu.data(), 2 * Q4Plan::DRAFT_INTERMEDIATE, 2048, fgu.data(), num_threads);
            ly.w_dn_fp8_s  = quantize_bf16_to_fp8_host_mt(reinterpret_cast<const uint16_t*>(store.data_ptr(*t_dn)), 2048, Q4Plan::DRAFT_INTERMEDIATE, fdn.data(), num_threads);
            if (!gpu_alloc_copy(&ly.w_o_fp8,   fo.data(),   fo.size(),   out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_gu_fp8,  fgu.data(),  fgu.size(),  out.total_gpu_bytes)) return false;
            if (!gpu_alloc_copy(&ly.w_dn_fp8,  fdn.data(),  fdn.size(),  out.total_gpu_bytes)) return false;
        }

        if (!st_same((pfx + "attention_conv.base_kernel").c_str()))
            if (!gpu_alloc_copy(&ly.attn_conv_base, store.data_ptr(*t_acb), 2ull * 2 * 2048, out.total_gpu_bytes)) return false;
        if (!st_same((pfx + "attention_conv.kernel_projection.weight").c_str()))
            if (!gpu_alloc_copy(&ly.attn_conv_proj, store.data_ptr(*t_acp), 512ull * 2048,   out.total_gpu_bytes)) return false;
        if (!st_same((pfx + "mlp_conv.base_kernel").c_str()))
            if (!gpu_alloc_copy(&ly.mlp_conv_base,  store.data_ptr(*t_mcb), 2ull * 2 * 2048, out.total_gpu_bytes)) return false;
        if (!st_same((pfx + "mlp_conv.kernel_projection.weight").c_str()))
            if (!gpu_alloc_copy(&ly.mlp_conv_proj,  store.data_ptr(*t_mcp), 512ull * 2048,   out.total_gpu_bytes)) return false;
        store.drop_cache_soft();
        share_store.drop_cache_soft();
    }

    // 6. Dual-Gated 8-Table WideEngram-56 (share 2.0 GiB frozen tables when byte-identical!)
    const char* eng_names[8] = {
        "engram.e3_0.weight", "engram.e3_1.weight", "engram.e4_0.weight", "engram.e4_1.weight",
        "engram.e5_0.weight", "engram.e5_1.weight", "engram.e6_0.weight", "engram.e6_1.weight"
    };
    if (store.get(eng_names[0])) {
        out.has_engram56 = true;
        for (int i = 0; i < 8; ++i) {
            const auto* te = store.get(eng_names[i]);
            if (!te) { fprintf(stderr, "[q4_weight_loader] missing %s\n", eng_names[i]); return false; }
            const size_t n_slots = static_cast<size_t>(te->shape[0]);
            if (i == 0) out.engram_slots_34 = static_cast<int>(n_slots);
            if (i == 4) out.engram_slots_56 = static_cast<int>(n_slots);
            if (!st_same(eng_names[i])) {
                if (!gpu_alloc_copy(&out.eng_tables[i], store.data_ptr(*te), n_slots * out.selector_rank, out.total_gpu_bytes)) return false;
            }
            store.drop_tensor_cache(*te);
            if (have_share_st) {
                const auto* te_share = share_store.get(eng_names[i]);
                if (te_share) share_store.drop_tensor_cache(*te_share);
            }
        }
        const auto* t_qp   = store.get("engram.q_proj.weight");
        const auto* t_kp   = store.get("engram.k_proj.weight");
        const auto* t_qp56 = store.get("engram.q_proj_56.weight");
        const auto* t_kp56 = store.get("engram.k_proj_56.weight");
        if (!t_qp || !t_kp || !t_qp56 || !t_kp56) {
            fprintf(stderr, "[q4_weight_loader] missing engram gate projections\n");
            return false;
        }
        out.engram_gate_dim = static_cast<int>(t_qp->shape[0]);
        if (!st_same("engram.q_proj.weight"))
            if (!gpu_alloc_copy(&out.eng_q_proj,    store.data_ptr(*t_qp),   static_cast<size_t>(out.engram_gate_dim) * 2048, out.total_gpu_bytes)) return false;
        if (!st_same("engram.k_proj.weight"))
            if (!gpu_alloc_copy(&out.eng_k_proj,    store.data_ptr(*t_kp),   static_cast<size_t>(out.engram_gate_dim) * out.selector_rank, out.total_gpu_bytes)) return false;
        if (!st_same("engram.q_proj_56.weight"))
            if (!gpu_alloc_copy(&out.eng_q_proj_56, store.data_ptr(*t_qp56), static_cast<size_t>(out.engram_gate_dim) * 2048, out.total_gpu_bytes)) return false;
        if (!st_same("engram.k_proj_56.weight"))
            if (!gpu_alloc_copy(&out.eng_k_proj_56, store.data_ptr(*t_kp56), static_cast<size_t>(out.engram_gate_dim) * out.selector_rank, out.total_gpu_bytes)) return false;
        out.eng_gate_scale    = store.read_scalar_f32("engram.gate_scale", 4.0f);
        out.eng_gate_bias     = store.read_scalar_f32("engram.gate_bias", 0.0f);
        out.eng_gate_scale_56 = store.read_scalar_f32("engram.gate_scale_56", 4.0f);
        out.eng_gate_bias_56  = store.read_scalar_f32("engram.gate_bias_56", 0.0f);
    }
    store.drop_cache_soft();
    share_store.drop_cache_soft();
    }
    if (!share) {

    // V7 Track 4B: optional MacroForge binary (deterministic idiom table + neural idiom gate).
    {
        std::string mpath = dspark_dir + "/q4_macro_forge.bin";
        std::ifstream mf(mpath, std::ios::binary);
        WlFadviseFd mf_fadv(mpath);
        uint64_t mf_off = 0;
        if (mf) {
            struct MFHeader {
                uint64_t magic;
                uint32_t version, num_idioms, num_ctx, max_len, hidden, gate_hidden;
                float threshold;
                uint32_t flags;
                uint32_t reserved[6];
            };
            static_assert(sizeof(MFHeader) == 64, "MFHeader must be 64 bytes");
            MFHeader h{};
            (void)wl_ifstream_read_tracked(mf, &h, sizeof(h), mf_off, mf_fadv.fd());
            constexpr uint64_t MF_MAGIC = 0x51344D4143524F47ULL; // "Q4MACROG"
            if (mf && h.magic == MF_MAGIC && h.hidden == 2048 && h.max_len <= 6 &&
                h.gate_hidden > 0 && h.gate_hidden <= 2048 && h.num_idioms > 0 && h.num_ctx > 0) {
                const size_t N = h.num_idioms;
                const size_t NC = h.num_ctx;
                const size_t GH = h.gate_hidden;
                std::vector<uint32_t> raw(N * 10), lengths(N), first(N), prevs(N), toks(N * 6);
                (void)wl_ifstream_read_tracked(mf, raw.data(), raw.size() * sizeof(uint32_t), mf_off, mf_fadv.fd());
                for (size_t i = 0; i < N; ++i) {
                    lengths[i] = raw[i * 10 + 0];
                    first[i]   = raw[i * 10 + 1];
                    prevs[i]   = raw[i * 10 + 2];
                    for (int k = 0; k < 6; ++k) toks[i * 6 + k] = raw[i * 10 + 4 + k];
                }
                std::vector<uint64_t> keys(NC);
                std::vector<uint32_t> cids(NC);
                std::vector<float> cp(NC);
                std::vector<float> w1h(GH * 2048), b1h(GH), w1t(GH * 2048), w1p(GH * 2048);
                std::vector<float> w1d(GH), w1c(GH), w1r(GH), w2(GH);
                float b2 = 0.0f;
                (void)wl_ifstream_read_tracked(mf, keys.data(), keys.size() * sizeof(uint64_t), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, cids.data(), cids.size() * sizeof(uint32_t), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, cp.data(), cp.size() * sizeof(float), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, w1h.data(), w1h.size() * sizeof(float), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, b1h.data(), b1h.size() * sizeof(float), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, w1t.data(), w1t.size() * sizeof(float), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, w1p.data(), w1p.size() * sizeof(float), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, w1d.data(), w1d.size() * sizeof(float), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, w1c.data(), w1c.size() * sizeof(float), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, w1r.data(), w1r.size() * sizeof(float), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, w2.data(), w2.size() * sizeof(float), mf_off, mf_fadv.fd());
                (void)wl_ifstream_read_tracked(mf, &b2, sizeof(float), mf_off, mf_fadv.fd());
                if (mf) {
                    if (!gpu_alloc_copy(&out.macro_lengths, lengths.data(), lengths.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_first, first.data(), first.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_prev, prevs.data(), prevs.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_tokens, toks.data(), toks.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_ctx_keys, keys.data(), keys.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_ctx_idiom, cids.data(), cids.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_ctx_prec, cp.data(), cp.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_w1h, w1h.data(), w1h.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_b1h, b1h.data(), b1h.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_w1t, w1t.data(), w1t.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_w1p, w1p.data(), w1p.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_w1d, w1d.data(), w1d.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_w1c, w1c.data(), w1c.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_w1r, w1r.data(), w1r.size(), out.total_gpu_bytes)) return false;
                    if (!gpu_alloc_copy(&out.macro_w2, w2.data(), w2.size(), out.total_gpu_bytes)) return false;
                    out.macro_b2 = b2;
                    out.has_macro_forge = true;
                    out.macro_num_idioms = static_cast<int>(N);
                    out.macro_num_ctx = static_cast<int>(NC);
                    out.macro_max_len = static_cast<int>(h.max_len);
                    out.macro_gate_hidden = static_cast<int>(GH);
                    out.macro_threshold = h.threshold;
                    if (verbose) {
                        fprintf(stderr, "[q4_weight_loader] Loaded V7 MacroForge: idioms=%zu ctx=%zu max_len=%u gate_hidden=%zu thr=%.3f (%.2f MB)\n",
                                N, NC, h.max_len, GH, h.threshold,
                                static_cast<double>(out.total_gpu_bytes) / (1024.0 * 1024.0));
                    }
                }
            }
        }
    }

    }

    out.loaded       = true;
    out.is_dflash2   = true;
    out.is_dspark16  = true;
    out.weights_3bit = true;
    auto t1 = std::chrono::steady_clock::now();
    if (verbose) {
        fprintf(stderr, "[q4_weight_loader] Loaded ALDRISE Q4-DSpark-16 + WideEngram-56 (block=%d, V_sub=%d, fc_hc4=%d, engram=%d/%d, NVFP4_lm32k+INT8_mk): %.2f MiB GPU in %.2fs\n",
                out.block_size, out.draft_vocab_size, out.fc_hc4_q3 ? 1 : 0,
                out.engram_slots_34, out.engram_slots_56,
                static_cast<double>(out.total_gpu_bytes) / (1024.0 * 1024.0),
                std::chrono::duration<double>(t1 - t0).count());
    }
    return true;
}

} // namespace q4_eng
