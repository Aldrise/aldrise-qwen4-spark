// ALDRISE Engine Q4 — 4-Bit Gaussian Lloyd-Max Layer-1 PLE N-gram Table Format
// Cuts Layer-1 PLE VRAM from 19.074 GiB (FP8 E4M3) -> 9.537 GiB (0-scale 4-bit) or 9.686 GiB (FP8 row-scale 4-bit)!
//
// File layout:
//   [0 .. 127]                              : Q4Ple4BitHdr (exact 128 bytes, 64-byte aligned!)
//   [128 .. 128 + n_rows * 64 - 1]          : uint8_t packed_codes[n_rows][64]
//                                             Nibble packing (little-endian):
//                                               low  4 bits (byte & 0x0F) -> even col (2*j)
//                                               high 4 bits (byte >> 4)   -> odd  col (2*j + 1)
//   [scales_offset .. scales_offset+n_rows-1]: (ONLY if has_row_scales == 1)
//                                             uint8_t row_scales_fp8_e4m3[n_rows]
//
// Exact CUDA Dequantization (10 lines!):
//   uint8_t b = packed_codes[row * 64 + (col >> 1)];
//   uint8_t q = (col & 1) ? (b >> 4) : (b & 0x0F);
//   float val = lut[q];
//   if (has_row_scales) val *= float(__nv_fp8_e4m3(row_scales[row])) * row_scale_mult;
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4_ple {

static constexpr char     Q4_PLE_4BIT_MAGIC[8] = {'Q', '4', 'P', 'L', '4', 'B', 'I', 'T'};
static constexpr uint32_t Q4_PLE_4BIT_VERSION  = 1u;

struct alignas(8) Q4Ple4BitHdr {
    char     magic[8];          // "Q4PL4BIT" (bytes 0..7)
    uint32_t version;           // 1          (bytes 8..11)
    uint32_t has_row_scales;    // 0 = pure global 16-entry LUT (64 B/row), 1 = +FP8 E4M3 per-row scale (bytes 12..15)
    uint64_t n_rows;            // 160,003,584 (bytes 16..23)
    uint32_t dim;               // 128         (bytes 24..27)
    uint32_t packed_row_bytes;  // 64 (dim/2)  (bytes 28..31)
    float    lut[16];           // 64 bytes    (bytes 32..95) — sorted ascending 16-level optimal Lloyd-Max codebook
    float    row_scale_mult;    // global FP32 multiplier for FP8 row scales (1.0f if has_row_scales == 0) (bytes 96..99)
    uint32_t flags;             // bit0=0: lo nibble=even col, hi nibble=odd col (bytes 100..103)
    uint64_t scales_offset;     // byte offset to optional row_scales[n_rows] (0 if has_row_scales == 0) (bytes 104..111)
    uint64_t reserved[2];       // 0 (bytes 112..127)
};
static_assert(sizeof(Q4Ple4BitHdr) == 128, "Q4Ple4BitHdr must be exactly 128 bytes");

class MappedQ4Ple4BitStore {
public:
    ~MappedQ4Ple4BitStore() { close_file(); }

    bool open_file(const char* path) {
        close_file();
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(Q4Ple4BitHdr)) {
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

        if (std::memcmp(hdr_.magic, Q4_PLE_4BIT_MAGIC, 8) != 0 ||
            hdr_.version != Q4_PLE_4BIT_VERSION ||
            hdr_.dim != 128u ||
            hdr_.packed_row_bytes != 64u ||
            hdr_.n_rows == 0ull ||
            hdr_.has_row_scales > 1u) {
            close_file();
            return false;
        }
        const size_t codes_bytes = static_cast<size_t>(hdr_.n_rows) * static_cast<size_t>(hdr_.packed_row_bytes);
        const size_t expected_total = sizeof(Q4Ple4BitHdr) + codes_bytes +
            (hdr_.has_row_scales ? static_cast<size_t>(hdr_.n_rows) : 0ull);
        if (size_ != expected_total) {
            close_file();
            return false;
        }
        if (hdr_.has_row_scales && hdr_.scales_offset != sizeof(Q4Ple4BitHdr) + codes_bytes) {
            close_file();
            return false;
        }
        return true;
    }

    void close_file() {
        if (base_) { ::munmap(const_cast<uint8_t*>(base_), size_); base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        size_ = 0;
    }

    const Q4Ple4BitHdr& header() const { return hdr_; }
    const float* lut16() const { return hdr_.lut; }
    const uint8_t* packed_codes_ptr() const { return base_ ? (base_ + sizeof(Q4Ple4BitHdr)) : nullptr; }
    size_t packed_codes_bytes() const { return static_cast<size_t>(hdr_.n_rows) * static_cast<size_t>(hdr_.packed_row_bytes); }
    const uint8_t* row_scales_fp8_ptr() const {
        return (base_ && hdr_.has_row_scales) ? (base_ + hdr_.scales_offset) : nullptr;
    }
    size_t row_scales_bytes() const { return hdr_.has_row_scales ? static_cast<size_t>(hdr_.n_rows) : 0ull; }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    Q4Ple4BitHdr hdr_{};
};

} // namespace q4_ple
