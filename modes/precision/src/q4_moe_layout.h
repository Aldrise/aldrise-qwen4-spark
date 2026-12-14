// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace qbr2 {
// MP is measured in rows of eight slots. This guard also works if future
// builds shrink prefill scratch below twice the decode row ceiling.
constexpr bool can_pack(int rows, int mp) {
    return rows > 0 && rows <= mp/2;
}

// Keep physical activation rows in range and the stock S2 address invariant.
#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
inline void remap(int rows, int& tok, int& slt) {
    if (tok >= rows) { tok -= rows; slt += rows * 8; }
}
} // namespace qbr2
