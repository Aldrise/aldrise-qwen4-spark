// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace q4_eng {
// W11 accepts E4M3 K/V. Leave the canonical BF16 KV untouched for snapshots,
// short prefills and decode. The single temporary mirror follows the current
// direct-prefill slot. A new request, restored prefix, different slot or gap
// forces rematerialization from the authoritative BF16 rows.
__global__ void rc20_pack_qsa_kv_k(
    const uint4* __restrict__ k, const uint4* __restrict__ v,
    uint2* __restrict__ k8, uint2* __restrict__ v8,
    const int* pos, int rows, int slot_tag, const int* valid_end) {
    const int off = *pos;
    const int first = (*valid_end == slot_tag + off) ? off : 0;
    const int stop = (off + rows) * 64;
    for (int i = first * 64 + int(blockIdx.x * blockDim.x + threadIdx.x);
         i < stop; i += int(blockDim.x * gridDim.x)) {
        const uint4 x = blockIdx.y ? v[i] : k[i];
        __nv_bfloat162 pair[4];
        memcpy(pair, &x, sizeof(x));
        unsigned h[4];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const float2 f = __bfloat1622float2(pair[j]);
            h[j] = w11_qsa_fp8x2(f.x,f.y);
        }
        (blockIdx.y ? v8 : k8)[i] = make_uint2(h[0] | (h[1]<<16), h[2] | (h[3]<<16));
    }
}

__global__ void rc20_stamp_qsa_kv_k(int* valid_end, const int* pos, int tag_end) {
    *valid_end = tag_end + *pos;
}
}
