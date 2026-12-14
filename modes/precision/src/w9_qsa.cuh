
// One CTA owns one (query, split, KV head). The eight columns of each
// m16n8k16 are heads of ONE query. Neither M nor a sibling's selection
// enters the reduction order. As in the scalar split-K reference, only
// split zero processes the incomplete group, as a separate last tile.
constexpr int W9_QSA_SPLITS = 16;
static_assert(W9_QSA_SPLITS <= ENG_ATTN_SPLIT_K && Q4Plan::QSA_GROUP_BUDGET == 512);

// Wave 21 uses the same logical tiling for dense rows and sparse rows.
// E4M3 cache entries are exactly representable as BF16, including subnormals.
template<class KV>
__global__ void __launch_bounds__(128, 3) w9_qsa_bf16_k(
    const __nv_bfloat16* __restrict__ q,
    const KV* __restrict__ kc, const KV* __restrict__ vc,
    const int32_t* __restrict__ groups, const int32_t* __restrict__ counts,
    float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl,
    const int32_t* __restrict__ base, const int32_t* __restrict__ depth,
    const uint64_t* __restrict__ ancestors, int max_ctx) {
    constexpr unsigned FULL = 0xffffffffu;
    constexpr int S = W9_QSA_SPLITS;
    const int t = blockIdx.x, sp = blockIdx.y, kh = blockIdx.z;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int row = lane >> 2, pair = lane & 3, h = 8 * kh;
    const int pb = *base, dep = depth ? depth[t] : t;
    const int end = pb + dep + 1, complete = end & ~3;
    const int tail = sp == 0 ? (end & 3) : 0;
    const bool sparse=sizeof(KV)>1 || (counts && (end>>2)>Q4Plan::QSA_GROUP_BUDGET);
    const int n = sparse ? counts[t] : end>>2, chunk = (n + S - 1) / S;
    const int start = sp * chunk, length = max(0, min(chunk, n - start));
    const int nt = (length + 3) >> 2, tiles = nt + (tail != 0);
    const int* selected = sparse ? groups + t * 512 : nullptr;

    // At most 18.25 KiB static shared. A warp owns 64 contiguous channels
    // of all 8 heads. Four independent QK partials share one reduction tree.
    __shared__ uint4 kv[2][16][32];
    __shared__ float4 partial[4][32];
    __shared__ int path[ENG_MAX_TREE_M];
    if (ancestors) {
        if (tid <= t && ((ancestors[t] >> tid) & 1ull))
            path[depth[tid]] = pb + tid;
        __syncthreads();
    }
    const int r = tid >> 3, col = tid & 7;
    auto physical = [&](int tile) {
        const int gi = tile * 4 + (r >> 2);
        int p = -1;
        if (tile < nt) {
            if (gi < length) p = 4 * (sparse ? selected[start+gi] : start+gi) + (r & 3);
        } else if (r < tail) p = complete + r;
        return ancestors && p >= pb ? path[p - pb] : p;
    };
    auto issue = [&](int slot, const KV* cache, int p) {
        const bool ok = p >= 0 && p < max_ctx;
        const uint4* src = reinterpret_cast<const uint4*>(cache) +
                           ((ok ? p : 0) * 2 + kh) * (16*sizeof(KV));
        if constexpr (sizeof(KV)==1) {
            #pragma unroll
            for (int i=0;i<2;i++) {
                const int c=i*8+col;
                const uint4 x=ok ? src[c] : uint4{};
                auto unpack=[](uint32_t a,uint32_t b) {
                    __half2 y[4];
                    eng_unpack4_fp8_h2_hw(a,y);
                    eng_unpack4_fp8_h2_hw(b,y+2);
                    __nv_bfloat162 z[4];
                    #pragma unroll
                    for(int j=0;j<4;j++) {
                        float2 f=__half22float2(y[j]);
                        z[j]=__floats2bfloat162_rn(f.x,f.y);
                    }
                    uint4 raw;
                    memcpy(&raw,z,16);
                    return raw;
                };
                kv[slot][r][(2*c)^ (r&7)] = unpack(x.x,x.y);
                kv[slot][r][(2*c+1)^ (r&7)] = unpack(x.z,x.w);
            }
            return;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = i * 8 + col;
            eng_cp_async_cg_16(&kv[slot][r][c ^ (r & 7)], src + c, ok);
        }
        eng_cp_async_commit();
    };

    if (tiles) {
        int p = physical(0);
        issue(0, kc, p);
        issue(1, vc, p);
    }
    uint2 qb[4];
    const auto* qp = reinterpret_cast<const uint32_t*>(q + (t * 16 + h + row) * 256 + w * 64);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        qb[i] = make_uint2(qp[i * 8 + pair], qp[i * 8 + pair + 4]);

    float m[2] = {-1.e30f, -1.e30f}, l[2] = {};
    float4 out[4] = {};
    #pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        const bool next = tile + 1 < tiles;
        const int next_p = next ? physical(tile + 1) : -1;
        const int valid = tile < nt ? min(16, 4 * (length - tile * 4)) : tail;
        eng_cp_async_wait<1>();
        __syncthreads();
        float4 a = {};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kr = lane & 15, c = w * 8 + 2 * i + (lane >> 4);
            uint32_t b0, b1, b2, b3;
            eng_ldmatrix_x4(b0,b1,b2,b3, &kv[0][kr][c ^ (kr & 7)]);
            eng_mma_m16n8k16_f32_bf16(a.x,a.y,a.z,a.w,b0,b1,b2,b3,qb[i].x,qb[i].y);
        }
        partial[w][lane] = a;
        eng_cp_async_wait<0>();
        __syncthreads();  // K consumed, V and all four score fragments ready
        if (next) issue(0, kc, next_p);
        const float4 a0 = partial[0][lane], a1 = partial[1][lane];
        const float4 a2 = partial[2][lane], a3 = partial[3][lane];
        const float score[4] = {
            ((a0.x+a1.x)+(a2.x+a3.x)) * 0.0625f,
            ((a0.y+a1.y)+(a2.y+a3.y)) * 0.0625f,
            ((a0.z+a1.z)+(a2.z+a3.z)) * 0.0625f,
            ((a0.w+a1.w)+(a2.w+a3.w)) * 0.0625f
        };
        uint4 v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int vr = (lane & 7) + (lane >> 4) * 8;
            const int c = w * 8 + 2 * i + ((lane >> 3) & 1);
            eng_ldmatrix_x4_trans(v[i].x,v[i].y,v[i].z,v[i].w, &kv[1][vr][c ^ (vr & 7)]);
        }
        __syncthreads();  // V and partial scratch can now be recycled
        if (next) issue(1, vc, next_p);

        float p[4], alpha[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float mx = fmaxf(row < valid ? score[j] : -1.e30f,
                             row + 8 < valid ? score[j+2] : -1.e30f);
            #pragma unroll
            for (int off = 4; off <= 16; off *= 2)
                mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, off));
            mx = fmaxf(mx, m[j]);
            alpha[j] = tile ? __expf(m[j] - mx) : 0.f;
            p[j]   = row < valid     ? __expf(score[j] - mx)   : 0.f;
            p[j+2] = row + 8 < valid ? __expf(score[j+2] - mx) : 0.f;
            float sum = p[j] + p[j+2];
            #pragma unroll
            for (int off = 4; off <= 16; off *= 2)
                sum += __shfl_xor_sync(FULL, sum, off);
            l[j] = fmaf(l[j], alpha[j], sum);
            m[j] = mx;
        }

        // Keep the running numerator out of the MMA accumulator. Expand P
        // into three BF16 terms and combine the tile with one FP32 FMA.
        uint32_t pt[3][2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float x = p[j*2], y = p[j*2+1];
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const auto b = __floats2bfloat162_rn(x,y);
                pt[u][j] = w4_pt(b, lane);
                const float2 f = __bfloat1622float2(b);
                x -= f.x;
                y -= f.y;
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 y = {};
            #pragma unroll
            for (int u = 2; u >= 0; --u)
                eng_mma_m16n8k16_f32_bf16(y.x,y.y,y.z,y.w,v[i].x,v[i].y,v[i].z,v[i].w,pt[u][0],pt[u][1]);
            out[i].x = fmaf(out[i].x, alpha[0], y.x);
            out[i].y = fmaf(out[i].y, alpha[1], y.y);
            out[i].z = fmaf(out[i].z, alpha[0], y.z);
            out[i].w = fmaf(out[i].w, alpha[1], y.w);
        }
    }
    const int ml = (t * 16 + h + 2 * pair) * S + sp;
    if (w == 0 && row == 0) {
        pm[ml] = m[0]; pm[ml+S] = m[1];
        pl[ml] = l[0]; pl[ml+S] = l[1];
    }
    float* dst = po + ml * 256 + w * 64 + row;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i*16]             = out[i].x;
        dst[i*16 + S*256]     = out[i].y;
        dst[i*16 + 8]         = out[i].z;
        dst[i*16 + S*256 + 8] = out[i].w;
    }
}
