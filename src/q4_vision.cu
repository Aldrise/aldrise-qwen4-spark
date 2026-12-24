#include "q4_vision.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace q4_vision {
namespace {

constexpr uint32_t kVisMagic = 0x51345653u;  // "Q4VS"

// ---------------- Minimal JSON helpers for safetensors & config.json ----------------
struct MiniJson {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<MiniJson> arr;
    std::unordered_map<std::string, MiniJson> obj;

    const MiniJson* find(const std::string& k) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

struct MiniParser {
    const char* p;
    const char* end;
    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    bool parse_str(std::string& out) {
        ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u' && p + 4 <= end) { p += 4; out.push_back('?'); }
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_val(MiniJson& out) {
        ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            out.type = MiniJson::STR;
            return parse_str(out.str);
        }
        if (c == '{') {
            ++p;
            out.type = MiniJson::OBJ;
            out.obj.clear();
            ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                std::string k;
                if (!parse_str(k)) return false;
                ws();
                if (p >= end || *p != ':') return false;
                ++p;
                MiniJson v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            out.type = MiniJson::ARR;
            out.arr.clear();
            ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                MiniJson v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; out.type = MiniJson::BOOL; out.b = true; return true;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; out.type = MiniJson::BOOL; out.b = false; return true;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; out.type = MiniJson::NUL; return true;
        }
        char* ep = nullptr;
        double d = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        out.type = MiniJson::NUM;
        out.num = d;
        return true;
    }
};

static bool parse_json_str(const std::string& s, MiniJson& out) {
    MiniParser mp{s.data(), s.data() + s.size()};
    return mp.parse_val(out);
}

static bool read_file_str(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static bool read_exact_fd(int fd, void* dst, size_t n) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::recv(fd, p + got, n - got, 0);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static bool write_exact_fd(int fd, const void* src, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(src);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

// ---------------- CUDA Kernels for Qwen4ExpVisionModel ----------------

// Fused: add patch_embed bias + bilinear-interpolated 48x48 pos_embed (align_corners=True)
// in spatial-merge block order (t, block_row, block_col, in_row, in_col).
__global__ void k_vis_add_bias_and_pos_embed(
    __nv_bfloat16* __restrict__ hidden,          // [N, H]
    const __nv_bfloat16* __restrict__ bias,      // [H]
    const __nv_bfloat16* __restrict__ pos_embed, // [side*side, H]
    int N, int H, int grid_h, int grid_w, int merge_size, int side) {
    const int p = blockIdx.x;
    if (p >= N) return;
    const int hw = grid_h * grid_w;
    const int within = p % hw;
    const int blocks_w = grid_w / merge_size;
    const int in_col = within % merge_size;
    const int in_row = (within / merge_size) % merge_size;
    const int block_col = (within / (merge_size * merge_size)) % blocks_w;
    const int block_row = within / (merge_size * merge_size * blocks_w);
    const int row = block_row * merge_size + in_row;
    const int col = block_col * merge_size + in_col;

    const float yf = (grid_h > 1) ? (float(row) * float(side - 1) / float(grid_h - 1)) : 0.0f;
    const float xf = (grid_w > 1) ? (float(col) * float(side - 1) / float(grid_w - 1)) : 0.0f;
    const int y0 = min(max(int(floorf(yf)), 0), side - 1);
    const int y1 = min(y0 + 1, side - 1);
    const float wy1 = yf - float(y0);
    const float wy0 = 1.0f - wy1;
    const int x0 = min(max(int(floorf(xf)), 0), side - 1);
    const int x1 = min(x0 + 1, side - 1);
    const float wx1 = xf - float(x0);
    const float wx0 = 1.0f - wx1;

    const float w00 = wy0 * wx0;
    const float w01 = wy0 * wx1;
    const float w10 = wy1 * wx0;
    const float w11 = wy1 * wx1;

    const __nv_bfloat16* pe00 = pos_embed + (size_t)(y0 * side + x0) * H;
    const __nv_bfloat16* pe01 = pos_embed + (size_t)(y0 * side + x1) * H;
    const __nv_bfloat16* pe10 = pos_embed + (size_t)(y1 * side + x0) * H;
    const __nv_bfloat16* pe11 = pos_embed + (size_t)(y1 * side + x1) * H;
    __nv_bfloat16* dst = hidden + (size_t)p * H;

    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float pe = w00 * __bfloat162float(pe00[d]) +
                         w01 * __bfloat162float(pe01[d]) +
                         w10 * __bfloat162float(pe10[d]) +
                         w11 * __bfloat162float(pe11[d]);
        const float v = __bfloat162float(dst[d]) + __bfloat162float(bias[d]) + __bfloat162float(__float2bfloat16(pe));
        dst[d] = __float2bfloat16(v);
    }
}

// Standard LayerNorm(eps=1e-6) in FP32 accumulation -> BF16 output.
__global__ void k_vis_layernorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    int N, int H) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* xr = x + (size_t)row * H;
    __nv_bfloat16* yr = y + (size_t)row * H;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    float sum = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) sum += __bfloat162float(xr[d]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    __shared__ float ws[16];
    if (lane == 0) ws[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nwarps) ? ws[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
        if (lane == 0) ws[0] = t / float(H);
    }
    __syncthreads();
    const float mean = ws[0];

    float var = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        float diff = __bfloat162float(xr[d]) - mean;
        var += diff * diff;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) var += __shfl_down_sync(0xffffffffu, var, o);
    if (lane == 0) ws[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nwarps) ? ws[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
        if (lane == 0) ws[0] = rsqrtf(t / float(H) + 1e-6f);
    }
    __syncthreads();
    const float inv = ws[0];

    for (int d = tid; d < H; d += blockDim.x) {
        float v = (__bfloat162float(xr[d]) - mean) * inv * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        yr[d] = __float2bfloat16(v);
    }
}

// Add QKV bias + apply axial 2D RoPE to Q and K in-place, unpacking [N, 3, num_heads, head_dim]
// into separate [N, num_heads, head_dim] Q, K, V tensors for coalesced attention reads.
__global__ void k_vis_qkv_bias_rope_unpack(
    const __nv_bfloat16* __restrict__ qkv,  // [N, 3 * H]
    const __nv_bfloat16* __restrict__ bias, // [3 * H]
    __nv_bfloat16* __restrict__ Q,          // [N, num_heads, head_dim]
    __nv_bfloat16* __restrict__ K,          // [N, num_heads, head_dim]
    __nv_bfloat16* __restrict__ V,          // [N, num_heads, head_dim]
    int N, int num_heads, int head_dim,
    int grid_h, int grid_w, int merge_size, float rope_theta) {
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    if (p >= N || h >= num_heads) return;
    const int half = head_dim / 2;       // 36
    const int quarter = head_dim / 4;    // 18
    const int i = threadIdx.x;
    if (i >= half) return;

    const int hw = grid_h * grid_w;
    const int within = p % hw;
    const int blocks_w = grid_w / merge_size;
    const int in_col = within % merge_size;
    const int in_row = (within / merge_size) % merge_size;
    const int block_col = (within / (merge_size * merge_size)) % blocks_w;
    const int block_row = within / (merge_size * merge_size * blocks_w);
    const int row = block_row * merge_size + in_row;
    const int col = block_col * merge_size + in_col;

    const int H = num_heads * head_dim;
    const __nv_bfloat16* base = qkv + (size_t)p * (3 * H);
    const int q_off = 0 * H + h * head_dim;
    const int k_off = 1 * H + h * head_dim;
    const int v_off = 2 * H + h * head_dim;

    // Axial 2D RoPE: i in [0..quarter-1] uses row, i in [quarter..half-1] uses col.
    const int k_idx = (i < quarter) ? i : (i - quarter);
    const float coord = (i < quarter) ? float(row) : float(col);
    const float inv_freq = 1.0f / powf(rope_theta, float(2 * k_idx) / float(half));
    const float ang = coord * inv_freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);

    const float q0 = __bfloat162float(base[q_off + i]) + __bfloat162float(bias[q_off + i]);
    const float q1 = __bfloat162float(base[q_off + i + half]) + __bfloat162float(bias[q_off + i + half]);
    const float k0 = __bfloat162float(base[k_off + i]) + __bfloat162float(bias[k_off + i]);
    const float k1 = __bfloat162float(base[k_off + i + half]) + __bfloat162float(bias[k_off + i + half]);
    const float v0 = __bfloat162float(base[v_off + i]) + __bfloat162float(bias[v_off + i]);
    const float v1 = __bfloat162float(base[v_off + i + half]) + __bfloat162float(bias[v_off + i + half]);

    const size_t dst_off = ((size_t)p * num_heads + h) * head_dim;
    Q[dst_off + i]        = __float2bfloat16(q0 * cs - q1 * sn);
    Q[dst_off + i + half] = __float2bfloat16(q1 * cs + q0 * sn);
    K[dst_off + i]        = __float2bfloat16(k0 * cs - k1 * sn);
    K[dst_off + i + half] = __float2bfloat16(k1 * cs + k0 * sn);
    V[dst_off + i]        = __float2bfloat16(v0);
    V[dst_off + i + half] = __float2bfloat16(v1);
}

// Per-frame bidirectional FlashAttention with exact FP32 online softmax.
// Grid: (grid_t * ceil(F / 4), num_heads), Block: 128 threads (4 warps, 1 warp per query token).
// Each warp lane holds 3 elements of head_dim=72 (lanes 0..23 hold 3 dims, or stride-32: lane + 0, +32, +64).
template<int HEAD_DIM = 72>
__global__ void k_vis_bidirectional_attn(
    const __nv_bfloat16* __restrict__ Q,   // [N, num_heads, HEAD_DIM]
    const __nv_bfloat16* __restrict__ K,   // [N, num_heads, HEAD_DIM]
    const __nv_bfloat16* __restrict__ V,   // [N, num_heads, HEAD_DIM]
    __nv_bfloat16* __restrict__ O,         // [N, num_heads, HEAD_DIM]
    int grid_t, int F, int num_heads, float scale) {
    const int f_blocks = (F + 3) / 4;
    const int frame = blockIdx.x / f_blocks;
    const int fb = blockIdx.x % f_blocks;
    const int h = blockIdx.y;
    if (frame >= grid_t || h >= num_heads) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int q_local = fb * 4 + wid;
    const int frame_base = frame * F;

    // Load Q vector for this warp's query token (up to 3 elements per lane for HEAD_DIM=72)
    float qv[3] = {0.0f, 0.0f, 0.0f};
    if (q_local < F) {
        const __nv_bfloat16* qp = Q + ((size_t)(frame_base + q_local) * num_heads + h) * HEAD_DIM;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            int d = lane + c * 32;
            if (d < HEAD_DIM) qv[c] = __bfloat162float(qp[d]) * scale;
        }
    }

    float acc[3] = {0.0f, 0.0f, 0.0f};
    float m_max = -1e30f;
    float l_sum = 0.0f;

    // Shared memory tile of 16 K and 16 V rows: 16 * 72 * 2 * 2 = 4,608 bytes
    constexpr int KTILE = 16;
    __shared__ __nv_bfloat16 sK[KTILE][HEAD_DIM];
    __shared__ __nv_bfloat16 sV[KTILE][HEAD_DIM];

    for (int k0 = 0; k0 < F; k0 += KTILE) {
        const int kn = min(KTILE, F - k0);
        // Cooperative load of K and V tile
        const int total_elems = kn * HEAD_DIM;
        for (int idx = tid; idx < total_elems; idx += blockDim.x) {
            int r = idx / HEAD_DIM;
            int d = idx % HEAD_DIM;
            size_t g_off = ((size_t)(frame_base + k0 + r) * num_heads + h) * HEAD_DIM + d;
            sK[r][d] = K[g_off];
            sV[r][d] = V[g_off];
        }
        __syncthreads();

        if (q_local < F) {
            for (int r = 0; r < kn; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    int d = lane + c * 32;
                    if (d < HEAD_DIM) dot += qv[c] * __bfloat162float(sK[r][d]);
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

                const float new_m = fmaxf(m_max, dot);
                const float alpha = expf(m_max - new_m);
                const float p = expf(dot - new_m);
                l_sum = l_sum * alpha + p;
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    int d = lane + c * 32;
                    float vv = (d < HEAD_DIM) ? __bfloat162float(sV[r][d]) : 0.0f;
                    acc[c] = acc[c] * alpha + p * vv;
                }
                m_max = new_m;
            }
        }
        __syncthreads();
    }

    if (q_local < F) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* op = O + ((size_t)(frame_base + q_local) * num_heads + h) * HEAD_DIM;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            int d = lane + c * 32;
            if (d < HEAD_DIM) op[d] = __float2bfloat16(acc[c] * inv_l);
        }
    }
}

// Residual + bias add: dst[p, d] = dst[p, d] + src[p, d] + bias[d]
__global__ void k_vis_add_residual_bias(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    int N, int H) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * H;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % static_cast<size_t>(H));
    float v = __bfloat162float(dst[idx]) + __bfloat162float(src[idx]) + __bfloat162float(bias[d]);
    dst[idx] = __float2bfloat16(v);
}

// Bias + GELU (tanh approximation for ViT blocks, exact erf for PatchMerger)
template<bool UseTanh>
__global__ void k_vis_bias_gelu(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N, int H) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * H;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % static_cast<size_t>(H));
    const float v = __bfloat162float(x[idx]) + __bfloat162float(bias[d]);
    float g;
    if constexpr (UseTanh) {
        g = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    } else {
        g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
    x[idx] = __float2bfloat16(g);
}

__global__ void k_vis_add_bias_inplace(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N, int H) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * H;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % static_cast<size_t>(H));
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[d]));
}

// ---------------- VisionEncoder Implementation ----------------
struct BlockWeights {
    __nv_bfloat16* norm1_w = nullptr;
    __nv_bfloat16* norm1_b = nullptr;
    __nv_bfloat16* qkv_w = nullptr;
    __nv_bfloat16* qkv_b = nullptr;
    __nv_bfloat16* proj_w = nullptr;
    __nv_bfloat16* proj_b = nullptr;
    __nv_bfloat16* norm2_w = nullptr;
    __nv_bfloat16* norm2_b = nullptr;
    __nv_bfloat16* fc1_w = nullptr;
    __nv_bfloat16* fc1_b = nullptr;
    __nv_bfloat16* fc2_w = nullptr;
    __nv_bfloat16* fc2_b = nullptr;
};

}  // namespace

struct VisionEncoder::Impl {
    std::string model_dir;
    int device_id = 0;
    VisionConfig cfg;
    std::mutex mu;
    bool loaded = false;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    // Single contiguous GPU slab for all visual weights (clean single cudaFree)
    uint8_t* weight_slab = nullptr;
    size_t weight_slab_bytes = 0;

    __nv_bfloat16* patch_w = nullptr;
    __nv_bfloat16* patch_b = nullptr;
    __nv_bfloat16* pos_embed = nullptr;
    std::vector<BlockWeights> blocks;
    __nv_bfloat16* merger_norm_w = nullptr;
    __nv_bfloat16* merger_norm_b = nullptr;
    __nv_bfloat16* merger_fc1_w = nullptr;
    __nv_bfloat16* merger_fc1_b = nullptr;
    __nv_bfloat16* merger_fc2_w = nullptr;
    __nv_bfloat16* merger_fc2_b = nullptr;

    // Scratch buffers (grown dynamically to peak N_patches)
    size_t cap_n = 0;
    __nv_bfloat16* d_pix = nullptr;
    __nv_bfloat16* d_hidden = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_qkv = nullptr;
    __nv_bfloat16* d_q = nullptr;
    __nv_bfloat16* d_k = nullptr;
    __nv_bfloat16* d_v = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_mlp = nullptr;
    __nv_bfloat16* d_m1 = nullptr;
    __nv_bfloat16* d_out = nullptr;

    ~Impl() {
        if (d_pix) cudaFree(d_pix);
        if (d_hidden) cudaFree(d_hidden);
        if (d_norm) cudaFree(d_norm);
        if (d_qkv) cudaFree(d_qkv);
        if (d_q) cudaFree(d_q);
        if (d_k) cudaFree(d_k);
        if (d_v) cudaFree(d_v);
        if (d_attn_out) cudaFree(d_attn_out);
        if (d_mlp) cudaFree(d_mlp);
        if (d_m1) cudaFree(d_m1);
        if (d_out) cudaFree(d_out);
        if (weight_slab) cudaFree(weight_slab);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    bool ensure_scratch(size_t N, std::string& err) {
        if (N <= cap_n) return true;
        auto realloc_bf16 = [&](__nv_bfloat16*& ptr, size_t elems) -> bool {
            if (ptr) { cudaFree(ptr); ptr = nullptr; }
            cudaError_t ce = cudaMalloc(&ptr, elems * sizeof(__nv_bfloat16));
            if (ce != cudaSuccess) {
                err = std::string("q4_vision cudaMalloc scratch failed: ") + cudaGetErrorString(ce);
                return false;
            }
            return true;
        };
        const size_t H = static_cast<size_t>(cfg.hidden_size);
        const size_t I = static_cast<size_t>(cfg.intermediate_size);
        const size_t Pdim = static_cast<size_t>(cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size);
        const size_t m_unit = static_cast<size_t>(cfg.spatial_merge_size * cfg.spatial_merge_size);
        const size_t Nvis = std::max<size_t>(1, N / m_unit);
        const size_t Mhid = H * m_unit;
        const size_t Odim = static_cast<size_t>(cfg.out_hidden_size);
        if (!realloc_bf16(d_pix, N * Pdim) ||
            !realloc_bf16(d_hidden, N * H) ||
            !realloc_bf16(d_norm, N * H) ||
            !realloc_bf16(d_qkv, N * 3 * H) ||
            !realloc_bf16(d_q, N * H) ||
            !realloc_bf16(d_k, N * H) ||
            !realloc_bf16(d_v, N * H) ||
            !realloc_bf16(d_attn_out, N * H) ||
            !realloc_bf16(d_mlp, N * I) ||
            !realloc_bf16(d_m1, Nvis * Mhid) ||
            !realloc_bf16(d_out, Nvis * Odim)) {
            cap_n = 0;
            return false;
        }
        cap_n = N;
        return true;
    }

    // Row-major C[M, N] = A[M, K] @ B[N, K]^T
    bool gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                   int M, int N, int K, std::string& err) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, K,
            A, CUDA_R_16BF, K,
            &beta,
            C, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            err = "q4_vision cublasGemmEx failed status=" + std::to_string(int(st));
            return false;
        }
        return true;
    }

    bool load_locked(std::string& err) {
        if (loaded) return true;
        cudaError_t ce = cudaSetDevice(device_id);
        if (ce != cudaSuccess) {
            err = std::string("q4_vision cudaSetDevice failed: ") + cudaGetErrorString(ce);
            return false;
        }
        // Parse config.json vision_config
        std::string cfg_txt;
        if (!read_file_str(model_dir + "/config.json", cfg_txt)) {
            err = "q4_vision failed to read config.json";
            return false;
        }
        MiniJson root;
        if (!parse_json_str(cfg_txt, root)) {
            err = "q4_vision failed to parse config.json";
            return false;
        }
        const MiniJson* vc = root.find("vision_config");
        if (!vc || vc->type != MiniJson::OBJ) {
            err = "q4_vision checkpoint has no vision_config";
            return false;
        }
        auto get_i = [&](const char* k, int dflt) {
            const MiniJson* v = vc->find(k);
            return (v && v->type == MiniJson::NUM) ? int(v->num) : dflt;
        };
        cfg.depth = get_i("depth", 27);
        cfg.hidden_size = get_i("hidden_size", 1152);
        cfg.num_heads = get_i("num_heads", 16);
        cfg.head_dim = cfg.hidden_size / cfg.num_heads;
        cfg.intermediate_size = get_i("intermediate_size", 4304);
        cfg.out_hidden_size = get_i("out_hidden_size", 2048);
        cfg.patch_size = get_i("patch_size", 16);
        cfg.temporal_patch_size = get_i("temporal_patch_size", 2);
        cfg.spatial_merge_size = get_i("spatial_merge_size", 2);
        cfg.in_channels = get_i("in_channels", 3);
        cfg.num_position_embeddings = get_i("num_position_embeddings", 2304);
        cfg.rope_theta = 10000.0f;
        if (const MiniJson* rp = vc->find("rope_parameters")) {
            if (const MiniJson* rt = rp->find("rope_theta")) {
                if (rt->type == MiniJson::NUM) cfg.rope_theta = float(rt->num);
            }
        }
        if (cfg.head_dim != 72) {
            err = "q4_vision unsupported head_dim=" + std::to_string(cfg.head_dim) + " (expected 72)";
            return false;
        }

        // Find shards carrying model.visual.*
        std::vector<std::string> shards;
        std::string idx_txt;
        if (read_file_str(model_dir + "/model.safetensors.index.json", idx_txt)) {
            MiniJson idx_j;
            if (!parse_json_str(idx_txt, idx_j)) {
                err = "q4_vision failed to parse model.safetensors.index.json";
                return false;
            }
            const MiniJson* wm = idx_j.find("weight_map");
            if (!wm || wm->type != MiniJson::OBJ) {
                err = "q4_vision index missing weight_map";
                return false;
            }
            for (const auto& kv : wm->obj) {
                if (kv.first.rfind("model.visual.", 0) == 0 && kv.second.type == MiniJson::STR) {
                    if (std::find(shards.begin(), shards.end(), kv.second.str) == shards.end()) {
                        shards.push_back(kv.second.str);
                    }
                }
            }
            std::sort(shards.begin(), shards.end());
        } else {
            shards.push_back("model.safetensors");
        }
        if (shards.empty()) {
            err = "q4_vision found no model.visual.* tensors in checkpoint";
            return false;
        }

        struct TensorSpan {
            std::string shard;
            uint64_t data_off = 0;
            uint64_t nbytes = 0;
            std::string dtype;
            size_t slab_off = 0;
        };
        std::unordered_map<std::string, TensorSpan> spans;
        size_t total_slab = 0;

        for (const auto& sh : shards) {
            std::string full = model_dir + "/" + sh;
            int fd = ::open(full.c_str(), O_RDONLY);
            if (fd < 0) { err = "q4_vision cannot open " + full; return false; }
            uint64_t hdr_len = 0;
            if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len > (64ULL << 20)) {
                ::close(fd);
                err = "q4_vision invalid safetensors header in " + sh;
                return false;
            }
            std::string hdr_s(static_cast<size_t>(hdr_len), '\0');
            if (::pread(fd, hdr_s.data(), hdr_len, 8) != static_cast<ssize_t>(hdr_len)) {
                ::close(fd);
                err = "q4_vision truncated safetensors header in " + sh;
                return false;
            }
            ::close(fd);
            MiniJson hj;
            if (!parse_json_str(hdr_s, hj) || hj.type != MiniJson::OBJ) {
                err = "q4_vision failed to parse safetensors header in " + sh;
                return false;
            }
            const uint64_t base_off = 8ULL + hdr_len;
            for (const auto& kv : hj.obj) {
                if (kv.first.rfind("model.visual.", 0) != 0 || kv.second.type != MiniJson::OBJ) continue;
                const MiniJson* dt = kv.second.find("dtype");
                const MiniJson* offs = kv.second.find("data_offsets");
                if (!dt || dt->type != MiniJson::STR || !offs || offs->type != MiniJson::ARR || offs->arr.size() != 2) continue;
                uint64_t a = static_cast<uint64_t>(offs->arr[0].num);
                uint64_t b = static_cast<uint64_t>(offs->arr[1].num);
                if (b <= a) continue;
                size_t nb = static_cast<size_t>(b - a);
                // If F32/F16, we convert to BF16 in host buffer before upload -> always 2 bytes/elem in slab
                size_t slab_nb = (dt->str == "F32") ? (nb / 2) : nb;
                size_t aligned = (total_slab + 255ULL) & ~255ULL;
                TensorSpan sp;
                sp.shard = full;
                sp.data_off = base_off + a;
                sp.nbytes = nb;
                sp.dtype = dt->str;
                sp.slab_off = aligned;
                spans.emplace(kv.first, std::move(sp));
                total_slab = aligned + slab_nb;
            }
        }

        if (total_slab == 0) {
            err = "q4_vision zero visual tensor bytes found";
            return false;
        }
        ce = cudaMalloc(&weight_slab, total_slab);
        if (ce != cudaSuccess) {
            err = std::string("q4_vision cudaMalloc weights failed: ") + cudaGetErrorString(ce);
            return false;
        }
        weight_slab_bytes = total_slab;

        // Load by shard so each shard file is opened once and fadvise-evicted after load
        std::unordered_map<std::string, std::vector<const TensorSpan*>> by_shard;
        for (const auto& kv : spans) by_shard[kv.second.shard].push_back(&kv.second);
        std::vector<uint8_t> hbuf;
        std::vector<uint16_t> bf_conv;
        for (const auto& skv : by_shard) {
            int fd = ::open(skv.first.c_str(), O_RDONLY);
            if (fd < 0) { err = "q4_vision reopen failed: " + skv.first; return false; }
            for (const TensorSpan* sp : skv.second) {
                hbuf.resize(static_cast<size_t>(sp->nbytes));
                size_t got = 0;
                while (got < sp->nbytes) {
                    ssize_t r = ::pread(fd, hbuf.data() + got, sp->nbytes - got, static_cast<off_t>(sp->data_off + got));
                    if (r <= 0) { ::close(fd); err = "q4_vision pread failed"; return false; }
                    got += static_cast<size_t>(r);
                }
                if (sp->dtype == "BF16") {
                    ce = cudaMemcpy(weight_slab + sp->slab_off, hbuf.data(), sp->nbytes, cudaMemcpyHostToDevice);
                } else if (sp->dtype == "F32") {
                    size_t ne = static_cast<size_t>(sp->nbytes / 4);
                    bf_conv.resize(ne);
                    const float* fp = reinterpret_cast<const float*>(hbuf.data());
                    for (size_t i = 0; i < ne; ++i) {
                        __nv_bfloat16 b = __float2bfloat16(fp[i]);
                        std::memcpy(&bf_conv[i], &b, 2);
                    }
                    ce = cudaMemcpy(weight_slab + sp->slab_off, bf_conv.data(), ne * 2, cudaMemcpyHostToDevice);
                } else {
                    ::close(fd);
                    err = "q4_vision unsupported tensor dtype: " + sp->dtype;
                    return false;
                }
                if (ce != cudaSuccess) {
                    ::close(fd);
                    err = std::string("q4_vision cudaMemcpy weight failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
#ifdef POSIX_FADV_DONTNEED
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            ::close(fd);
        }

        auto need = [&](const std::string& name) -> __nv_bfloat16* {
            auto it = spans.find(name);
            if (it == spans.end()) {
                err = "q4_vision missing tensor: " + name;
                return nullptr;
            }
            return reinterpret_cast<__nv_bfloat16*>(weight_slab + it->second.slab_off);
        };

        patch_w = need("model.visual.patch_embed.proj.weight");
        patch_b = need("model.visual.patch_embed.proj.bias");
        pos_embed = need("model.visual.pos_embed.weight");
        merger_norm_w = need("model.visual.merger.norm.weight");
        merger_norm_b = need("model.visual.merger.norm.bias");
        merger_fc1_w = need("model.visual.merger.linear_fc1.weight");
        merger_fc1_b = need("model.visual.merger.linear_fc1.bias");
        merger_fc2_w = need("model.visual.merger.linear_fc2.weight");
        merger_fc2_b = need("model.visual.merger.linear_fc2.bias");
        if (!patch_w || !patch_b || !pos_embed || !merger_norm_w || !merger_norm_b ||
            !merger_fc1_w || !merger_fc1_b || !merger_fc2_w || !merger_fc2_b) return false;

        blocks.resize(static_cast<size_t>(cfg.depth));
        for (int l = 0; l < cfg.depth; ++l) {
            std::string pfx = "model.visual.blocks." + std::to_string(l) + ".";
            BlockWeights& bw = blocks[static_cast<size_t>(l)];
            bw.norm1_w = need(pfx + "norm1.weight");
            bw.norm1_b = need(pfx + "norm1.bias");
            bw.qkv_w   = need(pfx + "attn.qkv.weight");
            bw.qkv_b   = need(pfx + "attn.qkv.bias");
            bw.proj_w  = need(pfx + "attn.proj.weight");
            bw.proj_b  = need(pfx + "attn.proj.bias");
            bw.norm2_w = need(pfx + "norm2.weight");
            bw.norm2_b = need(pfx + "norm2.bias");
            bw.fc1_w   = need(pfx + "mlp.linear_fc1.weight");
            bw.fc1_b   = need(pfx + "mlp.linear_fc1.bias");
            bw.fc2_w   = need(pfx + "mlp.linear_fc2.weight");
            bw.fc2_b   = need(pfx + "mlp.linear_fc2.bias");
            if (!bw.norm1_w || !bw.norm1_b || !bw.qkv_w || !bw.qkv_b || !bw.proj_w || !bw.proj_b ||
                !bw.norm2_w || !bw.norm2_b || !bw.fc1_w || !bw.fc1_b || !bw.fc2_w || !bw.fc2_b) return false;
        }

        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(cublas, stream) != CUBLAS_STATUS_SUCCESS) {
            err = "q4_vision stream/cublas init failed";
            return false;
        }
        cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH);
        loaded = true;
        std::fprintf(stderr, "[q4_vision] Native CUDA ViT loaded (%zu tensors, %.1f MiB BF16, depth=%d, H=%d, heads=%d)\n",
                     spans.size(), double(weight_slab_bytes) / (1024.0 * 1024.0),
                     cfg.depth, cfg.hidden_size, cfg.num_heads);
        return true;
    }
};

VisionEncoder::VisionEncoder(std::string model_dir, int device_id) : impl_(std::make_unique<Impl>()) {
    impl_->model_dir = std::move(model_dir);
    impl_->device_id = device_id;
}
VisionEncoder::~VisionEncoder() = default;

bool VisionEncoder::ensure_loaded(std::string& err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->load_locked(err);
}
bool VisionEncoder::is_loaded() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->loaded;
}
const VisionConfig& VisionEncoder::config() const { return impl_->cfg; }

bool VisionEncoder::encode(uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                           const uint16_t* pixel_values_bf16, size_t n_pixel_u16,
                           std::vector<uint16_t>& out_embeds_bf16,
                           std::string& err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->load_locked(err)) return false;
    const auto& c = impl_->cfg;
    if (grid_t == 0 || grid_h == 0 || grid_w == 0 ||
        (grid_h % c.spatial_merge_size) != 0 || (grid_w % c.spatial_merge_size) != 0) {
        err = "q4_vision invalid grid_thw";
        return false;
    }
    const size_t N = static_cast<size_t>(grid_t) * grid_h * grid_w;
    const size_t Pdim = static_cast<size_t>(c.in_channels * c.temporal_patch_size * c.patch_size * c.patch_size);
    if (N > 262144 || n_pixel_u16 != N * Pdim) {
        err = "q4_vision pixel_values length mismatch";
        return false;
    }
    if (!impl_->ensure_scratch(N, err)) return false;

    cudaError_t ce = cudaSetDevice(impl_->device_id);
    if (ce != cudaSuccess) { err = "cudaSetDevice failed"; return false; }

    cudaStream_t s = impl_->stream;
    ce = cudaMemcpyAsync(impl_->d_pix, pixel_values_bf16, n_pixel_u16 * sizeof(uint16_t), cudaMemcpyHostToDevice, s);
    if (ce != cudaSuccess) { err = "cudaMemcpyAsync pix failed"; return false; }

    const int Ni = static_cast<int>(N);
    const int H = c.hidden_size;
    const int I = c.intermediate_size;
    const int side = static_cast<int>(std::lround(std::sqrt(double(c.num_position_embeddings))));

    // 1. PatchEmbed GEMM + bias + bilinear pos_embed
    if (!impl_->gemm_bf16(impl_->d_pix, impl_->patch_w, impl_->d_hidden, Ni, H, static_cast<int>(Pdim), err)) return false;
    k_vis_add_bias_and_pos_embed<<<Ni, 256, 0, s>>>(
        impl_->d_hidden, impl_->patch_b, impl_->pos_embed,
        Ni, H, static_cast<int>(grid_h), static_cast<int>(grid_w), c.spatial_merge_size, side);

    const int F = static_cast<int>(grid_h * grid_w);
    const int attn_gx = static_cast<int>(grid_t) * ((F + 3) / 4);
    const float attn_scale = 1.0f / std::sqrt(float(c.head_dim));
    const int elem_H_blocks = static_cast<int>(((size_t)Ni * H + 255) / 256);
    const int elem_I_blocks = static_cast<int>(((size_t)Ni * I + 255) / 256);

    // 2. 27 ViT blocks
    for (int l = 0; l < c.depth; ++l) {
        const BlockWeights& bw = impl_->blocks[static_cast<size_t>(l)];
        k_vis_layernorm<<<Ni, 256, 0, s>>>(impl_->d_hidden, bw.norm1_w, bw.norm1_b, impl_->d_norm, Ni, H);
        if (!impl_->gemm_bf16(impl_->d_norm, bw.qkv_w, impl_->d_qkv, Ni, 3 * H, H, err)) return false;
        k_vis_qkv_bias_rope_unpack<<<dim3(Ni, c.num_heads), 64, 0, s>>>(
            impl_->d_qkv, bw.qkv_b, impl_->d_q, impl_->d_k, impl_->d_v,
            Ni, c.num_heads, c.head_dim,
            static_cast<int>(grid_h), static_cast<int>(grid_w), c.spatial_merge_size, c.rope_theta);
        k_vis_bidirectional_attn<72><<<dim3(attn_gx, c.num_heads), 128, 0, s>>>(
            impl_->d_q, impl_->d_k, impl_->d_v, impl_->d_attn_out,
            static_cast<int>(grid_t), F, c.num_heads, attn_scale);
        if (!impl_->gemm_bf16(impl_->d_attn_out, bw.proj_w, impl_->d_norm, Ni, H, H, err)) return false;
        k_vis_add_residual_bias<<<elem_H_blocks, 256, 0, s>>>(impl_->d_hidden, impl_->d_norm, bw.proj_b, Ni, H);

        k_vis_layernorm<<<Ni, 256, 0, s>>>(impl_->d_hidden, bw.norm2_w, bw.norm2_b, impl_->d_norm, Ni, H);
        if (!impl_->gemm_bf16(impl_->d_norm, bw.fc1_w, impl_->d_mlp, Ni, I, H, err)) return false;
        k_vis_bias_gelu<true><<<elem_I_blocks, 256, 0, s>>>(impl_->d_mlp, bw.fc1_b, Ni, I);
        if (!impl_->gemm_bf16(impl_->d_mlp, bw.fc2_w, impl_->d_norm, Ni, H, I, err)) return false;
        k_vis_add_residual_bias<<<elem_H_blocks, 256, 0, s>>>(impl_->d_hidden, impl_->d_norm, bw.fc2_b, Ni, H);
    }

    // 3. PatchMerger (use_postshuffle_norm = false: LayerNorm on [N, H], then view [N/4, 4*H])
    const int m_unit = c.spatial_merge_size * c.spatial_merge_size;
    const int Nvis = Ni / m_unit;
    const int Mhid = H * m_unit;
    k_vis_layernorm<<<Ni, 256, 0, s>>>(impl_->d_hidden, impl_->merger_norm_w, impl_->merger_norm_b, impl_->d_norm, Ni, H);
    if (!impl_->gemm_bf16(impl_->d_norm, impl_->merger_fc1_w, impl_->d_m1, Nvis, Mhid, Mhid, err)) return false;
    const int elem_M_blocks = static_cast<int>(((size_t)Nvis * Mhid + 255) / 256);
    k_vis_bias_gelu<false><<<elem_M_blocks, 256, 0, s>>>(impl_->d_m1, impl_->merger_fc1_b, Nvis, Mhid);
    if (!impl_->gemm_bf16(impl_->d_m1, impl_->merger_fc2_w, impl_->d_out, Nvis, c.out_hidden_size, Mhid, err)) return false;
    const int elem_O_blocks = static_cast<int>(((size_t)Nvis * c.out_hidden_size + 255) / 256);
    k_vis_add_bias_inplace<<<elem_O_blocks, 256, 0, s>>>(impl_->d_out, impl_->merger_fc2_b, Nvis, c.out_hidden_size);

    out_embeds_bf16.resize(static_cast<size_t>(Nvis) * c.out_hidden_size);
    ce = cudaMemcpyAsync(out_embeds_bf16.data(), impl_->d_out,
                         out_embeds_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s);
    if (ce != cudaSuccess) { err = "cudaMemcpyAsync D2H failed"; return false; }
    ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) {
        err = std::string("q4_vision cudaStreamSynchronize failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// ---------------- VisionIpcServer ----------------
struct VisionIpcServer::Impl {
    std::string model_dir;
    std::string sock_path;
    int device_id = 0;
    bool preload = false;
    std::unique_ptr<VisionEncoder> enc;
    int lfd = -1;
    std::atomic<bool> stop_flag{false};
    std::thread worker;

    void serve_loop() {
        while (!stop_flag.load(std::memory_order_relaxed)) {
            struct pollfd pfd{lfd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 200);
            if (pr <= 0 || !(pfd.revents & POLLIN)) continue;
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) continue;
            handle_conn(cfd);
            ::close(cfd);
        }
    }

    void handle_conn(int cfd) {
        uint32_t hdr[4] = {};
        if (!read_exact_fd(cfd, hdr, sizeof(hdr)) || hdr[0] != kVisMagic) return;
        const uint32_t gt = hdr[1], gh = hdr[2], gw = hdr[3];
        const uint64_t n_patches = uint64_t(gt) * gh * gw;
        if (n_patches == 0 || n_patches > 262144ULL) {
            std::string e = "invalid vision grid dimensions";
            uint32_t rh[4] = {1u, 0u, 0u, static_cast<uint32_t>(e.size())};
            write_exact_fd(cfd, rh, sizeof(rh));
            write_exact_fd(cfd, e.data(), e.size());
            return;
        }
        const size_t n_u16 = static_cast<size_t>(n_patches) * 1536ULL;
        std::vector<uint16_t> pix(n_u16);
        if (!read_exact_fd(cfd, pix.data(), n_u16 * sizeof(uint16_t))) return;
        std::vector<uint16_t> out;
        std::string err;
        if (!enc->encode(gt, gh, gw, pix.data(), n_u16, out, err)) {
            uint32_t rh[4] = {2u, 0u, 0u, static_cast<uint32_t>(err.size())};
            write_exact_fd(cfd, rh, sizeof(rh));
            if (!err.empty()) write_exact_fd(cfd, err.data(), err.size());
            return;
        }
        const uint32_t odim = static_cast<uint32_t>(enc->config().out_hidden_size);
        const uint32_t nvis = static_cast<uint32_t>(out.size() / odim);
        uint32_t rh[4] = {0u, nvis, odim, 0u};
        if (write_exact_fd(cfd, rh, sizeof(rh))) {
            write_exact_fd(cfd, out.data(), out.size() * sizeof(uint16_t));
        }
    }
};

VisionIpcServer::VisionIpcServer(std::string model_dir, std::string sock_path, int device_id, bool preload)
    : impl_(std::make_unique<Impl>()) {
    impl_->model_dir = std::move(model_dir);
    impl_->sock_path = std::move(sock_path);
    impl_->device_id = device_id;
    impl_->preload = preload;
}

VisionIpcServer::~VisionIpcServer() { stop(); }

bool VisionIpcServer::start(std::string& err) {
    impl_->enc = std::make_unique<VisionEncoder>(impl_->model_dir, impl_->device_id);
    if (impl_->preload) {
        if (!impl_->enc->ensure_loaded(err)) return false;
    }
    ::unlink(impl_->sock_path.c_str());
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { err = "q4_vision socket() failed"; return false; }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (impl_->sock_path.size() >= sizeof(addr.sun_path)) {
        ::close(fd);
        err = "q4_vision socket path too long";
        return false;
    }
    std::strncpy(addr.sun_path, impl_->sock_path.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 16) != 0) {
        ::close(fd);
        err = "q4_vision bind/listen failed on " + impl_->sock_path;
        return false;
    }
    impl_->lfd = fd;
    impl_->stop_flag.store(false);
    impl_->worker = std::thread([this]() { impl_->serve_loop(); });
    return true;
}

void VisionIpcServer::stop() {
    if (!impl_) return;
    impl_->stop_flag.store(true);
    if (impl_->worker.joinable()) impl_->worker.join();
    if (impl_->lfd >= 0) {
        ::close(impl_->lfd);
        impl_->lfd = -1;
    }
    if (!impl_->sock_path.empty()) ::unlink(impl_->sock_path.c_str());
}

const std::string& VisionIpcServer::sock_path() const { return impl_->sock_path; }

}  // namespace q4_vision
