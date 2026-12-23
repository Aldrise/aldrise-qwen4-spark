// ALDRISE Engine Q4 — Zero-Copy mmap Safetensors Weight Loader Header (TP=1)
// Supports:
//   - RadixArk/Qwen4-35B-A3B-NVFP4 (native NVFP4 256E MoE, 128-shard FP8 PLE, BF16/FP8/NVFP4 dense & HC, Exact BF16 lm_head + 1-bit Hot-Vocab Pass-1)
//   - Qwen/Qwen4-35B-A3B / Qwen4-35B-A3B-FP8 (auto-detected)
//   - RadixArk/Qwen4-35B-A3B-Dflash2 (5L GQA-8 SWA-2048, GroupedDynamicCausalConv, CP-Bigram CandidateSelector, BF16/FP8/NVFP4/3-bit!)

#pragma once

#include "q4_plan.h"
#include <cuda_runtime.h>
#include "w6_hc_pack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4_eng {

// Dense precision mode for Target GDN, Full-Attn, Hyper-Connections, and Shared Expert:
//   0 = Exact BF16 (100% faithful to RadixArk/Qwen4-35B-A3B-NVFP4 checkpoint; ideal for PyTorch verification!)
//   1 = Fast FP8 E4M3 dense + NVFP4 Shared Expert (2x less dense DRAM traffic on GB10!)
//   2 = Ultra-Fast NVFP4 dense + NVFP4 Shared Expert (3.5x less dense DRAM traffic on GB10; FP8 kept for prefill!)
enum class DenseMode : int {
    BF16 = 0,
    FP8 = 1,
    NVFP4 = 2,
};

struct LoadOptions {
    int tp_size = 1;
    int rank = 0;
    int num_threads = 16;
    DenseMode dense_mode = DenseMode::BF16;
    std::string dense_qtip_path = "";   // Offline QTIP L=16 HYB-2048 Had-64 Dense checkpoint (all_k6 / auto_mixed)
    std::string hc_qtip_path = "";      // Stage 3C: Offline QTIP L=16 HYB-2048 Had-64 Hyper-Connections (162 matrices, 29.95 dB!)
    std::string ple_4bit_path = "";     // Stage 3C: 4-bit Gaussian Lloyd-Max Layer-1 PLE table (9.686 GiB = -9.39 GiB VRAM!)
    std::string moe_qtip_w13_path = ""; // Offline QTIP L=16 HYB-2048 Had-64 MoE W13 checkpoint (routed + shared)
    std::string moe_qtip_w2_path = "";  // Offline QTIP L=16 HYB-2048 Had-64 MoE W2 checkpoint (routed + shared)
    std::string moe_shared_qtip_w13_path = ""; // V8: Optional K=7 3.53-bpw Shared-Expert QTIP W13 override when routed W13 uses mixed K5/K7!
    std::string moe_tail_qtip_w13_path = ""; // Multi-Copy Mipmap Tail QTIP W13 (e.g. MIP-1 2.66b or MIP-2 Trellis 2.01b)
    std::string moe_tail_qtip_w2_path = "";  // Multi-Copy Mipmap Tail QTIP W2 (e.g. MIP-1 2.68b or MIP-2 Trellis 2.03b)
    // V7 WT16 RCO-Safe-Floor25b: reject any QTIP MoE layer below 2.5 bits
    // (bits_x2 < 5).  Guarantees no 2.0-bit W13/W2 layers while retaining the
    // ~10.0 GiB mixed-trunk MoE DRAM saving.
    bool moe_qtip_safe25b = false;
    std::string moe_2bit_path = "";     // ALDRISE-LOD Bit-LOD: Packed 2.0-bit Lloyd-Max Had-64 Cholesky-LDLQ routed MoE!
    std::string lod_patch_path = "";    // ALDRISE-LOD Unified Patch: Folded Shared-Expert LoRA + Distilled Routers + Half-MoE skip!
    bool disagg_nvfp4_prefill = false;  // Wave A3: Keep native NVFP4 MoE weights resident in unified RAM for 479-TFLOPS mxf4nvf4 prefill alongside 3.25-bpw QTIP decode!
    bool lm_pass1_1bit = false;       // Tiered 32K+384spec 3-bit Hot + 1.008-bit Cold Had-32 Pass-1 lm_head + Exact BF16 refine
    bool lm_pass1_nvfp4 = false;      // NVFP4 Pass-1 lm_head + Exact BF16 refine
    std::string lm_cert_pca32_path = ""; // V8 Certified Cauchy-Schwarz + Rank-32 Orthogonal Residual PCA LM-Head (q4_lm_cert_pca32.bin)
    std::string lm_hot_vocab_path = "";
    std::string cache_dir = "/tmp";
    bool skip_ple_table = false;      // Debug-only flag (default false = ALWAYS load full 128-shard PLE!)
    int  dense_qtip_keep_out = 0;     // V8: 0=all QTIP, 1=attn_o FP8, 2=all 40 FP8, 3=all 40 BF16 decode, 4=30x gdn_out W8A16 + 10x attn_o BF16, 5=all 40 W8A16 decode
    bool verbose = true;
};

// Qwen4MoeTextGatedResidual (hc_count=4, hc_lowrank=256)
struct HyperConnWeights {
    int w6_hc = 0;
    bool has_combine = true;
    __nv_bfloat16* hc_norm_w = nullptr;      // [8192] (group-2048 RMSNorm, 1+w)
    // Exact BF16 weights (always loaded in BF16 mode; w_down_inj packs [w_down[256]; w_inj[4]] = [260, 8192] or [256, 8192])
    __nv_bfloat16* w_down = nullptr;         // [256, 8192] BF16
    __nv_bfloat16* w_up   = nullptr;         // [8192, 256] BF16
    __nv_bfloat16* w_inj  = nullptr;         // [4, 8192] BF16 (null when !has_combine)
    // Optional FP8 weights (dense_mode >= FP8)
    __nv_fp8_e4m3* w_down_fp8 = nullptr;     // [256, 8192] F8_E4M3
    float          ws_down = 1.0f;
    __nv_fp8_e4m3* w_up_fp8 = nullptr;       // [8192, 256] F8_E4M3
    float          ws_up = 1.0f;
    // Optional NVFP4 uint4 weights (dense_mode == NVFP4)
    uint4*         w_down_q = nullptr;       // [8, 256, 32] uint4 (N=256, K=8192)
    uint16_t*      w_down_s = nullptr;
    float          ws2_down = 1.0f;
    uint4*         w_up_q   = nullptr;       // [256, 8, 32] uint4 (N=8192, K=256)
    uint16_t*      w_up_s   = nullptr;
    float          ws2_up   = 1.0f;
    // W16_PF: Direct-from-BF16 cuBLASLt VEC16_UE4M3 NVFP4 weights (zero BF16->FP8->NVFP4 double quant)
    uint8_t*       w_down_lt_q = nullptr;
    uint8_t*       w_down_lt_s = nullptr;
    // Stage 3C: Offline Calibrated QTIP L=16 HYB-2048 + Had-64 HC weights (122.81 MiB, 29.95 dB = +2.60 dB over NVFP4!)
    uint4*         w_down_qtip_q  = nullptr; // [8, 512, 2*BITS_X2] uint4
    __half*        w_down_qtip_rs = nullptr; // [256] __half
    int            w_down_qtip_bits = 0;
    uint4*         w_up_qtip_q    = nullptr; // [256, 16, 2*BITS_X2] uint4
    __half*        w_up_qtip_rs   = nullptr; // [8192] __half
    int            w_up_qtip_bits = 0;
    bool has_qtip() const { return w_down_qtip_q != nullptr && w_up_qtip_q != nullptr; }
};

// Layer-1 PLE N-gram Embedding (ple_layer_ids=[2] => layer_idx == 1 ONLY)
struct PleWeights {
    bool loaded = false;
    bool table_is_bf16 = false;
    bool table_is_4bit = false;
    __nv_fp8_e4m3* ngram_fp8 = nullptr;      // [160003584, 128] F8_E4M3 (~20.48 GB contiguous!)
    __nv_bfloat16* ngram_bf16 = nullptr;     // optional if BF16 checkpoint
    uint8_t*       ngram_q4 = nullptr;       // Stage 3C: [160003584, 64] packed 4-bit nibbles (9.537 GiB!)
    uint8_t*       ngram_q4_rs = nullptr;    // Stage 3C: optional [160003584] FP8 E4M3 row scales (0.149 GiB!)
    float*         d_ngram_lut16 = nullptr;  // Stage 3C: [16] FP32 Lloyd-Max LUT on GPU
    float          ngram_q4_scale_mult = 1.0f;
    float          ngram_scale = 1.0f;       // F32 scalar (0.005126953125 in RadixArk NVFP4)
    int64_t        total_rows = 0;

    int64_t*       d_layer_multipliers = nullptr; // [3]
    int64_t*       d_head_vocab_sizes  = nullptr; // [16]
    int64_t*       d_head_offsets      = nullptr; // [16]
    int64_t        h_layer_multipliers[3] = {0, 0, 0};
    int64_t        h_head_vocab_sizes[16] = {0};
    int64_t        h_head_offsets[16]     = {0};

    __nv_bfloat16* key_proj   = nullptr;     // [8192, 2048] BF16
    __nv_bfloat16* value_proj = nullptr;     // [2048, 2048] BF16
    // Stage 3A: Fused NVFP4 [10240, 2048] (key_proj[8192] || value_proj[2048]) for fast decode (11.8 MB vs 42 MB BF16!)
    uint4*         kv_proj_q  = nullptr;     // [320, 64, 32] uint4
    uint16_t*      kv_proj_s  = nullptr;     // [320, 64, 32] uint16_t
    float          kv_proj_ws2[2] = {1.0f, 1.0f};
    // Stage 5.8: Fused FP8 [10240, 2048] (key_proj[8192] || value_proj[2048]) for fast FP8 decode (20.0 MiB, 28+ dB!)
    __nv_fp8_e4m3* kv_proj_fp8 = nullptr;
    float          kv_proj_fp8_ws[2] = {1.0f, 1.0f};
    __nv_fp8_e4m3* kv_proj_pf_fp8 = nullptr;
    float          kv_proj_pf_fp8_ws[2] = {1.0f, 1.0f};
    __nv_bfloat16* norm_key   = nullptr;     // [8192] BF16 (group-2048, 1+w)
    __nv_bfloat16* norm_query = nullptr;     // [8192] BF16 (group-2048, 1+w)
    __nv_bfloat16* norm_conv  = nullptr;     // [8192] BF16 (group-2048, 1+w)
    __nv_bfloat16* conv_w     = nullptr;     // [4, 8192] BF16 (transposed from [8192, 1, 4]!)
};

struct alignas(128) Q4W17K64Block {
    uint4    wq0[32];
    uint4    wq1[32];
    uint32_t ws[32];
};

struct TargetLayerWeights {
    bool is_full_attn = false;

    HyperConnWeights attn_hc{};
    HyperConnWeights mlp_hc{};

    // ---- GDN (linear_attn) weights (30 layers) ----
    __nv_bfloat16* gdn_w_qkvz_bf16 = nullptr; // [12288, 2048] BF16 (dense_mode == BF16)
    __nv_bfloat16* gdn_w_out_bf16  = nullptr; // [2048, 4096] BF16
    int8_t*        gdn_w_out_w8g32 = nullptr; // [2048, 4096] INT8 group-32 (W8A16 KeepOut 4/5)
    __nv_bfloat16* gdn_w_out_w8g32_sc = nullptr; // [2048, 128] BF16 scales
    __nv_fp8_e4m3* gdn_w_qkvz_fp8  = nullptr; // [12288, 2048] FP8 (dense_mode >= FP8)
    float          gdn_ws_qkv = 1.0f;
    float          gdn_ws_z   = 1.0f;
    __nv_fp8_e4m3* gdn_w_out_fp8   = nullptr; // [2048, 4096] FP8
    float          gdn_ws_out = 1.0f;
    uint4*         gdn_w_qkvz_q    = nullptr; // [384, 64, 32] uint4 NVFP4 (dense_mode == NVFP4)
    uint16_t*      gdn_w_qkvz_s    = nullptr;
    float          gdn_qkvz_ws2[2] = {1.0f, 1.0f};
    uint4*         gdn_w_out_q     = nullptr; // [64, 128, 32] uint4 NVFP4
    uint16_t*      gdn_w_out_s     = nullptr;
    float          gdn_out_ws2     = 1.0f;
    uint8_t*       gdn_w_qkvz_lt_q = nullptr;
    uint8_t*       gdn_w_qkvz_lt_s = nullptr;
    uint8_t*       gdn_w_out_lt_q  = nullptr;
    uint8_t*       gdn_w_out_lt_s  = nullptr;
    Q4W17K64Block* gdn_w_qkvz_w17  = nullptr;

    __nv_bfloat16* gdn_w_ba   = nullptr;      // [64, 2048] BF16 (0..31=b, 32..63=a)
    __nv_fp8_e4m3* gdn_w_ba_fp8 = nullptr;    // [64, 2048] per-row FP8 E4M3
    float*         gdn_w_ba_row_sc = nullptr; // [64] per-row FP32 scales
    __nv_bfloat16* gdn_conv_w = nullptr;      // [4, 8192] BF16 (transposed)
    float*         gdn_neg_A  = nullptr;      // [32] FP32 (-expf(A_log))
    __nv_bfloat16* gdn_dt_bias = nullptr;     // [32] BF16
    __nv_bfloat16* gdn_norm_w  = nullptr;     // [128] BF16 (plain RMSNorm weight, NOT 1+w!)

    // ---- Full-Attn + QSA Indexer weights (10 layers) ----
    __nv_bfloat16* attn_w_qkv_bf16 = nullptr; // [9216, 2048] BF16 (qgate[8192]||k[512]||v[512])
    __nv_bfloat16* attn_w_o_bf16   = nullptr; // [2048, 4096] BF16
    int8_t*        attn_w_o_w8g32  = nullptr; // [2048, 4096] INT8 group-32 (W8A16 KeepOut 5)
    __nv_bfloat16* attn_w_o_w8g32_sc = nullptr; // [2048, 128] BF16 scales
    __nv_fp8_e4m3* attn_w_qkv_fp8  = nullptr; // [9216, 2048] FP8
    float          attn_ws_q = 1.0f;
    float          attn_ws_k = 1.0f;
    float          attn_ws_v = 1.0f;
    __nv_fp8_e4m3* attn_w_o_fp8    = nullptr; // [2048, 4096] FP8
    float          attn_ws_o = 1.0f;
    uint4*         attn_w_qkv_q    = nullptr; // [288, 64, 32] uint4 NVFP4
    uint16_t*      attn_w_qkv_s    = nullptr;
    float          attn_qkv_ws2[3] = {1.0f, 1.0f, 1.0f};
    uint4*         attn_w_o_q      = nullptr; // [64, 128, 32] uint4 NVFP4
    uint16_t*      attn_w_o_s      = nullptr;
    float          attn_o_ws2      = 1.0f;
    uint8_t*       attn_w_qkv_lt_q = nullptr;
    uint8_t*       attn_w_qkv_lt_s = nullptr;
    uint8_t*       attn_w_o_lt_q   = nullptr;
    uint8_t*       attn_w_o_lt_s   = nullptr;
    Q4W17K64Block* attn_w_qkv_w17  = nullptr;

    __nv_bfloat16* attn_q_norm_w   = nullptr; // [256] (1+w)
    __nv_bfloat16* attn_k_norm_w   = nullptr; // [256] (1+w)

    // QSA Indexer (exact BF16: 640*2048 = 2.6 MB/layer = 26 MB total across 10 layers!)
    __nv_bfloat16* qsa_w_qk        = nullptr; // [640, 2048] BF16 (4*128 Q || 1*128 K)
    __nv_fp8_e4m3* qsa_w_qk_fp8    = nullptr; // [640, 2048] FP8 E4M3 (fast prefill TC)
    float          qsa_w_qk_fp8_s  = 1.0f;
    __nv_bfloat16* qsa_q_norm_w    = nullptr; // [128] (1+w)
    __nv_bfloat16* qsa_k_norm_w    = nullptr; // [128] (1+w)

    // ---- Fused Router [256, 2048] + Shared Expert Gate [1, 2048] padded to [272, 2048] ----
    __nv_bfloat16* w_router_shg     = nullptr; // [272, 2048] BF16
    __nv_fp8_e4m3* w_router_fp8     = nullptr; // [264, 2048] per-row FP8 E4M3 (0..255 router, 256 shg, 257..263 zero)
    float*         w_router_row_sc  = nullptr; // [264] per-row FP32 scales (amax / 448)

    // ---- Shared Expert (Exact BF16 in BF16 mode; Paired Half-Warp uint4 NVFP4 + Fast Large-M FP8!) ----
    __nv_bfloat16* sh_w13_bf16 = nullptr;     // [1024, 2048] BF16 (gate[512] || up[512])
    __nv_bfloat16* sh_w2_bf16  = nullptr;     // [2048, 512] BF16
    __nv_fp8_e4m3* sh_w13_fp8  = nullptr;     // [1024, 2048] FP8 E4M3 (fast B=64 cuBLASLt TC!)
    __nv_fp8_e4m3* sh_w2_fp8   = nullptr;     // [2048, 512] FP8 E4M3
    float          sh_w13_fp8_s = 1.0f;
    float          sh_w2_fp8_s  = 1.0f;
    uint4*         sh_w13_q    = nullptr;     // [32, 64, 32] uint4
    uint16_t*      sh_w13_s    = nullptr;
    float          sh_w13_ws2[2] = {1.0f, 1.0f};
    uint4*         sh_w2_q4    = nullptr;     // [64, 16, 32] uint4 (g_down=32 is even!)
    uint16_t*      sh_w2_s4    = nullptr;
    float          sh_w2_ws2   = 1.0f;

    // ---- Routed MoE (256 experts, native NVFP4 Paired Half-Warp uint4!) ----
    uint4*         moe_w13_q   = nullptr;     // [256, 32, 64, 32] uint4
    uint16_t*      moe_w13_s   = nullptr;     // [256, 32, 64, 32] uint16_t
    float*         moe_w13_ws2 = nullptr;     // [256, 2]
    uint4*         moe_w2_q4   = nullptr;     // [256, 64, 16, 32] uint4
    uint16_t*      moe_w2_s4   = nullptr;     // [256, 64, 16, 32] uint16_t
    float*         moe_w2_ws2  = nullptr;     // [256]

    // ---- Offline Calibrated QTIP L=16 HYB-2048 + Had-64 Dense Projections (decode!) ----
    bool    gdn_qtip_fused_qkvz = false;
    int     gdn_qkvz_qtip_bits = 0, gdn_qkv_qtip_bits = 0, gdn_z_qtip_bits = 0, gdn_out_qtip_bits = 0;
    uint4*  gdn_w_qkvz_qtip_q  = nullptr; __half* gdn_w_qkvz_qtip_rs = nullptr;
    uint4*  gdn_w_qkv_qtip_q   = nullptr; __half* gdn_w_qkv_qtip_rs  = nullptr;
    uint4*  gdn_w_z_qtip_q     = nullptr; __half* gdn_w_z_qtip_rs    = nullptr;
    uint4*  gdn_w_out_qtip_q   = nullptr; __half* gdn_w_out_qtip_rs  = nullptr;

    bool    attn_qtip_fused_qkv = false, attn_qtip_fused_kv = false;
    int     attn_qkv_qtip_bits = 0, attn_q_qtip_bits = 0, attn_kv_qtip_bits = 0;
    int     attn_k_qtip_bits = 0, attn_v_qtip_bits = 0, attn_o_qtip_bits = 0;
    uint4*  attn_w_qkv_qtip_q  = nullptr; __half* attn_w_qkv_qtip_rs = nullptr;
    uint4*  attn_w_q_qtip_q    = nullptr; __half* attn_w_q_qtip_rs   = nullptr;
    uint4*  attn_w_kv_qtip_q   = nullptr; __half* attn_w_kv_qtip_rs  = nullptr;
    uint4*  attn_w_k_qtip_q    = nullptr; __half* attn_w_k_qtip_rs   = nullptr;
    uint4*  attn_w_v_qtip_q    = nullptr; __half* attn_w_v_qtip_rs   = nullptr;
    uint4*  attn_w_o_qtip_q    = nullptr; __half* attn_w_o_qtip_rs   = nullptr;

    bool has_gdn_qkvz_qtip() const { return gdn_w_qkvz_qtip_q != nullptr || (gdn_w_qkv_qtip_q != nullptr && gdn_w_z_qtip_q != nullptr); }
    bool has_gdn_out_qtip()  const { return gdn_w_out_qtip_q != nullptr; }
    bool has_attn_qkv_qtip() const { return attn_w_qkv_qtip_q != nullptr || (attn_w_q_qtip_q != nullptr && (attn_w_kv_qtip_q != nullptr || (attn_w_k_qtip_q != nullptr && attn_w_v_qtip_q != nullptr))); }
    bool has_attn_o_qtip()   const { return attn_w_o_qtip_q != nullptr; }

    // ---- Offline Calibrated QTIP L=16 HYB-2048 + Had-64 MoE W13 & W2 (routed + shared!) ----
    bool    indexed_w13 = false, indexed_w2 = false;
    bool    use_w13_qtip = false;
    bool    use_w2_qtip  = false;
    int     qtip_w13_bits_x2 = 0;
    int     qtip_sh_w13_bits_x2 = 0;
    int     qtip_w2_bits_x2  = 0;
    uint4*  moe_w13_qtip_q   = nullptr; __half* moe_w13_qtip_rs = nullptr;
    uint4*  sh_w13_qtip_q    = nullptr; __half* sh_w13_qtip_rs  = nullptr;
    uint4*  moe_w2_qtip_q    = nullptr; __half* moe_w2_qtip_rs  = nullptr;
    uint4*  sh_w2_qtip_q     = nullptr; __half* sh_w2_qtip_rs   = nullptr;

    // ---- Multi-Copy Viterbi QTIP Tail Mipmap (MIP-1 2.67b or MIP-2 Trellis 2.02b for Anisotropic Tail!) ----
    bool    use_tail_w13_qtip = false;
    bool    use_tail_w2_qtip  = false;
    int     qtip_tail_w13_bits_x2 = 0;
    int     qtip_tail_w2_bits_x2  = 0;
    uint4*  moe_w13_tail_qtip_q = nullptr; __half* moe_w13_tail_qtip_rs = nullptr;
    uint4*  moe_w2_tail_qtip_q  = nullptr; __half* moe_w2_tail_qtip_rs  = nullptr;

    // ---- ALDRISE-LOD Bit-LOD: Packed 2.0-Bit Lloyd-Max Had-64 Routed MoE + Unified LOD Patch ----
    bool    use_moe_2bit     = false;
    bool    moe_2bit_g64     = false;
    bool    skip_routed_moe  = false;
    float   moe_out_scale    = 1.0f;
    uint4*  moe_w13_2bit_q   = nullptr; __half* moe_w13_2bit_s  = nullptr;
    uint4*  moe_w2_2bit_q    = nullptr; __half* moe_w2_2bit_s   = nullptr;
};

struct TargetModelWeights {
    Q4RankDims dims = Q4RankDims::make(1, 0);
    DenseMode dense_mode = DenseMode::BF16;
    bool      has_dense_qtip = false;
    bool      has_hc_qtip = false;
    uint32_t  dense_qtip_mode_id = 0;
    bool      has_moe_qtip_w13 = false;
    bool      has_moe_qtip_w2  = false;
    bool      has_moe_tail_qtip_w13 = false;
    bool      has_moe_tail_qtip_w2  = false;
    uint32_t* qtip_lut_hyb2048 = nullptr; // [256] canonical 1-KB HYB-2048 packed __half2 LUT on GPU!
    bool      has_moe_2bit = false;
    bool      moe_2bit_g64 = false;
    uint32_t* moe_2bit_lut16 = nullptr;   // [16] packed __half2 Lloyd-Max pair LUT (64 B) on GPU!

    __nv_bfloat16* embed_tokens = nullptr;    // [248320, 2048] BF16
    HyperConnWeights final_hc{};              // model.language_model.hyper_connection_mixer (has_combine=false)
    PleWeights ple{};                         // Layer-1 PLE

    // Exact BF16 lm_head + optional fast Pass-1 (NVFP4, FP8, or 1-bit Hot-Vocab Had-32)
    __nv_bfloat16* lm_head_bf16 = nullptr;    // [248320, 2048] BF16
    bool           has_lm_head_bf16 = false;
    __nv_fp8_e4m3* lm_head_fp8 = nullptr;     // [248320, 2048] FP8 E4M3 (fast large-M Pass-1!)
    float          lm_head_fp8_s = 1.0f;
    uint4*         lm_head_q = nullptr;       // [7760, 64, 32] uint4 NVFP4
    uint16_t*      lm_head_s = nullptr;
    float          lm_head_ws2 = 1.0f;
    bool           has_lm_cert_pca32 = false;
    int            lm_cert_rank      = 32;     // 32, 64, or 128
    __nv_bfloat16* lm_cert_v_bf16 = nullptr;  // [2048, lm_cert_rank] BF16
    __nv_bfloat16* lm_cert_c_bf16 = nullptr;  // [vocab_local, lm_cert_rank] BF16 (optional fallback)
    uint8_t*       lm_cert_c_fp8  = nullptr;  // [vocab_local, lm_cert_rank] FP8 E4M3 (30.3 MiB @ rank=128!)
    float*         lm_cert_c_sc_f32 = nullptr;// [vocab_local] FP32 per-row FP8 scale
    float*         lm_cert_r_f32  = nullptr;  // [vocab_local] FP32 (0.99 MB @ TP=1)
    float*         lm_cert_r_fp8_f32 = nullptr; // [vocab_local] FP32 outward-rounded radius including exact FP8 C + FP16 U slack!

    // Tiered 1-bit Hot-Vocab Pass-1 lm_head (32K+384 3-bit Hot + Cold 1.008-bit Had-32, ~83 MB!)
    int            lm_head_hot_rows = 0;
    uint4*         lm_head_q3_hot   = nullptr;
    uint32_t*      lm_head_s3_hot   = nullptr;
    float          lm_head_ws2_3b_hot = 1.0f;
    uint4*         lm_head_q1       = nullptr;
    __half*        lm_head_rs1      = nullptr;
    int32_t*       lm_head_hot_ids  = nullptr;
    int32_t*       lm_head_cold_ids = nullptr;

    TargetLayerWeights layers[Q4Plan::NUM_LAYERS];
    size_t total_gpu_bytes = 0;

    void free_all();
};

// 5L GQA-8 DFlash2 Drafter Layer (H=2048, I=6144, HQ=16, HKV=2, D=128)
struct DrafterLayerWeights {
    __nv_bfloat16* input_ln_w     = nullptr;  // [2048] (standard RMSNorm: w, NOT 1+w!)
    __nv_bfloat16* post_attn_ln_w = nullptr;  // [2048]
    __nv_bfloat16* q_norm_w       = nullptr;  // [128]
    __nv_bfloat16* k_norm_w       = nullptr;  // [128]

    __nv_bfloat16* w_qkv     = nullptr;       // [2560, 2048] BF16 (Q[2048]||K[256]||V[256])
    __nv_bfloat16* w_o       = nullptr;       // [2048, 2048] BF16
    __nv_bfloat16* w_gate_up = nullptr;       // [12288, 2048] BF16
    __nv_bfloat16* w_down    = nullptr;       // [2048, 6144] BF16

    // Optional FP8 E4M3 weights (quant_mode == 2)
    __nv_fp8_e4m3* w_qkv_fp8 = nullptr; float w_qkv_fp8_s = 1.0f;
    __nv_fp8_e4m3* w_o_fp8   = nullptr; float w_o_fp8_s   = 1.0f;
    __nv_fp8_e4m3* w_gu_fp8  = nullptr; float w_gu_fp8_s  = 1.0f;
    __nv_fp8_e4m3* w_dn_fp8  = nullptr; float w_dn_fp8_s  = 1.0f;

    // Optional NVFP4 uint4 weights (quant_mode == 1)
    uint4* w_qkv_q = nullptr; uint16_t* w_qkv_s = nullptr; float w_qkv_ws2 = 1.0f;
    uint4* w_o_q   = nullptr; uint16_t* w_o_s   = nullptr; float w_o_ws2   = 1.0f;
    uint4* w_gu_q  = nullptr; uint16_t* w_gu_s  = nullptr; float w_gu_ws2[2] = {1.0f, 1.0f};
    uint4* w_dn_q  = nullptr; uint16_t* w_dn_s  = nullptr; float w_dn_ws2  = 1.0f;

    // Optional 3-bit Had-32 weights (quant_mode == 3)
    uint4* w_qkv_q3 = nullptr; uint32_t* w_qkv_s3 = nullptr; float w_qkv_ws2_3b = 1.0f;
    uint4* w_o_q3   = nullptr; uint32_t* w_o_s3   = nullptr; float w_o_ws2_3b   = 1.0f;
    uint4* w_gu_q3  = nullptr; uint32_t* w_gu_s3  = nullptr; float w_gu_ws2_3b[2] = {1.0f, 1.0f};
    uint4* w_dn_q3  = nullptr; uint32_t* w_dn_s3  = nullptr; float w_dn_ws2_3b  = 1.0f;

    // DFlash2 2-tap Grouped Dynamic Causal Convs (exact BF16)
    __nv_bfloat16* attn_conv_base = nullptr;  // [2, 2, 2048]
    __nv_bfloat16* attn_conv_proj = nullptr;  // [512, 2048]
    __nv_bfloat16* mlp_conv_base  = nullptr;  // [2, 2, 2048]
    __nv_bfloat16* mlp_conv_proj  = nullptr;  // [512, 2048]
};

struct DrafterModelWeights {
    bool loaded = false;
    bool is_dflash2 = true;
    bool weights_nvfp4 = false;
    bool weights_fp8   = false;
    bool weights_3bit  = false;
    int  num_layers    = Q4Plan::DRAFT_NUM_LAYERS;
    int  mask_token_id = 248077;
    int  block_size    = 8;
    int  sliding_window = 2048;
    int  layer_sliding_window[Q4Plan::DRAFT_NUM_LAYERS] = {2048, 2048, 2048, 2048, 2048};
    bool layer_causal[Q4Plan::DRAFT_NUM_LAYERS]         = {true, true, true, true, true};

    int  conv_group_size  = 16;
    int  conv_kernel_size = 2;
    int  selector_rank    = 256;
    int  selector_top_k   = 16;

    __nv_bfloat16* sel_hidden_proj = nullptr; // [256, 2048] BF16
    __nv_bfloat16* sel_pred_cb     = nullptr; // [248320, 256] BF16
    __nv_bfloat16* sel_succ_cb     = nullptr; // [248320, 256] BF16

    __nv_bfloat16* fc_w            = nullptr; // [2048, 10240] BF16
    __nv_fp8_e4m3* fc_w_fp8        = nullptr; float fc_w_fp8_s = 1.0f;
    uint4*         fc_w_q          = nullptr; uint16_t* fc_w_s = nullptr; float fc_w_ws2 = 1.0f;
    uint4*         fc_w_q3         = nullptr; uint32_t* fc_w_s3 = nullptr; float fc_w_ws2_3b = 1.0f;

    __nv_bfloat16* hidden_norm_w   = nullptr; // [2048] BF16 (standard RMSNorm)
    __nv_bfloat16* norm_w          = nullptr; // [2048] BF16 (standard RMSNorm)
    DrafterLayerWeights layers[Q4Plan::DRAFT_NUM_LAYERS];

    // WT-9 Track A1: 5-layer contiguous KV-only 3-bit pack [N = 5*512, K = 2048]
    // (rows 0..511 = layer 0 KV, 512..1023 = layer 1, ...) + per-32-row ws2 scales.
    uint4*    all_kv_q3      = nullptr;
    uint32_t* all_kv_s3      = nullptr;
    float*    all_kv_ws2_3b  = nullptr; // [DRAFT_NUM_LAYERS * 16]

    // Stage 3C: ALDRISE Q4-DSpark-16 + WideEngram-56 + INT8 DP4A Markov + NVFP4 32K lm_head!
    bool           is_dspark16      = false;
    std::string    dspark_src_dir;             // WT-29: source dir for q3 tensor dedup
    int            photon_sink_pins = 0;       // WT-12 PHOTON: R pinned prefix KV sinks (0=baseline)
    int            draft_vocab_size = 0;       // 32768 (or 98304 w/ dynamic BPE prose extension!)
    int            markov_vocab_size = 32768;  // 32768 trained INT8 Markov rows
    int32_t*       d_sub_ids        = nullptr; // [draft_vocab_size] sub-vocab -> full 248K token IDs
    __nv_bfloat16* fc_hc4_w         = nullptr; // [2048, 8192] BF16 (prefill)
    uint4*         fc_hc4_q3        = nullptr; // [64, 64, 3, 32] uint4 (3-bit Had-32 decode)
    uint32_t*      fc_hc4_s3        = nullptr; // [64, 64, 32] uint32
    float          fc_hc4_ws2_3b    = 1.0f;
    uint4*         lm32k_q          = nullptr; // [1024, 64, 32] uint4 NVFP4 32K lm_head (35.6 MB!)
    uint16_t*      lm32k_s          = nullptr; // [1024, 64, 32] uint16
    float          lm32k_ws2        = 1.0f;
    __nv_fp8_e4m3* lm32k_fp8        = nullptr; // [32768, 2048] FP8 E4M3 (67 MB, ultra-fast B=64 cuBLASLt TC!)
    float          lm32k_fp8_s      = 1.0f;
    int8_t*        sel_succ_i8      = nullptr; // [32768, 256] INT8 DP4A Markov successor codebook (8.52 MB!)
    __nv_fp8_e4m3* sel_succ_fp8     = nullptr; // [32768, 256] FP8 E4M3 Markov codebook (from mk8.q8, scale=1.0f, fast B=64 TC!)
    float*         sel_succ_sc      = nullptr; // [32768] FP32 per-row scales
    bool           has_engram56     = false;
    int            engram_slots_34  = 524288;
    int            engram_slots_56  = 524288;
    int            engram_gate_dim  = 64;
    __nv_bfloat16* eng_tables[8]    = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    __nv_bfloat16* eng_q_proj       = nullptr; // [64, 2048]
    __nv_bfloat16* eng_k_proj       = nullptr; // [64, 256]
    float          eng_gate_scale   = 4.0f;
    float          eng_gate_bias    = 0.0f;
    __nv_bfloat16* eng_q_proj_56    = nullptr; // [64, 2048]
    __nv_bfloat16* eng_k_proj_56    = nullptr; // [64, 256]
    float          eng_gate_scale_56 = 4.0f;
    float          eng_gate_bias_56  = 0.0f;

    // ---- V7 Track 4A: learned full-vocab Target-LM-Head Pointer Bridge ----
    bool           has_pointer_bridge = false;
    int            pointer_bridge_dim = 0;     // 2048
    __nv_bfloat16* ptr_bridge      = nullptr;  // [2048, 2048] BF16
    __nv_bfloat16* ptr_bridge_norm = nullptr;  // [2048] BF16

    // ---- V7 Track 4B: Macro-Continuation / Idiom-Gate head + deterministic idiom table ----
    bool           has_macro_forge = false;
    int            macro_num_idioms = 0;
    int            macro_num_ctx = 0;
    int            macro_max_len = 6;
    int            macro_gate_hidden = 0;
    float          macro_threshold = 0.85f;
    uint32_t*      macro_lengths = nullptr;    // [num_idioms]
    uint32_t*      macro_first   = nullptr;    // [num_idioms]
    uint32_t*      macro_prev    = nullptr;    // [num_idioms]
    uint32_t*      macro_tokens  = nullptr;    // [num_idioms, 6]
    uint64_t*      macro_ctx_keys = nullptr;   // [num_ctx] (prev<<18 | first)
    uint32_t*      macro_ctx_idiom = nullptr;  // [num_ctx]
    float*         macro_ctx_prec = nullptr;   // [num_ctx]
    float*         macro_w1h = nullptr;        // [gate_hidden, 2048]
    float*         macro_b1h = nullptr;        // [gate_hidden]
    float*         macro_w1t = nullptr;        // [gate_hidden, 2048]
    float*         macro_w1p = nullptr;        // [gate_hidden, 2048]
    float*         macro_w1d = nullptr;        // [gate_hidden]
    float*         macro_w1c = nullptr;        // [gate_hidden]
    float*         macro_w1r = nullptr;        // [gate_hidden]
    float*         macro_w2  = nullptr;        // [gate_hidden]
    float          macro_b2 = 0.0f;

    size_t total_gpu_bytes = 0;

    void free_all();
};

bool load_target_weights(const std::string& model_dir, const LoadOptions& opts, TargetModelWeights& out);

// quant_mode: 0 = BF16, 1 = NVFP4, 2 = FP8, 3 = 3-bit Had-32
bool load_drafter_weights(const std::string& drafter_dir, DrafterModelWeights& out,
                          bool verbose = true, int quant_mode = 0,
                          const std::string& cache_dir = "/tmp", int num_threads = 16);

// Stage 3C: ALDRISE Q4-DSpark-16 + WideEngram-56 + INT8 DP4A Markov + NVFP4 32K lm_head loader!
// WT-29: when `share` is non-null (drafter-pool mode), only the specialist's
// 3-bit Had-32 backbone + INT8 Markov codebook are loaded/allocated; every other
// tensor (including the frozen WideEngram tables) aliases `share` (slot 0).
bool load_dspark16_weights(const std::string& dspark_dir, DrafterModelWeights& out,
                           bool verbose = true, int num_threads = 16,
                           const std::string& base_model_dir = "",
                           const DrafterModelWeights* share = nullptr);

} // namespace q4_eng
