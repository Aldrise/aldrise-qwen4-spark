// ALDRISE Engine Q4 — Standalone TP=1 Plan for Qwen4-35B-A3B + 5L GQA-8 DFlash2
// Target Model: RadixArk/Qwen4-35B-A3B-NVFP4 (40L = 10 x (3 GDN + 1 Full-Attn/QSA),
//               4-stream Hyper-Connections, Layer-1 FP8 PLE N-gram, 256E Top-8+1 MoE, Exact BF16 lm_head)
// Drafter:      RadixArk/Qwen4-35B-A3B-Dflash2 (5L GQA-8 H_q=16 H_kv=2 D=128 SWA=2048,
//               block_size=8, 5 target taps [19,23,27,31,35] -> capture attn_hc mix at [20,24,28,32,36])

#pragma once

#include <cstddef>
#include <cstdint>

namespace q4_eng {

struct Q4Plan {
    // Core Target Backbone
    static constexpr int HIDDEN_SIZE = 2048;
    static constexpr int HC_COUNT = 4;
    static constexpr int HC_HIDDEN = HIDDEN_SIZE * HC_COUNT; // 8192
    static constexpr int HC_LOWRANK = 256;

    static constexpr int NUM_LAYERS = 40;
    static constexpr int NUM_GDN_LAYERS = 30;
    static constexpr int NUM_ATTN_LAYERS = 10;
    static constexpr int FULL_ATTN_INTERVAL = 4; // 3, 7, 11, 15, 19, 23, 27, 31, 35, 39
    static constexpr float RMS_NORM_EPS = 1e-6f;
    static constexpr int VOCAB_SIZE = 248320;
    static constexpr int EOS_TOKEN_ID = 248044;

    // MoE + Shared Expert (TP=1)
    static constexpr int NUM_EXPERTS = 256;
    static constexpr int TOP_K = 8;
    static constexpr int MOE_INTERMEDIATE = 512;
    static constexpr int SHARED_INTERMEDIATE = 512;
    static constexpr int MOE_N_BLKS = MOE_INTERMEDIATE / 16; // 32 (even -> 128-bit uint4 W2!)

    // 30x Gated DeltaNet (GDN): H_k=16, H_v=32, D=128, conv_k=4, output_gate=sigmoid!
    static constexpr int GDN_HK = 16;
    static constexpr int GDN_HV = 32;
    static constexpr int GDN_HEAD_DIM = 128;
    static constexpr int GDN_CONV_K = 4;
    static constexpr int GDN_QKV_DIM = (2 * GDN_HK + GDN_HV) * GDN_HEAD_DIM; // 8192
    static constexpr int GDN_Z_DIM = GDN_HV * GDN_HEAD_DIM;                  // 4096
    static constexpr int GDN_BA_STRIDE = 64;                                 // 2 * 32

    // 10x Full Attention (GQA-8 + output sigmoid gate + partial RoPE 64 dims, theta=1e7)
    static constexpr int ATTN_HQ = 16;
    static constexpr int ATTN_HKV = 2;
    static constexpr int ATTN_HEAD_DIM = 256;
    static constexpr int ATTN_ROTARY_DIM = 64;
    static constexpr float ROPE_THETA = 10000000.0f;
    static constexpr int ATTN_QGATE_DIM = ATTN_HQ * ATTN_HEAD_DIM * 2; // 8192
    static constexpr int ATTN_O_IN_DIM = ATTN_HQ * ATTN_HEAD_DIM;      // 4096
    static constexpr int ATTN_KV_DIM = ATTN_HKV * ATTN_HEAD_DIM;       // 512

    // QSA Indexer on 10 Full-Attention layers
    static constexpr int QSA_N_HEADS = 4;
    static constexpr int QSA_KV_HEADS = 1;
    static constexpr int QSA_HEAD_DIM = 128;
    static constexpr int QSA_QK_DIM = (QSA_N_HEADS + QSA_KV_HEADS) * QSA_HEAD_DIM; // 640
    static constexpr int QSA_GROUP_SIZE = 4;
    static constexpr int QSA_TOKEN_BUDGET = 2048;
    static constexpr int QSA_GROUP_BUDGET = QSA_TOKEN_BUDGET / QSA_GROUP_SIZE; // 512

    // Layer-1 PLE N-gram Embedding (ple_layer_ids=[2] => layer_idx == 1 ONLY)
    static constexpr int PLE_LAYER_IDX = 1;
    static constexpr int PLE_NGRAM_SIZE = 3;
    static constexpr int PLE_CONTEXT_LEN = 2;
    static constexpr int PLE_HEADS_PER_NGRAM = 8;
    static constexpr int PLE_NGRAM_HEADS = 16;
    static constexpr int PLE_HEAD_DIM = 128;
    static constexpr int PLE_EMBED_DIM = 2048;
    static constexpr int PLE_CONV_K = 4;
    static constexpr int PLE_CONV_DIL = 3;
    static constexpr int PLE_CONV_STATE_LEN = (PLE_CONV_K - 1) * PLE_CONV_DIL; // 9
    static constexpr int PLE_NUM_SHARDS = 128;
    static constexpr int64_t PLE_SHARD_ROWS = 1250028;
    static constexpr int64_t PLE_TOTAL_ROWS = PLE_NUM_SHARDS * PLE_SHARD_ROWS; // 160,003,584

    // 5L DFlash2 Speculative Drafter (RadixArk/Qwen4-35B-A3B-Dflash2)
    // SGLang PR #55182 taps layers[target_layer_id + 1].attn_hyper_connection mixed_input (2048-dim)!
    static constexpr int DRAFT_NUM_LAYERS = 5;
    static constexpr int DRAFT_HIDDEN_SIZE = 2048;
    static constexpr int DRAFT_INTERMEDIATE = 6144;
    static constexpr int DRAFT_HEAD_DIM = 128;
    static constexpr int DRAFT_HQ = 16;
    static constexpr int DRAFT_HKV = 2;
    static constexpr int DRAFT_GQA = DRAFT_HQ / DRAFT_HKV; // 8
    static constexpr int DRAFT_QKV_DIM = (DRAFT_HQ + 2 * DRAFT_HKV) * DRAFT_HEAD_DIM; // 2560
    static constexpr int DRAFT_O_IN_DIM = DRAFT_HQ * DRAFT_HEAD_DIM;                  // 2048
    static constexpr int DRAFT_NUM_TARGET_TAPS = 5;
    static constexpr int DRAFT_FC_IN_DIM = DRAFT_NUM_TARGET_TAPS * DRAFT_HIDDEN_SIZE; // 10240
    static constexpr int DRAFT_TARGET_LAYER_IDS[5]  = {19, 23, 27, 31, 35};
    static constexpr int DRAFT_CAPTURE_LAYER_IDS[5] = {20, 24, 28, 32, 36};

    static constexpr bool is_full_attn_layer(int layer_idx) {
        return ((layer_idx + 1) % FULL_ATTN_INTERVAL) == 0;
    }

    static constexpr int capture_tap_idx_for_layer(int layer_idx) {
        for (int ti = 0; ti < DRAFT_NUM_TARGET_TAPS; ++ti) {
            if (DRAFT_CAPTURE_LAYER_IDS[ti] == layer_idx) return ti;
        }
        return -1;
    }
};

// Symmetric TP=1 / TP=2 per-rank dimension table (zero padding on Qwen4-35B-A3B!)
struct Q4RankDims {
    int tp_size = 1;
    int rank = 0;

    int gdn_hk = Q4Plan::GDN_HK;
    int gdn_hk_off = 0;
    int gdn_hv = Q4Plan::GDN_HV;
    int gdn_hv_off = 0;
    int gdn_qkv_dim = Q4Plan::GDN_QKV_DIM;
    int gdn_z_dim = Q4Plan::GDN_Z_DIM;
    int gdn_qkvz_dim = Q4Plan::GDN_QKV_DIM + Q4Plan::GDN_Z_DIM;
    int gdn_ba_stride = Q4Plan::GDN_BA_STRIDE;

    int attn_hq = Q4Plan::ATTN_HQ;
    int attn_hq_off = 0;
    int attn_hkv = Q4Plan::ATTN_HKV;
    int attn_hkv_off = 0;
    int attn_qgate_dim = Q4Plan::ATTN_QGATE_DIM;
    int attn_o_in_dim = Q4Plan::ATTN_O_IN_DIM;
    int attn_kv_dim = Q4Plan::ATTN_KV_DIM;
    int attn_qkv_dim = Q4Plan::ATTN_QGATE_DIM + 2 * Q4Plan::ATTN_KV_DIM;

    int moe_inter = Q4Plan::MOE_INTERMEDIATE;
    int moe_inter_off = 0;
    int shared_inter = Q4Plan::SHARED_INTERMEDIATE;
    int shared_inter_off = 0;
    int moe_n_blks = Q4Plan::MOE_N_BLKS;

    int vocab_local = Q4Plan::VOCAB_SIZE;
    int vocab_off = 0;

    static constexpr Q4RankDims make(int tp, int r) {
        Q4RankDims d{};
        const int t = (tp < 1) ? 1 : (tp > 4 ? 4 : tp);
        d.tp_size = t;
        d.rank = (r < 0) ? 0 : (r >= t ? t - 1 : r);
        const int rk = d.rank;

        if (t == 1) {
            d.gdn_hk = 16; d.gdn_hk_off = 0;
            d.gdn_hv = 32; d.gdn_hv_off = 0;
            d.attn_hq = 16; d.attn_hq_off = 0;
            d.attn_hkv = 2; d.attn_hkv_off = 0;
            d.moe_inter = 512; d.moe_inter_off = 0;
            d.vocab_local = Q4Plan::VOCAB_SIZE; d.vocab_off = 0;
        } else if (t == 2) {
            d.gdn_hk = 8; d.gdn_hk_off = rk * 8;
            d.gdn_hv = 16; d.gdn_hv_off = rk * 16;
            d.attn_hq = 8; d.attn_hq_off = rk * 8;
            d.attn_hkv = 1; d.attn_hkv_off = rk;
            d.moe_inter = 256; d.moe_inter_off = rk * 256;
            d.vocab_local = 124160; d.vocab_off = rk * 124160;
        } else if (t == 3) {
            d.gdn_hk = (rk == 2) ? 4 : 6;
            d.gdn_hk_off = (rk == 0) ? 0 : ((rk == 1) ? 6 : 12);
            d.gdn_hv = 2 * d.gdn_hk;
            d.gdn_hv_off = 2 * d.gdn_hk_off;
            d.attn_hq = (rk == 1) ? 4 : 6;
            d.attn_hq_off = (rk == 0) ? 0 : ((rk == 1) ? 6 : 10);
            d.attn_hkv = (rk == 1) ? 2 : 1;
            d.attn_hkv_off = (rk == 2) ? 1 : 0;
            d.moe_inter = (rk == 2) ? 128 : 192;
            d.moe_inter_off = (rk == 0) ? 0 : ((rk == 1) ? 192 : 384);
            d.vocab_local = (rk == 2) ? 82432 : 82944;
            d.vocab_off = (rk == 0) ? 0 : ((rk == 1) ? 82944 : 165888);
        } else {
            d.gdn_hk = 4; d.gdn_hk_off = rk * 4;
            d.gdn_hv = 8; d.gdn_hv_off = rk * 8;
            d.attn_hq = 4; d.attn_hq_off = rk * 4;
            d.attn_hkv = 1; d.attn_hkv_off = rk / 2;
            d.moe_inter = 128; d.moe_inter_off = rk * 128;
            d.vocab_local = (rk == 3) ? 61696 : 62208;
            d.vocab_off = (rk == 0) ? 0 : ((rk == 1) ? 62208 : ((rk == 2) ? 124416 : 186624));
        }
        d.gdn_qkv_dim = (2 * d.gdn_hk + d.gdn_hv) * Q4Plan::GDN_HEAD_DIM;
        d.gdn_z_dim = d.gdn_hv * Q4Plan::GDN_HEAD_DIM;
        d.gdn_qkvz_dim = d.gdn_qkv_dim + d.gdn_z_dim;
        d.gdn_ba_stride = 2 * d.gdn_hv;

        d.attn_qgate_dim = d.attn_hq * Q4Plan::ATTN_HEAD_DIM * 2;
        d.attn_o_in_dim = d.attn_hq * Q4Plan::ATTN_HEAD_DIM;
        d.attn_kv_dim = d.attn_hkv * Q4Plan::ATTN_HEAD_DIM;
        d.attn_qkv_dim = d.attn_qgate_dim + 2 * d.attn_kv_dim;

        d.shared_inter = d.moe_inter;
        d.shared_inter_off = d.moe_inter_off;
        d.moe_n_blks = d.moe_inter / 16;
        return d;
    }
};

} // namespace q4_eng
