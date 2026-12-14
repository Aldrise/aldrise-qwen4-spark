// Exact CUDA-graph cache identity for the verify step (ASTRA Section 1).
//
// The reviewed engine keyed captured verify graphs with a lossy XOR of the
// temperature / top-p / presence-penalty bit patterns.  Distinct settings such
// as (T, top_p) = (0.5, 0.75) and (1.0, 0.751953125) collapsed to the same key,
// so a replayed graph could silently keep the previous request's scalars.
//
// This header is pure C++ so the host regression test can exercise the exact
// production key builder without CUDA.
#pragma once

#include <cstdint>
#include <cstring>

namespace q4_eng {

struct VerifyGraphKey {
    uint64_t v[16] = {};

    bool operator==(const VerifyGraphKey& o) const {
        for (int i = 0; i < 16; ++i) {
            if (v[i] != o.v[i]) return false;
        }
        return true;
    }
    bool operator<(const VerifyGraphKey& o) const {
        for (int i = 0; i < 16; ++i) {
            if (v[i] != o.v[i]) return v[i] < o.v[i];
        }
        return false;
    }
};

static inline uint32_t q4_key_f32_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

static inline uint64_t q4_key_pack(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

// Every scalar that is captured as a kernel argument (or changes which kernels
// are launched) must appear here.  Seed / step index are excluded because they
// are read from device metadata at replay time.
static inline VerifyGraphKey make_verify_graph_key(
    int M_step, bool use_tree, bool is_stoch, bool j_need_sig, bool vl1_active,
    bool rsm_standard, int top_k, float temperature, float top_p, float presence_penalty,
    float fly_tau, float soft_beta, float soft_hmin, float soft_dz, float soft_pmin,
    bool safefly_w1, int safefly_max_bridges,
    int judge_code_strict, int judge_max_bridges, int judge_min_cont,
    float judge_hmin, float judge_dz, float judge_pmin, float judge_cos_min,
    float judge_soft_beta, float judge_direct_p, float judge_direct_dz,
    float judge_think_mult, int judge_lut_ver, int tree_car2_primary_only,
    int tp_size, const void* tok_lut, int session_tage)
{
    VerifyGraphKey k{};
    k.v[0] = q4_key_pack(static_cast<uint32_t>(M_step),
                         (static_cast<uint32_t>(use_tree) << 1) |
                         (static_cast<uint32_t>(is_stoch) << 2) |
                         (static_cast<uint32_t>(j_need_sig) << 3) |
                         (static_cast<uint32_t>(vl1_active) << 4) |
                         (static_cast<uint32_t>(rsm_standard) << 5) |
                         (static_cast<uint32_t>(safefly_w1) << 6) |
                         (static_cast<uint32_t>(session_tage) << 7));
    k.v[1] = q4_key_pack(static_cast<uint32_t>(top_k),
                         static_cast<uint32_t>(safefly_max_bridges));
    k.v[2] = q4_key_pack(q4_key_f32_bits(temperature), q4_key_f32_bits(top_p));
    k.v[3] = q4_key_pack(q4_key_f32_bits(presence_penalty), q4_key_f32_bits(fly_tau));
    k.v[4] = q4_key_pack(q4_key_f32_bits(soft_beta), q4_key_f32_bits(soft_hmin));
    k.v[5] = q4_key_pack(q4_key_f32_bits(soft_dz), q4_key_f32_bits(soft_pmin));
    k.v[6] = q4_key_pack(static_cast<uint32_t>(judge_code_strict),
                         static_cast<uint32_t>(judge_max_bridges));
    k.v[7] = q4_key_pack(static_cast<uint32_t>(judge_min_cont),
                         static_cast<uint32_t>(judge_lut_ver));
    k.v[8] = q4_key_pack(q4_key_f32_bits(judge_hmin), q4_key_f32_bits(judge_dz));
    k.v[9] = q4_key_pack(q4_key_f32_bits(judge_pmin), q4_key_f32_bits(judge_cos_min));
    k.v[10] = q4_key_pack(q4_key_f32_bits(judge_soft_beta), q4_key_f32_bits(judge_direct_p));
    k.v[11] = q4_key_pack(q4_key_f32_bits(judge_direct_dz), q4_key_f32_bits(judge_think_mult));
    k.v[12] = static_cast<uint64_t>(static_cast<uint32_t>(tree_car2_primary_only));
    k.v[13] = static_cast<uint64_t>(static_cast<uint32_t>(tp_size));
    k.v[14] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tok_lut));
    k.v[15] = static_cast<uint64_t>(static_cast<uint32_t>(judge_max_bridges)) * 2654435761ull;
    return k;
}

} // namespace q4_eng
