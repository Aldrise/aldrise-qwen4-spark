#pragma once
// Opt-in per-layer selective dense output precision policy for ALDRISE V8.1.
// Default (all env vars unset): 100% identical to upstream --dense-qtip-keep-out / Q4_QTIP_KEEP_OUT.
//
// Supported env controls (all optional, independently switchable):
//   Q4_QTIP_KEEP_OUT_GDN=0..5       Override keep-out mode for GDN out_proj layers only (-1 = inherit base)
//   Q4_QTIP_KEEP_OUT_ATTN=0..5      Override keep-out mode for Full-Attn o_proj layers only (-1 = inherit base)
//   Q4_QTIP_KEEP_OUT_OUTER=N        Apply outer precision to layers [0..N-1] and [40-N..39] (0 = all layers)
//   Q4_QTIP_KEEP_OUT_ATTN_ALL=0|1   When OUTER > 0, keep all 10 Full-Attn o_proj at outer precision (default 1)
//   Q4_QTIP_KEEP_OUT_INTERIOR=0..5  Precision mode for non-outer interior layers when OUTER > 0 (default 0 = QTIP)
//   Q4_QTIP_KEEP_OUT_BF16_MASK=0x.. 40-bit hex mask of layers forced to BF16 (mode 3) regardless of base/OUTER
//   Q4_QTIP_KEEP_OUT_W8_MASK=0x..   40-bit hex mask of layers forced to W8G32 (mode 5) unless in BF16_MASK
//
// Precedence (highest to lowest): BF16_MASK -> W8_MASK -> OUTER/INTERIOR split -> GDN/ATTN override -> base.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace q4_eng {

struct SelectiveKeepOutPolicy {
    int gdn_override = -1;
    int attn_override = -1;
    int outer_n = 0;
    int attn_all = 1;
    int interior_mode = 0;
    uint64_t bf16_mask = 0;
    uint64_t w8_mask = 0;

    static uint64_t parse_mask(const char* name) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) return 0ull;
        return std::strtoull(e, nullptr, 0);
    }

    static int parse_opt_mode(const char* name, int fallback) {
        const char* e = std::getenv(name);
        if (!e || !e[0]) return fallback;
        return std::max(0, std::min(5, std::atoi(e)));
    }

    static SelectiveKeepOutPolicy from_env() {
        SelectiveKeepOutPolicy p;
        p.gdn_override = parse_opt_mode("Q4_QTIP_KEEP_OUT_GDN", -1);
        p.attn_override = parse_opt_mode("Q4_QTIP_KEEP_OUT_ATTN", -1);
        if (const char* e = std::getenv("Q4_QTIP_KEEP_OUT_OUTER")) p.outer_n = std::max(0, std::atoi(e));
        if (const char* e = std::getenv("Q4_QTIP_KEEP_OUT_ATTN_ALL")) p.attn_all = (std::atoi(e) != 0) ? 1 : 0;
        p.interior_mode = parse_opt_mode("Q4_QTIP_KEEP_OUT_INTERIOR", 0);
        p.bf16_mask = parse_mask("Q4_QTIP_KEEP_OUT_BF16_MASK");
        p.w8_mask = parse_mask("Q4_QTIP_KEEP_OUT_W8_MASK");
        return p;
    }

    bool active() const {
        return gdn_override >= 0 || attn_override >= 0 || outer_n > 0 || bf16_mask != 0 || w8_mask != 0;
    }

    int resolve_layer(int layer, int num_layers, bool is_full_attn, int base_mode) const {
        const uint64_t bit = (layer >= 0 && layer < 64) ? (1ull << layer) : 0ull;
        if (bf16_mask & bit) return 3;
        if (w8_mask & bit) return 5;
        int mode = base_mode;
        if (is_full_attn && attn_override >= 0) mode = attn_override;
        if (!is_full_attn && gdn_override >= 0) mode = gdn_override;
        if (outer_n > 0) {
            const bool in_outer = (layer < outer_n) || (layer >= num_layers - outer_n);
            const bool keep_high = in_outer || (is_full_attn && attn_all > 0);
            if (!keep_high) return interior_mode;
        }
        return mode;
    }

    void log_summary(int num_layers, int base_mode) const {
        if (!active()) return;
        int c_qtip = 0, c_fp8 = 0, c_bf16 = 0, c_w8 = 0;
        for (int l = 0; l < num_layers; ++l) {
            const bool attn = ((l + 1) % 4) == 0;
            const int m = resolve_layer(l, num_layers, attn, base_mode);
            if (attn) {
                if (m < 1) ++c_qtip;
                else if (m == 3 || m == 4) ++c_bf16;
                else if (m >= 5) ++c_w8;
                else ++c_fp8;
            } else {
                if (m < 2) ++c_qtip;
                else if (m == 3) ++c_bf16;
                else if (m >= 4) ++c_w8;
                else ++c_fp8;
            }
        }
        std::fprintf(stderr,
            "[q4_weight_loader] Selective keep-out (base=%d gdn=%d attn=%d outer=%d attn_all=%d interior=%d bf16_mask=0x%llx w8_mask=0x%llx): "
            "40 outputs -> %d BF16, %d W8G32, %d FP8, %d QTIP\n",
            base_mode, gdn_override, attn_override, outer_n, attn_all, interior_mode,
            static_cast<unsigned long long>(bf16_mask), static_cast<unsigned long long>(w8_mask),
            c_bf16, c_w8, c_fp8, c_qtip);
    }
};

inline const SelectiveKeepOutPolicy& q4_selective_keep_out_policy() {
    static const SelectiveKeepOutPolicy inst = SelectiveKeepOutPolicy::from_env();
    return inst;
}

} // namespace q4_eng
