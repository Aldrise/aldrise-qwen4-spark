// Astra 6.3 Patch 2B: Dual-SAM earns its copy width.
//
// The previous engine immediately proposed the widest configured SAM horizon
// (up to 160 rows) on every prompt-copy match.  A single stale 4-gram could then
// burn 32..160 target rows past the first identifier divergence.  The policy is
// now a confirmed-copy ramp:
//
//   confirmed_rounds = 0  -> M = 32  (31 copy tokens + anchor)
//   confirmed_rounds = 1  -> M = 64  (63 copy tokens + anchor)
//   confirmed_rounds = 2  -> M = 128 (or 160 when --sam-bypass-m >= 160)
//
// A partial copy, source change, phase boundary or stop resets the streak to 0.
// `Q4_SAM_EAGER=1` / `--sam-eager-160` keeps the old eager width as an A/B control.
#pragma once

#include <algorithm>
#include <cstdlib>

namespace q4_sam {

inline bool eager_from_env() {
    const char* e = std::getenv("Q4_SAM_EAGER");
    return e != nullptr && e[0] == '1';
}

inline int ramp_target_m(int confirmed_rounds, int sam_bypass_m, int raw_sam_m) {
    int target = (confirmed_rounds <= 0) ? 32 : ((confirmed_rounds == 1) ? 64 : 128);
    if (confirmed_rounds >= 2 && sam_bypass_m >= 160) target = 160;
    if (sam_bypass_m >= 8) target = std::min(target, sam_bypass_m);
    if (raw_sam_m > 0) target = std::min(target, raw_sam_m);
    return target;
}

// Smallest supported bucket >= n (16..160).  Used by the multi-match
// disagreement cap so a known divergence at token d stops at the first valid
// graph bucket after d+1 instead of wasting a full 32/64-row probe.
inline int bucket_up(int n) {
    static const int buckets[] = {16, 24, 32, 48, 64, 96, 128, 160};
    for (int b : buckets) if (b >= n) return b;
    return 160;
}

// V7 WT16: intra-generation code copies are short and highly repetitive
// (method signatures, template headers, assert blocks).  Right-size the verify
// width instead of paying the prompt-copy ramp's M=32/64/128 buckets.
// Confirmed intra-generation copies ramp 24 -> 48 -> 96, never wider.
inline int code_ramp_target_m(int confirmed_rounds) {
    if (confirmed_rounds <= 0) return 24;
    if (confirmed_rounds == 1) return 48;
    return 96;
}

inline int choose_code_bucket(int target_m, int avail_len) {
    static const int buckets[] = {96, 64, 48, 32, 24, 16};
    for (int b : buckets) {
        if (b <= target_m && avail_len >= b - 1) return b;
    }
    return 0;
}

// Clamp a requested copy width onto the supported linear-verification buckets
// (the same set the engine already used) and the available continuation.
inline int choose_bucket(int target_m, int avail_len, int step_k, int m_step) {
    static const int buckets[] = {160, 128, 96, 64, 48, 32, 24, 16};
    int chosen = 0;
    if (target_m > 0 && avail_len >= target_m - 1) {
        chosen = target_m;
    } else {
        for (int b : buckets) {
            if (b <= target_m && avail_len >= b - 1) { chosen = b; break; }
        }
    }
    if (chosen <= 0 && avail_len >= step_k) chosen = m_step;
    return chosen >= 16 ? chosen : 0;
}

} // namespace q4_sam
