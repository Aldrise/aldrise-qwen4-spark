// ALDRISE AS-1 Gen-2 (AS1-exp4 WIN) — Zipf-PMI Draft-Prefix Probe ABI
// Shared between libdual_sam_v2.so (implementation) and q4_engine (consumer).
//
// The probe takes the drafter's own DSpark-16 draft prefix as the query suffix,
// searches the committed exact 4-gram reverse chains for a homologous occurrence,
// and returns the committed continuation tail.  When the whole draft prefix is
// validated (u >= base_K) the tail is appended (whole-draft extension); the
// target verifier still owns every accept, so 0-TV exactness is preserved.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ZipfPmiHit {
    int32_t match_len;   // matched committed suffix length
    int32_t avail_len;   // continuation tokens available in the earlier occurrence
    int32_t pos;         // earlier occurrence end index in history
    int32_t source;      // 0 = prompt, 1 = generated history
    int32_t tier;        // 4 = draft-prefix probe continuation
    int32_t gapped;      // reserved (always 0)
    int32_t prefix_keep; // draft-prefix probe: validated draft tokens to keep [0..prefix_keep-1]
    int32_t tail_len;    // draft-prefix probe: continuation tail tokens to append
    int32_t match_cnt;   // candidate occurrences examined
    float   pmi_bits;    // recency-weighted Zipf-PMI information mass (bits)
    float   pmi_raw;     // raw Zipf-PMI information mass (bits)
    float   est_accept;  // rough expected accepted continuation tokens
} ZipfPmiHit;

typedef void (*fn_zipf_pmi_clear_t)(int64_t slot);

typedef int32_t (*fn_zipf_pmi_probe_t)(
    int64_t slot,
    const int32_t* hist,
    int32_t hist_len,
    const int32_t* draft,
    int32_t draft_len,
    int32_t prompt_len,
    int32_t max_tail,
    int32_t min_ml,
    int32_t* out_tail,
    ZipfPmiHit* out_hit);

int32_t zipf_pmi_intra_probe(
    int64_t slot,
    const int32_t* hist,
    int32_t hist_len,
    const int32_t* draft,
    int32_t draft_len,
    int32_t prompt_len,
    int32_t max_tail,
    int32_t min_ml,
    int32_t* out_tail,
    ZipfPmiHit* out_hit);

void zipf_pmi_intra_clear(int64_t slot);

#ifdef __cplusplus
}
#endif
