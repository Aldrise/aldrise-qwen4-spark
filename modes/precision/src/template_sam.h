// ALDRISE V7 WT1 — De-Bruijn Template-SAM + Cold-Start Universal Corpus ABI
// Shared between libdual_sam_v2.so (implementation) and q4_engine (consumer).
//
// The corpus is built from permissive local/stdlib sources only (never benchmark
// prompts).  Identifier-like vocabulary tokens are normalized to per-scope,
// first-use "de-Bruijn" slots SLOT_BASE + k (k in 0..15), while syntax/keywords/
// punctuation/common-stdlib stay literal.  At query time the matched template
// continuation is re-bound onto the *current* scope's local identifiers.
//
// Every returned token is only a draft proposal.  The untouched target verifier
// (point-mass q=1.0 / 0-TV Leviathan) still owns every accept, so output tokens
// remain bit-exact at T=0 and exact 0-TV at T>0.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TSAM_MAGIC0 0x4d415354u  // "TSAM" little-endian prefix
#define TSAM_VERSION 1u

#define TSAM_SLOT_BASE 2000000
#define TSAM_MAX_SLOTS 16
#define TSAM_MIN_N_DEFAULT 5
#define TSAM_OVERFLOW_SLOT (TSAM_SLOT_BASE + TSAM_MAX_SLOTS)

typedef struct TemplateSamHit {
    int32_t match_len;   // normalized (template) or exact context length matched
    int32_t pred_run;    // continuation tokens available before rebind/scope stop
    int32_t source;      // 0 = universal corpus, 1 = live intra-generation
    int32_t unique;      // 1 = single observed continuation (high confidence)
    int32_t avail_len;   // pred_run after successful identifier rebinding
    int32_t matched_pos; // source position of the occurrence (intra: end index)
    int32_t count;       // observed vote count (corpus) / occurrence count (intra)
    float   confidence;  // [0,1] heuristic
    int32_t prefix_keep; // probe: validated draft-prefix tokens [0..prefix_keep-1]
} TemplateSamHit;

// Load the mmap-friendly universal corpus index.  Returns 0 on success.
int32_t template_sam_load_corpus(const char* path);
int32_t template_sam_corpus_loaded(void);

// Query the universal corpus + live intra-generation Template-SAM for slot.
// Updates the per-slot normalized history incrementally O(delta).  Writes up to
// max_run rebound token ids into out_draft and fills out_hit.  Returns the best
// usable run length (0 = miss).
int32_t template_sam_query_and_update(
    int64_t slot,
    const int32_t* hist,
    int32_t hist_len,
    int32_t prompt_len,
    int32_t max_run,
    int32_t min_ctx,
    int32_t* out_draft,
    TemplateSamHit* out_hit);

// Draft-prefix probe: extends the drafter's own draft with the earlier
// occurrence of the same normalized (Template-SAM) context.  prefix_keep reports
// how many draft tokens were validated; only prefix_keep == draft_len yields a
// strictly additive tail (the engine appends out_draft after the whole draft).
int32_t template_sam_probe(
    int64_t slot,
    const int32_t* hist,
    int32_t hist_len,
    const int32_t* draft,
    int32_t draft_len,
    int32_t max_tail,
    int32_t min_ctx,
    int32_t* out_tail,
    TemplateSamHit* out_hit);

void template_sam_clear(int64_t slot);

#ifdef __cplusplus
}
#endif
