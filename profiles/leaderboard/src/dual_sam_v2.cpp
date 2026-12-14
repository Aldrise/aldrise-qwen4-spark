// ALDRISE Engine — Lock-Free Prompt-Bounded Dual-SAM v2.1 (0-TV Suffix Continuation Drafter)
// Exact 32-byte DualSamQueryResult C ABI match with q4_core_kernels.cuh; supports all 64 batch slots
// and uses an exact intrusive 4-gram reverse chain (zero 64-entry bucket eviction on 64K..1M repositories).
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "zipf_pmi_intra.h"

struct DualSamQueryResult {
    int32_t match_len;      // offset 0
    int32_t match_cnt;      // offset 4
    int32_t source;         // offset 8 (0 = prompt, 1 = generated)
    int32_t avail_len;      // offset 12
    int32_t streak;         // offset 16
    int32_t recommended_k;  // offset 20
    float   est_accept;     // offset 24
    float   p0_conf;        // offset 28
};
static_assert(sizeof(DualSamQueryResult) == 32, "DualSamQueryResult ABI must be 32 bytes");

namespace {

static constexpr int kMaxSamSlots = 64;

static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint32_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint32_t>(a));
    mix(static_cast<uint32_t>(b));
    mix(static_cast<uint32_t>(c));
    mix(static_cast<uint32_t>(d));
    return h;
}

struct SlotSam {
    int gram = 4;
    uint64_t key(const int32_t* h, int32_t i) const {
        return hash4(gram==4 ? h[i-3] : 0, h[i-2], h[i-1], h[i]);
    }
    bool equal(const int32_t* h, int32_t i, int32_t j) const {
        return h[i]==h[j] && h[i-1]==h[j-1] && h[i-2]==h[j-2] &&
               (gram==3 || h[i-3]==h[j-3]);
    }
    std::vector<int32_t> toks;
    // Intrusive reverse chain: head4[hash] -> newest end index i; prev_same[i] -> previous index with same 4-gram hash (-1 = end).
    // Zero bucket-cap eviction across 64K..1M token repositories, O(delta) append!
    std::vector<int32_t> prev_same;
    std::unordered_map<uint64_t, int32_t> head4;

    // Per-request immutable prompt index (prompt-only mode, flags > 1).
    int32_t prompt_len = 0;
    uint64_t prompt_sig = 0;
    bool prompt_indexed = false;

    // Astra 6.3 Patch 2B: earliest offset where equally good matches disagree.
    // 0 = no known disagreement; k > 0 = first differing continuation token.
    int32_t last_divergence = 0;

    void clear() {
        toks.clear();
        prev_same.clear();
        head4.clear();
        prompt_len = 0;
        prompt_sig = 0;
        prompt_indexed = false;
        last_divergence = 0;
    }

    // O(1) sampled content fingerprint: catches slot reuse, same-length prompt
    // replacement (including the middle of long prompts) and full reversal
    // without an O(N) memcmp on every decoded token.
    static uint64_t fingerprint(const int32_t* h, int32_t len) {
        uint64_t x = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { x ^= v; x *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(static_cast<uint32_t>(len)));
        if (len <= 0) return x;
        const int n = (len < 64) ? len : 64;
        for (int k = 0; k < n; ++k) {
            const int idx = (n <= 1) ? 0 : static_cast<int>((static_cast<int64_t>(k) * (len - 1)) / (n - 1));
            mix(static_cast<uint64_t>(static_cast<uint32_t>(h[idx])));
        }
        const int head = (len < 32) ? len : 32;
        for (int i = 0; i < head; ++i) mix(static_cast<uint64_t>(static_cast<uint32_t>(h[i])));
        const int tail0 = (len > 32) ? (len - 32) : 0;
        for (int i = tail0; i < len; ++i) mix(static_cast<uint64_t>(static_cast<uint32_t>(h[i])));
        // Fixed landmarks make any contiguous same-length replacement around the
        // middle / quarters visible without a full O(N) comparison.
        const int marks[7] = {len / 4, len / 2, (3 * len) / 4, len / 8, (3 * len) / 8,
                              (5 * len) / 8, (7 * len) / 8};
        for (int m : marks) {
            if (m >= 0 && m < len) mix(static_cast<uint64_t>(static_cast<uint32_t>(h[m])));
            if (m + 1 >= 0 && m + 1 < len) mix(static_cast<uint64_t>(static_cast<uint32_t>(h[m + 1])));
        }
        return x;
    }

    void index_range(const int32_t* h, int32_t start, int32_t end) {
        if (end <= start) return;
        toks.resize(end);
        prev_same.resize(end, -1);
        std::memcpy(toks.data() + start, h + start, static_cast<size_t>(end - start) * sizeof(int32_t));
        if (head4.bucket_count() < static_cast<size_t>(end)) {
            head4.reserve(static_cast<size_t>(end));
        }
        const int32_t i0 = std::max<int32_t>(gram-1, start);
        for (int32_t i = i0; i < end; ++i) {
            const uint64_t k = key(toks.data(),i);
            auto it = head4.find(k);
            if (it == head4.end()) {
                prev_same[i] = -1;
                head4.emplace(k, i);
            } else {
                prev_same[i] = it->second;
                it->second = i;
            }
        }
    }

    // Prompt-only mode: index the fixed prompt once per request and never index
    // generated tokens.  Slot reuse / prompt replacement (same length included)
    // rebuilds cleanly.
    void sync_prompt(const int32_t* h, int32_t plen) {
        const uint64_t sig = fingerprint(h, plen);
        if (prompt_indexed && prompt_len == plen && prompt_sig == sig &&
            static_cast<int32_t>(toks.size()) == plen) {
            return;
        }
        clear();
        index_range(h, 0, plen);
        prompt_len = plen;
        prompt_sig = sig;
        prompt_indexed = true;
    }

    // Full-history mode: append-only incremental indexing (kept working).
    void sync_history(const int32_t* h, int32_t len) {
        const int32_t cur = static_cast<int32_t>(toks.size());
        if (cur == len && cur > 0) {
            // Same-length history: detect replacement/reversal via fingerprint.
            if (fingerprint(h, len) != fingerprint(toks.data(), cur)) clear();
        } else if (cur > len) {
            clear();
        }
        const int32_t start = static_cast<int32_t>(toks.size());
        if (len > start) index_range(h, start, len);
    }
};

static SlotSam g_slots[kMaxSamSlots];

} // namespace

extern "C" {

void dual_sam_clear(int64_t /*handle_or_unused*/, int32_t slot) {
    if (slot >= 0 && slot < kMaxSamSlots) g_slots[slot].clear();
}

// Astra 6.3 Patch 2B: out-of-band disagreement hint for the last query on a slot.
// Returns 0 when no equally-good match diverged inside the first 31 copy tokens.
int32_t dual_sam_last_divergence(int64_t slot64) {
    const int32_t slot = static_cast<int32_t>(slot64);
    if (slot < 0 || slot >= kMaxSamSlots) return 0;
    return g_slots[slot].last_divergence;
}

int32_t dual_sam_query_and_update(
    int64_t slot64,
    const int32_t* hist,
    int32_t hist_len,
    int32_t min_match,
    int32_t max_match,
    int32_t req_k,
    int32_t flags,
    int32_t* out_draft,
    float* out_conf,
    DualSamQueryResult* out_res
) {
    if (out_res) {
        std::memset(out_res, 0, sizeof(DualSamQueryResult));
    }
    const int32_t slot = static_cast<int32_t>(slot64);
    if (slot < 0 || slot >= kMaxSamSlots || !hist || hist_len < 4 || req_k <= 0) return 0;

    SlotSam& s = g_slots[slot];
    // Anti-Loop Guard: when flags > 1, flags is prompt_len — restrict SAM matches
    // strictly to prompt tokens.  V7 WT16 adds flags < -1 = "auto" mode: index the
    // full history (prompt + generated) but still label prompt matches as source 0
    // and intra-generation self-copies as source 1.  This lets warm code edits keep
    // their wide prompt-copy ramp while cold code earns right-sized intra-gen copies.
    const bool auto_mode = (flags < -1);
    const int32_t prompt_len_auto = auto_mode ? -flags : 0;
    const int32_t limit_pos = auto_mode ? (hist_len - 1)
                              : ((flags > 1) ? std::min(hist_len - 1, flags) : (hist_len - 1));
    // V8: Always maintain append-only incremental history index (zero O(N) rebuilds when
    // toggling between prompt-only flags > 1 and code-regime auto_mode flags < -1!).
    const int gram=min_match==3 ? 3 : 4;
    if (s.gram!=gram) { s.clear(); s.gram=gram; }
    s.sync_history(hist, hist_len);
    s.last_divergence=0;

    const int32_t end_i = hist_len - 1;
    const uint64_t qk = s.key(hist,end_i);
    auto it = s.head4.find(qk);
    if (it == s.head4.end()) return 0;

    const int32_t cap_match = std::max(max_match, 64);
    int32_t best_ml = 0;
    int32_t best_pos = -1;
    int32_t best_avail = 0;
    int32_t match_cnt = 0;

    // Walk reverse chain from newest occurrence backward (cap scan at 512 hits for bounded <20 us worst-case latency;
    // cap skipped generated positions when flags > 1 prompt-only so pathological repeats stay O(1)).
    int32_t scanned = 0, skipped = 0;
    for (int32_t p = it->second; p >= gram-1 && scanned < 512 && skipped < 65536; p = s.prev_same[p]) {
        if (p >= limit_pos) { ++skipped; continue; }
        ++scanned;
        if (!s.equal(hist,p,end_i)) {
            continue;
        }
        int32_t ml = gram;
        while (ml < cap_match && (p - ml) >= 0 && (end_i - ml) >= 0 && hist[p - ml] == hist[end_i - ml]) {
            ++ml;
        }
        const int32_t avail = limit_pos - p - 1;
        if (avail < 1) continue;
        ++match_cnt;
        // Newest eligible short continuation wins. A strong literal still
        // takes precedence, with the old wide-copy tie break for edits.
        if (ml < std::max(min_match, gram)) continue;
        if (auto_mode && min_match>=3 && ml<8 && best_pos>=0) continue;
        if (ml > best_ml || (ml == best_ml && ((avail >= req_k && best_avail < req_k) || (avail >= req_k && p > best_pos)))) {
            best_ml = ml;
            best_pos = p;
            best_avail = avail;
        }
    }

    if (best_ml < std::max(min_match, gram) || best_pos < 0) return 0;

    // Astra 6.3 Patch 2B: multi-match disagreement cap.  When several suffix
    // matches are equally good but their continuations diverge at offset d < 31
    // (typically a renamed identifier), the engine can stop the first probe at
    // d+1 rows instead of spending a full 32/64-row bucket past the divergence.
    // This is an out-of-band hint only: the 32-byte ABI/result stays identical.
    s.last_divergence = 0;
    static const int s_disagree_cap = []() {
        const char* e = getenv("Q4_SAM_DISAGREE_CAP");
        return e ? atoi(e) : 1;
    }();
    if (s_disagree_cap > 0 && match_cnt > 1 && best_avail >= 2) {
        const int32_t lim = std::min({best_ml, 31, req_k, best_avail});
        int32_t scan2 = 0;
        for (int32_t p = it->second; p >= gram-1 && scan2 < 512; p = s.prev_same[p]) {
            if (p >= limit_pos) continue;
            ++scan2;
            if (!s.equal(hist,p,end_i)) {
                continue;
            }
            int32_t ml = gram;
            while (ml < cap_match && (p - ml) >= 0 && (end_i - ml) >= 0 && hist[p - ml] == hist[end_i - ml]) {
                ++ml;
            }
            if (ml < best_ml) continue;
            const int32_t p_avail = limit_pos - p - 1;
            if (p_avail < 1) continue;
            const int32_t cmplim = std::min(lim, p_avail);
            for (int32_t i = 0; i < cmplim; ++i) {
                if (hist[best_pos + 1 + i] != hist[p + 1 + i]) {
                    if (s.last_divergence == 0 || (i + 1) < s.last_divergence) s.last_divergence = i + 1;
                    break;
                }
            }
        }
    }

    const int32_t copy_n = std::min(req_k, best_avail);
    for (int32_t i = 0; i < copy_n; ++i) {
        out_draft[i] = hist[best_pos + 1 + i];
        if (out_conf) out_conf[i] = 1.0f;
    }
    if (out_res) {
        out_res->match_len = best_ml;
        out_res->match_cnt = std::max(1, match_cnt);
        out_res->source = auto_mode ? ((best_pos < prompt_len_auto) ? 0 : 1)
                                    : ((flags > 1 || best_pos < flags) ? 0 : 1);
        out_res->avail_len = best_avail;
        out_res->recommended_k = copy_n;
        out_res->est_accept = static_cast<float>(copy_n);
        out_res->p0_conf = 1.0f;
    }
    return best_ml;
}

} // extern "C"

// ============================================================================
// AS-1 Gen-2 (AS1-exp4 WIN): Zipf-PMI Draft-Prefix Probe Whole-Draft Extension
//
// The speculative step skips past most repeated blocks, so a raw anchor rarely
// lands on one.  Instead we take the drafter's own DSpark-16 draft prefix as
// the query suffix and search the committed exact 4-gram reverse chains for a
// homologous occurrence; the committed tokens after that occurrence are the
// continuation tail.  When the whole draft prefix is validated (u >= base_K)
// the tail is appended.  The engine only ever consumes these tokens through the
// untouched target verifier (point-mass q=1.0), so 0-TV exactness is preserved.
// ============================================================================
namespace {

static constexpr int kZipfMaxSlots = 64;
static constexpr int kZipfVocab    = 248320; // Q4Plan::VOCAB_SIZE

static inline uint64_t zipf_mix(uint64_t h, uint32_t v) {
    h ^= static_cast<uint64_t>(v);
    h *= 1099511628211ULL;
    return h;
}
static inline uint64_t zipf_h4(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = 14695981039346656037ULL;
    h = zipf_mix(h, static_cast<uint32_t>(a));
    h = zipf_mix(h, static_cast<uint32_t>(b));
    h = zipf_mix(h, static_cast<uint32_t>(c));
    h = zipf_mix(h, static_cast<uint32_t>(d));
    return h;
}

struct ZipfPmiParams {
    float gamma;
    float probe_pmi;
    int   scan_cap;
    int   probe_max_u;
    int   probe_min_back;

    static ZipfPmiParams load() {
        ZipfPmiParams p{};
        auto fenv = [](const char* n, float d) { const char* e = getenv(n); return e ? static_cast<float>(atof(e)) : d; };
        auto ienv = [](const char* n, int d)   { const char* e = getenv(n); return e ? atoi(e) : d; };
        p.gamma          = fenv("Q4_ZIPF_GAMMA", 0.08f);
        p.probe_pmi      = fenv("Q4_ZIPF_PROBE_PMI", 80.0f);
        p.scan_cap       = ienv("Q4_ZIPF_SCAN", 192);
        p.probe_max_u    = ienv("Q4_ZIPF_PROBE_MAX_U", 16);
        p.probe_min_back = ienv("Q4_ZIPF_PROBE_MIN_BACK", 2);
        if (p.scan_cap < 4) p.scan_cap = 4;
        return p;
    }
};

struct ZipfSlot {
    std::vector<int32_t>  tok;
    std::vector<int32_t>  prev4;     // reverse chain: previous end index with same exact 4-gram
    std::unordered_map<uint64_t, int32_t> head4;
    std::vector<uint32_t> freq;      // token frequency in the current request history (Zipf proxy)
    size_t   indexed = 0;
    uint32_t total   = 0;

    void clear() {
        tok.clear();
        prev4.clear();
        head4.clear();
        freq.assign(kZipfVocab, 0u);
        indexed = 0;
        total = 0;
    }

    void ingest(const int32_t* h, int32_t len) {
        const size_t n = static_cast<size_t>(len);
        if (n <= indexed) return;
        if (freq.empty()) freq.assign(kZipfVocab, 0u);
        tok.resize(n);
        prev4.resize(n, -1);
        if (head4.bucket_count() < n) head4.reserve(n * 2);
        for (size_t i = indexed; i < n; ++i) {
            const int32_t t = h[i];
            tok[i] = t;
            ++total;
            if (t >= 0 && t < kZipfVocab) ++freq[static_cast<size_t>(t)];
            if (i >= 3) {
                const uint64_t k4 = zipf_h4(h[i - 3], h[i - 2], h[i - 1], h[i]);
                auto it = head4.find(k4);
                if (it == head4.end()) {
                    prev4[i] = -1;
                    head4.emplace(k4, static_cast<int32_t>(i));
                } else {
                    prev4[i] = it->second;
                    it->second = static_cast<int32_t>(i);
                }
            }
        }
        indexed = n;
    }

    double self_bits(int32_t t) const {
        uint32_t f = 1;
        if (t >= 0 && t < kZipfVocab) {
            const uint32_t x = freq[static_cast<size_t>(t)];
            if (x > 0) f = x;
        }
        return std::log2(1.0 + static_cast<double>(total) / static_cast<double>(f));
    }

    // Draft-prefix probe: the speculative step advances past most repeats, so the anchor
    // rarely lands on one.  Use the drafter's own draft prefix as the query suffix and
    // search the committed reverse chains for a homologous occurrence; the committed
    // tokens after that occurrence are the continuation tail.
    int32_t probe(const int32_t* h, int32_t len, const int32_t* d, int32_t dlen,
                  int32_t prompt_len, int32_t max_tail, int32_t min_ml,
                  int32_t* out_tail, const ZipfPmiParams& P, ZipfPmiHit& hit) {
        hit = ZipfPmiHit{};
        const int n = len;
        if (n < 6 || dlen < 2 || max_tail < 1 || out_tail == nullptr) return 0;
        if (min_ml < 4) min_ml = 4;
        auto ctok = [&](int j) -> int32_t { return (j < n) ? h[j] : d[j - n]; };

        struct PCand { int u=-1, ml=0, pos=-1, avail=0, tail=0; double pmi=0, raw=0, score=-1e30; } best;
        bool have = false;
        const int maxu = std::min({dlen, P.probe_max_u, 16});
        int examined = 0;
        for (int u = 1; u <= maxu; ++u) {
            const int qend = n - 1 + u;
            if (qend < 4) continue;
            const uint64_t qk = zipf_h4(ctok(qend - 3), ctok(qend - 2), ctok(qend - 1), ctok(qend));
            auto it = head4.find(qk);
            if (it == head4.end()) continue;
            int scanned = 0;
            for (int32_t p = it->second; p >= 3 && p <= n - 2 && scanned < P.scan_cap;
                 p = prev4[static_cast<size_t>(p)]) {
                ++scanned;
                if (h[p] != ctok(qend) || h[p - 1] != ctok(qend - 1) ||
                    h[p - 2] != ctok(qend - 2) || h[p - 3] != ctok(qend - 3)) continue;
                int ml = 4;
                const int ml_cap = std::min(64, qend + 1);
                while (ml < ml_cap && (p - ml) >= 0 && (qend - ml) >= 0 &&
                       h[p - ml] == ctok(qend - ml)) {
                    ++ml;
                }
                if (ml < u + 1) continue;   // must validate the live anchor, not just draft tokens
                if (ml < u + 1 + P.probe_min_back) continue; // require committed back-context beyond the anchor
                if (ml < min_ml) continue;
                if (p >= qend - ml + 1) continue; // self-overlapping occurrence
                const int avail = n - 1 - p;      // committed continuation tokens after p
                if (avail < 1) continue;
                double pm = 0.0;
                for (int i = 0; i < ml; ++i) pm += self_bits(ctok(qend - i));
                const double dt = static_cast<double>(qend - p);
                const double rec = std::pow(1.0 + dt / 64.0, -static_cast<double>(P.gamma));
                const double pmi = pm * rec;
                if (pmi < static_cast<double>(P.probe_pmi)) continue;
                ++examined;
                const int tl = std::min(avail, max_tail);
                const double score = 1000.0 * ml + 32.0 * u + std::min(avail, 32) + 0.01 * pmi;
                if (!have || score > best.score) {
                    best.u = u; best.ml = ml; best.pos = p; best.avail = avail;
                    best.tail = tl; best.pmi = pmi; best.raw = pm; best.score = score;
                    have = true;
                }
            }
        }
        if (!have) return 0;
        hit.match_len = best.ml;
        hit.avail_len = best.avail;
        hit.pos = best.pos;
        hit.source = (best.pos < prompt_len) ? 0 : 1;
        hit.tier = 4; // draft-prefix probe continuation
        hit.gapped = 0;
        hit.prefix_keep = best.u;
        hit.tail_len = best.tail;
        hit.match_cnt = examined;
        hit.pmi_bits = static_cast<float>(best.pmi);
        hit.pmi_raw = static_cast<float>(best.raw);
        hit.est_accept = static_cast<float>(best.tail);
        for (int i = 0; i < best.tail; ++i) out_tail[i] = h[best.pos + 1 + i];
        return best.u;
    }
};

ZipfSlot g_zipf_slots[kZipfMaxSlots];

} // namespace

extern "C" {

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
    ZipfPmiHit* out_hit
) {
    if (out_hit) std::memset(out_hit, 0, sizeof(ZipfPmiHit));
    const int32_t s = static_cast<int32_t>(slot);
    if (s < 0 || s >= kZipfMaxSlots || !hist || !draft || hist_len < 6 || draft_len < 2 || max_tail <= 0) return 0;
    static const ZipfPmiParams P = ZipfPmiParams::load();
    ZipfSlot& z = g_zipf_slots[s];
    z.ingest(hist, hist_len);
    ZipfPmiHit hit{};
    const int32_t ret = z.probe(hist, hist_len, draft, draft_len, prompt_len, max_tail, min_ml, out_tail, P, hit);
    static const int ztrace = []() { const char* e = getenv("Q4_ZIPF_TRACE"); return e ? atoi(e) : 0; }();
    if (ztrace > 0 && hit.tier > 0) {
        fprintf(stderr, "[zipf-probe] ret=%d n=%d u=%d ml=%d avail=%d tail=%d pmi=%.1f src=%d\n",
                ret, hist_len, hit.prefix_keep, hit.match_len, hit.avail_len, hit.tail_len,
                hit.pmi_bits, hit.source);
    }
    if (out_hit) *out_hit = hit;
    return ret;
}

void zipf_pmi_intra_clear(int64_t slot) {
    const int32_t s = static_cast<int32_t>(slot);
    static const int ztrace_clear = []() { const char* e = getenv("Q4_ZIPF_TRACE"); return e ? atoi(e) : 0; }();
    if (ztrace_clear > 0) fprintf(stderr, "[zipf] clear slot=%d\n", s);
    if (s >= 0 && s < kZipfMaxSlots) g_zipf_slots[s].clear();
}

} // extern "C"

// ============================================================================
// V7 WT1 — De-Bruijn Template-SAM + Cold-Start Universal Corpus SAM
//
//  * Exact corpus index: literal 4..12-gram -> continuation run.
//  * Template corpus index: identifier-normalized 5..12-gram -> continuation.
//  * Live intra-generation template index: O(delta) append-only normalized
//    suffix map; continuation read directly from the normalized history.
//
// Identifier-like vocab tokens are normalized to per-scope first-use slots
// SLOT_BASE + k (k in 0..15).  Scope resets on { } def class lambda.
// All proposals are verified by the untouched target model (0-TV).
// ============================================================================
#include "template_sam.h"
#include "slot_sam_v3.h"
#include <functional>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace {

static constexpr int   kTsamMinN = 5;
static constexpr int   kTsamMaxN = 12;
static constexpr int   kTsamExactMinN = 4;
static constexpr int   kTsamMaxRun = 64;   // intra continuation run cap
static constexpr int   kTsamMaxSlots = 64;

struct TsamValue {
    uint32_t cont_off;   // u32 index into pool
    uint16_t run_len;    // stored continuation length
    uint8_t  unique;     // 1 = single observed winner
    uint8_t  flags;
    uint32_t count;      // observed vote count
    uint16_t pad0;
    uint16_t pad1;
};
static_assert(sizeof(TsamValue) == 16, "TsamValue must be 16 bytes");

struct TsamHeader {
    char     magic[8];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t n_scope_reset;
    uint32_t slot_base;
    uint32_t max_slots;
    uint32_t flags;
    uint64_t class_off;
    uint64_t scope_off;
    uint64_t exact_keys_off;
    uint64_t exact_vals_off;
    uint64_t tmpl_keys_off;
    uint64_t tmpl_vals_off;
    uint64_t pool_off;
    uint64_t pool_tokens;
    uint64_t exact_buckets;
    uint64_t tmpl_buckets;
    uint64_t exact_count;
    uint64_t tmpl_count;
    uint64_t exact_pool_off;
    uint64_t exact_pool_tokens;
    uint64_t tmpl_pool_off;
    uint64_t tmpl_pool_tokens;
    uint64_t reserved[4];
};
static_assert(sizeof(TsamHeader) == 192, "TsamHeader must be 192 bytes");

struct TsamCorpus {
    const uint8_t*          base = nullptr;
    size_t                  bytes = 0;
    TsamHeader              h{};
    const uint8_t*          classes = nullptr;
    const uint8_t*          scope_flag = nullptr;
    std::vector<uint8_t>    scope_owned;
    const uint64_t*         exact_keys = nullptr;
    const TsamValue*        exact_vals = nullptr;
    const uint64_t*         tmpl_keys = nullptr;
    const TsamValue*        tmpl_vals = nullptr;
    const int32_t*          pool = nullptr;
    uint64_t                exact_mask = 0;
    uint64_t                tmpl_mask = 0;
    bool                    loaded = false;
};
static TsamCorpus g_corpus;

// SPDX-License-Identifier: Apache-2.0
// Slot-SAM v3 is selected only by an explicit .ssam3 corpus. As in v2 the
// engine owns a slot exclusively and loads the corpus before workers start.
static slot_sam::Corpus g_slot_corpus;
static slot_sam::Session g_slot_sessions[kTsamMaxSlots];
static bool slot_enabled() { return !g_slot_corpus.tape.code.empty(); }
static int slot_propose(int64_t slot, const int32_t* history, int n,
                        const int32_t* draft, int keep, int cap, int min_ctx,
                        int32_t* out, TemplateSamHit* hit) {
    if (slot < 0 || slot >= kTsamMaxSlots || keep < 0 || keep > 16) return 0;
    // The anchor consumes one row. The engine selects its verification cap.
    // W11 direct anchor queries can request up to 63 ordinary BPE tokens.
    // Legacy callers and prefix-extension probes retain their previous cap.
    static const bool wide=[] {
        const char* v=std::getenv("Q4_W11_SAM_GRAPH_GRAFT");
        return v && std::atoi(v)==1;
    }();
    auto h = g_slot_sessions[slot].query(g_slot_corpus, history, n, draft, keep,
                                         min_ctx, out, std::min(cap, wide && !keep ? 63 : 47-keep));
    if (hit && h.run) {
        hit->match_len = h.length;
        hit->pred_run = h.run;
        hit->avail_len = h.run;
        hit->source = h.source;
        hit->unique = h.unique;
        hit->matched_pos = h.pos;
        hit->count = h.count;
        hit->prefix_keep = keep;
        hit->confidence = h.unique ? 1.f : std::min(1.f,h.count*0.25f);
    }
    return h.run;
}

static inline uint64_t tsam_hash(const int32_t* t, int n) {
    // Must exactly match tools/build_universal_template_sam.py polynomial hash.
    uint64_t h = 0;
    for (int i = 0; i < n; ++i)
        h = h * 1000003ULL + static_cast<uint64_t>(static_cast<uint32_t>(t[i]) + 1u);
    return h ? h : 1ULL;
}

static inline int tsam_probe(const uint64_t* keys, const TsamValue* vals,
                             uint64_t mask, uint64_t key, TsamValue* out) {
    uint64_t i = key & mask;
    for (uint64_t step = 0; step <= mask; ++step) {
        const uint64_t k = keys[i];
        if (k == 0) return 0;
        if (k == key) { *out = vals[i]; return 1; }
        i = (i + 1) & mask;
    }
    return 0;
}

struct TemplateSlot {
    std::vector<int32_t> raw;
    std::vector<int32_t> norm;
    size_t indexed = 0;
    std::unordered_map<int32_t, int32_t> id_to_slot;
    int32_t slot_to_id[TSAM_MAX_SLOTS];
    int32_t next_slot = 0;
    std::unordered_map<uint64_t, int32_t> intra; // key -> first continuation index

    TemplateSlot() { reset_binder(); }

    void reset_binder() {
        id_to_slot.clear();
        next_slot = 0;
        for (int i = 0; i < TSAM_MAX_SLOTS; ++i) slot_to_id[i] = -1;
    }

    void clear() {
        raw.clear();
        norm.clear();
        indexed = 0;
        intra.clear();
        reset_binder();
    }

    int32_t normalize(int32_t t) {
        auto it = id_to_slot.find(t);
        if (it != id_to_slot.end()) return TSAM_SLOT_BASE + it->second;
        if (next_slot < TSAM_MAX_SLOTS) {
            const int32_t s = next_slot++;
            id_to_slot.emplace(t, s);
            slot_to_id[s] = t;
            return TSAM_SLOT_BASE + s;
        }
        return TSAM_OVERFLOW_SLOT;
    }

    void ingest(const int32_t* h, int32_t len) {
        const size_t n = static_cast<size_t>(len);
        bool rebuild = false;
        if (n < raw.size()) rebuild = true;
        if (!rebuild && !raw.empty()) {
            const size_t tail = std::min<size_t>(raw.size(), 64);
            const size_t off = raw.size() - tail;
            if (std::memcmp(raw.data() + off, h + off, tail * sizeof(int32_t)) != 0)
                rebuild = true;
        }
        if (rebuild) clear();
        if (n <= raw.size()) return;

        raw.resize(n);
        std::memcpy(raw.data() + indexed, h + indexed,
                    (n - indexed) * sizeof(int32_t));
        if (intra.bucket_count() < n) intra.reserve(n * 2);
        norm.resize(n);

        for (size_t i = indexed; i < n; ++i) {
            const int32_t t = h[i];
            const bool reset = (t >= 0 && t < static_cast<int32_t>(g_corpus.h.vocab_size) &&
                                g_corpus.scope_flag && g_corpus.scope_flag[t]);
            int32_t nt = t;
            if (!reset && t >= 0 && t < static_cast<int32_t>(g_corpus.h.vocab_size) &&
                g_corpus.classes && g_corpus.classes[t] == 1) {
                nt = normalize(t);
            }
            norm[i] = nt;
            for (int k = kTsamMinN; k <= kTsamMaxN; ++k) {
                if (static_cast<int>(i) < k) continue;
                const uint64_t key = tsam_hash(norm.data() + i - k, k);
                intra[key] = static_cast<int32_t>(i);
            }
            if (reset) reset_binder();
        }
        indexed = n;
    }

    int rebind(const int32_t* cont, int len, int max_run, bool templ,
               int32_t* out) {
        int n = 0;
        for (int i = 0; i < len && n < max_run; ++i) {
            int32_t t = cont[i];
            if (templ && t >= TSAM_SLOT_BASE) {
                const int32_t s = t - TSAM_SLOT_BASE;
                if (s < 0 || s >= TSAM_MAX_SLOTS) break;
                t = slot_to_id[s];
                if (t < 0) break;
            }
            out[n++] = t;
            const bool reset = (t >= 0 && t < static_cast<int32_t>(g_corpus.h.vocab_size) &&
                                g_corpus.scope_flag && g_corpus.scope_flag[t]);
            if (reset) break;
        }
        return n;
    }
};

TemplateSlot g_tsam_slots[kTsamMaxSlots];

static bool tsam_load(const char* path) {
    if (!path || !*path) return false;
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(TsamHeader))) {
        ::close(fd);
        return false;
    }
    void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;

    TsamCorpus c;
    c.base = static_cast<const uint8_t*>(p);
    c.bytes = static_cast<size_t>(st.st_size);
    std::memcpy(&c.h, c.base, sizeof(TsamHeader));
    if (std::memcmp(c.h.magic, "Q4TSAM1", 7) != 0 || c.h.version != TSAM_VERSION ||
        c.h.exact_buckets == 0 || c.h.tmpl_buckets == 0 ||
        (c.h.exact_buckets & (c.h.exact_buckets - 1)) != 0 ||
        (c.h.tmpl_buckets & (c.h.tmpl_buckets - 1)) != 0) {
        ::munmap(p, c.bytes);
        return false;
    }
    auto in_range = [&](uint64_t off, uint64_t len) {
        return off <= c.bytes && len <= c.bytes - off;
    };
    if (!in_range(c.h.class_off, c.h.vocab_size) ||
        !in_range(c.h.scope_off, static_cast<uint64_t>(c.h.n_scope_reset) * 4ull) ||
        !in_range(c.h.exact_keys_off, c.h.exact_buckets * 8ull) ||
        !in_range(c.h.exact_vals_off, c.h.exact_buckets * sizeof(TsamValue)) ||
        !in_range(c.h.tmpl_keys_off, c.h.tmpl_buckets * 8ull) ||
        !in_range(c.h.tmpl_vals_off, c.h.tmpl_buckets * sizeof(TsamValue)) ||
        !in_range(c.h.pool_off, c.h.pool_tokens * 4ull)) {
        ::munmap(p, c.bytes);
        return false;
    }
    c.classes = c.base + c.h.class_off;
    c.exact_keys = reinterpret_cast<const uint64_t*>(c.base + c.h.exact_keys_off);
    c.exact_vals = reinterpret_cast<const TsamValue*>(c.base + c.h.exact_vals_off);
    c.tmpl_keys = reinterpret_cast<const uint64_t*>(c.base + c.h.tmpl_keys_off);
    c.tmpl_vals = reinterpret_cast<const TsamValue*>(c.base + c.h.tmpl_vals_off);
    c.pool = reinterpret_cast<const int32_t*>(c.base + c.h.pool_off);
    c.exact_mask = c.h.exact_buckets - 1;
    c.tmpl_mask = c.h.tmpl_buckets - 1;
    c.scope_owned.assign(c.h.vocab_size, 0);
    const uint32_t* scope_ids = reinterpret_cast<const uint32_t*>(c.base + c.h.scope_off);
    for (uint32_t i = 0; i < c.h.n_scope_reset; ++i) {
        if (scope_ids[i] < c.h.vocab_size) c.scope_owned[scope_ids[i]] = 1;
    }
    c.scope_flag = c.scope_owned.data();
    c.loaded = true;

    if (g_corpus.base) ::munmap(const_cast<uint8_t*>(g_corpus.base), g_corpus.bytes);
    g_corpus = std::move(c);
    return true;
}

} // namespace

extern "C" {

int32_t template_sam_load_corpus(const char* path) {
    if (path && std::strlen(path) >= 14 && !std::strcmp(path + std::strlen(path) - 14, "tiktoken.model")) {
        if (!g_slot_corpus.init_from_tiktoken(path)) return -1;
        for (auto& s : g_slot_sessions) s = slot_sam::Session{};
        fprintf(stderr, "[slot-sam] initialized live zero-corpus BPE vocab (%zu tokens) from %s\n",
                g_slot_corpus.vocab.text.size(), path);
        return 0;
    }
    if (path && std::strlen(path) >= 6 && !std::strcmp(path + std::strlen(path)-6, ".ssam3")) {
        if (!g_slot_corpus.load(path)) return -1;
        for (auto& s : g_slot_sessions) s = slot_sam::Session{};
        fprintf(stderr,"[slot-sam] loaded %zu events from %s\n",g_slot_corpus.tape.code.size(),path);
        return 0;
    }
    const bool ok = tsam_load(path);
    if (ok && slot_enabled()) {
        g_slot_corpus = slot_sam::Corpus{};
        for (auto& s : g_slot_sessions) s = slot_sam::Session{};
        for (auto& s : g_tsam_slots) s.clear();
    }
    fprintf(stderr, "[template-sam] corpus %s: %s (exact=%llu tmpl=%llu buckets=%llu/%llu)\n",
            path ? path : "(null)", ok ? "loaded" : "FAILED",
            static_cast<unsigned long long>(g_corpus.h.exact_count),
            static_cast<unsigned long long>(g_corpus.h.tmpl_count),
            static_cast<unsigned long long>(g_corpus.h.exact_buckets),
            static_cast<unsigned long long>(g_corpus.h.tmpl_buckets));
    return ok ? 0 : -1;
}

int32_t template_sam_corpus_loaded(void) {
    return g_corpus.loaded || slot_enabled() ? 1 : 0;
}

int32_t template_sam_query_and_update(
    int64_t slot64,
    const int32_t* hist,
    int32_t hist_len,
    int32_t prompt_len,
    int32_t max_run,
    int32_t min_ctx,
    int32_t* out_draft,
    TemplateSamHit* out_hit
) {
    (void)prompt_len;
    if (out_hit) std::memset(out_hit, 0, sizeof(TemplateSamHit));
    if (slot_enabled())
        return slot_propose(slot64,hist,hist_len,nullptr,0,max_run,min_ctx,out_draft,out_hit);
    const int32_t s = static_cast<int32_t>(slot64);
    if (s < 0 || s >= kTsamMaxSlots || !hist || hist_len < 2 || !out_draft || max_run <= 0)
        return 0;
    TemplateSlot& st = g_tsam_slots[s];
    st.ingest(hist, hist_len);
    if (min_ctx < kTsamMinN) min_ctx = kTsamMinN;

    struct Cand {
        int ml = 0;
        int run = 0;
        int src = 0;        // 0 corpus, 1 intra
        int templ = 1;      // normalized template continuation
        int unique = 0;
        int count = 0;
        int pos = -1;
        const int32_t* cont = nullptr;
        int cont_len = 0;
        int pool_off = 0;
        double score = -1e30;
    } best;

    auto consider = [&](Cand c) {
        if (c.cont_len <= 0) return;
        c.score = 1000.0 * c.ml + 24.0 * c.run + (c.unique ? 24.0 : 0.0) +
                  (c.src == 1 ? 8.0 : 0.0) + (c.templ && c.ml >= 6 ? 16.0 : 0.0) +
                  std::min(8.0, std::log2(1.0 + static_cast<double>(c.count)));
        if (c.score > best.score) best = c;
    };

    if (g_corpus.loaded) {
        // Template corpus: 12..5-gram over normalized history.
        for (int n = std::min(kTsamMaxN, hist_len); n >= min_ctx; --n) {
            const int32_t* q = st.norm.data() + hist_len - n;
            const uint64_t key = tsam_hash(q, n);
            TsamValue v{};
            if (tsam_probe(g_corpus.tmpl_keys, g_corpus.tmpl_vals, g_corpus.tmpl_mask, key, &v) &&
                v.run_len > 0 && v.cont_off + v.run_len <= g_corpus.h.pool_tokens) {
                Cand c;
                c.ml = n; c.run = v.run_len; c.src = 0; c.templ = 1;
                c.unique = v.unique; c.count = static_cast<int>(v.count);
                c.cont = g_corpus.pool + v.cont_off; c.cont_len = v.run_len;
                c.pool_off = static_cast<int>(v.cont_off);
                consider(c);
            }
        }
        // Exact corpus: 12..4-gram over raw history.
        for (int n = std::min(kTsamMaxN, hist_len); n >= kTsamExactMinN; --n) {
            const int32_t* q = hist + hist_len - n;
            const uint64_t key = tsam_hash(q, n);
            TsamValue v{};
            if (tsam_probe(g_corpus.exact_keys, g_corpus.exact_vals, g_corpus.exact_mask, key, &v) &&
                v.run_len > 0 && v.cont_off + v.run_len <= g_corpus.h.pool_tokens) {
                Cand c;
                c.ml = n; c.run = v.run_len; c.src = 0; c.templ = 0;
                c.unique = v.unique; c.count = static_cast<int>(v.count);
                c.cont = g_corpus.pool + v.cont_off; c.cont_len = v.run_len;
                c.pool_off = static_cast<int>(v.cont_off);
                consider(c);
            }
        }
    }

    // Live intra-generation template: 12..5-gram over normalized history.
    for (int n = std::min(kTsamMaxN, hist_len); n >= min_ctx; --n) {
        const int32_t* q = st.norm.data() + hist_len - n;
        const uint64_t key = tsam_hash(q, n);
        auto it = st.intra.find(key);
        if (it == st.intra.end()) continue;
        const int pos = it->second;             // first continuation index
        if (pos < 0 || pos > hist_len - n - 1 || pos >= hist_len) continue; // no self/predict-suffix overlap
        Cand c;
        c.ml = n; c.run = std::min(kTsamMaxRun, hist_len - pos);
        c.src = 1; c.templ = 1; c.unique = 0; c.count = 1; c.pos = pos;
        c.cont = st.norm.data() + pos; c.cont_len = c.run;
        consider(c);
    }

    if (best.cont_len <= 0) return 0;
    const int rebound = st.rebind(best.cont, best.cont_len, max_run, best.templ != 0, out_draft);
    if (rebound <= 0) return 0;
    if (out_hit) {
        out_hit->match_len = best.ml;
        out_hit->pred_run = best.run;
        out_hit->source = best.src;
        out_hit->unique = best.unique;
        out_hit->avail_len = rebound;
        out_hit->matched_pos = best.pos >= 0 ? best.pos : best.pool_off;
        out_hit->count = best.count;
        out_hit->confidence = static_cast<float>(std::min(1.0, static_cast<double>(best.count) / 4.0));
        if (best.unique) out_hit->confidence = 1.0f;
    }
    return rebound;
}

int32_t template_sam_probe(
    int64_t slot64,
    const int32_t* hist,
    int32_t hist_len,
    const int32_t* draft,
    int32_t draft_len,
    int32_t max_tail,
    int32_t min_ctx,
    int32_t* out_tail,
    TemplateSamHit* out_hit
) {
    if (out_hit) std::memset(out_hit, 0, sizeof(TemplateSamHit));
    if (slot_enabled())
        return draft_len > 0 ? slot_propose(slot64,hist,hist_len,draft,draft_len,max_tail,
                                            min_ctx,out_tail,out_hit) : 0;
    const int32_t s = static_cast<int32_t>(slot64);
    if (s < 0 || s >= kTsamMaxSlots || !hist || !draft || hist_len < 4 ||
        draft_len <= 0 || max_tail <= 0 || !out_tail) return 0;
    if (min_ctx < kTsamMinN) min_ctx = kTsamMinN;
    TemplateSlot& st = g_tsam_slots[s];
    st.ingest(hist, hist_len);

    // Temporary binder state after the committed history; draft tokens extend it.
    std::unordered_map<int32_t, int32_t> id2s = st.id_to_slot;
    int32_t s2id[TSAM_MAX_SLOTS];
    for (int i = 0; i < TSAM_MAX_SLOTS; ++i) s2id[i] = st.slot_to_id[i];
    int32_t next_slot = st.next_slot;
    auto tnorm = [&](int32_t t) -> int32_t {
        auto it = id2s.find(t);
        if (it != id2s.end()) return TSAM_SLOT_BASE + it->second;
        if (next_slot < TSAM_MAX_SLOTS) {
            const int32_t k = next_slot++;
            id2s.emplace(t, k);
            s2id[k] = t;
            return TSAM_SLOT_BASE + k;
        }
        return TSAM_OVERFLOW_SLOT;
    };

    struct Cand {
        int u = 0, n = 0, run = 0, src = 0, templ = 1, uniq = 0, cnt = 0, pos = -1;
        const int32_t* cont = nullptr;
        int cont_len = 0;
        int poff = 0;
        double score = -1e30;
    } best;

    auto consider = [&](Cand c) {
        if (c.cont_len <= 0) return;
        c.score = 100000.0 * c.u + 1000.0 * c.n + 10.0 * std::min(c.run, 64) +
                  (c.uniq ? 50.0 : 0.0) + (c.src == 1 ? 4.0 : 0.0) +
                  std::min(8.0, std::log2(1.0 + static_cast<double>(c.cnt)));
        if (c.score > best.score) best = c;
    };

    std::vector<int32_t> tail;
    tail.reserve(16);
    const int keep = std::min(hist_len, kTsamMaxN);
    for (int i = hist_len - keep; i < hist_len; ++i) tail.push_back(st.norm[i]);

    for (int u = 1; u <= draft_len; ++u) {
        const int32_t t = draft[u - 1];
        const bool reset = (t >= 0 && t < static_cast<int32_t>(g_corpus.h.vocab_size) &&
                            g_corpus.scope_flag && g_corpus.scope_flag[t]);
        int32_t nt = t;
        if (!reset && t >= 0 && t < static_cast<int32_t>(g_corpus.h.vocab_size) &&
            g_corpus.classes && g_corpus.classes[t] == 1) {
            nt = tnorm(t);
        }
        tail.push_back(nt);
        if (static_cast<int>(tail.size()) > kTsamMaxN)
            tail.erase(tail.begin(), tail.begin() + (tail.size() - kTsamMaxN));
        if (reset) {
            id2s.clear();
            next_slot = 0;
            for (int i = 0; i < TSAM_MAX_SLOTS; ++i) s2id[i] = -1;
        }
        const int Lq = hist_len + u;
        const int nloc = std::min<int>(kTsamMaxN, static_cast<int>(tail.size()));
        for (int n = nloc; n >= min_ctx; --n) {
            const int32_t* q = tail.data() + tail.size() - n;
            const uint64_t key = tsam_hash(q, n);
            if (g_corpus.loaded) {
                TsamValue v{};
                if (tsam_probe(g_corpus.tmpl_keys, g_corpus.tmpl_vals, g_corpus.tmpl_mask, key, &v) &&
                    v.run_len > 0 && v.cont_off + v.run_len <= g_corpus.h.pool_tokens) {
                    Cand c;
                    c.u = u; c.n = n; c.run = v.run_len; c.src = 0; c.templ = 1;
                    c.uniq = v.unique; c.cnt = static_cast<int>(v.count);
                    c.cont = g_corpus.pool + v.cont_off; c.cont_len = v.run_len;
                    c.poff = static_cast<int>(v.cont_off);
                    consider(c);
                }
            }
            auto it = st.intra.find(key);
            if (it == st.intra.end()) continue;
            const int pos = it->second;
            if (pos < 0 || pos >= hist_len || pos - n < 0) continue;
            const int hist_query_start = Lq - n;
            if (pos - 1 >= hist_query_start) continue;  // no overlap with query context
            Cand c;
            c.u = u; c.n = n; c.src = 1; c.templ = 1; c.uniq = 0; c.cnt = 1;
            c.pos = pos;
            c.run = std::min(kTsamMaxRun, hist_len - pos);
            c.cont = st.norm.data() + pos; c.cont_len = c.run;
            consider(c);
        }
    }

    if (best.cont_len <= 0) return 0;
    int rebound = 0;
    for (int i = 0; i < best.cont_len && rebound < max_tail; ++i) {
        int32_t t = best.cont[i];
        if (best.templ && t >= TSAM_SLOT_BASE) {
            const int32_t k = t - TSAM_SLOT_BASE;
            if (k < 0 || k >= TSAM_MAX_SLOTS) break;
            t = s2id[k];
            if (t < 0) break;
        }
        out_tail[rebound++] = t;
        const bool reset = (t >= 0 && t < static_cast<int32_t>(g_corpus.h.vocab_size) &&
                            g_corpus.scope_flag && g_corpus.scope_flag[t]);
        if (reset) break;
    }
    if (rebound <= 0) return 0;
    if (out_hit) {
        out_hit->match_len = best.n;
        out_hit->pred_run = best.run;
        out_hit->source = best.src;
        out_hit->unique = best.uniq;
        out_hit->avail_len = rebound;
        out_hit->matched_pos = best.pos >= 0 ? best.pos : best.poff;
        out_hit->count = best.cnt;
        out_hit->confidence = static_cast<float>(std::min(1.0, static_cast<double>(best.cnt) / 4.0));
        if (best.uniq) out_hit->confidence = 1.0f;
        out_hit->prefix_keep = best.u;
    }
    return rebound;
}

void template_sam_clear(int64_t slot) {
    if (slot_enabled() && slot >= 0 && slot < kTsamMaxSlots)
        g_slot_sessions[slot] = slot_sam::Session{};
    const int32_t s = static_cast<int32_t>(slot);
    if (s >= 0 && s < kTsamMaxSlots) g_tsam_slots[s].clear();
}

} // extern "C"
