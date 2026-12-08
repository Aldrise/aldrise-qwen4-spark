// ALDRISE Engine — Lock-Free Prompt-Bounded Dual-SAM v2.1 (0-TV Suffix Continuation Drafter)
// Exact 32-byte DualSamQueryResult C ABI match with q4_core_kernels.cuh; supports all 64 batch slots
// and uses an exact intrusive 4-gram reverse chain (zero 64-entry bucket eviction on 64K..1M repositories).
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <algorithm>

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
    std::vector<int32_t> toks;
    // Intrusive reverse chain: head4[hash] -> newest end index i; prev_same[i] -> previous index with same 4-gram hash (-1 = end).
    // Zero bucket-cap eviction across 64K..1M token repositories, O(delta) append!
    std::vector<int32_t> prev_same;
    std::unordered_map<uint64_t, int32_t> head4;

    void clear() {
        toks.clear();
        prev_same.clear();
        head4.clear();
    }

    void sync_history(const int32_t* h, int32_t len) {
        const int32_t cur = static_cast<int32_t>(toks.size());
        bool is_prefix = (cur <= len);
        if (is_prefix && cur > 0) {
            if (std::memcmp(toks.data(), h, static_cast<size_t>(cur) * sizeof(int32_t)) != 0) {
                is_prefix = false;
            }
        }
        if (!is_prefix) {
            clear();
        }
        const int32_t start = static_cast<int32_t>(toks.size());
        if (len > start) {
            toks.resize(len);
            prev_same.resize(len, -1);
            std::memcpy(toks.data() + start, h + start, static_cast<size_t>(len - start) * sizeof(int32_t));
            if (head4.bucket_count() < static_cast<size_t>(len)) {
                head4.reserve(static_cast<size_t>(len));
            }
            const int32_t i0 = std::max<int32_t>(3, start);
            for (int32_t i = i0; i < len; ++i) {
                const uint64_t k = hash4(toks[i - 3], toks[i - 2], toks[i - 1], toks[i]);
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
    }
};

static SlotSam g_slots[kMaxSamSlots];

} // namespace

extern "C" {

void dual_sam_clear(int64_t /*handle_or_unused*/, int32_t slot) {
    if (slot >= 0 && slot < kMaxSamSlots) g_slots[slot].clear();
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
    s.sync_history(hist, hist_len);

    const int32_t end_i = hist_len - 1;
    // Anti-Loop Guard: when flags > 1, flags is prompt_len — restrict SAM matches strictly to prompt tokens!
    const int32_t limit_pos = (flags > 1) ? std::min(end_i, flags) : end_i;
    const uint64_t qk = hash4(hist[end_i - 3], hist[end_i - 2], hist[end_i - 1], hist[end_i]);
    auto it = s.head4.find(qk);
    if (it == s.head4.end()) return 0;

    const int32_t cap_match = std::max(max_match, 64);
    int32_t best_ml = 0;
    int32_t best_pos = -1;
    int32_t best_avail = 0;
    int32_t match_cnt = 0;

    // Walk reverse chain from newest occurrence backward (cap scan at 512 hits for bounded <20 us worst-case latency)
    int32_t scanned = 0;
    for (int32_t p = it->second; p >= 3 && scanned < 512; p = s.prev_same[p]) {
        if (p >= limit_pos) continue;
        ++scanned;
        if (hist[p] != hist[end_i] || hist[p - 1] != hist[end_i - 1] ||
            hist[p - 2] != hist[end_i - 2] || hist[p - 3] != hist[end_i - 3]) {
            continue;
        }
        int32_t ml = 4;
        while (ml < cap_match && (p - ml) >= 0 && (end_i - ml) >= 0 && hist[p - ml] == hist[end_i - ml]) {
            ++ml;
        }
        const int32_t avail = limit_pos - p - 1;
        if (avail < 1) continue;
        ++match_cnt;
        if (ml > best_ml || (ml == best_ml && ((avail >= req_k && best_avail < req_k) || (avail >= req_k && p > best_pos)))) {
            best_ml = ml;
            best_pos = p;
            best_avail = avail;
        }
    }

    if (best_ml < std::max(min_match, 4) || best_pos < 0) return 0;

    const int32_t copy_n = std::min(req_k, best_avail);
    for (int32_t i = 0; i < copy_n; ++i) {
        out_draft[i] = hist[best_pos + 1 + i];
        if (out_conf) out_conf[i] = 1.0f;
    }
    if (out_res) {
        out_res->match_len = best_ml;
        out_res->match_cnt = std::max(1, match_cnt);
        out_res->source = (flags > 1 || best_pos < flags) ? 0 : 1;
        out_res->avail_len = best_avail;
        out_res->recommended_k = copy_n;
        out_res->est_accept = static_cast<float>(copy_n);
        out_res->p0_conf = 1.0f;
    }
    return best_ml;
}

} // extern "C"
