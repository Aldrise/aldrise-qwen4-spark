// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstddef>

namespace q4_eng {

constexpr int kPrefixBlockRows = 64;

// Allocation and preflight use the same rounded upper bound. The extra
// scratch is capacity only, never permission to exceed a batch's row budget.
inline int prefill_scratch_rows(int batch, bool disagg, int chunk, int macro_cap,
                                bool auto_chunk, int ctx, int spec_cap, int hard_cap) {
    const int auto_cap = auto_chunk ? (ctx >= 16384 ? 16384 : ctx >= 8192 ? 8192 : 4096) : 0;
    const int floor = disagg || batch >= 4 ? 8192 : 1024;
    const int rows = std::min(hard_cap, std::max({floor, batch * 16, spec_cap, macro_cap,
                                                  auto_cap, chunk == 4096 ? 4352 : chunk}));
    return std::min(hard_cap, ((rows + 511) / 512) * 512);
}

// Return the end of a contiguous pack of whole prompts. An oversize
// singleton is handled by the regular chunked single-slot prefill path.
template<class Slots>
inline std::size_t prefill_pack_end(const Slots& slots, std::size_t first, int budget) {
    std::size_t end = first;
    while (end < slots.size()) {
        const auto n = slots[end]->prompt_ids.size();
        if (n > static_cast<std::size_t>(budget)) break;
        budget -= static_cast<int>(n);
        ++end;
    }
    return end == first ? first + 1 : end;
}

// Both chunk planning and draft KV retention stop at the first pending snapshot.
inline int prefill_next_boundary(int off, int P, int sys_snap, int prompt_snap,
                                 int stride_snap, bool snapshots) {
    if (!snapshots) return P;
    int bound = P;
    for (int snap : {sys_snap, prompt_snap, stride_snap})
        if (snap > off) bound = std::min(bound, snap);
    return bound;
}

// If later chunks refill the entire rolling window before that boundary,
// keep only the pins actually present in this chunk. Otherwise the store
// trims a full chunk to its pins and last (ring - pins) rows.
inline int prefill_draft_rows(int pos, int chunk, int remaining, int ring, int pins) {
    if (remaining < ring - pins) return chunk;
    return std::min(chunk, std::max(0, pins - pos));
}

// One flattened tensor may contain several independent pin/tail windows.
// Capture every row in that case and let each slot's ring store trim it.
struct PrefillTapWindow { int first_tail, pins; };
inline PrefillTapWindow prefill_tap_window(int rows, int ring, int pins, bool full) {
    if (full || rows <= ring) return {0, 0};
    return {rows - (ring - pins), pins};
}

// Target K and V, complete four-token QSA groups, and int32 token IDs.
// Dimensions come from the rank plan, with at most 1M input rows.
inline std::size_t prefix_archive_kv_bytes(std::size_t pos, std::size_t layers,
                                           std::size_t kv_width, bool bf16, bool qsa_bf16) {
    const std::size_t kv = 2 * pos * kv_width * (bf16 ? 2u : 1u);
    const std::size_t qsa = (pos / 4) * (qsa_bf16 ? 256u : 72u);
    return (kv + qsa) * layers + pos * 4;
}

// Reserve space before staging any host arrays. An entry that cannot fit
// by itself must leave the existing LRU intact.
template<class Slots, class Recycle>
inline bool prefix_archive_make_room(Slots& slots, int pos, std::size_t incoming,
                                     std::size_t budget, std::size_t limit, Recycle recycle) {
    if (incoming > budget || !limit) return false;
    // Coalesce tiny utility sessions. Longer openings may represent
    // different branches. Retain them under the same count and byte caps.
    static constexpr int utility_rows = 2 * kPrefixBlockRows;
    if (pos <= utility_rows) {
        for (auto& s : slots) if (s.saved_pos <= utility_rows) recycle(s);
        slots.erase(std::remove_if(slots.begin(), slots.end(),
                                  [](const auto& s) { return s.saved_pos <= utility_rows; }), slots.end());
    }
    std::size_t used = 0;
    for (const auto& s : slots) used += s.total_bytes;
    while (slots.size() >= limit || used > budget - incoming) {
        used -= slots.front().total_bytes;
        recycle(slots.front());
        slots.erase(slots.begin());
    }
    return true;
}

template<class Slots>
inline bool prefix_archive_make_room(Slots& slots, int pos, std::size_t incoming,
                                     std::size_t budget, std::size_t limit) {
    return prefix_archive_make_room(slots, pos, incoming, budget, limit, [](auto&){});
}

// The first limit belongs to the physical kernels. The second is a
// request-level decision made once, after restoring a matching prefix.
constexpr int kWidePrefillRows = 2048;
constexpr int kLongUncachedRows = 8192;
constexpr int kArDirectProfile = 6; // Distinguish AR from a one-row prompt tail in the graph cache.
struct Rc19PrefillPlan {
    const bool large;
    explicit Rc19PrefillPlan(int uncached) : large(uncached >= kLongUncachedRows) {}
    int rows(int off, int end, int cap) const {
        const int span = end - off;
        if (!large) return std::min({cap, span, kPrefixBlockRows - off % kPrefixBlockRows});
        // Keep even a one-token remainder on MXF4. Rebalance the last
        // two launches, aligning the first for the packed 128-row path.
        if (span <= cap) return span;
        if (span - cap < kWidePrefillRows)
            return (span - kWidePrefillRows) & ~127;
        return cap;
    }
};
inline bool rc19_fp8_dense(bool all_fp8, int rows, bool direct, int profile) {
    return all_fp8 || rows > 32 || (direct && profile != kArDirectProfile);
}

// Keep an evicted buffer only if its excess capacity fits beside the other
// entries. Growing a nonempty vector with resize() can silently double it.
template<class Buffer>
inline void fit_archive_buffer(Buffer& buf, std::size_t need, std::size_t& spare) {
    if (buf.capacity() < need || (buf.capacity()-need)*sizeof(typename Buffer::value_type) > spare)
        Buffer().swap(buf);
    buf.resize(need);
    spare -= (buf.capacity()-need)*sizeof(typename Buffer::value_type);
}

} // namespace q4_eng
