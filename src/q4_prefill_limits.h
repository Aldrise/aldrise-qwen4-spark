// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>

namespace q4_prefill {

// Keep preflight and allocation identical, including padding for tiled GEMMs.
inline int scratch_rows(int chunk, int macro, int max_ctx, bool automatic,
                        int batch, bool disagg, int spec_rows, int max_rows) {
    const int automatic_rows = automatic ? (max_ctx >= 16384 ? 16384 : max_ctx >= 8192 ? 8192 : 4096) : 0;
    const int floor = disagg || batch >= 4 ? 8192 : 1024;
    const int rows = std::max({chunk, macro, automatic_rows, floor, spec_rows, batch * 16});
    return std::min(max_rows, (std::min(rows, max_rows) + 511) & ~511);
}

inline int step_limit(int scratch, int chunk) {
    return std::min(scratch, chunk);
}

// Pack only whole prompts. If the first prompt exceeds the budget it goes to
// the regular single-slot chunker, which carries its position across steps.
template<class Iter>
Iter next_pack_end(Iter first, Iter end, int budget) {
    Iter it = first;
    for (; it != end; ++it) {
        const auto rows = (*it)->prompt_ids.size();
        if (rows > static_cast<std::size_t>(budget)) break;
        budget -= static_cast<int>(rows);
    }
    return it == first && first != end ? first + 1 : it;
}

struct TapWindow {
    int min_row;
    int sink_rows;
};

// A ragged batch represents several independent rings. Pruning it to the
// suffix of a single ring would leave the first slots' tap features stale.
inline TapWindow tap_window(int rows, int capacity, int pins, bool keep_all) {
    if (keep_all || rows <= capacity) return {0, 0};
    return {rows - (capacity - pins), pins};
}

} // namespace q4_prefill
