// ALDRISE Engine — Lock-Free Prompt-Bounded Dual-SAM v2.1 (0-TV Suffix Continuation Drafter)
// Exact 32-byte DualSamQueryResult C ABI match with q4_core_kernels.cuh; supports all 64 batch slots
// and uses an exact intrusive 4-gram reverse chain (zero 64-entry bucket eviction on 64K..1M repositories).
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <climits>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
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

// ============================================================================
// Opt-in Format-Aware Shadow-View Suffix Matching (Q4_SAM_JSON_SHADOW=0 default)
//
// When generating JSON-escaped tool-call arguments or unified diffs from raw
// prompt code, exact token IDs diverge due to escape sequences (\n, \", \t, \\)
// or line prefixes (+ / space). This shadow view lazily transforms the prompt
// tail ONCE per request ONLY after the generated tail exhibits an active JSON
// escape or diff trigger (0.00 ms overhead on prose/thinking/normal code).
// All proposed continuations remain 100% 0-TV exact via the target verifier.
// ============================================================================
static constexpr int32_t kShadowMaxVocab = 248000; // ordinary BPE IDs (< chat controls)

struct ShadowBpeVocab {
    bool loaded = false;
    std::vector<std::string> id_to_bytes;
    std::vector<uint8_t>     tok_flags;
    // tok_flags bits:
    //   0x01: contains raw '\n'
    //   0x02: contains in-token JSON escape (\n, \t, \r, \", \\)
    //   0x04: ends with '\\'
    //   0x08: starts with 'n', 't', 'r', '"', or '\\'
    //   0x10: contains unified-diff marker ("\n+", "\n-", "@@ ", "+++ ", "--- ")
    //   0x20: starts with '+' or '-'
    //   0x40: ends with '\n'
    std::unordered_map<std::string, int32_t> bytes_to_id;
    int32_t byte_to_id[256];

    ShadowBpeVocab() {
        for (int i = 0; i < 256; ++i) byte_to_id[i] = -1;
    }

    static bool decode_b64(const std::string& in, std::string& out) {
        static const int8_t T[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        out.clear();
        uint32_t val = 0;
        int bits = -8;
        for (unsigned char ch : in) {
            const int8_t d = T[ch];
            if (d == -1) return false;
            if (d == -2) break;
            val = (val << 6) | static_cast<uint32_t>(d);
            bits += 6;
            if (bits >= 0) {
                out.push_back(static_cast<char>((val >> bits) & 0xFFu));
                bits -= 8;
            }
        }
        return true;
    }

    static uint8_t classify_token_bytes(const std::string& s) {
        if (s.empty()) return 0u;
        uint8_t fl = 0u;
        if (s.find('\n') != std::string::npos) fl |= 0x01u;
        if (s.back() == '\\') fl |= 0x04u;
        if (s.back() == '\n') fl |= 0x40u;
        const char c0 = s.front();
        if (c0 == 'n' || c0 == 't' || c0 == 'r' || c0 == '"' || c0 == '\\') fl |= 0x08u;
        if (c0 == '+' || c0 == '-') fl |= 0x20u;
        for (size_t i = 0; i + 1 < s.size(); ++i) {
            if (s[i] == '\\') {
                const char nx = s[i + 1];
                if (nx == 'n' || nx == 't' || nx == 'r' || nx == '"' || nx == '\\') {
                    fl |= 0x02u;
                    break;
                }
            }
        }
        if (s.find("\n+") != std::string::npos || s.find("\n-") != std::string::npos ||
            s.find("@@ ") != std::string::npos || s.find("+++ ") != std::string::npos ||
            s.find("--- ") != std::string::npos) {
            fl |= 0x10u;
        }
        return fl;
    }

    bool load_tiktoken(const char* path) {
        if (!path || !*path) return false;
        std::ifstream f(path);
        if (!f.is_open()) return false;

        std::vector<std::string> tmp_bytes(static_cast<size_t>(kShadowMaxVocab));
        std::vector<uint8_t> tmp_flags(static_cast<size_t>(kShadowMaxVocab), 0u);
        std::unordered_map<std::string, int32_t> tmp_b2i;
        tmp_b2i.reserve(static_cast<size_t>(kShadowMaxVocab) * 2);
        int32_t tmp_byte[256];
        for (int i = 0; i < 256; ++i) tmp_byte[i] = -1;

        std::string b64, tok;
        int32_t id = -1, max_id = -1;
        int32_t count = 0;
        while (f >> b64 >> id) {
            if (id < 0 || id >= kShadowMaxVocab) continue;
            if (!decode_b64(b64, tok) || tok.empty() || tok.size() > 512) continue;
            tmp_bytes[static_cast<size_t>(id)] = tok;
            tmp_flags[static_cast<size_t>(id)] = classify_token_bytes(tok);
            auto it = tmp_b2i.find(tok);
            if (it == tmp_b2i.end() || id < it->second) tmp_b2i[tok] = id;
            if (tok.size() == 1) {
                const unsigned char b = static_cast<unsigned char>(tok[0]);
                if (tmp_byte[b] < 0 || id < tmp_byte[b]) tmp_byte[b] = id;
            }
            if (id > max_id) max_id = id;
            ++count;
        }
        if (count < 1000 || max_id < 0) return false;
        tmp_bytes.resize(static_cast<size_t>(max_id + 1));
        tmp_flags.resize(static_cast<size_t>(max_id + 1));
        id_to_bytes = std::move(tmp_bytes);
        tok_flags = std::move(tmp_flags);
        bytes_to_id = std::move(tmp_b2i);
        for (int i = 0; i < 256; ++i) byte_to_id[i] = tmp_byte[i];
        loaded = true;
        return true;
    }

    static inline size_t utf8_step(const char* s, size_t n, size_t i) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80) return 1;
        if ((b0 & 0xE0) == 0xC0 && i + 1 < n) return 2;
        if ((b0 & 0xF0) == 0xE0 && i + 2 < n) return 3;
        if ((b0 & 0xF8) == 0xF0 && i + 3 < n) return 4;
        return 1;
    }

    static inline bool is_letter_byte(unsigned char b) {
        return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b >= 0x80;
    }
    static inline bool is_digit_byte(unsigned char b) {
        return b >= '0' && b <= '9';
    }
    static inline bool is_space_byte(unsigned char b) {
        return b == ' ' || (b >= 9 && b <= 13);
    }
    static inline bool is_punct_byte(unsigned char b) {
        return b < 0x80 && !is_space_byte(b) && !is_letter_byte(b) && !is_digit_byte(b);
    }

    // Qwen4 tiktoken pre-tokenization pattern:
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
    //   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    static size_t match_piece(const char* s, size_t n, size_t i) {
        if (i >= n) return 0;
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        const size_t l0 = utf8_step(s, n, i);

        // Alt 1: contractions
        if (b0 == '\'' && i + 1 < n) {
            const char c1 = s[i + 1];
            if (c1 == 's' || c1 == 'S' || c1 == 't' || c1 == 'T' ||
                c1 == 'm' || c1 == 'M' || c1 == 'd' || c1 == 'D') return 2;
            if (i + 2 < n) {
                const char c2 = s[i + 2];
                if (((c1 == 'r' || c1 == 'R' || c1 == 'v' || c1 == 'V') && (c2 == 'e' || c2 == 'E')) ||
                    ((c1 == 'l' || c1 == 'L') && (c2 == 'l' || c2 == 'L'))) return 3;
            }
        }

        // Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_letter_byte(b0)) {
            size_t j = i + l0;
            while (j < n && is_letter_byte(static_cast<unsigned char>(s[j]))) {
                j += utf8_step(s, n, j);
            }
            return j - i;
        }
        if (b0 != '\r' && b0 != '\n' && !is_digit_byte(b0) && i + l0 < n &&
            is_letter_byte(static_cast<unsigned char>(s[i + l0]))) {
            size_t j = i + l0 + utf8_step(s, n, i + l0);
            while (j < n && is_letter_byte(static_cast<unsigned char>(s[j]))) {
                j += utf8_step(s, n, j);
            }
            return j - i;
        }

        // Alt 3: \p{N} (single digit)
        if (is_digit_byte(b0)) return 1;

        // Alt 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t p = i;
            bool ok = false;
            if (b0 == ' ' && i + 1 < n && is_punct_byte(static_cast<unsigned char>(s[i + 1]))) {
                p = i + 1;
                ok = true;
            } else if (is_punct_byte(b0)) {
                ok = true;
            }
            if (ok) {
                size_t j = p;
                while (j < n && is_punct_byte(static_cast<unsigned char>(s[j]))) ++j;
                while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
                return j - i;
            }
        }

        // Alt 5..7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if (is_space_byte(b0)) {
            size_t j = i;
            size_t last_crlf = static_cast<size_t>(-1);
            size_t last_sp = i;
            while (j < n && is_space_byte(static_cast<unsigned char>(s[j]))) {
                if (s[j] == '\r' || s[j] == '\n') last_crlf = j;
                last_sp = j;
                ++j;
            }
            if (last_crlf != static_cast<size_t>(-1)) {
                size_t e = last_crlf;
                while (e < n && (s[e] == '\r' || s[e] == '\n')) ++e;
                return e - i;
            }
            if (j >= n) return j - i;
            if (last_sp > i) return last_sp - i;
            return j - i;
        }
        return l0;
    }

    void encode_piece(const char* p, size_t len, std::vector<int32_t>& out,
                      std::unordered_map<std::string, std::vector<int32_t>>& memo) const {
        if (len == 0) return;
        std::string key(p, len);
        auto it_v = bytes_to_id.find(key);
        if (it_v != bytes_to_id.end()) {
            out.push_back(it_v->second);
            return;
        }
        if (len == 1) {
            const int32_t b = byte_to_id[static_cast<unsigned char>(p[0])];
            if (b >= 0) out.push_back(b);
            return;
        }
        auto it_m = memo.find(key);
        if (it_m != memo.end()) {
            out.insert(out.end(), it_m->second.begin(), it_m->second.end());
            return;
        }
        std::vector<int32_t> piece_ids;
        size_t off = 0;
        while (off < len) {
            const size_t chunk = std::min<size_t>(len - off, 256);
            const char* cp = p + off;
            std::vector<std::pair<size_t, int32_t>> parts;
            parts.reserve(chunk + 1);
            auto pair_rank = [&](size_t a_start, size_t b_end) -> int32_t {
                auto it = bytes_to_id.find(std::string(cp + a_start, b_end - a_start));
                return (it != bytes_to_id.end()) ? it->second : INT32_MAX;
            };
            for (size_t i = 0; i < chunk; ++i) {
                const int32_t r = (i + 1 < chunk) ? pair_rank(i, i + 2) : INT32_MAX;
                parts.emplace_back(i, r);
            }
            parts.emplace_back(chunk, INT32_MAX);
            while (parts.size() > 2) {
                int32_t best_r = INT32_MAX;
                size_t best_i = 0;
                const size_t n_pairs = parts.size() - 2;
                for (size_t i = 0; i < n_pairs; ++i) {
                    if (parts[i].second < best_r) {
                        best_r = parts[i].second;
                        best_i = i;
                    }
                }
                if (best_r == INT32_MAX) break;
                parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
                if (best_i + 2 < parts.size()) {
                    parts[best_i].second = pair_rank(parts[best_i].first, parts[best_i + 2].first);
                } else {
                    parts[best_i].second = INT32_MAX;
                }
                if (best_i > 0) {
                    parts[best_i - 1].second = pair_rank(parts[best_i - 1].first, parts[best_i + 1].first);
                }
            }
            for (size_t i = 0; i + 1 < parts.size(); ++i) {
                const size_t s0 = parts[i].first;
                const size_t s1 = parts[i + 1].first;
                auto it = bytes_to_id.find(std::string(cp + s0, s1 - s0));
                if (it != bytes_to_id.end()) {
                    piece_ids.push_back(it->second);
                } else {
                    for (size_t b = s0; b < s1; ++b) {
                        const int32_t bid = byte_to_id[static_cast<unsigned char>(cp[b])];
                        if (bid >= 0) piece_ids.push_back(bid);
                    }
                }
            }
            off += chunk;
        }
        if (memo.size() < 32768) memo.emplace(std::move(key), piece_ids);
        out.insert(out.end(), piece_ids.begin(), piece_ids.end());
    }

    void encode_text(const std::string& text, std::vector<int32_t>& out,
                     std::unordered_map<std::string, std::vector<int32_t>>& memo) const {
        const char* s = text.data();
        const size_t n = text.size();
        size_t i = 0;
        while (i < n) {
            size_t step = match_piece(s, n, i);
            if (step == 0) step = 1;
            encode_piece(s + i, step, out, memo);
            i += step;
        }
    }
};

static ShadowBpeVocab g_shadow_vocab;

static std::string shadow_json_escape_text(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 8 + 16);
    for (unsigned char c : raw) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

static std::string shadow_prefix_lines_text(const std::string& raw, char prefix) {
    std::string out;
    out.reserve(raw.size() + raw.size() / 16 + 16);
    bool at_line_start = true;
    for (char c : raw) {
        if (at_line_start) {
            out.push_back(prefix);
            at_line_start = false;
        }
        out.push_back(c);
        if (c == '\n') at_line_start = true;
    }
    return out;
}

// Fast (<50 ns) generated-tail detector for JSON-escaped strings and unified diffs.
static inline void detect_shadow_triggers(
    const ShadowBpeVocab& vocab,
    const int32_t* hist,
    int32_t hist_len,
    int32_t prompt_len,
    int mode,
    bool& want_json,
    bool& want_diff
) {
    want_json = false;
    want_diff = false;
    if (!vocab.loaded || mode <= 0 || hist_len <= prompt_len) return;
    const int32_t n_vocab = static_cast<int32_t>(vocab.tok_flags.size());
    const int32_t lo = std::max<int32_t>(prompt_len, hist_len - 64);
    const int32_t diff_lo = std::max<int32_t>(prompt_len, hist_len - 24);
    bool json_stopped = false;
    for (int32_t i = hist_len - 1; i >= lo; --i) {
        const int32_t t = hist[i];
        if (t < 0 || t >= n_vocab) {
            json_stopped = true;
            if (mode < 2 || want_diff || i < diff_lo) break;
            continue;
        }
        const uint8_t fl = vocab.tok_flags[static_cast<size_t>(t)];
        if (!json_stopped && !want_json) {
            if (i + 1 < hist_len) {
                const int32_t tn = hist[i + 1];
                if (tn >= 0 && tn < n_vocab && (fl & 0x04u) &&
                    (vocab.tok_flags[static_cast<size_t>(tn)] & 0x08u)) {
                    want_json = true;
                }
            }
            if (!want_json && (fl & 0x02u)) {
                if (!(fl & 0x01u)) {
                    want_json = true;
                } else {
                    const std::string& s = vocab.id_to_bytes[static_cast<size_t>(t)];
                    const size_t nl = s.rfind('\n');
                    size_t esc = std::string::npos;
                    for (size_t k = 0; k + 1 < s.size(); ++k) {
                        if (s[k] == '\\') {
                            const char nx = s[k + 1];
                            if (nx == 'n' || nx == 't' || nx == 'r' || nx == '"' || nx == '\\') esc = k;
                        }
                    }
                    if (esc != std::string::npos && (nl == std::string::npos || esc > nl)) {
                        want_json = true;
                    } else {
                        json_stopped = true;
                    }
                }
            } else if (!want_json && (fl & 0x01u)) {
                // Raw '\n' is illegal inside RFC 8259 JSON strings -> not in a JSON string value.
                json_stopped = true;
            }
        }
        if (mode >= 2 && !want_diff && i >= diff_lo) {
            if (fl & 0x10u) {
                want_diff = true;
            } else if (i + 1 < hist_len && (fl & 0x40u)) {
                const int32_t tn = hist[i + 1];
                if (tn >= 0 && tn < n_vocab && (vocab.tok_flags[static_cast<size_t>(tn)] & 0x20u)) {
                    want_diff = true;
                }
            }
        }
        if ((want_json || json_stopped) && (mode < 2 || want_diff || i <= diff_lo)) break;
    }
}

struct ShadowSamView {
    std::vector<int32_t> toks; // transformed prompt views separated by -1 sentinels
    std::vector<int32_t> prev4;
    std::unordered_map<uint64_t, int32_t> head4;
    int32_t built_plen = 0;
    uint64_t built_sig = 0;
    bool built = false;

    void clear() {
        toks.clear();
        prev4.clear();
        head4.clear();
        built_plen = 0;
        built_sig = 0;
        built = false;
    }

    void index_tokens() {
        const int32_t n = static_cast<int32_t>(toks.size());
        prev4.assign(static_cast<size_t>(n), -1);
        head4.clear();
        if (n < 5) return;
        head4.reserve(static_cast<size_t>(n));
        for (int32_t i = 3; i < n; ++i) {
            if (toks[i] < 0 || toks[i - 1] < 0 || toks[i - 2] < 0 || toks[i - 3] < 0) continue;
            const uint64_t k = hash4(toks[i - 3], toks[i - 2], toks[i - 1], toks[i]);
            auto it = head4.find(k);
            if (it == head4.end()) {
                prev4[i] = -1;
                head4.emplace(k, i);
            } else {
                prev4[i] = it->second;
                it->second = i;
            }
        }
    }

    void ensure_built(const ShadowBpeVocab& vocab, const int32_t* hist, int32_t plen,
                      uint64_t sig, int32_t limit_toks, bool is_diff, int trace) {
        if (built && built_plen == plen && built_sig == sig) return;
        clear();
        built = true;
        built_plen = plen;
        built_sig = sig;
        if (!vocab.loaded || plen < 8) return;

        const int32_t n_vocab = static_cast<int32_t>(vocab.id_to_bytes.size());
        const int32_t start = (plen > limit_toks) ? (plen - limit_toks) : 0;
        std::unordered_map<std::string, std::vector<int32_t>> memo;
        memo.reserve(4096);
        toks.reserve(static_cast<size_t>(plen - start) * (is_diff ? 3ull : 2ull));

        // Decode contiguous ordinary-BPE segments split at control tokens (>= 248000).
        std::vector<std::string> segs;
        std::string cur;
        cur.reserve(4096);
        for (int32_t i = start; i < plen; ++i) {
            const int32_t t = hist[i];
            if (t < 0 || t >= n_vocab || vocab.id_to_bytes[static_cast<size_t>(t)].empty()) {
                if (cur.size() >= 16) segs.push_back(std::move(cur));
                cur.clear();
            } else {
                cur.append(vocab.id_to_bytes[static_cast<size_t>(t)]);
            }
        }
        if (cur.size() >= 16) segs.push_back(std::move(cur));

        for (const std::string& seg : segs) {
            if (!is_diff) {
                const std::string esc = shadow_json_escape_text(seg);
                vocab.encode_text(esc, toks, memo);
                toks.push_back(-1);
            } else {
                const std::string plus_v = shadow_prefix_lines_text(seg, '+');
                vocab.encode_text(plus_v, toks, memo);
                toks.push_back(-1);
                const std::string sp_v = shadow_prefix_lines_text(seg, ' ');
                vocab.encode_text(sp_v, toks, memo);
                toks.push_back(-1);
            }
        }
        index_tokens();
        if (trace > 0) {
            std::fprintf(stderr, "[dual-sam-shadow] built %s plen=%d slice=%d..%d segs=%zu shadow_toks=%zu\n",
                         is_diff ? "diff" : "json", plen, start, plen, segs.size(), toks.size());
        }
    }

    int32_t query(
        const int32_t* hist,
        int32_t hist_len,
        int32_t min_match,
        int32_t cap_match,
        int32_t req_k,
        bool check_disagree,
        int32_t* out_draft,
        float* out_conf,
        DualSamQueryResult* out_res,
        int32_t* out_div
    ) const {
        if (!built || toks.size() < 5 || hist_len < 4 || req_k <= 0) return 0;
        const int32_t end_i = hist_len - 1;
        const uint64_t qk = hash4(hist[end_i - 3], hist[end_i - 2], hist[end_i - 1], hist[end_i]);
        auto it = head4.find(qk);
        if (it == head4.end()) return 0;

        const int32_t n = static_cast<int32_t>(toks.size());
        const int32_t min_req = std::max<int32_t>(4, min_match);
        int32_t best_ml = 0;
        int32_t best_pos = -1;
        int32_t best_avail = 0;
        int32_t match_cnt = 0;

        auto forward_avail = [&](int32_t p) -> int32_t {
            int32_t av = 0;
            const int32_t lim = std::min<int32_t>(n - 1 - p, std::max<int32_t>(req_k, 160));
            while (av < lim) {
                const int32_t tk = toks[p + 1 + av];
                if (tk < 0 || tk >= kShadowMaxVocab) break;
                ++av;
            }
            return av;
        };

        int32_t scanned = 0;
        for (int32_t p = it->second; p >= 3 && scanned < 512; p = prev4[p]) {
            ++scanned;
            if (toks[p] != hist[end_i] || toks[p - 1] != hist[end_i - 1] ||
                toks[p - 2] != hist[end_i - 2] || toks[p - 3] != hist[end_i - 3]) continue;
            int32_t ml = 4;
            while (ml < cap_match && (p - ml) >= 0 && (end_i - ml) >= 0 &&
                   toks[p - ml] >= 0 && toks[p - ml] == hist[end_i - ml]) {
                ++ml;
            }
            const int32_t avail = forward_avail(p);
            if (avail < 1) continue;
            ++match_cnt;
            if (ml < min_req) continue;
            if (ml > best_ml || (ml == best_ml && ((avail >= req_k && best_avail < req_k) || (avail >= req_k && p > best_pos)))) {
                best_ml = ml;
                best_pos = p;
                best_avail = avail;
            }
        }
        if (best_ml < min_req || best_pos < 0) return 0;

        int32_t div = 0;
        if (check_disagree && match_cnt > 1 && best_avail >= 2) {
            const int32_t lim = std::min({best_ml, 31, req_k, best_avail});
            int32_t scan2 = 0;
            for (int32_t p = it->second; p >= 3 && scan2 < 512; p = prev4[p]) {
                ++scan2;
                if (toks[p] != hist[end_i] || toks[p - 1] != hist[end_i - 1] ||
                    toks[p - 2] != hist[end_i - 2] || toks[p - 3] != hist[end_i - 3]) continue;
                int32_t ml = 4;
                while (ml < cap_match && (p - ml) >= 0 && (end_i - ml) >= 0 &&
                       toks[p - ml] >= 0 && toks[p - ml] == hist[end_i - ml]) {
                    ++ml;
                }
                if (ml < best_ml) continue;
                const int32_t p_avail = forward_avail(p);
                if (p_avail < 1) continue;
                const int32_t cmplim = std::min(lim, p_avail);
                for (int32_t i = 0; i < cmplim; ++i) {
                    if (toks[best_pos + 1 + i] != toks[p + 1 + i]) {
                        if (div == 0 || (i + 1) < div) div = i + 1;
                        break;
                    }
                }
            }
        }

        const int32_t copy_n = std::min(req_k, best_avail);
        if (out_draft) {
            for (int32_t i = 0; i < copy_n; ++i) {
                out_draft[i] = toks[best_pos + 1 + i];
                if (out_conf) out_conf[i] = 1.0f;
            }
        }
        if (out_res) {
            out_res->match_len = best_ml;
            out_res->match_cnt = std::max(1, match_cnt);
            out_res->source = 0; // prompt-derived shadow view
            out_res->avail_len = best_avail;
            out_res->recommended_k = copy_n;
            out_res->est_accept = static_cast<float>(copy_n);
            out_res->p0_conf = 1.0f;
        }
        if (out_div) *out_div = div;
        return best_ml;
    }
};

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

    // Opt-in format-aware prompt shadow views (lazy, built only when triggered).
    ShadowSamView json_shadow;
    ShadowSamView diff_shadow;

    void clear() {
        toks.clear();
        prev_same.clear();
        head4.clear();
        prompt_len = 0;
        prompt_sig = 0;
        prompt_indexed = false;
        last_divergence = 0;
        json_shadow.clear();
        diff_shadow.clear();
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

int32_t dual_sam_load_vocab(const char* tiktoken_path) {
    if (!tiktoken_path || !*tiktoken_path) return -1;
    if (!g_shadow_vocab.load_tiktoken(tiktoken_path)) return -1;
    std::fprintf(stderr, "[dual-sam-shadow] loaded BPE vocab (%zu tokens) from %s\n",
                 g_shadow_vocab.id_to_bytes.size(), tiktoken_path);
    return 0;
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

    const int32_t cap_match = std::max(max_match, 64);
    int32_t best_ml = 0;
    int32_t best_pos = -1;
    int32_t best_avail = 0;
    int32_t match_cnt = 0;

    if (it != s.head4.end()) {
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
    }

    static const int s_disagree_cap = []() {
        const char* e = getenv("Q4_SAM_DISAGREE_CAP");
        return e ? atoi(e) : 1;
    }();
    static const int s_shadow_mode = []() {
        const char* e = getenv("Q4_SAM_JSON_SHADOW");
        return e ? atoi(e) : 0; // 0 = OFF (default), 1 = JSON-escaped, 2 = JSON + unified diff
    }();
    static const int s_shadow_min_match = []() {
        const char* e = getenv("Q4_SAM_SHADOW_MIN_MATCH");
        const int v = e ? atoi(e) : 6;
        return std::max(4, std::min(32, v));
    }();
    static const int s_shadow_limit = []() {
        const char* e = getenv("Q4_SAM_SHADOW_LIMIT");
        const int v = e ? atoi(e) : 16384;
        return std::max(1024, std::min(32768, v));
    }();
    static const int s_shadow_trace = []() {
        const char* e = getenv("Q4_SAM_SHADOW_TRACE");
        return e ? atoi(e) : 0;
    }();

    // Opt-in Format-Aware JSON-Escaped / Unified-Diff Shadow-View fallback.
    // Fires ONLY when Q4_SAM_JSON_SHADOW > 0 and the generated tail exhibits an active
    // JSON escape or diff line-prefix trigger (<50 ns L1 flag scan; zero build on prose/code).
    // Allowed to override a shorter single-line exact match (or one whose continuation would
    // emit a raw '\n' inside a JSON string) whenever the shadow view finds a strictly stronger match.
    if (s_shadow_mode > 0) {
        if (!g_shadow_vocab.loaded) {
            static bool s_env_vocab_tried = false;
            if (!s_env_vocab_tried) {
                s_env_vocab_tried = true;
                const char* vp = getenv("Q4_SAM_SHADOW_VOCAB");
                if (vp && *vp) dual_sam_load_vocab(vp);
            }
        }
        const int32_t plen_eff = auto_mode ? std::min(hist_len, prompt_len_auto)
                                           : ((flags > 1) ? std::min(hist_len, flags) : 0);
        if (g_shadow_vocab.loaded && plen_eff >= 16 && hist_len > plen_eff) {
            bool want_json = false, want_diff = false;
            detect_shadow_triggers(g_shadow_vocab, hist, hist_len, plen_eff, s_shadow_mode, want_json, want_diff);
            if (want_json || want_diff) {
                const uint64_t psig = SlotSam::fingerprint(hist, plen_eff);
                bool exact_has_raw_nl = false;
                if (want_json && best_pos >= 0 && best_avail > 0) {
                    const int32_t n_vocab = static_cast<int32_t>(g_shadow_vocab.tok_flags.size());
                    const int32_t chk = std::min<int32_t>(best_avail, std::min<int32_t>(req_k, 16));
                    for (int32_t i = 0; i < chk; ++i) {
                        const int32_t tk = hist[best_pos + 1 + i];
                        if (tk >= 0 && tk < n_vocab && (g_shadow_vocab.tok_flags[static_cast<size_t>(tk)] & 0x01u)) {
                            exact_has_raw_nl = true;
                            break;
                        }
                    }
                }
                const int32_t base_min = std::max(min_match, s_shadow_min_match);
                const int32_t json_req = exact_has_raw_nl ? base_min : std::max(base_min, best_ml + 1);
                const int32_t diff_req = std::max(base_min, best_ml + 1);
                int32_t sh_ml = 0;
                int32_t sh_div = 0;
                const char* sh_kind = nullptr;
                if (want_json) {
                    s.json_shadow.ensure_built(g_shadow_vocab, hist, plen_eff, psig, s_shadow_limit, false, s_shadow_trace);
                    sh_ml = s.json_shadow.query(hist, hist_len, json_req, cap_match, req_k,
                                                s_disagree_cap > 0, out_draft, out_conf, out_res, &sh_div);
                    if (sh_ml >= json_req) sh_kind = "json";
                }
                if (!sh_kind && want_diff) {
                    s.diff_shadow.ensure_built(g_shadow_vocab, hist, plen_eff, psig, s_shadow_limit, true, s_shadow_trace);
                    sh_ml = s.diff_shadow.query(hist, hist_len, diff_req, cap_match, req_k,
                                                s_disagree_cap > 0, out_draft, out_conf, out_res, &sh_div);
                    if (sh_ml >= diff_req) sh_kind = "diff";
                }
                if (sh_kind) {
                    s.last_divergence = sh_div;
                    if (s_shadow_trace > 0) {
                        std::fprintf(stderr, "[dual-sam-shadow] HIT kind=%s ctx=%d ml=%d exact_ml=%d avail=%d div=%d\n",
                                     sh_kind, hist_len, sh_ml, best_ml,
                                     out_res ? out_res->avail_len : 0, sh_div);
                    }
                    return sh_ml;
                }
            }
        }
    }

    if (best_ml < std::max(min_match, gram) || best_pos < 0) return 0;

    // Astra 6.3 Patch 2B: multi-match disagreement cap.  When several suffix
    // matches are equally good but their continuations diverge at offset d < 31
    // (typically a renamed identifier), the engine can stop the first probe at
    // d+1 rows instead of spending a full 32/64-row bucket past the divergence.
    // This is an out-of-band hint only: the 32-byte ABI/result stays identical.
    s.last_divergence = 0;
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
        if (!g_shadow_vocab.loaded) {
            const char* se = getenv("Q4_SAM_JSON_SHADOW");
            if (se && atoi(se) > 0) dual_sam_load_vocab(path);
        }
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
