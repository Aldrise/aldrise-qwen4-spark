// SPDX-License-Identifier: Apache-2.0
// V8 Unified Tokenizer-Derived Proposal Regime Tracker & Specialist Classifier.
// Parses Qwen4's tiktoken.model (<base64> <token_id>) directly in C++ at startup (~6 ms),
// providing identical prompt-tail + live-token regime tracking across CLI generate() and
// B1 continuous-batched server. Strictly affects PROPOSAL STRATEGY ONLY (never target
// weights, router policy, or sampling distribution -> 100% fixed-target 0-TV exact).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace q4_v8_regime {

static constexpr int kMaxVocab = 248320;

// Flag bits in tok_lut[id] (compatible with legacy 0x80/0x40/0x20/0x10 layout):
//   0x80 : contains "```" markdown code fence
//   0x40 : contains single '`' inline code backtick (without "```")
//   0x20 : contains '\n' newline
//   0x10 : strong code syntax / line-start raw-code token
//   0x08 : contains "\n\n" double newline
//   0x04 : leading multi-space / tab indentation ("  ", "    ", "\t")
//   0x02 : plain alphabetic prose word (no '_', digits, or code operators)
//   0x01 : code operator / punctuation (';', '{', '}', "::", "->", "==", "!=", "<=", ">=", "()", "[]")

inline bool decode_base64(const std::string& in, std::string& out) {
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
    for (unsigned char c : in) {
        int8_t d = T[c];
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

inline bool contains_sub(const std::string& s, const char* pat) {
    return s.find(pat) != std::string::npos;
}

inline bool starts_trimmed(const std::string& s, const char* kw) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    const size_t n = std::strlen(kw);
    if (s.size() - i < n) return false;
    if (std::memcmp(s.data() + i, kw, n) != 0) return false;
    if (i + n == s.size()) return true;
    const char nxt = s[i + n];
    const char last = kw[n - 1];
    const bool kw_word = (last >= 'a' && last <= 'z') || (last >= 'A' && last <= 'Z') || last == '_';
    if (!kw_word) return true;
    const bool nxt_word = (nxt >= 'a' && nxt <= 'z') || (nxt >= 'A' && nxt <= 'Z') ||
                          (nxt >= '0' && nxt <= '9') || nxt == '_';
    return !nxt_word;
}

struct TokenizerRegimeTable {
    std::vector<uint8_t> tok_lut;       // [kMaxVocab] regime flags
    std::vector<uint8_t> dom_mask;      // [kMaxVocab] bit0=cpp/sys, bit1=py, bit2=web/json, bit3=prose, bit4=strong_lang
    bool loaded = false;

    bool init_from_model_dir(const std::string& model_dir, std::string* out_tiktoken_path = nullptr) {
        const std::string path = model_dir + "/tiktoken.model";
        std::ifstream f(path);
        if (!f.is_open()) return false;
        if (out_tiktoken_path) *out_tiktoken_path = path;

        tok_lut.assign(kMaxVocab, 0u);
        dom_mask.assign(kMaxVocab, 0u);

        static const char* kRawCodeStarts[] = {
            "#include", "#pragma", "#define", "#ifndef", "#ifdef", "#endif",
            "template", "constexpr", "consteval", "namespace", "struct", "class",
            "inline", "static", "virtual", "explicit", "noexcept", "typedef", "using",
            "public:", "private:", "protected:", "std::", "uint64_t", "uint32_t",
            "int64_t", "int32_t", "size_t", "auto", "void", "bool", "return",
            "__global__", "__device__", "__host__", "__forceinline__",
            "def", "async", "import", "from", "elif", "except", "finally",
            "self.", "@dataclass", "@staticmethod", "@classmethod", "if __name__",
            "package", "func", "type", "chan", "defer", "go", "fallthrough",
            "fn", "pub", "impl", "trait", "mod", "crate", "let", "mut", "match",
            "function", "export", "interface", "const", "//", "/*", "*/"
        };

        int n_decoded = 0;
        std::string b64, tok;
        int id = -1;
        while (f >> b64 >> id) {
            if (id < 0 || id >= kMaxVocab) continue;
            if (!decode_base64(b64, tok) || tok.empty()) continue;
            ++n_decoded;

            uint8_t fl = 0u;
            if (contains_sub(tok, "```")) {
                fl |= 0x80u;
            } else if (tok.find('`') != std::string::npos) {
                fl |= 0x40u;
            }
            if (tok.find('\n') != std::string::npos) {
                fl |= 0x20u;
                if (contains_sub(tok, "\n\n") || contains_sub(tok, "\r\n\r\n")) fl |= 0x08u;
            }
            if (contains_sub(tok, "    ") || contains_sub(tok, "\n  ") || tok.find('\t') != std::string::npos) {
                fl |= 0x04u;
            }
            if (contains_sub(tok, "::") || contains_sub(tok, "->") || contains_sub(tok, "==") ||
                contains_sub(tok, "!=") || contains_sub(tok, "<=") || contains_sub(tok, ">=") ||
                contains_sub(tok, ":=") || contains_sub(tok, "=>") || contains_sub(tok, "();") ||
                tok.find('{') != std::string::npos || tok.find('}') != std::string::npos ||
                tok.find(';') != std::string::npos) {
                fl |= 0x01u;
            }
            for (const char* kw : kRawCodeStarts) {
                if (starts_trimmed(tok, kw)) { fl |= 0x10u; break; }
            }
            if ((fl & 0x04u) && (fl & 0x01u)) fl |= 0x10u;

            // Check plain alphabetic prose word (e.g. " The", "However", "In")
            bool has_alpha = false, all_prose_chars = true;
            for (size_t i = 0; i < tok.size(); ++i) {
                unsigned char c = static_cast<unsigned char>(tok[i]);
                if (i == 0 && c == ' ') continue;
                if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
                    has_alpha = true;
                } else if (c == '\'' || c == '-' || c == ',' || c == '.') {
                    // allowed in prose words
                } else {
                    all_prose_chars = false;
                    break;
                }
            }
            if (has_alpha && all_prose_chars && !(fl & 0xD5u)) fl |= 0x02u;
            tok_lut[id] = fl;

            // Specialist domain flags (unambiguous technical tokens)
            uint8_t dm = 0u;
            if (contains_sub(tok, "C++") || contains_sub(tok, "c++") || contains_sub(tok, "std::") ||
                contains_sub(tok, "#include") || contains_sub(tok, "constexpr") || contains_sub(tok, "template") ||
                contains_sub(tok, "nullptr") || contains_sub(tok, "uint64_t") || contains_sub(tok, "uint32_t") ||
                contains_sub(tok, "size_t") || contains_sub(tok, "noexcept") || contains_sub(tok, "__global__") ||
                contains_sub(tok, "CUDA") || contains_sub(tok, ".cpp") || contains_sub(tok, ".hpp") ||
                contains_sub(tok, "atomic") || contains_sub(tok, "mutex") || contains_sub(tok, "unique_ptr") ||
                contains_sub(tok, "vector<") || contains_sub(tok, "Rust") ||
                starts_trimmed(tok, "impl") || starts_trimmed(tok, "fn")) {
                dm |= 0x01u | 0x10u;
            }
            if (contains_sub(tok, "golang") || contains_sub(tok, "Golang") || contains_sub(tok, "goroutine") ||
                contains_sub(tok, ".go") || starts_trimmed(tok, "Go") || starts_trimmed(tok, "func") ||
                starts_trimmed(tok, "package") || starts_trimmed(tok, "chan") || starts_trimmed(tok, "defer")) {
                dm |= 0x20u | 0x10u;
            }
            if (contains_sub(tok, "Python") || contains_sub(tok, "python") || contains_sub(tok, "pytest") ||
                contains_sub(tok, "asyncio") || contains_sub(tok, "numpy") || contains_sub(tok, "torch") ||
                contains_sub(tok, "__init__") || contains_sub(tok, "self.") || contains_sub(tok, "dataclass") ||
                contains_sub(tok, ".py") || starts_trimmed(tok, "def") || starts_trimmed(tok, "elif") ||
                starts_trimmed(tok, "import")) {
                dm |= 0x02u | 0x10u;
            }
            if (contains_sub(tok, "JavaScript") || contains_sub(tok, "TypeScript") || contains_sub(tok, "Three.js") ||
                contains_sub(tok, "three.js") || contains_sub(tok, "WebGL") || contains_sub(tok, "React") ||
                contains_sub(tok, "<html") || contains_sub(tok, "<div") || contains_sub(tok, "<script") ||
                contains_sub(tok, "document.") || contains_sub(tok, "requestAnimationFrame") ||
                contains_sub(tok, "JSON") || contains_sub(tok, "json_schema") || contains_sub(tok, "tool_call")) {
                dm |= 0x04u | 0x10u;
            }
            if (contains_sub(tok, "essay") || contains_sub(tok, "poem") || contains_sub(tok, "story") ||
                contains_sub(tok, "philosoph") || contains_sub(tok, "histor") || contains_sub(tok, "literature")) {
                dm |= 0x08u;
            }
            dom_mask[id] = dm;
        }
        // Always ensure known Qwen4 fence token IDs carry 0x80 even if split weirdly
        if (52451 < kMaxVocab) tok_lut[52451] |= 0x80u;
        if (71093 < kMaxVocab) tok_lut[71093] |= 0x80u;
        loaded = (n_decoded >= 1000);
        return loaded;
    }

    // Returns 0=cpp/systems/rust, 1=py, 2=web/json, 3=prose, 4=go
    int classify_specialist(const std::vector<int32_t>& ids, int fallback_dom, bool has_go_slot = false) const {
        if (!loaded) return fallback_dom;
        int sc[5] = {0, 0, 0, 0, 0};
        int code_ops = 0;
        for (int32_t id : ids) {
            if (id < 0 || id >= kMaxVocab) continue;
            const uint8_t dm = dom_mask[id];
            const int w = (dm & 0x10u) ? 3 : 1;
            if (dm & 0x01u) sc[0] += w;
            if (dm & 0x02u) sc[1] += w;
            if (dm & 0x04u) sc[2] += w;
            if (dm & 0x08u) sc[3] += 1;
            if (dm & 0x20u) {
                if (has_go_slot) sc[4] += w;
                else             sc[0] += w;
            }
            const uint8_t fl = tok_lut[id];
            if (fl & (0x10u | 0x01u)) ++code_ops;
        }
        int best_code = -1, best_code_v = 0;
        for (int d : {0, 1, 2, 4}) {
            if (sc[d] > best_code_v) { best_code_v = sc[d]; best_code = d; }
        }
        if (best_code >= 0 && best_code_v >= 3 && best_code_v >= sc[3]) return best_code;
        if (best_code < 0 && code_ops >= 12) return 0; // raw C-family/systems code without explicit language name
        if (sc[3] >= 2 && best_code_v < 3 && code_ops < 8) return 3;
        return fallback_dom;
    }
};

// Shared proposal-only regime state used identically by CLI generate() and B1 server.
struct ProposalRegimeState {
    bool in_think = false;
    bool in_code_fence = false;
    bool in_inline_code = false;
    bool in_raw_code = false;
    bool at_line_start = true;
    int  blank_line_cnt = 0;
    int  backtick_run = 0;
    int  prose_streak = 0;
    int  ring_pos = 0;
    int  code_density_win = 0; // exact sum of rolling 16-token sig_ring
    uint8_t sig_ring[16] = {0};

    void clear_ring() {
        std::memset(sig_ring, 0, sizeof(sig_ring));
        ring_pos = 0;
        code_density_win = 0;
        prose_streak = 0;
        backtick_run = 0;
    }

    void push_sig(uint8_t v) {
        code_density_win -= static_cast<int>(sig_ring[ring_pos]);
        sig_ring[ring_pos] = v;
        code_density_win += static_cast<int>(v);
        ring_pos = (ring_pos + 1) & 15;
    }

    void toggle_fence() {
        in_code_fence = !in_code_fence;
        in_inline_code = false;
        in_raw_code = false;
        clear_ring();
    }

    void reset() {
        in_think = false;
        in_code_fence = false;
        in_inline_code = false;
        in_raw_code = false;
        at_line_start = true;
        blank_line_cnt = 0;
        clear_ring();
    }

    void step_token(int32_t tk, const std::vector<uint8_t>& lut) {
        if (tk == 248068) { // <think>
            in_think = true;
            in_raw_code = false;
            in_inline_code = false;
            at_line_start = true;
            blank_line_cnt = 0;
            clear_ring();
            return;
        }
        if (tk == 248069 || tk == 248045) { // </think> or turn boundary
            in_think = false;
            in_code_fence = false;
            in_inline_code = false;
            in_raw_code = false;
            at_line_start = true;
            blank_line_cnt = 0;
            clear_ring();
            return;
        }
        if (tk == 52451 || tk == 71093) {
            toggle_fence();
            return;
        }
        if (lut.empty() || tk < 0 || tk >= static_cast<int32_t>(lut.size())) return;
        const uint8_t fl = lut[tk];
        if (fl & 0x80u) {
            toggle_fence();
            return;
        }
        if (fl & 0x40u) {
            ++backtick_run;
            if (backtick_run >= 3) {
                toggle_fence();
                return;
            }
            if (!in_code_fence) in_inline_code = !in_inline_code;
        } else {
            backtick_run = 0;
        }
        if (fl & 0x20u) in_inline_code = false;

        // Genuine 16-token rolling code-syntax density (isolated outside fences & <think>)
        if (!in_think && !in_code_fence) {
            const uint8_t sig = (fl & 0x10u) ? 3u : ((fl & (0x01u | 0x04u)) ? 1u : 0u);
            push_sig(sig);
            if ((fl & 0x02u) && sig == 0u) {
                ++prose_streak;
            } else if (sig > 0u) {
                prose_streak = 0;
            }
            if ((at_line_start && (fl & 0x10u)) || code_density_win >= 8) {
                in_raw_code = true;
            } else if (in_raw_code && prose_streak >= 10 && code_density_win <= 2) {
                in_raw_code = false;
            }
        }

        if (fl & 0x20u) {
            at_line_start = true;
            if (!(fl & 0x80u) && !(fl & 0x40u)) {
                const bool is_dbl = ((fl & 0x08u) != 0u) ||
                    (tk == 271 || tk == 845 || tk == 987 || tk == 1358 || tk == 4558);
                blank_line_cnt += is_dbl ? 2 : 1;
            }
        } else {
            at_line_start = false;
            if (in_raw_code && blank_line_cnt >= 2 && (fl & 0x02u) && !(fl & (0x10u | 0x01u | 0x04u)) && code_density_win <= 3) {
                in_raw_code = false;
            }
            blank_line_cnt = 0;
        }
    }

    void init_from_prompt(const std::vector<int32_t>& prompt_ids, const std::vector<uint8_t>& lut) {
        reset();
        for (int32_t tk : prompt_ids) {
            step_token(tk, lut);
        }
    }

    bool is_code_proposal_regime() const {
        return !in_think && (in_code_fence || in_raw_code || in_inline_code);
    }
    void init_from_prompt(const TokenizerRegimeTable& t, const std::vector<int32_t>& prompt_ids) {
        init_from_prompt(prompt_ids, t.tok_lut);
    }
    void track_tok(const TokenizerRegimeTable& t, int32_t tk) {
        step_token(tk, t.tok_lut);
    }
    bool is_code_proposal() const {
        return is_code_proposal_regime();
    }
};

} // namespace q4_v8_regime
