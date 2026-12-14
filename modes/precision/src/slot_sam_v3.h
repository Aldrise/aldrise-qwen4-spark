// SPDX-License-Identifier: Apache-2.0
// A bounded suffix matcher over lexical events. No logits or target state.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace slot_sam {
using Id = int32_t;
constexpr int kWindow = 20, kKey = 5, kMaxRun = 64;
constexpr int kVocab = 248000;  // ordinary BPE rows, never output chat controls
constexpr int kMaxEvents = 16000000;
constexpr Id kCut = -1, kEnter = -2, kLeave = -3;
constexpr Id kSlot = 1 << 20, kSpace = 64, kFresh = 32;
constexpr int kCaps[] = {16, 8, 8};
constexpr int kStart[] = {0, 16, 24};
enum Role { Identifier, Type, Member };

// Preserve BPE segmentation, including the variant with a leading space.
// Refuse to synthesize a token that is absent in the target vocabulary.
struct Vocab {
    std::vector<std::string> text;
    std::unordered_map<std::string, Id> ids;
    bool init() {
        ids.clear();
        if (text.empty() || text.size() > kVocab) return false;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i].size() > 512) return false;
            if (!text[i].empty() && !ids.emplace(text[i], Id(i)).second) return false;
        }
        return true;
    }
    bool valid(Id x) const { return x >= 0 && size_t(x) < text.size() && !text[x].empty(); }
};

struct Name {
    std::array<Id, 8> tokens{};
    int n = 0;
    bool space = false;
    uint64_t hash = 0;
};
struct Bindings {
    std::array<Name, 32> names{};
    Name& at(int r, int j) { return names[kStart[r] + j]; }
    void touch(int r, int j, Name name) {
        for (int i = j; i > 0; --i) at(r, i) = at(r, i-1);
        at(r, 0) = name;
    }
    // An unseen name is a capture in a context and a hard stop in a continuation.
    Id bind(int r, Name name) {
        int j = 0;
        while (j < kCaps[r] && (!at(r,j).n || at(r, j).hash != name.hash)) ++j;
        touch(r, std::min(j, kCaps[r]-1), name);
        return kSlot + (name.space ? kSpace : 0) +
               (j == kCaps[r] ? kFresh + r : kStart[r] + j);
    }
};
struct Scope {
    Bindings live;
    std::vector<Bindings> parents;
    bool enter() {
        if (parents.size() >= 64) return false;
        parents.push_back(live);
        return true;
    }
    bool leave() {
        if (parents.empty()) return false;
        live = parents.back();
        parents.pop_back();
        return true;
    }
};

inline bool is_letter(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}
inline bool word_char(char c) { return is_letter(c) || (c >= '0' && c <= '9'); }
inline bool keyword(const std::string& w) {
    static const std::unordered_set<std::string> words{
        "auto","if","else","for","while","do","break","case","continue","catch","try","throw",
        "switch","default","return","void","int","long","short","unsigned","signed","bool","float",
        "double","char","const","constexpr","consteval","static","inline","new","delete","virtual",
        "noexcept","override","nullptr","true","false","using","public","private","protected",
        "operator","enum","struct","class","typename","template","typedef","namespace","std",
        "this","size_t","string","vector","move","unique_ptr","shared_ptr","lock_guard","mutex",
        "int64_t","uint64_t","int32_t","uint32_t","int16_t","uint16_t","int8_t","uint8_t",
        "def","None","True","False","self","and","or","not","import","from","as","in","is",
        "pass","raise","except","finally","lambda","with","yield","async","await",
        "function","export","let","var","of","null","undefined","typeof","extends","interface",
        "func","package","type","chan","defer","go","select","fallthrough","range","map",
        "make","len","cap","append","nil","error","int64","uint64","int32","uint32","byte","rune",
        "fn","pub","impl","trait","mod","crate","mut","match","where","Some","Ok","Err",
        "usize","isize","Vec","Option","Result"
    };
    return words.count(w) != 0;
}

// The last word stays pending across append boundaries. Only a query snapshot
// flushes it. Partial BPE identifiers therefore never enter committed bindings.
struct Parser {
    Scope scope;
    std::array<Id, kWindow> tail{};
    int used = 0;
    uint64_t emitted = 0;
    Name span;
    std::string word;
    bool after_type = false, after_dot = false, escaped = false, too_long = false;
    char quote = 0, prev = 0; // '#' line comment, '*' block comment
    int overflow = 0;
    bool python = false, line_start = true, colon = false;
    int indent = 0;
    std::vector<std::pair<int,size_t>> py_frames;
    template<class Emit> void put(Id x, Emit& emit) {
        emit(x);
        ++emitted;
        if (x == kCut) { used = 0; after_dot = after_type = false; return; }
        if (used == kWindow) {
            std::memmove(tail.data(), tail.data()+1, (kWindow-1)*sizeof(Id));
            --used;
        }
        tail[used++] = x;
    }
    // Only infer Python indentation once a def has been seen. An inline
    // dictionary's brace frame must close before a surrounding dedent.
    template<class Emit> void start_token(Emit& emit) {
        if (line_start && python) {
            while (!py_frames.empty() && py_frames.back().first > indent &&
                   scope.parents.size() == py_frames.back().second) {
                scope.leave();
                py_frames.pop_back();
                put(kLeave,emit);
            }
            if (colon && indent > (py_frames.empty() ? 0 : py_frames.back().first)) {
                if (scope.enter()) {
                    py_frames.emplace_back(indent, scope.parents.size());
                    put(kEnter,emit);
                } else put(kCut,emit);
            }
        }
        colon = line_start = false;
    }
    template<class Emit> void flush(Emit& emit) {
        if (word.empty()) return;
        bool kw = keyword(word);
        if (kw) {
            for (int i = 0; i < span.n; ++i) put(span.tokens[i], emit);
        } else {
            int role = (after_dot || word.back() == '_') ? Member :
                (after_type || (word.front() >= 'A' && word.front() <= 'Z')) ? Type : Identifier;
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : word) h = (h ^ c) * 1099511628211ULL;
            span.hash = h;
            put(scope.live.bind(role, span), emit);
        }
        after_type = word == "class" || word == "struct" || word == "typename" ||
                     word == "enum" || word == "interface" || word == "type" ||
                     word == "trait" || word == "impl";
        if (word == "def") python = true;
        after_dot = false;
        span = Name{};
        word.clear();
        prev = 'x';
    }
    template<class Emit> void feed(const Vocab& v, Id id, Emit& emit) {
        if (!v.valid(id)) {
            flush(emit);
            put(kCut, emit);
            quote = prev = 0;
            escaped = too_long = false;
            line_start = true;
            indent = 0;
            colon = false;
            return;
        }
        const auto& s = v.text[id];
        const int start = s[0] == ' ';
        if (!quote && !overflow && size_t(start) < s.size() &&
            (is_letter(s[start]) || (!start && (too_long || !word.empty()) && word_char(s[0]))) &&
            std::all_of(s.begin()+start, s.end(), word_char)) {
            if (start) { flush(emit); too_long = false; }
            if (too_long) return;
            if (!span.n) {
                if (line_start) indent += start;
                start_token(emit);
            }
            if (span.n == int(span.tokens.size())) {
                span = Name{}; word.clear(); too_long = true; put(kCut, emit);
                return;
            }
            if (!span.n) span.space = start;
            span.tokens[span.n++] = id;
            word.append(s, start, std::string::npos);
            return;
        }
        too_long = false;
        flush(emit);
        bool literal = !quote && !overflow;
        if (s.find("```") != std::string::npos && !quote) {
            put(kCut, emit); prev = 0; return;
        }
        for (char c : s) {
            if (c == '\n') { line_start = true; indent = 0; }
            else if (!quote && (c == ' ' || c == '\t')) {
                if (line_start) indent += c == '\t' ? 8 - indent%8 : 1;
            } else if (!quote && c != '\r' && c != '#') {
                start_token(emit);
                colon = c == ':';
            }
            if (quote) {
                literal = false;
                if (quote == '#') { if (c == '\n') quote = 0; }
                else if (quote == '*') { if (prev == '*' && c == '/') quote = 0; }
                else if (escaped) escaped = false;
                else if (c == '\\') escaped = true;
                else if (c == quote) quote = 0;
            } else if (c == '#' || (c == '/' && prev == '/')) {
                quote = '#'; literal = false;
            } else if (prev == '/' && c == '*') {
                quote = '*'; literal = false;
            } else if (c == '"' || c == '\'' || c == '`') {
                quote = c; literal = false;
            } else {
                if (c == '{') {
                    if (overflow || !scope.enter()) { ++overflow; literal = false; }
                    else put(kEnter, emit);
                } else if (c == '}') {
                    if (overflow) { --overflow; literal = false; }
                    else if (!py_frames.empty() && py_frames.back().second == scope.parents.size())
                        literal = false;
                    else if (scope.leave()) put(kLeave, emit);
                    else { scope.live = Bindings{}; literal = false; }
                }
                // A mixed punctuation + identifier merge is an opaque boundary.
                if (is_letter(c) || static_cast<unsigned char>(c) >= 128) literal = false;
                if (c != ' ' && c != '\t') {
                    after_type = false;
                    after_dot = c == '.' || (prev == '-' && c == '>');
                }
            }
            prev = c;
        }
        put(literal ? id : kCut, emit);
    }
};

inline uint64_t hash5(const Id* a) {
    uint64_t h = 0;
    for (int i=0; i<kKey; ++i) h = h*1000003 + uint32_t(a[i]);
    return h;
}
struct Hit {
    int length = 0, run = 0, pos = 0, count = 0, source = 0;
    bool unique = false;
};
inline int rebind(const Vocab& v, Scope scope, const Id* seq, int n, Id* out, int limit) {
    int written = 0;
    for (int i = 0; i < n && i < 3*(limit<=48 ? 48 : kMaxRun) && written < limit; ++i) {
        Id x = seq[i];
        if (x == kCut) break;
        if (x == kEnter) { if (!scope.enter()) break; continue; }
        if (x == kLeave) { if (!scope.leave()) break; continue; }
        if (x < kSlot) { out[written++] = x; continue; }
        int j = (x - kSlot) & (kSpace-1);
        if (j >= kFresh) break;
        int r = j < 16 ? Identifier : j < 24 ? Type : Member;
        j -= kStart[r];
        Name name = scope.live.at(r,j);
        if (!name.n || name.n > limit-written) break;
        bool space = (x-kSlot) & kSpace;
        Id first = name.tokens[0];
        if (name.space != space) {
            const auto& t = v.text[first];
            auto it = v.ids.find(space ? " " + t : t.substr(1));
            if (it == v.ids.end()) break;
            first = it->second;
        }
        scope.live.touch(r,j,name);
        out[written++] = first;
        for (int a=1; a<name.n; ++a) out[written++] = name.tokens[a];
    }
    return written;
}

// One suffix chain per 5-event key. Every candidate is checked exactly, with
// bounded backoff to shorter contexts. A hash collision cannot create a match.
struct Tape {
    std::vector<Id> code, prev;
    std::unordered_map<uint64_t, Id> head;
    void append(Id x) {
        code.push_back(x);
        prev.push_back(-1);
        if (code.size() < kKey || x == kCut) return;
        auto& p = head[hash5(code.data()+code.size()-kKey)];
        prev.back() = p ? p : -1;
        p = Id(code.size()); // offset of first continuation event
    }
    Hit find(const Vocab& v, const Parser& p, int min_ctx, int limit, Id* out, int source) const {
        Hit best;
        if (p.used < min_ctx || p.used < kKey || limit <= 0) return best;
        limit = std::min(limit,kMaxRun);
        auto it = head.find(hash5(p.tail.data()+p.used-kKey));
        if (it == head.end()) return best;
        int scanned = 0;
        std::array<Id,kMaxRun> tmp{};
        int contenders = 0;
        for (int at=it->second; at > 0 && scanned++ < 24; at=prev[at-1]) {
            const int available = int(code.size())-at;
            if (!available || code[at] == kCut) continue;
            int ml = 0;
            while (ml < p.used && ml < at && p.tail[p.used-1-ml] == code[at-1-ml]) ++ml;
            if (ml < std::max({kKey, min_ctx, best.length})) continue;
            int run = rebind(v, p.scope, code.data()+at, available, tmp.data(), limit);
            if (!run) continue;
            if (ml > best.length) { best = Hit{}; contenders = 0; }
            ++contenders;
            if (run > best.run) {
                best = {ml,run,at,1,source,false};
                std::copy_n(tmp.data(), run, out);
            } else if (run == best.run && std::equal(tmp.begin(), tmp.begin()+run, out)) {
                ++best.count;
            }
        }
        best.unique = best.run && contenders == best.count && scanned <= 24;
        return best;
    }
};

struct Corpus {
    Vocab vocab;
    Tape tape;
    bool add(const std::vector<Id>& doc) {
        Parser p;
        auto emit = [&](Id x) { tape.append(x); };
        for (Id id : doc) {
            if (!vocab.valid(id) || tape.code.size() >= kMaxEvents) return false;
            p.feed(vocab, id, emit);
        }
        p.flush(emit);
        tape.append(kCut);
        return tape.code.size() <= kMaxEvents;
    }
    // Little-endian Linux/aarch64. Serialize only normalized events and vocab.
    // Reconstruct the chains on load so disk data cannot supply pointer links.
    bool save(const char* file) const {
        std::ofstream f(file, std::ios::binary);
        f.write("Q4SSAM3\0", 8);
        auto u32 = [&](uint32_t x) { f.write(reinterpret_cast<const char*>(&x), 4); };
        u32(uint32_t(vocab.text.size()));
        u32(uint32_t(tape.code.size()));
        for (const auto& s : vocab.text) {
            u32(uint32_t(s.size()));
            f.write(s.data(), s.size());
        }
        f.write(reinterpret_cast<const char*>(tape.code.data()), tape.code.size()*sizeof(Id));
        f.close();
        return bool(f);
    }
    bool load(const char* file) {
        if (!file) return false;
        std::ifstream f(file, std::ios::binary);
        char magic[8];
        if (!f.read(magic,8) || std::memcmp(magic,"Q4SSAM3\0",8)) return false;
        auto read = [&](auto& x) { return bool(f.read(reinterpret_cast<char*>(&x), 4)); };
        uint32_t nv, n;
        if (!read(nv) || !read(n) || !nv || nv > kVocab || n < kKey+1 || n > kMaxEvents)
            return false;
        Corpus c;
        c.vocab.text.resize(nv);
        for (auto& s : c.vocab.text) {
            uint32_t bytes;
            if (!read(bytes) || bytes > 512) return false;
            s.resize(bytes);
            if (!f.read(s.data(),bytes)) return false;
        }
        if (!c.vocab.init()) return false;
        for (uint32_t i=0; i<n; ++i) {
            Id x;
            if (!read(x)) return false;
            bool slot = x >= kSlot && x < kSlot + 2*kSpace && ((x-kSlot)&63) <= kFresh+Member;
            if (!(slot || x == kCut || x == kEnter || x == kLeave || c.vocab.valid(x))) return false;
            c.tape.append(x);
        }
        if (f.peek() != std::char_traits<char>::eof() || c.tape.code.back() != kCut) return false;
        *this = std::move(c);
        return true;
    }
    // Live zero-corpus initialization directly from Qwen4's tiktoken.model (<base64> <id>).
    // Populates exact BPE vocabulary for intra-prompt + intra-generation Slot-SAM rebinding
    // with ZERO external retrieval corpus (100% 0-TV & zero contamination).
    bool init_from_tiktoken(const char* file) {
        if (!file) return false;
        std::ifstream f(file);
        if (!f.is_open()) return false;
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
        Corpus c;
        c.vocab.text.resize(kVocab);
        std::string b64, tok;
        int id = -1, max_id = -1;
        while (f >> b64 >> id) {
            if (id < 0 || id >= kVocab) continue;
            tok.clear();
            uint32_t val = 0;
            int bits = -8;
            bool ok = true;
            for (unsigned char ch : b64) {
                int8_t d = T[ch];
                if (d == -1) { ok = false; break; }
                if (d == -2) break;
                val = (val << 6) | static_cast<uint32_t>(d);
                bits += 6;
                if (bits >= 0) {
                    tok.push_back(static_cast<char>((val >> bits) & 0xFFu));
                    bits -= 8;
                }
            }
            if (!ok || tok.empty() || tok.size() > 512) continue;
            c.vocab.text[id] = tok;
            if (id > max_id) max_id = id;
        }
        if (max_id < 1000) return false;
        c.vocab.text.resize(static_cast<size_t>(max_id + 1));
        // Deduplicate any alias byte strings if present so vocab.init() succeeds cleanly
        std::unordered_set<std::string> seen;
        seen.reserve(c.vocab.text.size());
        for (auto& s : c.vocab.text) {
            if (!s.empty() && !seen.insert(s).second) s.clear();
        }
        if (!c.vocab.init()) return false;
        c.tape.append(kCut); // Sentinel only: 0 external corpus events!
        *this = std::move(c);
        return true;
    }
};

struct Session {
    Parser committed;
    Tape intra;
    std::vector<Id> history;
    Hit query(const Corpus& c, const Id* h, int n, const Id* draft, int keep,
              int min_ctx, Id* out, int cap) {
        if (!h || !out || n < 1 || n >= 24576 || keep < 0 || keep > 16 ||
            (keep && !draft) || cap <= 0) return {};
        if (int(history.size()) > n || !std::equal(history.begin(), history.end(), h))
            *this = Session{};
        auto append = [&](Id x) { intra.append(x); };
        for (int i=int(history.size()); i<n; ++i) {
            committed.feed(c.vocab,h[i],append);
            history.push_back(h[i]);
        }
        Parser p = committed;
        auto ignore = [](Id) {};
        for (int j=0; j<keep; ++j) p.feed(c.vocab,draft[j],ignore);
        p.flush(ignore);
        if (keep) {
            // Entire draft plus committed back-context must participate.
            min_ctx = std::max(min_ctx, int(p.emitted-committed.emitted)+1);
        }
        const int limit = std::min(kMaxRun, cap);
        Hit hit = c.tape.find(c.vocab,p,min_ctx,limit,out,0);
        Id other[kMaxRun];
        Hit local = intra.find(c.vocab,p,min_ctx,limit,other,1);
        if (local.run && (!hit.run || (local.run >= hit.run && local.length > hit.length))) {
            std::copy_n(other,local.run,out);
            return local;
        }
        return hit;
    }
};
} // namespace slot_sam
