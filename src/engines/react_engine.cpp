// Modified for Gol Desktop: opt-in progress counters.
#include "golx/progress.hpp"
#include "golx/engines/react_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <deque>
#include <mutex>
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("popcnt")
#endif
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "golx/common/rle.hpp"
#include "golx/core/apgcode.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/cuda/catalyst_cuda.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"
#include "golx/cuda/soup_cuda.hpp"
#include "golx/solver/mini_cdcl.hpp"

namespace golx {
namespace {

// =============================================================================
// 1. Word Abstraction: 64-bit Fast Path & 128-bit Extended Path
// =============================================================================

struct Word128 {
    uint64_t lo = 0;
    uint64_t hi = 0;

    constexpr bool operator==(const Word128& o) const = default;
    constexpr Word128 operator~() const { return {~lo, ~hi}; }
    constexpr Word128 operator&(const Word128& o) const { return {lo & o.lo, hi & o.hi}; }
    constexpr Word128 operator|(const Word128& o) const { return {lo | o.lo, hi | o.hi}; }
    constexpr Word128 operator^(const Word128& o) const { return {lo ^ o.lo, hi ^ o.hi}; }
    Word128& operator&=(const Word128& o) {
        lo &= o.lo;
        hi &= o.hi;
        return *this;
    }
    Word128& operator|=(const Word128& o) {
        lo |= o.lo;
        hi |= o.hi;
        return *this;
    }
    Word128& operator^=(const Word128& o) {
        lo ^= o.lo;
        hi ^= o.hi;
        return *this;
    }
};

template <int N>
struct GridTraits;

template <>
struct GridTraits<64> {
    using Word = uint64_t;
    static constexpr int kMaxDim = 64;

    static constexpr Word zero() { return 0ULL; }
    static constexpr Word ones() { return ~0ULL; }
    static constexpr bool any(Word w) { return w != 0ULL; }
    static constexpr bool le2(Word w) {
        Word w1 = w & (w - 1ULL);
        return (w1 & (w1 - 1ULL)) == 0ULL;
    }
    static constexpr Word shl1(Word w) { return w << 1; }
    static constexpr Word shr1(Word w) { return w >> 1; }
    static inline int popcnt(Word w) { return std::popcount(w); }
    static inline int ctz(Word w) { return std::countr_zero(w); }
    static inline int clz(Word w) { return std::countl_zero(w); }
    static constexpr Word bit(int c) { return 1ULL << c; }
    static constexpr bool test_bit(Word w, int c) { return ((w >> c) & 1ULL) != 0; }
    static inline void set_bit(Word& w, int c) { w |= (1ULL << c); }
    static inline void clear_bit(Word& w, int c) { w &= ~(1ULL << c); }
    static inline Word prefix_mask(int n) {
        if (n <= 0) return 0ULL;
        if (n >= 64) return ~0ULL;
        return (1ULL << n) - 1ULL;
    }
    static inline uint16_t extract_3bits(Word w, int c) {
        // Requires c >= 1 && c <= 62 (guaranteed by border padding).
        return static_cast<uint16_t>((w >> (c - 1)) & 7ULL);
    }
    static inline uint64_t hash_word(Word w) { return w; }
};

template <>
struct GridTraits<128> {
    using Word = Word128;
    static constexpr int kMaxDim = 128;

    static constexpr Word zero() { return {0ULL, 0ULL}; }
    static constexpr Word ones() { return {~0ULL, ~0ULL}; }
    static constexpr bool any(const Word& w) { return (w.lo | w.hi) != 0ULL; }
    static inline bool le2(const Word& w) {
        return popcnt(w) <= 2;
    }
    static constexpr Word shl1(const Word& w) {
        return {w.lo << 1, (w.hi << 1) | (w.lo >> 63)};
    }
    static constexpr Word shr1(const Word& w) {
        return {(w.lo >> 1) | (w.hi << 63), w.hi >> 1};
    }
    static inline int popcnt(const Word& w) {
        return std::popcount(w.lo) + std::popcount(w.hi);
    }
    static inline int ctz(const Word& w) {
        return (w.lo != 0ULL) ? std::countr_zero(w.lo) : (64 + std::countr_zero(w.hi));
    }
    static inline int clz(const Word& w) {
        return (w.hi != 0ULL) ? std::countl_zero(w.hi) : (64 + std::countl_zero(w.lo));
    }
    static constexpr Word bit(int c) {
        return (c < 64) ? Word{1ULL << c, 0ULL} : Word{0ULL, 1ULL << (c - 64)};
    }
    static constexpr bool test_bit(const Word& w, int c) {
        return (c < 64) ? (((w.lo >> c) & 1ULL) != 0) : (((w.hi >> (c - 64)) & 1ULL) != 0);
    }
    static inline void set_bit(Word& w, int c) {
        if (c < 64) w.lo |= (1ULL << c);
        else w.hi |= (1ULL << (c - 64));
    }
    static inline void clear_bit(Word& w, int c) {
        if (c < 64) w.lo &= ~(1ULL << c);
        else w.hi &= ~(1ULL << (c - 64));
    }
    static inline Word prefix_mask(int n) {
        if (n <= 0) return {0ULL, 0ULL};
        if (n < 64) return {(1ULL << n) - 1ULL, 0ULL};
        if (n == 64) return {~0ULL, 0ULL};
        if (n >= 128) return {~0ULL, ~0ULL};
        return {~0ULL, (1ULL << (n - 64)) - 1ULL};
    }
    static inline uint16_t extract_3bits(const Word& w, int c) {
        if (c <= 62) {
            return static_cast<uint16_t>((w.lo >> (c - 1)) & 7ULL);
        }
        if (c == 63) {
            return static_cast<uint16_t>(((w.lo >> 62) & 3ULL) | ((w.hi & 1ULL) << 2));
        }
        if (c == 64) {
            return static_cast<uint16_t>(((w.lo >> 63) & 1ULL) | ((w.hi & 3ULL) << 1));
        }
        return static_cast<uint16_t>((w.hi >> (c - 65)) & 7ULL);
    }
    static inline uint64_t hash_word(const Word& w) {
        return w.lo ^ (w.hi * 0x9e3779b97f4a7c15ULL);
    }
};

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Canonical bit order in RuleSpec::lut:
// 0=se(r+1,c+1), 1=s(r+1,c), 2=sw(r+1,c-1),
// 3=e(r,c+1),    4=w(r,c-1),
// 5=ne(r-1,c+1), 6=n(r-1,c), 7=nw(r-1,c-1), 8=c(r,c)
constexpr uint8_t kPop8[256] = {
    0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,
    1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
    1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
    2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
    1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,
    2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
    2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,
    3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8
};

constexpr std::array<int, 9> kNbrDr = {1, 1, 1, 0, 0, -1, -1, -1, 0};
constexpr std::array<int, 9> kNbrDc = {1, 0, -1, 1, -1, 1, 0, -1, 0};
constexpr uint16_t kRev3[8] = {0, 4, 2, 6, 1, 5, 3, 7};

template <int N>
inline uint16_t extract_9bits(const typename GridTraits<N>::Word* rows, int r, int c) {
    uint16_t bot = kRev3[GridTraits<N>::extract_3bits(rows[r + 1], c)];
    uint16_t top = kRev3[GridTraits<N>::extract_3bits(rows[r - 1], c)];
    uint16_t mid = GridTraits<N>::extract_3bits(rows[r], c);
    uint16_t mid_bits = static_cast<uint16_t>(((mid & 4u) << 1) |
                                              ((mid & 1u) << 4) |
                                              ((mid & 2u) << 7));
    return static_cast<uint16_t>(bot | mid_bits | (top << 5));
}

// =============================================================================
// 2. Classic dr / drift.cfg / Modern RLE & LifeHistory Input Parsing
// =============================================================================

enum class DrSymmetry {
    NoSymm = 0,
    Hor,
    Vert,
    Diag,
    Rot90,
    Rot180,
    Plus,
    X,
    Full
};

struct DrRegion {
    char type = 'r';  // r=rect, l=line, p=point, t=triangle
    int minr = 0, minc = 0, maxr = 0, maxc = 0;
    int r0 = 0, c0 = 0, r1 = 0, c1 = 0, r2 = 0, c2 = 0;
    int64_t orient = 0;

    bool contains(int r, int c) const {
        if (r < minr || r > maxr || c < minc || c > maxc) return false;
        switch (type) {
            case 'p':
            case 'r':
                return true;
            case 'l':
                return static_cast<int64_t>(r0) * (c1 - c) +
                       static_cast<int64_t>(r1) * (c - c0) +
                       static_cast<int64_t>(r) * (c0 - c1) == 0;
            case 't': {
                int64_t s0 = static_cast<int64_t>(r0) * (c1 - c) +
                             static_cast<int64_t>(r1) * (c - c0) +
                             static_cast<int64_t>(r) * (c0 - c1);
                int64_t s1 = static_cast<int64_t>(r0) * (c - c2) +
                             static_cast<int64_t>(r) * (c2 - c0) +
                             static_cast<int64_t>(r2) * (c0 - c);
                int64_t s2 = static_cast<int64_t>(r) * (c1 - c2) +
                             static_cast<int64_t>(r1) * (c2 - c) +
                             static_cast<int64_t>(r2) * (c - c1);
                return (orient * s0 >= 0) && (orient * s1 >= 0) && (orient * s2 >= 0);
            }
        }
        return false;
    }

    void shift(int dr, int dc) {
        r0 += dr; r1 += dr; r2 += dr;
        minr += dr; maxr += dr;
        c0 += dc; c1 += dc; c2 += dc;
        minc += dc; maxc += dc;
        if (type == 't') {
            orient = static_cast<int64_t>(r0) * (c1 - c2) +
                     static_cast<int64_t>(r1) * (c2 - c0) +
                     static_cast<int64_t>(r2) * (c0 - c1);
        }
    }
};

struct PatternOp {
    enum Kind { ReadGrid, ReadRLE, Clear, SetFlag, ClearFlag } kind = ReadGrid;
    int r = 0;
    int c = 0;
    int pat_w = 0;
    int pat_h = 0;
    std::vector<std::string> lines;
    std::string rle_text;
    DrRegion reg;
    uint8_t flag_bit = 0;  // 0=dont_change, 1=dont_count, 2=dont_check, 3=must_reach
};

struct DrSetup {
    int H = 81;
    int W = 81;
    bool explicit_hw = false;
    int max_changed = 12;
    int max_width = 32;
    int max_height = 32;
    int max_gen = 64;
    int prob = 50;
    uint64_t seed = 1;
    DrSymmetry symm = DrSymmetry::NoSymm;
    bool check_border = false;
    bool skip_stable = false;
    bool skip_fizzle = false;
    bool skip_maxgen = false;
    int min_period = 1;
    bool pattern_no_count = false;
    bool has_must_reach = false;
    std::vector<int> req_chg_count;
    bool has_rule_override = false;
    std::string rule_override;
    std::vector<PatternOp> ops;
};

inline std::string trim_str(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline std::string to_lower_str(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

bool parse_region_str(const std::string& str, DrRegion& reg, char def_type) {
    const char* p = str.c_str();
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (!*p) return false;

    if (*p == 'r' || *p == 'l' || *p == 'p' || *p == 't') {
        reg.type = *p++;
    } else if (std::isdigit(static_cast<unsigned char>(*p)) || *p == '-') {
        reg.type = def_type;
    } else {
        return false;
    }

    std::istringstream iss(p);
    if (reg.type == 'p') {
        if (!(iss >> reg.r0 >> reg.c0)) return false;
        reg.minr = reg.maxr = reg.r0;
        reg.minc = reg.maxc = reg.c0;
    } else if (reg.type == 'r' || reg.type == 'l') {
        if (!(iss >> reg.r0 >> reg.c0 >> reg.r1 >> reg.c1)) return false;
        reg.minr = std::min(reg.r0, reg.r1);
        reg.maxr = std::max(reg.r0, reg.r1);
        reg.minc = std::min(reg.c0, reg.c1);
        reg.maxc = std::max(reg.c0, reg.c1);
    } else if (reg.type == 't') {
        if (!(iss >> reg.r0 >> reg.c0 >> reg.r1 >> reg.c1 >> reg.r2 >> reg.c2)) return false;
        reg.orient = static_cast<int64_t>(reg.r0) * (reg.c1 - reg.c2) +
                     static_cast<int64_t>(reg.r1) * (reg.c2 - reg.c0) +
                     static_cast<int64_t>(reg.r2) * (reg.c0 - reg.c1);
        if (reg.orient == 0) return false;
        reg.minr = std::min({reg.r0, reg.r1, reg.r2});
        reg.maxr = std::max({reg.r0, reg.r1, reg.r2});
        reg.minc = std::min({reg.c0, reg.c1, reg.c2});
        reg.maxc = std::max({reg.c0, reg.c1, reg.c2});
    }
    return true;
}

DrSymmetry parse_symm_name(const std::string& raw) {
    std::string s = to_lower_str(trim_str(raw));
    if (s == "nosymm" || s == "none" || s == "no") return DrSymmetry::NoSymm;
    if (s == "horsymm" || s == "hor" || s == "horizontal") return DrSymmetry::Hor;
    if (s == "vertsymm" || s == "vert" || s == "vertical") return DrSymmetry::Vert;
    if (s == "diagsymm" || s == "diag" || s == "diagonal") return DrSymmetry::Diag;
    if (s == "rot90symm" || s == "rot90") return DrSymmetry::Rot90;
    if (s == "rot180symm" || s == "rot180") return DrSymmetry::Rot180;
    if (s == "plussymm" || s == "plus") return DrSymmetry::Plus;
    if (s == "xsymm" || s == "x") return DrSymmetry::X;
    if (s == "fullsymm" || s == "full") return DrSymmetry::Full;
    return DrSymmetry::NoSymm;
}

DrSymmetry gate_symmetry_by_rule(DrSymmetry symm, const RuleSymmetry& rsym) {
    if (rsym.is_isotropic) return symm;
    switch (symm) {
        case DrSymmetry::NoSymm: return DrSymmetry::NoSymm;
        case DrSymmetry::Hor: return rsym.flip_v ? DrSymmetry::Hor : DrSymmetry::NoSymm;
        case DrSymmetry::Vert: return rsym.flip_h ? DrSymmetry::Vert : DrSymmetry::NoSymm;
        case DrSymmetry::Diag: return rsym.flip_diag ? DrSymmetry::Diag : DrSymmetry::NoSymm;
        case DrSymmetry::Rot90:
            if (rsym.rot90) return DrSymmetry::Rot90;
            if (rsym.rot180) return DrSymmetry::Rot180;
            return DrSymmetry::NoSymm;
        case DrSymmetry::Rot180: return rsym.rot180 ? DrSymmetry::Rot180 : DrSymmetry::NoSymm;
        case DrSymmetry::Plus:
            if (rsym.flip_v && rsym.flip_h) return DrSymmetry::Plus;
            if (rsym.flip_v) return DrSymmetry::Hor;
            if (rsym.flip_h) return DrSymmetry::Vert;
            if (rsym.rot180) return DrSymmetry::Rot180;
            return DrSymmetry::NoSymm;
        case DrSymmetry::X:
            if (rsym.flip_diag && rsym.flip_anti) return DrSymmetry::X;
            if (rsym.flip_diag) return DrSymmetry::Diag;
            if (rsym.rot180) return DrSymmetry::Rot180;
            return DrSymmetry::NoSymm;
        case DrSymmetry::Full:
            if (rsym.rot90 && rsym.flip_h) return DrSymmetry::Full;
            if (rsym.rot90) return DrSymmetry::Rot90;
            if (rsym.flip_v && rsym.flip_h) return DrSymmetry::Plus;
            if (rsym.rot180) return DrSymmetry::Rot180;
            return DrSymmetry::NoSymm;
    }
    return DrSymmetry::NoSymm;
}

bool looks_like_classic_dr(const std::string& text) {
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        std::string t = trim_str(line);
        if (t.empty() || t[0] == ';' || t[0] == '#') continue;
        if (t[0] == 'r' && t.size() > 1 && (std::isdigit(static_cast<unsigned char>(t[1])) || t[1] == ' ' || t[1] == '-')) {
            return true;
        }
        if (t == "pattern:" || t == "pattern =" || t == "pattern=") return false;
        if (t[0] == 'x' && t.find('=') != std::string::npos) return false;
    }
    return false;
}

bool looks_like_drift_cfg(const std::string& text) {
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        std::string t = trim_str(line);
        if (t.empty() || t[0] == '#' || t[0] == ';') continue;
        if (t == "pattern:" || t == "pattern =" || t == "pattern=") return true;
        if (t.rfind("max-changed", 0) == 0 || t.rfind("size", 0) == 0 ||
            t.rfind("symmetry", 0) == 0) {
            return true;
        }
    }
    return false;
}

DrSetup parse_dr_setup(const ReactConfig& cfg) {
    DrSetup s;
    s.max_changed = cfg.max_changed;
    s.max_width = cfg.max_width;
    s.max_height = cfg.max_height;
    s.max_gen = cfg.max_gen;
    s.skip_stable = cfg.skip_stable;
    s.skip_fizzle = cfg.skip_fizzle;
    s.min_period = std::max(1, cfg.min_period);
    s.seed = cfg.seed ? cfg.seed : 1;

    const bool use_classic = cfg.classic_mode || looks_like_classic_dr(cfg.input_text);
    const bool use_cfg = !use_classic && looks_like_drift_cfg(cfg.input_text);

    if (use_classic) {
        s.H = 81;
        s.W = 81;
        s.explicit_hw = true;
        std::istringstream iss(cfg.input_text);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string t = trim_str(line);
            if (t.empty()) continue;
            if (t[0] == ';' || t[0] == '#') continue;

            if (t == "nosymm" || t == "horsymm" || t == "vertsymm" ||
                t == "diagsymm" || t == "rot90symm" || t == "rot180symm" ||
                t == "plussymm" || t == "xsymm" || t == "fullsymm") {
                s.symm = parse_symm_name(t);
            } else if (t == "skipstable") {
                s.skip_stable = true;
            } else if (t == "skipfizzle") {
                s.skip_fizzle = true;
            } else if (t == "nopics" || t == "showfin" || t == "showall" || t == "?") {
                // recognized display/info command (no-op for search)
            } else if (t.size() >= 2 && t[0] == 'c' && t[1] == 'c') {
                s.req_chg_count.clear();
                std::istringstream cs(t.substr(2));
                int v = 0;
                while (cs >> v) s.req_chg_count.push_back(v);
            } else if (t[0] == 'c' && t.size() > 1) {
                s.max_changed = std::max(1, std::atoi(t.c_str() + 1));
            } else if (t[0] == 'h' && t.size() > 1) {
                s.max_height = std::max(1, std::atoi(t.c_str() + 1));
            } else if (t[0] == 'w' && t.size() > 1) {
                s.max_width = std::max(1, std::atoi(t.c_str() + 1));
            } else if (t[0] == 'G' && t.size() > 1) {
                s.max_gen = std::max(1, std::atoi(t.c_str() + 1));
            } else if (t[0] == 'P' && t.size() > 1) {
                s.prob = std::clamp(std::atoi(t.c_str() + 1), 0, 100);
            } else if (t[0] == 's' && t.size() > 1) {
                s.seed = static_cast<uint64_t>(std::strtoull(t.c_str() + 1, nullptr, 10));
                if (s.seed == 0) s.seed = 1;
            } else if (t[0] == 'H' && t.size() > 1) {
                s.H = std::clamp(std::atoi(t.c_str() + 1), 5, 128);
                s.ops.clear();
            } else if (t[0] == 'W' && t.size() > 1) {
                s.W = std::clamp(std::atoi(t.c_str() + 1), 5, 128);
                s.ops.clear();
            } else if (t[0] == 'R' && t.size() > 1) {
                s.has_rule_override = true;
                s.rule_override = trim_str(t.substr(1));
            } else if (t[0] == 'v' && t.size() > 1) {
                int vnum = 0;
                long vval = 0;
                std::istringstream vs(t.substr(1));
                if ((vs >> vnum >> vval) && vnum == 127) {
                    s.pattern_no_count = (vval != 0);
                }
            } else if (t[0] == 'r' && t.size() > 1) {
                PatternOp op;
                op.kind = PatternOp::ReadGrid;
                std::istringstream rs(t.substr(1));
                if (rs >> op.r >> op.c) {
                    std::string pline;
                    while (std::getline(iss, pline)) {
                        if (!pline.empty() && pline.back() == '\r') pline.pop_back();
                        op.lines.push_back(pline);
                        if (pline.find('!') != std::string::npos) break;
                    }
                    s.ops.push_back(std::move(op));
                }
            } else if (t[0] == 'C' && t.size() > 1) {
                PatternOp op;
                op.kind = PatternOp::Clear;
                if (parse_region_str(t.substr(1), op.reg, 'r')) {
                    s.ops.push_back(std::move(op));
                }
            } else if ((t[0] == 'd' || t[0] == 'D') && t.size() > 2) {
                int bit = t[1] - '0';
                if (bit >= 0 && bit <= 3) {
                    PatternOp op;
                    op.kind = (t[0] == 'd') ? PatternOp::SetFlag : PatternOp::ClearFlag;
                    op.flag_bit = static_cast<uint8_t>(bit);
                    if (parse_region_str(t.substr(2), op.reg, 'r')) {
                        if (op.kind == PatternOp::SetFlag && bit == 3) s.has_must_reach = true;
                        s.ops.push_back(std::move(op));
                    }
                }
            }
        }
        return s;
    }

    if (use_cfg) {
        s.H = 0;
        s.W = 0;
        int margin = 30;
        std::string inline_pat;
        std::vector<PatternOp> pending_regions;
        std::istringstream iss(cfg.input_text);
        std::string line;
        while (std::getline(iss, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string t = trim_str(line);
            if (t.empty() || t[0] == '#' || t[0] == ';') continue;
            for (size_t k = 1; k < t.size(); ++k) {
                if (t[k] == '#' && std::isspace(static_cast<unsigned char>(t[k - 1]))) {
                    t = trim_str(t.substr(0, k));
                    break;
                }
            }
            if (t == "pattern:" || t == "pattern =" || t == "pattern=") {
                std::string pline;
                while (std::getline(iss, pline)) {
                    if (!pline.empty() && pline.back() == '\r') pline.pop_back();
                    inline_pat += pline + "\n";
                    if (pline.find('!') != std::string::npos) break;
                }
                continue;
            }
            size_t eq = t.find('=');
            std::string key, val;
            if (eq != std::string::npos) {
                key = to_lower_str(trim_str(t.substr(0, eq)));
                val = trim_str(t.substr(eq + 1));
            } else {
                key = to_lower_str(t);
            }
            if (key == "rule" && !val.empty()) {
                s.has_rule_override = true;
                s.rule_override = val;
            } else if (key == "max-changed") {
                s.max_changed = std::max(1, std::atoi(val.c_str()));
            } else if (key == "max-width") {
                s.max_width = std::max(1, std::atoi(val.c_str()));
            } else if (key == "max-height") {
                s.max_height = std::max(1, std::atoi(val.c_str()));
            } else if (key == "size") {
                int w = 0, h = 0;
                for (char& ch : val) if (ch == 'X' || ch == '*') ch = 'x';
                if (sscanf(val.c_str(), "%dx%d", &w, &h) == 2 && w > 0 && h > 0) {
                    s.max_width = w;
                    s.max_height = h;
                }
            } else if (key == "max-gen") {
                s.max_gen = std::max(1, std::atoi(val.c_str()));
            } else if (key == "symmetry") {
                s.symm = parse_symm_name(val);
            } else if (key == "margin") {
                margin = std::clamp(std::atoi(val.c_str()), 4, 50);
            } else if (key == "min-period") {
                s.min_period = std::max(1, std::atoi(val.c_str()));
            } else if (key == "pattern-no-count") {
                s.pattern_no_count = (val.empty() || val == "1" || val == "yes" || val == "true");
            } else if (key == "skip-stable") {
                s.skip_stable = true;
            } else if (key == "skip-fizzle") {
                s.skip_fizzle = true;
            } else if (key == "skip") {
                std::string lv = to_lower_str(val);
                if (lv.find("stable") != std::string::npos) s.skip_stable = true;
                if (lv.find("fizzle") != std::string::npos) s.skip_fizzle = true;
                if (lv.find("maxgen") != std::string::npos) s.skip_maxgen = true;
            } else if (key == "clear" || key == "no-change" || key == "allow-change" ||
                       key == "no-count" || key == "count" || key == "no-check" ||
                       key == "check" || key == "must-reach") {
                PatternOp op;
                if (key == "clear") op.kind = PatternOp::Clear;
                else if (key == "no-change") { op.kind = PatternOp::SetFlag; op.flag_bit = 0; }
                else if (key == "allow-change") { op.kind = PatternOp::ClearFlag; op.flag_bit = 0; }
                else if (key == "no-count") { op.kind = PatternOp::SetFlag; op.flag_bit = 1; }
                else if (key == "count") { op.kind = PatternOp::ClearFlag; op.flag_bit = 1; }
                else if (key == "no-check") { op.kind = PatternOp::SetFlag; op.flag_bit = 2; }
                else if (key == "check") { op.kind = PatternOp::ClearFlag; op.flag_bit = 2; }
                else if (key == "must-reach") { op.kind = PatternOp::SetFlag; op.flag_bit = 3; s.has_must_reach = true; }
                if (parse_region_str(val, op.reg, 'r')) {
                    pending_regions.push_back(std::move(op));
                }
            }
        }
        // Check if inline_pat is RLE or dr grid
        bool is_rle = (inline_pat.find('$') != std::string::npos) ||
                      (inline_pat.find("x =") != std::string::npos) ||
                      (inline_pat.find("x=") != std::string::npos);
        std::vector<std::string> raw_lines;
        {
            std::istringstream ps(inline_pat);
            std::string l;
            while (std::getline(ps, l)) {
                std::string tl = trim_str(l);
                if (!tl.empty() && tl[0] != '#' && tl[0] != ';') raw_lines.push_back(tl);
            }
        }
        int ph = 1, pw = 1;
        if (is_rle) {
            std::string rle_rule;
            Pattern2D pat = parse_rle(inline_pat, &rle_rule);
            if (!rle_rule.empty() && to_lower_str(rle_rule) != "lifehistory" && !s.has_rule_override) {
                s.has_rule_override = true;
                s.rule_override = rle_rule;
            }
            pw = std::max(1, pat.width);
            ph = std::max(1, pat.height);
        } else {
            ph = std::max(1, static_cast<int>(raw_lines.size()));
            pw = 1;
            for (const auto& l : raw_lines) {
                int len = 0;
                for (char ch : l) {
                    if (ch == '!') break;
                    ++len;
                }
                pw = std::max(pw, len);
            }
        }
        int dim_h = std::min(128, std::max({ph + 2 * margin, ph + s.max_height + 16, 41}));
        int dim_w = std::min(128, std::max({pw + 2 * margin, pw + s.max_width + 16, 41}));
        if (dim_h <= 63 && dim_w <= 63) {
            if ((dim_h & 1) != (ph & 1)) ++dim_h;
            if ((dim_w & 1) != (pw & 1)) ++dim_w;
            dim_h = std::min(dim_h, 64);
            dim_w = std::min(dim_w, 64);
        }
        s.H = dim_h;
        s.W = dim_w;
        int top_r = (s.H - ph) / 2;
        int left_c = (s.W - pw) / 2;
        if (is_rle) {
            PatternOp op;
            op.kind = PatternOp::ReadRLE;
            op.r = top_r;
            op.c = left_c;
            op.pat_w = pw;
            op.pat_h = ph;
            op.rle_text = inline_pat;
            s.ops.push_back(std::move(op));
        } else {
            PatternOp op;
            op.kind = PatternOp::ReadGrid;
            op.r = top_r;
            op.c = left_c;
            op.lines = std::move(raw_lines);
            s.ops.push_back(std::move(op));
        }
        for (auto& rop : pending_regions) {
            rop.reg.shift(top_r, left_c);
            s.ops.push_back(std::move(rop));
        }
        return s;
    }

    // Modern RLE / LifeHistory
    std::string rle_rule;
    Pattern2D pat = parse_rle(cfg.input_text, &rle_rule);
    if (!rle_rule.empty() && to_lower_str(rle_rule) != "lifehistory") {
        s.has_rule_override = true;
        s.rule_override = rle_rule;
    }
    int pw = std::max(1, pat.width);
    int ph = std::max(1, pat.height);
    int dim_h = std::min(128, std::max({ph + 2 * std::max(s.max_height, 12) + 8, 48}));
    int dim_w = std::min(128, std::max({pw + 2 * std::max(s.max_width, 12) + 8, 48}));
    if (dim_h <= 64 && dim_w <= 64) {
        s.H = std::max(dim_h, 48);
        s.W = std::max(dim_w, 48);
    } else {
        s.H = dim_h;
        s.W = dim_w;
    }
    PatternOp op;
    op.kind = PatternOp::ReadRLE;
    op.r = (s.H - ph) / 2;
    op.c = (s.W - pw) / 2;
    op.pat_w = pw;
    op.pat_h = ph;
    op.rle_text = cfg.input_text;
    s.ops.push_back(std::move(op));
    return s;
}

// =============================================================================
// 3. Bit-Sliced Differential Wavefront Drifter (Templated on 64 or 128)
// =============================================================================

struct RuleInterval {
    uint8_t lo = 0;
    uint8_t hi = 0;
};

struct SplitGroup {
    uint8_t center = 0;          // 0 or 1
    uint8_t k = 0;               // neighbor popcount in 0..8
    bool minority_is_1 = true;   // true => stored masks give lut=1; false => lut=0
    uint8_t count = 0;           // 1..16
    std::array<uint8_t, 16> masks{};
    std::array<uint8_t, 16> fast_masks{};
    struct TPair {
        uint8_t t = 0;
        uint8_t mn = 0;
        uint8_t mx = 0;
    };
    std::array<TPair, 16> t_pairs{};  // (mn, mx) with mn < k < mx and 2 <= binom(mx-mn, k-mn) <= count
    uint8_t num_t_pairs = 0;
};

struct RuleAccel {
    uint16_t unif_b1 = 0;
    uint16_t unif_b0 = 0;
    uint16_t split_b = 0;
    uint16_t unif_s1 = 0;
    uint16_t unif_s0 = 0;
    uint16_t split_s = 0;
    uint16_t tri_fb_b = 0;  // split counts (c=0) not covered by SplitGroup
    uint16_t tri_fb_s = 0;  // split counts (c=1) not covered by SplitGroup
    std::array<RuleInterval, 5> iv_b1{};
    std::array<RuleInterval, 5> iv_b0{};
    std::array<RuleInterval, 5> iv_s1{};
    std::array<RuleInterval, 5> iv_s0{};
    uint8_t n_b1 = 0, n_b0 = 0, n_s1 = 0, n_s0 = 0;
    bool has_splits = false;
    bool has_tri_fallback = false;
    bool unif_both_all = false;
    std::vector<SplitGroup> groups;
};

static inline void extract_intervals(uint16_t mask, std::array<RuleInterval, 5>& out, uint8_t& count) {
    count = 0;
    int k = 0;
    while (k < 9) {
        if (!((mask >> k) & 1u)) {
            ++k;
            continue;
        }
        int lo = k;
        while (k + 1 < 9 && ((mask >> (k + 1)) & 1u)) ++k;
        out[count++] = {static_cast<uint8_t>(lo), static_cast<uint8_t>(k)};
        ++k;
    }
}

RuleAccel build_rule_accel(const RuleSpec& rule) {
    RuleAccel a;
    static constexpr int kBinom[9][9] = {
        {1, 0, 0, 0, 0, 0, 0, 0, 0},
        {1, 1, 0, 0, 0, 0, 0, 0, 0},
        {1, 2, 1, 0, 0, 0, 0, 0, 0},
        {1, 3, 3, 1, 0, 0, 0, 0, 0},
        {1, 4, 6, 4, 1, 0, 0, 0, 0},
        {1, 5, 10, 10, 5, 1, 0, 0, 0},
        {1, 6, 15, 20, 15, 6, 1, 0, 0},
        {1, 7, 21, 35, 35, 21, 7, 1, 0},
        {1, 8, 28, 56, 70, 56, 28, 8, 1},
    };
    for (int c = 0; c < 2; ++c) {
        std::array<std::vector<uint8_t>, 9> m1_by_k;
        std::array<std::vector<uint8_t>, 9> m0_by_k;
        for (uint16_t m = 0; m < 256; ++m) {
            int k = kPop8[m];
            if (rule.lut[(c << 8) | m]) {
                m1_by_k[k].push_back(static_cast<uint8_t>(m));
            } else {
                m0_by_k[k].push_back(static_cast<uint8_t>(m));
            }
        }
        for (int k = 0; k < 9; ++k) {
            uint16_t bit = static_cast<uint16_t>(1u << k);
            if (m0_by_k[k].empty()) {
                if (c == 0) a.unif_b1 |= bit;
                else a.unif_s1 |= bit;
            } else if (m1_by_k[k].empty()) {
                if (c == 0) a.unif_b0 |= bit;
                else a.unif_s0 |= bit;
            } else {
                if (c == 0) a.split_b |= bit;
                else a.split_s |= bit;
                bool min_is_1 = (m1_by_k[k].size() <= m0_by_k[k].size());
                const auto& min_vec = min_is_1 ? m1_by_k[k] : m0_by_k[k];
                if (min_vec.size() <= 16) {
                    SplitGroup g;
                    g.center = static_cast<uint8_t>(c);
                    g.k = static_cast<uint8_t>(k);
                    g.minority_is_1 = min_is_1;
                    g.count = static_cast<uint8_t>(min_vec.size());
                    for (size_t i = 0; i < min_vec.size(); ++i) {
                        uint8_t M = min_vec[i];
                        g.masks[i] = M;
                        uint8_t fm = 0;
                        if (M & (1u << 2)) fm |= (1u << 0);
                        if (M & (1u << 1)) fm |= (1u << 1);
                        if (M & (1u << 0)) fm |= (1u << 2);
                        if (M & (1u << 7)) fm |= (1u << 3);
                        if (M & (1u << 6)) fm |= (1u << 4);
                        if (M & (1u << 5)) fm |= (1u << 5);
                        if (M & (1u << 4)) fm |= (1u << 6);
                        if (M & (1u << 3)) fm |= (1u << 7);
                        g.fast_masks[i] = fm;
                    }
                    for (int mn = 0; mn < k; ++mn) {
                        for (int mx = k + 1; mx <= 8; ++mx) {
                            int t = kBinom[mx - mn][k - mn];
                            if (t >= 2 && t <= static_cast<int>(g.count)) {
                                g.t_pairs[g.num_t_pairs++] = {
                                    static_cast<uint8_t>(t),
                                    static_cast<uint8_t>(mn),
                                    static_cast<uint8_t>(mx)
                                };
                            }
                        }
                    }
                    a.groups.push_back(g);
                } else {
                    if (c == 0) a.tri_fb_b |= bit;
                    else a.tri_fb_s |= bit;
                }
            }
        }
    }
    extract_intervals(a.unif_b1, a.iv_b1, a.n_b1);
    extract_intervals(a.unif_b0, a.iv_b0, a.n_b0);
    extract_intervals(a.unif_s1, a.iv_s1, a.n_s1);
    extract_intervals(a.unif_s0, a.iv_s0, a.n_s0);
    a.has_splits = !a.groups.empty();
    a.has_tri_fallback = (a.tri_fb_b != 0 || a.tri_fb_s != 0);
    a.unif_both_all = ((a.unif_s1 | a.unif_b0) & 0x1FFu) == 0x1FFu;
    return a;
}

struct SharedDrifterOutcome {
    uint64_t reaction_hash = 0;
    bool is_fizzle = false;
    bool is_stable = false;
    int period = 1;
    int settle_gen = 0;
    int bbox_w = 0;
    int bbox_h = 0;
    // Normalized coordinates relative to tight bbox
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    std::vector<std::pair<int, int>> bg_on;
    std::vector<std::pair<int, int>> bg_off_in_box;
    std::vector<std::pair<int, int>> gen0_changed_on;   // bg=0, cur0=1
    std::vector<std::pair<int, int>> gen0_changed_off;  // bg=1, cur0=0
    std::vector<std::pair<int, int>> dont_check_cells;
    std::vector<std::pair<int, int>> bg_unk_in_box;
};

struct DrifterShared {
    const ReactConfig* cfg = nullptr;
    const RuleSpec* rule = nullptr;
    const CompiledRule* compiled = nullptr;
    const TriRuleTables* tri = nullptr;
    RuleAccel accel;
    DrSetup setup;

    std::atomic<bool> stop{false};
    std::atomic<bool> exhausted_done{false};
    std::atomic<bool> any_slice_aborted{false};
    std::atomic<size_t> emitted_count{0};
    std::atomic<uint64_t> nodes_explored{0};
    std::atomic<uint64_t> prunes_changed{0};
    std::atomic<uint64_t> prunes_consistency{0};
    std::atomic<uint64_t> nogood_hits{0};
    std::chrono::steady_clock::time_point start_time;

    std::mutex out_mtx;
    std::unordered_set<uint64_t> seen_reactions;
    std::vector<SearchRecord> records;

    // Work-stealing pool
    std::mutex pool_mtx;
    std::condition_variable pool_cv;
    std::deque<std::vector<uint8_t>> task_queue;
    std::atomic<size_t> queue_size{0};
    std::atomic<int> idle_workers{0};
    std::atomic<int> active_workers{0};
    std::atomic<int> num_threads{1};
    uint64_t restart_slice_nodes = 524288ULL;
    uint64_t restart_round = 0;
    size_t round_donations = 0;
    bool all_done = false;
};

template <int N>
class DrifterWorker {
public:
    using Traits = GridTraits<N>;
    using Word = typename Traits::Word;

    static constexpr int kMaxHistory = 512;
    static constexpr size_t kNogoodSize = 1u << 12;  // 4096 slots = 64 KiB/worker (L2 resident)

    struct TrailEntry {
        uint16_t r = 0;
        uint16_t c = 0;
        uint8_t prev_may1 = 0;
        uint8_t prev_may0 = 0;
    };

    struct ChoiceFrame {
        int gen = 0;
        size_t trail_pos = 0;
        uint16_t r = 0;
        uint16_t c = 0;
        uint8_t first_val = 0;
        uint8_t active_val = 0;
        bool tried_second = false;
        bool donated = false;
        bool descendant_donated = false;
        uint64_t saved_rng = 1;
    };

    struct NogoodSlot {
        uint64_t sig1 = 0;
        uint64_t sig2 = 0;
    };

    DrifterShared& shared;
    int H = 64;
    int W = 64;
    int shift_r = 0;
    int shift_c = 0;
    DrSymmetry symm = DrSymmetry::NoSymm;

    std::array<Word, N> bg_may1{};
    std::array<Word, N> bg_may0{};
    std::array<Word, N> dont_change{};
    std::array<Word, N> dont_count{};
    std::array<Word, N> dont_check{};
    std::array<Word, N> bg_dont_check{};
    std::array<Word, N> must_reach{};
    std::array<Word, N> playable{};

    std::vector<std::array<Word, N>> changed_hist;
    std::vector<int> chg_rmin;
    std::vector<int> chg_rmax;
    std::vector<uint64_t> chg_zobrist_hist;
    std::vector<uint64_t> rolling_sig2_hist;
    int dc_rmin = N;
    int dc_rmax = -1;

    // Reusable active-band scratch buffers (avoid per-node stack memset!)
    std::array<Word, N> sc_horizon{};
    std::array<Word, N> sc_cur_k1{};
    std::array<Word, N> sc_cur_m1{};
    std::array<Word, N> sc_cur_m0{};
    std::array<Word, N> sc_next_chg{};
    std::array<Word, N> sc_unresolved{};
    std::array<Word, N> sc_unk_known_out{};
    std::array<Word, N> sc_cand_unk{};
    std::array<Word, N> sc_sig{};
    std::array<Word, N> sc_bg_unk{};
    std::array<Word, N> sc_k_h1{};
    std::array<Word, N> sc_k_h0{};
    std::array<Word, N> sc_m_h1{};
    std::array<Word, N> sc_m_h0{};

    std::vector<TrailEntry> trail;
    std::vector<ChoiceFrame> choices;
    std::vector<uint8_t> replay_prefix;
    size_t replay_idx = 0;

    uint64_t bg_zobrist = 0;
    uint64_t rng = 1;
    uint64_t local_nodes = 0;
    uint64_t local_prunes_changed = 0;
    uint64_t local_prunes_cons = 0;
    uint64_t local_nogood_hits = 0;
    size_t local_outcomes = 0;
    size_t last_local_outcomes = 0;
    std::deque<std::vector<uint8_t>> local_queue;
    uint64_t slice_start_nodes = 0;
    uint64_t cur_slice_len = 524288ULL;
    uint64_t slice_end_nodes = std::numeric_limits<uint64_t>::max();
    size_t local_round_donations = 0;
    int eff_max_gen = 64;
    bool enable_restarts = false;
    bool slice_aborted = false;
    uint64_t restart_attempt = 0;
    Word cached_row_inner{};

    std::vector<NogoodSlot> nogood;
    std::array<std::array<uint64_t, 2>, N * N> z_cell{};
    std::array<uint64_t, kMaxHistory + 2> z_gen{};

    // Scratch queue for bg consistency propagation (packed (r << 7) | c)
    std::vector<uint16_t> bg_prop_q;
    std::array<Word, N> bg_prop_queued{};
    std::unordered_set<uint64_t> local_seen_reactions;

    explicit DrifterWorker(DrifterShared& sh, int H_, int W_, int sr, int sc, uint64_t worker_seed)
        : shared(sh),
          H(H_),
          W(W_),
          shift_r(sr),
          shift_c(sc),
          symm(gate_symmetry_by_rule(sh.setup.symm, sh.rule->sym)),
          rng(worker_seed ? worker_seed : 1),
          eff_max_gen(sh.setup.max_gen),
          nogood(kNogoodSize) {
        changed_hist.resize(static_cast<size_t>(sh.setup.max_gen) + 2);
        chg_rmin.assign(static_cast<size_t>(sh.setup.max_gen) + 2, H);
        chg_rmax.assign(static_cast<size_t>(sh.setup.max_gen) + 2, -1);
        chg_zobrist_hist.assign(static_cast<size_t>(sh.setup.max_gen) + 2, 0ULL);
        rolling_sig2_hist.assign(static_cast<size_t>(sh.setup.max_gen) + 2, 0ULL);
        trail.reserve(4096);
        choices.reserve(512);
        bg_prop_q.reserve(256);
        cached_row_inner = Traits::prefix_mask(W - 1) & ~Traits::prefix_mask(1);

        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                uint64_t base = static_cast<uint64_t>(r * N + c + 1) * 0x9e3779b97f4a7c15ULL;
                z_cell[static_cast<size_t>(r * N + c)][0] = splitmix64(base ^ 0x1111ULL);
                z_cell[static_cast<size_t>(r * N + c)][1] = splitmix64(base ^ 0x2222ULL);
            }
        }
        for (size_t g = 0; g < z_gen.size(); ++g) {
            z_gen[g] = splitmix64(0x55555555ULL + static_cast<uint64_t>(g) * 0xbf58476d1ce4e5b9ULL);
        }
    }

    inline uint64_t next_rand_u64() {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    }

    inline uint8_t pick_branch_val() {
        if (replay_idx < replay_prefix.size()) {
            return replay_prefix[replay_idx++];
        }
        int prob = shared.setup.prob;
        if (prob <= 0) {
            return 0;
        }
        if (prob >= 100) {
            return 1;
        }
        return (static_cast<int>(next_rand_u64() % 100ULL) < prob) ? 1 : 0;
    }

    inline bool is_bg_unk(int r, int c) const {
        return Traits::test_bit(bg_may1[r], c) && Traits::test_bit(bg_may0[r], c);
    }
    inline bool is_bg_known(int r, int c) const {
        return Traits::test_bit(bg_may1[r], c) != Traits::test_bit(bg_may0[r], c);
    }
    inline int bg_val(int r, int c) const {
        return Traits::test_bit(bg_may1[r], c) ? 1 : 0;
    }

    inline void raw_set_bg_cell(int r, int c, uint8_t val) {
        uint8_t pm1 = Traits::test_bit(bg_may1[r], c) ? 1 : 0;
        uint8_t pm0 = Traits::test_bit(bg_may0[r], c) ? 1 : 0;
        if (pm1 == val && pm0 == (1 - val)) return;
        trail.push_back(TrailEntry{static_cast<uint16_t>(r), static_cast<uint16_t>(c), pm1, pm0});
        if (pm1 == 1 && pm0 == 1) {
            bg_zobrist ^= z_cell[static_cast<size_t>(r * N + c)][val];
        }
        if (val) {
            Traits::set_bit(bg_may1[r], c);
            Traits::clear_bit(bg_may0[r], c);
        } else {
            Traits::clear_bit(bg_may1[r], c);
            Traits::set_bit(bg_may0[r], c);
        }
    }

    void undo_to(size_t target_trail_pos) {
        while (trail.size() > target_trail_pos) {
            const TrailEntry& e = trail.back();
            uint8_t cur_val = Traits::test_bit(bg_may1[e.r], e.c) ? 1 : 0;
            if (e.prev_may1 && e.prev_may0) {
                bg_zobrist ^= z_cell[static_cast<size_t>(e.r * N + e.c)][cur_val];
            }
            if (e.prev_may1) Traits::set_bit(bg_may1[e.r], e.c);
            else Traits::clear_bit(bg_may1[e.r], e.c);
            if (e.prev_may0) Traits::set_bit(bg_may0[e.r], e.c);
            else Traits::clear_bit(bg_may0[e.r], e.c);
            trail.pop_back();
        }
    }

    inline void enqueue_bg_3x3(int r, int c) {
        Word cb = Traits::bit(c);
        Word cols_mask = (Traits::shl1(cb) | cb | Traits::shr1(cb)) & cached_row_inner;
        const int r0 = (r > 1) ? (r - 1) : 1;
        const int r1 = (r + 1 < H - 1) ? (r + 1) : (H - 2);
        for (int nr = r0; nr <= r1; ++nr) {
            Word add = cols_mask & ~bg_dont_check[nr] & ~bg_prop_queued[nr];
            if (Traits::any(add)) {
                bg_prop_queued[nr] |= add;
                uint16_t row_tag = static_cast<uint16_t>(nr << 7);
                while (Traits::any(add)) {
                    int nc = Traits::ctz(add);
                    add &= ~Traits::bit(nc);
                    bg_prop_q.push_back(static_cast<uint16_t>(row_tag | nc));
                }
            }
        }
    }

    bool assign_bg_with_symm(int r, int c, uint8_t val) {
        auto try_one = [&](int rr, int cc, uint8_t v) -> bool {
            if (rr < 0 || rr >= H || cc < 0 || cc >= W) return false;
            bool m1 = Traits::test_bit(bg_may1[rr], cc);
            bool m0 = Traits::test_bit(bg_may0[rr], cc);
            if (!m1 && !m0) return false;
            if (m1 != m0) {
                return (m1 ? 1 : 0) == v;
            }
            if (!Traits::test_bit(playable[rr], cc) && v != 0) return false;
            raw_set_bg_cell(rr, cc, v);
            enqueue_bg_3x3(rr, cc);
            return true;
        };

        if (!try_one(r, c, val)) return false;

        switch (symm) {
            case DrSymmetry::NoSymm:
                break;
            case DrSymmetry::Hor:
                if (!try_one(H - 1 - r, c, val)) return false;
                break;
            case DrSymmetry::Vert:
                if (!try_one(r, W - 1 - c, val)) return false;
                break;
            case DrSymmetry::Diag:
                if (!try_one(c, r, val)) return false;
                break;
            case DrSymmetry::Rot90:
                if (!try_one(H - 1 - c, r, val)) return false;
                if (!try_one(H - 1 - r, H - 1 - c, val)) return false;
                if (!try_one(c, H - 1 - r, val)) return false;
                break;
            case DrSymmetry::Rot180:
                if (!try_one(H - 1 - r, W - 1 - c, val)) return false;
                break;
            case DrSymmetry::Plus:
                if (!try_one(H - 1 - r, c, val)) return false;
                if (!try_one(H - 1 - r, W - 1 - c, val)) return false;
                if (!try_one(r, W - 1 - c, val)) return false;
                break;
            case DrSymmetry::X:
                if (!try_one(c, r, val)) return false;
                if (!try_one(H - 1 - r, H - 1 - c, val)) return false;
                if (!try_one(H - 1 - c, H - 1 - r, val)) return false;
                break;
            case DrSymmetry::Full:
                if (!try_one(r, H - 1 - c, val)) return false;
                if (!try_one(H - 1 - r, c, val)) return false;
                if (!try_one(H - 1 - r, H - 1 - c, val)) return false;
                if (!try_one(c, r, val)) return false;
                if (!try_one(c, H - 1 - r, val)) return false;
                if (!try_one(H - 1 - c, r, val)) return false;
                if (!try_one(H - 1 - c, H - 1 - r, val)) return false;
                break;
        }
        return true;
    }

    void clear_prop_queue(size_t qhead) {
        while (qhead < bg_prop_q.size()) {
            uint16_t p = bg_prop_q[qhead++];
            Traits::clear_bit(bg_prop_queued[p >> 7], p & 127u);
        }
        bg_prop_q.clear();
    }

    bool force_unk_neighbors(int r, int c, uint16_t unk_8, uint8_t val, size_t qhead) {
        uint16_t u = unk_8;
        while (u) {
            int k = std::countr_zero(u);
            u &= static_cast<uint16_t>(u - 1u);
            if (!assign_bg_with_symm(r + kNbrDr[k], c + kNbrDc[k], val)) {
                clear_prop_queue(qhead);
                return false;
            }
        }
        return true;
    }

    bool propagate_bg() {
        if (shared.rule->kind == RuleKind::B3S23) {
            return propagate_bg_b3s23();
        }
        const auto& accel = shared.accel;
        const uint64_t* tri_ac = shared.tri->tri_ac.data();
        const bool unif_both_all = accel.unif_both_all;

        size_t qhead = 0;
        while (qhead < bg_prop_q.size()) {
            uint16_t packed = bg_prop_q[qhead++];
            int r = packed >> 7;
            int c = packed & 127;
            Traits::clear_bit(bg_prop_queued[r], c);

            uint16_t m1_bot = Traits::extract_3bits(bg_may1[r + 1], c);
            uint16_t m1_top = Traits::extract_3bits(bg_may1[r - 1], c);
            uint16_t m1_mid = Traits::extract_3bits(bg_may1[r], c);
            uint16_t m0_bot = Traits::extract_3bits(bg_may0[r + 1], c);
            uint16_t m0_top = Traits::extract_3bits(bg_may0[r - 1], c);
            uint16_t m0_mid = Traits::extract_3bits(bg_may0[r], c);

            bool c_m1 = (m1_mid & 2u) != 0;
            bool c_m0 = (m0_mid & 2u) != 0;
            if (!c_m1 && !c_m0) {
                clear_prop_queue(qhead);
                return false;
            }

            uint8_t m1_8_fast = static_cast<uint8_t>(m1_bot | (m1_top << 3) | ((m1_mid & 1u) << 6) | ((m1_mid & 4u) << 5));
            uint8_t m0_8_fast = static_cast<uint8_t>(m0_bot | (m0_top << 3) | ((m0_mid & 1u) << 6) | ((m0_mid & 4u) << 5));
            uint8_t k1_8_fast = static_cast<uint8_t>(m1_8_fast & ~m0_8_fast);
            uint8_t unk_8_fast = static_cast<uint8_t>(m1_8_fast & m0_8_fast);

            int min_on = kPop8[k1_8_fast];
            int max_on = kPop8[m1_8_fast];
            uint16_t rng_mask = static_cast<uint16_t>(((1u << (max_on + 1)) - 1u) & ~((1u << min_on) - 1u));

            if (c_m1 && c_m0) {
                uint16_t valid1 = static_cast<uint16_t>(rng_mask & accel.unif_s1);
                uint16_t valid0 = static_cast<uint16_t>(rng_mask & accel.unif_b0);
                if (valid1 != 0 && valid0 != 0) {
                    if (unif_both_all || !unk_8_fast) continue;
                    uint16_t valid_either = static_cast<uint16_t>(valid1 | valid0);
                    if ((valid_either != static_cast<uint16_t>(1u << min_on)) &&
                        (valid_either != static_cast<uint16_t>(1u << max_on))) {
                        continue;
                    }
                }
                if ((rng_mask & (accel.split_b | accel.split_s)) == 0) {
                    uint16_t valid_either = static_cast<uint16_t>(valid1 | valid0);
                    if (valid_either == 0) {
                        clear_prop_queue(qhead);
                        return false;
                    }
                    uint16_t m1 = extract_9bits<N>(bg_may1.data(), r, c);
                    uint16_t m0 = extract_9bits<N>(bg_may0.data(), r, c);
                    uint16_t unk_8 = static_cast<uint16_t>((m1 & m0) & 0xFFu);
                    if (valid1 == 0) {
                        if (!assign_bg_with_symm(r, c, 0)) {
                            clear_prop_queue(qhead);
                            return false;
                        }
                        if (unk_8) {
                            if (valid0 == static_cast<uint16_t>(1u << min_on)) {
                                if (!force_unk_neighbors(r, c, unk_8, 0, qhead)) return false;
                            } else if (valid0 == static_cast<uint16_t>(1u << max_on)) {
                                if (!force_unk_neighbors(r, c, unk_8, 1, qhead)) return false;
                            }
                        }
                    } else if (valid0 == 0) {
                        if (!assign_bg_with_symm(r, c, 1)) {
                            clear_prop_queue(qhead);
                            return false;
                        }
                        if (unk_8) {
                            if (valid1 == static_cast<uint16_t>(1u << min_on)) {
                                if (!force_unk_neighbors(r, c, unk_8, 0, qhead)) return false;
                            } else if (valid1 == static_cast<uint16_t>(1u << max_on)) {
                                if (!force_unk_neighbors(r, c, unk_8, 1, qhead)) return false;
                            }
                        }
                    } else if (unk_8) {
                        if (valid_either == static_cast<uint16_t>(1u << min_on)) {
                            if (!force_unk_neighbors(r, c, unk_8, 0, qhead)) return false;
                        } else if (valid_either == static_cast<uint16_t>(1u << max_on)) {
                            if (!force_unk_neighbors(r, c, unk_8, 1, qhead)) return false;
                        }
                    }
                    continue;
                }
            } else if (c_m1) {
                uint16_t valid_unif = static_cast<uint16_t>(rng_mask & accel.unif_s1);
                if (valid_unif != 0) {
                    if (!unk_8_fast) continue;
                    bool singleton_edge = (valid_unif == static_cast<uint16_t>(1u << min_on)) ||
                                          (valid_unif == static_cast<uint16_t>(1u << max_on));
                    if (!singleton_edge) continue;
                    if ((rng_mask & accel.split_s) == 0) {
                        uint16_t m1 = extract_9bits<N>(bg_may1.data(), r, c);
                        uint16_t m0 = extract_9bits<N>(bg_may0.data(), r, c);
                        uint16_t unk_8 = static_cast<uint16_t>((m1 & m0) & 0xFFu);
                        uint8_t val = (valid_unif == static_cast<uint16_t>(1u << min_on)) ? 0 : 1;
                        if (!force_unk_neighbors(r, c, unk_8, val, qhead)) return false;
                        continue;
                    }
                } else if ((rng_mask & accel.split_s) == 0) {
                    clear_prop_queue(qhead);
                    return false;
                }
            } else {
                uint16_t valid_unif = static_cast<uint16_t>(rng_mask & accel.unif_b0);
                if (valid_unif != 0) {
                    if (!unk_8_fast) continue;
                    bool singleton_edge = (valid_unif == static_cast<uint16_t>(1u << min_on)) ||
                                          (valid_unif == static_cast<uint16_t>(1u << max_on));
                    if (!singleton_edge) continue;
                    if ((rng_mask & accel.split_b) == 0) {
                        uint16_t m1 = extract_9bits<N>(bg_may1.data(), r, c);
                        uint16_t m0 = extract_9bits<N>(bg_may0.data(), r, c);
                        uint16_t unk_8 = static_cast<uint16_t>((m1 & m0) & 0xFFu);
                        uint8_t val = (valid_unif == static_cast<uint16_t>(1u << min_on)) ? 0 : 1;
                        if (!force_unk_neighbors(r, c, unk_8, val, qhead)) return false;
                        continue;
                    }
                } else if ((rng_mask & accel.split_b) == 0) {
                    clear_prop_queue(qhead);
                    return false;
                }
            }

            uint16_t m1 = extract_9bits<N>(bg_may1.data(), r, c);
            uint16_t m0 = extract_9bits<N>(bg_may0.data(), r, c);
            uint64_t ac = tri_ac[(static_cast<size_t>(m1) << 9) | static_cast<size_t>(m0)];
            if ((ac >> 62) & 1ULL) {
                clear_prop_queue(qhead);
                return false;
            }
            uint16_t fon = static_cast<uint16_t>((ac >> 44) & 0x1FFu);
            uint16_t foff = static_cast<uint16_t>((ac >> 53) & 0x1FFu);
            uint16_t unk = static_cast<uint16_t>(m1 & m0);
            uint16_t force1 = static_cast<uint16_t>(fon & unk);
            uint16_t force0 = static_cast<uint16_t>(foff & unk);
            if (force1 & force0) {
                clear_prop_queue(qhead);
                return false;
            }
            uint16_t forced = static_cast<uint16_t>(force1 | force0);
            while (forced) {
                int k = std::countr_zero(forced);
                forced &= static_cast<uint16_t>(forced - 1u);
                uint8_t val = ((force1 >> k) & 1u) ? 1 : 0;
                if (!assign_bg_with_symm(r + kNbrDr[k], c + kNbrDc[k], val)) {
                    clear_prop_queue(qhead);
                    return false;
                }
            }
        }
        bg_prop_q.clear();
        return true;
    }

    bool propagate_bg_b3s23() {
        auto clear_queue = [&](size_t qhead) {
            while (qhead < bg_prop_q.size()) {
                uint16_t p = bg_prop_q[qhead++];
                Traits::clear_bit(bg_prop_queued[p >> 7], p & 127u);
            }
            bg_prop_q.clear();
        };
        size_t qhead = 0;
        while (qhead < bg_prop_q.size()) {
            uint16_t packed = bg_prop_q[qhead++];
            int r = packed >> 7;
            int c = packed & 127;
            Traits::clear_bit(bg_prop_queued[r], c);

            uint16_t m1 = extract_9bits<N>(bg_may1.data(), r, c);
            uint16_t m0 = extract_9bits<N>(bg_may0.data(), r, c);
            uint16_t k1_8 = static_cast<uint16_t>((m1 & ~m0) & 0xFFu);
            uint16_t m1_8 = static_cast<uint16_t>(m1 & 0xFFu);
            uint16_t unk_8 = static_cast<uint16_t>((m1 & m0) & 0xFFu);
            int min_on = kPop8[k1_8];
            int max_on = kPop8[m1_8];

            bool c_m1 = ((m1 >> 8) & 1u) != 0;
            bool c_m0 = ((m0 >> 8) & 1u) != 0;
            if (!c_m1 && !c_m0) {
                clear_queue(qhead);
                return false;
            }
            if (c_m1 && !c_m0) {
                // c == Known1: needs 2 <= n <= 3
                if (min_on > 3 || max_on < 2) {
                    clear_queue(qhead);
                    return false;
                }
                if (unk_8) {
                    if (min_on == 3) {
                        uint16_t u = unk_8;
                        while (u) {
                            int k = std::countr_zero(u);
                            u &= static_cast<uint16_t>(u - 1u);
                            if (!assign_bg_with_symm(r + kNbrDr[k], c + kNbrDc[k], 0)) {
                                clear_queue(qhead);
                                return false;
                            }
                        }
                    } else if (max_on == 2) {
                        uint16_t u = unk_8;
                        while (u) {
                            int k = std::countr_zero(u);
                            u &= static_cast<uint16_t>(u - 1u);
                            if (!assign_bg_with_symm(r + kNbrDr[k], c + kNbrDc[k], 1)) {
                                clear_queue(qhead);
                                return false;
                            }
                        }
                    }
                }
            } else if (!c_m1 && c_m0) {
                // c == Known0: needs n != 3
                if (min_on == 3 && max_on == 3) {
                    clear_queue(qhead);
                    return false;
                }
                if (unk_8 && (unk_8 & static_cast<uint16_t>(unk_8 - 1u)) == 0) {
                    // Exactly 1 unknown neighbor
                    int k = std::countr_zero(unk_8);
                    if (min_on == 2) {
                        if (!assign_bg_with_symm(r + kNbrDr[k], c + kNbrDc[k], 0)) {
                            clear_queue(qhead);
                            return false;
                        }
                    } else if (min_on == 3) {
                        if (!assign_bg_with_symm(r + kNbrDr[k], c + kNbrDc[k], 1)) {
                            clear_queue(qhead);
                            return false;
                        }
                    }
                }
            } else {
                // c == Unknown
                if (min_on == 3 && max_on == 3) {
                    if (!assign_bg_with_symm(r, c, 1)) {
                        clear_queue(qhead);
                        return false;
                    }
                } else if (min_on > 3 || max_on < 2) {
                    if (!assign_bg_with_symm(r, c, 0)) {
                        clear_queue(qhead);
                        return false;
                    }
                }
            }
        }
        bg_prop_q.clear();
        return true;
    }

    bool set_bg_and_propagate(int r, int c, uint8_t val) {
        if (!assign_bg_with_symm(r, c, val)) {
            for (uint16_t p : bg_prop_q) Traits::clear_bit(bg_prop_queued[p >> 7], p & 127u);
            bg_prop_q.clear();
            return false;
        }
        return propagate_bg();
    }

    bool initialize_board() {
        for (int r = 0; r < N; ++r) {
            bg_may1[r] = Traits::zero();
            bg_may0[r] = Traits::zero();
            dont_change[r] = Traits::zero();
            dont_count[r] = Traits::zero();
            dont_check[r] = Traits::zero();
            bg_dont_check[r] = Traits::zero();
            must_reach[r] = Traits::zero();
            playable[r] = Traits::zero();
            bg_prop_queued[r] = Traits::zero();
            changed_hist[0][r] = Traits::zero();
        }

        // Default interior: rows [2..H-3], cols [2..W-3] are Unknown; 2-cell border is Known0.
        // Inner border (r=1, H-2 and c=1, W-2) remains in `playable` with `dont_change` set
        // so any perturbation spilling onto r=1/H-2 or c=1/W-2 is evaluated and caught!
        const int border = 2;
        Word row_all_w = Traits::prefix_mask(W);
        Word row_inner = Traits::prefix_mask(W - 1) & ~Traits::prefix_mask(1);
        Word row_interior = Traits::prefix_mask(W - border) & ~Traits::prefix_mask(border);
        Word col_border_outer = Traits::bit(0) | Traits::bit(W - 1);
        Word col_border_2 = col_border_outer | Traits::bit(1) | Traits::bit(W - 2);
        for (int r = 0; r < H; ++r) {
            if (r >= border && r < H - border) {
                playable[r] = row_inner;
                bg_may1[r] = row_interior;
                bg_may0[r] = row_all_w;
                dont_change[r] = col_border_2;
                bg_dont_check[r] = shared.setup.check_border ? col_border_outer : col_border_2;
            } else if (r == 1 || r == H - 2) {
                playable[r] = row_inner;
                bg_may1[r] = Traits::zero();
                bg_may0[r] = row_all_w;
                dont_change[r] = row_all_w;
                bg_dont_check[r] = shared.setup.check_border ? col_border_outer : row_all_w;
            } else {
                playable[r] = Traits::zero();
                bg_may1[r] = Traits::zero();
                bg_may0[r] = row_all_w;
                dont_change[r] = row_all_w;
                bg_dont_check[r] = row_all_w;
            }
        }

        // Check initial symmetry compatibility (Diag/Rot90/X/Full require H == W)
        if ((symm == DrSymmetry::Diag || symm == DrSymmetry::Rot90 ||
             symm == DrSymmetry::X || symm == DrSymmetry::Full) &&
            H != W) {
            symm = DrSymmetry::NoSymm;
        }

        auto set_init_cell = [&](int r, int c, int bg_v, int cr_v, bool dc_flag, bool dcnt_flag, bool dchk_flag) -> bool {
            if (r < 0 || r >= H || c < 0 || c >= W) return false;
            if (dc_flag) Traits::set_bit(dont_change[r], c);
            if (dcnt_flag) Traits::set_bit(dont_count[r], c);
            if (dchk_flag) {
                Traits::set_bit(dont_check[r], c);
                Traits::set_bit(bg_dont_check[r], c);
            }
            if (bg_v >= 0) {
                if (!set_bg_and_propagate(r, c, static_cast<uint8_t>(bg_v))) return false;
                if (cr_v >= 0 && cr_v != bg_v) {
                    Traits::set_bit(changed_hist[0][r], c);
                }
            }
            return true;
        };

        for (const PatternOp& op : shared.setup.ops) {
            if (op.kind == PatternOp::ReadGrid) {
                int r = op.r - shift_r;
                int c = op.c - shift_c;
                bool stop_read = false;
                for (const std::string& line : op.lines) {
                    if (stop_read) break;
                    int cur_c = c;
                    for (char ch : line) {
                        if (ch == '\r') continue;
                        if (ch == '!') {
                            stop_read = true;
                            break;
                        }
                        int bg_v = -1, cr_v = -1;
                        bool dc_f = false, dchk_f = false;
                        bool dcnt_f = shared.setup.pattern_no_count &&
                                      (ch == '.' || ch == 'o' || ch == '0' || ch == '1' ||
                                       ch == ',' || ch == '?' || ch == '2' || ch == '3' || ch == '4');
                        switch (ch) {
                            case '.': bg_v = 0; cr_v = 0; break;
                            case ':': bg_v = 0; cr_v = 0; dc_f = true; break;
                            case '2': bg_v = 0; cr_v = 0; dchk_f = true; break;
                            case 'o': bg_v = 1; cr_v = 1; break;
                            case 'O': bg_v = 1; cr_v = 1; dc_f = true; break;
                            case '3': bg_v = 1; cr_v = 1; dchk_f = true; break;
                            case '0': bg_v = 1; cr_v = 0; break;
                            case '1': bg_v = 0; cr_v = 1; break;
                            case 's': dc_f = true; break;
                            case '4': dchk_f = true; break;
                            case ',': case '?': break;
                            default: break;
                        }
                        if (r >= 0 && r < H && cur_c >= 0 && cur_c < W) {
                            if (!set_init_cell(r, cur_c, bg_v, cr_v, dc_f, dcnt_f, dchk_f)) {
                                return false;
                            }
                        }
                        ++cur_c;
                    }
                    ++r;
                }
            } else if (op.kind == PatternOp::ReadRLE) {
                std::string dummy_rule;
                Pattern2D pat = parse_rle(op.rle_text, &dummy_rule);
                const bool multistate = !pat.lh_states.empty() && pat.lh_states.size() == pat.cells.size();
                int base_r = op.r - shift_r;
                int base_c = op.c - shift_c;
                if (multistate) {
                    // Inside bounding box, unspecified cells (state 0 / '.') are Known0/Known0
                    for (int py = 0; py < pat.height; ++py) {
                        for (int px = 0; px < pat.width; ++px) {
                            int gr = base_r + py;
                            int gc = base_c + px;
                            if (gr >= border && gr < H - border && gc >= border && gc < W - border) {
                                // leave Unknown until placed? Wait: LifeHistory '.' is Known0!
                            }
                        }
                    }
                    std::vector<uint8_t> grid_st(static_cast<size_t>(std::max(1, pat.width) * std::max(1, pat.height)), 0);
                    for (size_t i = 0; i < pat.cells.size(); ++i) {
                        int px = pat.cells[i].first;
                        int py = pat.cells[i].second;
                        if (px >= 0 && px < pat.width && py >= 0 && py < pat.height) {
                            grid_st[static_cast<size_t>(py * pat.width + px)] = pat.lh_states[i];
                        }
                    }
                    for (int py = 0; py < pat.height; ++py) {
                        for (int px = 0; px < pat.width; ++px) {
                            int gr = base_r + py;
                            int gc = base_c + px;
                            if (gr < 0 || gr >= H || gc < 0 || gc >= W) continue;
                            uint8_t st = grid_st[static_cast<size_t>(py * pat.width + px)];
                            int bg_v = -1, cr_v = -1;
                            bool dc_f = false, dcnt_f = shared.setup.pattern_no_count;
                            if (st == 0) {
                                bg_v = 0; cr_v = 0;
                            } else if (st == 1) {
                                bg_v = 1; cr_v = 1;
                            } else if (st == 2) {
                                bg_v = 0; cr_v = 1;
                            } else if (st == 3) {
                                bg_v = 1; cr_v = 0;
                            } else if (st == 4) {
                                dc_f = true;
                            } else if (st == 5) {
                                dcnt_f = true;
                            } else if (st == 6) {
                                // unknown
                            }
                            if (!set_init_cell(gr, gc, bg_v, cr_v, dc_f, dcnt_f, false)) {
                                return false;
                            }
                        }
                    }
                } else {
                    // Plain 2-state RLE in Drifter mode: 'o' -> bg=0, cur0=1; '.' inside bbox -> bg=0, cur0=0
                    std::vector<uint8_t> has_o(static_cast<size_t>(std::max(1, pat.width) * std::max(1, pat.height)), 0);
                    for (const auto& cell : pat.cells) {
                        if (cell.first >= 0 && cell.first < pat.width &&
                            cell.second >= 0 && cell.second < pat.height) {
                            has_o[static_cast<size_t>(cell.second * pat.width + cell.first)] = 1;
                        }
                    }
                    for (int py = 0; py < pat.height; ++py) {
                        for (int px = 0; px < pat.width; ++px) {
                            int gr = base_r + py;
                            int gc = base_c + px;
                            if (gr < 0 || gr >= H || gc < 0 || gc >= W) continue;
                            bool is_on = has_o[static_cast<size_t>(py * pat.width + px)] != 0;
                            int bg_v = 0;
                            int cr_v = is_on ? 1 : 0;
                            if (!set_init_cell(gr, gc, bg_v, cr_v, false, shared.setup.pattern_no_count, false)) {
                                return false;
                            }
                        }
                    }
                }
            } else {
                DrRegion reg = op.reg;
                reg.shift(-shift_r, -shift_c);
                int r0 = std::max(0, reg.minr);
                int r1 = std::min(H - 1, reg.maxr);
                int c0 = std::max(0, reg.minc);
                int c1 = std::min(W - 1, reg.maxc);
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        if (!reg.contains(rr, cc)) continue;
                        if (op.kind == PatternOp::Clear) {
                            if (is_bg_unk(rr, cc)) {
                                if (!set_bg_and_propagate(rr, cc, 0)) return false;
                            }
                        } else if (op.kind == PatternOp::SetFlag) {
                            if (op.flag_bit == 0) Traits::set_bit(dont_change[rr], cc);
                            else if (op.flag_bit == 1) Traits::set_bit(dont_count[rr], cc);
                            else if (op.flag_bit == 2) {
                                Traits::set_bit(dont_check[rr], cc);
                                Traits::set_bit(bg_dont_check[rr], cc);
                            }
                            else if (op.flag_bit == 3) Traits::set_bit(must_reach[rr], cc);
                        } else if (op.kind == PatternOp::ClearFlag) {
                            if (op.flag_bit == 0) Traits::clear_bit(dont_change[rr], cc);
                            else if (op.flag_bit == 1) Traits::clear_bit(dont_count[rr], cc);
                            else if (op.flag_bit == 2) {
                                Traits::clear_bit(dont_check[rr], cc);
                                Traits::clear_bit(bg_dont_check[rr], cc);
                            }
                            else if (op.flag_bit == 3) Traits::clear_bit(must_reach[rr], cc);
                        }
                    }
                }
            }
        }

        // Initial propagation on all non-dont_check known cells (just to be 100% consistent)
        for (int r = 1; r < H - 1; ++r) {
            for (int c = 1; c < W - 1; ++c) {
                if (!Traits::test_bit(bg_dont_check[r], c) && is_bg_known(r, c)) {
                    enqueue_bg_3x3(r, c);
                }
            }
        }
        if (!propagate_bg()) return false;

        // Initialization is un-undoable
        trail.clear();
        dc_rmin = H;
        dc_rmax = -1;
        int r0 = H, r1 = -1;
        for (int r = 1; r < H - 1; ++r) {
            if (Traits::any(dont_check[r] & playable[r])) {
                dc_rmin = std::min(dc_rmin, r);
                dc_rmax = r;
            }
            if (Traits::any(changed_hist[0][r])) {
                r0 = std::min(r0, r);
                r1 = r;
            }
        }
        chg_rmin[0] = r0;
        chg_rmax[0] = r1;
        chg_zobrist_hist[0] = hash_changed_plane(changed_hist[0], r0, r1);
        rolling_sig2_hist[0] = splitmix64(chg_zobrist_hist[0]);
        return true;
    }

    uint64_t hash_changed_plane(const std::array<Word, N>& chg, int rmin, int rmax) const {
        uint64_t h = 0;
        for (int r = rmin; r <= rmax; ++r) {
            if (Traits::any(chg[r])) {
                h ^= splitmix64(Traits::hash_word(chg[r]) + static_cast<uint64_t>(r) * 0x9e3779b97f4a7c15ULL);
            }
        }
        return h;
    }

    // Word-parallel 8-neighbor CSA bounds for B/S rules across [r_min..r_max]
    static inline void neighbor_popcount_8(const Word* plane, int r,
                                           Word& s3, Word& s2, Word& s1, Word& s0) {
        auto row_sum3 = [&](int rr, Word& h1, Word& h0) {
            Word a = Traits::shl1(plane[rr]);
            Word b = plane[rr];
            Word c = Traits::shr1(plane[rr]);
            Word ab = a ^ b;
            h0 = ab ^ c;
            h1 = (a & b) | (c & ab);
        };
        Word t1, t0, b1, b0;
        row_sum3(r - 1, t1, t0);
        row_sum3(r + 1, b1, b0);
        Word l = Traits::shl1(plane[r]);
        Word rr = Traits::shr1(plane[r]);
        Word m0 = l ^ rr;
        Word m1 = l & rr;

        Word tb0 = t0 ^ b0;
        s0 = tb0 ^ m0;
        Word c1 = (t0 & b0) | (m0 & tb0);

        Word u1 = t1 ^ b1;
        Word c2a = t1 & b1;
        Word v1 = m1 ^ c1;
        Word c2b = m1 & c1;
        s1 = u1 ^ v1;
        Word c2c = u1 & v1;

        Word uv2 = c2a ^ c2b;
        s2 = uv2 ^ c2c;
        s3 = (c2a & c2b) | (c2c & uv2);
    }

    [[gnu::noinline]] void eval_split_group_wide(int r,
                                               const SplitGroup& g,
                                               const Word* ml,
                                               const Word* mg,
                                               Word in_k,
                                               Word need_maj,
                                               Word& can_b1,
                                               Word& can_b0,
                                               Word& can_s1,
                                               Word& can_s0) const {
        const Word all_ones = Traits::ones();
        Word nbr_m1[8], nbr_m0[8];
        nbr_m1[0] = Traits::shr1(sc_cur_m1[r + 1]);
        nbr_m1[1] = sc_cur_m1[r + 1];
        nbr_m1[2] = Traits::shl1(sc_cur_m1[r + 1]);
        nbr_m1[3] = Traits::shr1(sc_cur_m1[r]);
        nbr_m1[4] = Traits::shl1(sc_cur_m1[r]);
        nbr_m1[5] = Traits::shr1(sc_cur_m1[r - 1]);
        nbr_m1[6] = sc_cur_m1[r - 1];
        nbr_m1[7] = Traits::shl1(sc_cur_m1[r - 1]);

        nbr_m0[0] = ~Traits::shr1(sc_cur_k1[r + 1]);
        nbr_m0[1] = ~sc_cur_k1[r + 1];
        nbr_m0[2] = ~Traits::shl1(sc_cur_k1[r + 1]);
        nbr_m0[3] = ~Traits::shr1(sc_cur_k1[r]);
        nbr_m0[4] = ~Traits::shl1(sc_cur_k1[r]);
        nbr_m0[5] = ~Traits::shr1(sc_cur_k1[r - 1]);
        nbr_m0[6] = ~sc_cur_k1[r - 1];
        nbr_m0[7] = ~Traits::shl1(sc_cur_k1[r - 1]);

        Word match[16];
        Word any_m = Traits::zero();
        for (uint8_t i = 0; i < g.count; ++i) {
            uint8_t mask = g.masks[i];
            Word p01 = ((mask & 1u) ? nbr_m1[0] : nbr_m0[0]) & ((mask & 2u) ? nbr_m1[1] : nbr_m0[1]);
            Word p23 = ((mask & 4u) ? nbr_m1[2] : nbr_m0[2]) & ((mask & 8u) ? nbr_m1[3] : nbr_m0[3]);
            Word p45 = ((mask & 16u) ? nbr_m1[4] : nbr_m0[4]) & ((mask & 32u) ? nbr_m1[5] : nbr_m0[5]);
            Word p67 = ((mask & 64u) ? nbr_m1[6] : nbr_m0[6]) & ((mask & 128u) ? nbr_m1[7] : nbr_m0[7]);
            match[i] = (p01 & p23) & (p45 & p67);
            any_m |= match[i];
        }

        Word can_min = any_m;
        Word can_maj = Traits::zero();
        if (Traits::any(need_maj)) {
            Word ge[17];
            ge[1] = any_m;
            if (g.count == 2) {
                ge[2] = match[0] & match[1];
            } else if (g.count == 3) {
                Word a = match[0] | match[1], b = match[0] & match[1];
                ge[2] = b | (a & match[2]);
                ge[3] = b & match[2];
            } else if (g.count == 4) {
                Word aob = match[0] | match[1], ab = match[0] & match[1];
                Word cod = match[2] | match[3], cd = match[2] & match[3];
                ge[2] = ab | cd | (aob & cod);
                ge[3] = (ab & cod) | (cd & aob);
                ge[4] = ab & cd;
            } else if (g.count >= 5) {
                Word b0 = Traits::zero(), b1 = Traits::zero();
                Word b2 = Traits::zero(), b3 = Traits::zero(), b4 = Traits::zero();
                for (uint8_t i = 0; i < g.count; ++i) {
                    Word x = match[i];
                    Word c0 = b0 & x; b0 ^= x;
                    Word c1 = b1 & c0; b1 ^= c0;
                    Word c2 = b2 & c1; b2 ^= c1;
                    Word c3 = b3 & c2; b3 ^= c2;
                    b4 ^= c3;
                }
                Word n_b0 = ~b0, n_b1 = ~b1, n_b2 = ~b2, n_b3 = ~b3, n_b4 = ~b4;
                Word eq_t[17];
                for (uint8_t t = 2; t <= g.count; ++t) {
                    eq_t[t] = ((t & 1u) ? b0 : n_b0) & ((t & 2u) ? b1 : n_b1) &
                              ((t & 4u) ? b2 : n_b2) & ((t & 8u) ? b3 : n_b3) &
                              ((t & 16u) ? b4 : n_b4);
                }
                ge[g.count] = eq_t[g.count];
                for (int t = static_cast<int>(g.count) - 1; t >= 2; --t) {
                    ge[t] = ge[t + 1] | eq_t[t];
                }
            }
            Word mn_eq_k = ml[g.k] & ((g.k > 0) ? ~ml[g.k - 1] : all_ones);
            Word mx_eq_k = mg[g.k] & ((g.k < 8) ? ~mg[g.k + 1] : all_ones);
            Word forced_all_min = (mn_eq_k | mx_eq_k) & ge[1];
            for (uint8_t pi = 0; pi < g.num_t_pairs; ++pi) {
                const auto& tp = g.t_pairs[pi];
                Word eq_mn = ml[tp.mn] & ((tp.mn > 0) ? ~ml[tp.mn - 1] : all_ones);
                Word eq_mx = mg[tp.mx] & ((tp.mx < 8) ? ~mg[tp.mx + 1] : all_ones);
                forced_all_min |= eq_mn & eq_mx & ge[tp.t];
            }
            can_maj = in_k & ~forced_all_min;
        }

        Word can_1_k = g.minority_is_1 ? can_min : can_maj;
        Word can_0_k = g.minority_is_1 ? can_maj : can_min;
        if (g.center == 0) {
            can_b1 |= can_1_k;
            can_b0 |= can_0_k;
        } else {
            can_s1 |= can_1_k;
            can_s0 |= can_0_k;
        }
    }

    void eval_split_one_group(int r,
                                              const SplitGroup& g,
                                              const Word* ml,
                                              const Word* mg,
                                              Word in_k,
                                              Word need_any,
                                              Word need_maj,
                                              Word& can_b1,
                                              Word& can_b0,
                                              Word& can_s1,
                                              Word& can_s0) const {
        const Word all_ones = Traits::ones();
        if (Traits::le2(need_any) && g.count <= 8) {
            Word mn_eq_k = ml[g.k] & ((g.k > 0) ? ~ml[g.k - 1] : all_ones);
            Word mx_eq_k = mg[g.k] & ((g.k < 8) ? ~mg[g.k + 1] : all_ones);
            Word eq_k_1 = mn_eq_k | mx_eq_k;
            Word rem = need_any;
            while (Traits::any(rem)) {
                int c = Traits::ctz(rem);
                Word b = Traits::bit(c);
                rem &= ~b;
                uint16_t m1_bot = Traits::extract_3bits(sc_cur_m1[r + 1], c);
                uint16_t m1_top = Traits::extract_3bits(sc_cur_m1[r - 1], c);
                uint16_t m1_mid = Traits::extract_3bits(sc_cur_m1[r], c);
                uint16_t m0_bot = Traits::extract_3bits(sc_cur_m0[r + 1], c);
                uint16_t m0_top = Traits::extract_3bits(sc_cur_m0[r - 1], c);
                uint16_t m0_mid = Traits::extract_3bits(sc_cur_m0[r], c);
                uint8_t m1_8 = static_cast<uint8_t>(m1_bot | (m1_top << 3) | ((m1_mid & 1u) << 6) | ((m1_mid & 4u) << 5));
                uint8_t m0_8 = static_cast<uint8_t>(m0_bot | (m0_top << 3) | ((m0_mid & 1u) << 6) | ((m0_mid & 4u) << 5));
                int match_cnt = 0;
                for (uint8_t i = 0; i < g.count; ++i) {
                    uint8_t M = g.fast_masks[i];
                    if (((M & ~m1_8) | ((M ^ 0xFFu) & ~m0_8)) == 0) {
                        ++match_cnt;
                        if (!Traits::any(need_maj & b)) break;
                    }
                }
                bool can_min_b = (match_cnt >= 1);
                bool can_maj_b = false;
                if (Traits::any(need_maj & b)) {
                    if (!can_min_b) {
                        can_maj_b = true;
                    } else if (!Traits::any(eq_k_1 & b)) {
                        bool all_min = false;
                        for (uint8_t pi = 0; pi < g.num_t_pairs; ++pi) {
                            const auto& tp = g.t_pairs[pi];
                            if (match_cnt >= tp.t) {
                                Word eq_mn = ml[tp.mn] & ((tp.mn > 0) ? ~ml[tp.mn - 1] : all_ones);
                                Word eq_mx = mg[tp.mx] & ((tp.mx < 8) ? ~mg[tp.mx + 1] : all_ones);
                                if (Traits::any(eq_mn & eq_mx & b)) {
                                    all_min = true;
                                    break;
                                }
                            }
                        }
                        can_maj_b = !all_min;
                    }
                }
                bool c1 = g.minority_is_1 ? can_min_b : can_maj_b;
                bool c0 = g.minority_is_1 ? can_maj_b : can_min_b;
                if (g.center == 0) {
                    if (c1) can_b1 |= b;
                    if (c0) can_b0 |= b;
                } else {
                    if (c1) can_s1 |= b;
                    if (c0) can_s0 |= b;
                }
            }
            return;
        }
        eval_split_group_wide(r, g, ml, mg, in_k, need_maj, can_b1, can_b0, can_s1, can_s0);
    }

    [[gnu::noinline]] void eval_split_groups_row(int r,
                                               const Word* ml,
                                               const Word* mg,
                                               Word h,
                                               Word& can_b1,
                                               Word& can_b0,
                                               Word& can_s1,
                                               Word& can_s0) const {
        for (const auto& g : shared.accel.groups) {
            Word in_k = mg[g.k] & ml[g.k];
            Word active_c = (g.center == 0) ? sc_cur_m0[r] : sc_cur_m1[r];
            Word grp_h = h & in_k & active_c;
            Word cur_can1 = (g.center == 0) ? can_b1 : can_s1;
            Word cur_can0 = (g.center == 0) ? can_b0 : can_s0;
            Word need_min = grp_h & ~(g.minority_is_1 ? cur_can1 : cur_can0);
            Word need_maj = grp_h & ~(g.minority_is_1 ? cur_can0 : cur_can1);
            Word need_any = need_min | need_maj;
            if (!Traits::any(need_any)) continue;
            eval_split_one_group(r, g, ml, mg, in_k, need_any, need_maj, can_b1, can_b0, can_s1, can_s0);
        }
    }

    [[gnu::noinline]] void eval_tri_fallback_row(int r,
                                               const Word* ml,
                                               const Word* mg,
                                               Word h,
                                               const uint64_t* tri_ac,
                                               Word& om1,
                                               Word& om0) const {
        const auto& accel = shared.accel;
        Word need_fb_b = Traits::zero(), need_fb_s = Traits::zero();
        for (int k = 0; k < 9; ++k) {
            if ((accel.tri_fb_b >> k) & 1u) need_fb_b |= (mg[k] & ml[k]);
            if ((accel.tri_fb_s >> k) & 1u) need_fb_s |= (mg[k] & ml[k]);
        }
        Word need_tri = ((sc_cur_m0[r] & need_fb_b) | (sc_cur_m1[r] & need_fb_s)) & h;
        while (Traits::any(need_tri)) {
            int c = Traits::ctz(need_tri);
            Word b = Traits::bit(c);
            need_tri &= ~b;
            uint16_t m1 = extract_9bits<N>(sc_cur_m1.data(), r, c);
            uint16_t m0 = extract_9bits<N>(sc_cur_m0.data(), r, c);
            uint64_t ac = tri_ac[(static_cast<size_t>(m1) << 9) | static_cast<size_t>(m0)];
            if (ac & 1ULL) om1 |= b; else om1 &= ~b;
            if (ac & 2ULL) om0 |= b; else om0 &= ~b;
        }
    }

    // Evaluate wavefront for gen -> gen+1 strictly on active row band!
    // Returns false on immediate consistency/size prune.
    bool evaluate_wavefront(int gen,
                            int& out_rmin,
                            int& out_rmax,
                            int& out_chg_rmin,
                            int& out_chg_rmax,
                            int& out_tier1_r,
                            int& out_tier1_c) {
        const auto& prev_chg = changed_hist[gen];
        int p_rmin = chg_rmin[gen];
        int p_rmax = chg_rmax[gen];

        int band_r0 = std::max(1, std::min(p_rmin - 1, dc_rmin));
        int band_r1 = std::min(H - 2, std::max(p_rmax + 1, dc_rmax));

        out_tier1_r = -1;
        out_tier1_c = -1;

        if (band_r1 < band_r0) {
            out_rmin = H;
            out_rmax = -1;
            out_chg_rmin = H;
            out_chg_rmax = -1;
            return true;
        }

        int rmin = H;
        int rmax = -1;
        for (int r = band_r0; r <= band_r1; ++r) {
            Word pm1 = (r - 1 >= p_rmin && r - 1 <= p_rmax) ? prev_chg[r - 1] : Traits::zero();
            Word p0 = (r >= p_rmin && r <= p_rmax) ? prev_chg[r] : Traits::zero();
            Word pp1 = (r + 1 >= p_rmin && r + 1 <= p_rmax) ? prev_chg[r + 1] : Traits::zero();
            Word h_band = pm1 | p0 | pp1;
            Word h_row = (Traits::shl1(h_band) | h_band | Traits::shr1(h_band) | dont_check[r]) & playable[r];
            sc_horizon[r] = h_row;
            if (Traits::any(h_row)) {
                rmin = std::min(rmin, r);
                rmax = r;
            }
        }
        out_rmin = rmin;
        out_rmax = rmax;

        if (rmax < rmin) {
            out_chg_rmin = H;
            out_chg_rmax = -1;
            return true;
        }

        const int er0 = std::max(0, rmin - 1);
        const int er1 = std::min(H - 1, rmax + 1);
        Word* k_h1 = sc_k_h1.data();
        Word* k_h0 = sc_k_h0.data();
        Word* m_h1 = sc_m_h1.data();
        Word* m_h0 = sc_m_h0.data();
        for (int r = er0; r <= er1; ++r) {
            Word pc = (r >= p_rmin && r <= p_rmax) ? prev_chg[r] : Traits::zero();
            Word m1 = bg_may1[r] ^ pc;
            Word m0 = bg_may0[r] ^ pc;
            Word k1 = m1 & ~m0;
            sc_cur_m1[r] = m1;
            sc_cur_m0[r] = m0;
            sc_cur_k1[r] = k1;

            Word ka = Traits::shl1(k1), kc = Traits::shr1(k1);
            Word kab = ka ^ k1;
            k_h0[r] = kab ^ kc;
            k_h1[r] = (ka & k1) | (kc & kab);

            Word ma = Traits::shl1(m1), mc = Traits::shr1(m1);
            Word mab = ma ^ m1;
            m_h0[r] = mab ^ mc;
            m_h1[r] = (ma & m1) | (mc & mab);
        }

        auto sum8_cached = [](const Word* h1, const Word* h0, const Word* pl, int rr,
                              Word& s3, Word& s2, Word& s1, Word& s0) {
            Word t0 = h0[rr - 1], t1 = h1[rr - 1];
            Word b0 = h0[rr + 1], b1 = h1[rr + 1];
            Word l = Traits::shl1(pl[rr]), r_ = Traits::shr1(pl[rr]);
            Word m0 = l ^ r_, m1 = l & r_;
            Word tb0 = t0 ^ b0;
            s0 = tb0 ^ m0;
            Word c1 = (t0 & b0) | (m0 & tb0);
            Word u1 = t1 ^ b1, c2a = t1 & b1;
            Word v1 = m1 ^ c1, c2b = m1 & c1;
            s1 = u1 ^ v1;
            Word c2c = u1 & v1;
            Word uv2 = c2a ^ c2b;
            s2 = uv2 ^ c2c;
            s3 = (c2a & c2b) | (c2c & uv2);
        };

        int cnt = 0;
        int chg_minr = H, chg_maxr = -1;
        int cminr = H, cmaxr = -1;
        Word or_cols = Traits::zero();

        const RuleKind rkind = shared.rule->kind;
        if (rkind == RuleKind::B3S23) {
            for (int r = rmin; r <= rmax; ++r) {
                Word h = sc_horizon[r];
                if (!Traits::any(h)) {
                    sc_next_chg[r] = Traits::zero();
                    sc_unresolved[r] = Traits::zero();
                    sc_unk_known_out[r] = Traits::zero();
                    continue;
                }

                Word mn3, mn2, mn1, mn0;
                Word mx3, mx2, mx1, mx0;
                sum8_cached(k_h1, k_h0, sc_cur_k1.data(), r, mn3, mn2, mn1, mn0);
                sum8_cached(m_h1, m_h0, sc_cur_m1.data(), r, mx3, mx2, mx1, mx0);

                Word mn_le3 = ~(mn3 | mn2);
                Word mx_ge3 = mx3 | mx2 | (mx1 & mx0);
                Word mx_ge2 = mx3 | mx2 | mx1;

                Word can_b = mn_le3 & mx_ge3;
                Word must_b = mn_le3 & mn1 & mn0 & ~(mx3 | mx2) & mx1 & mx0;
                Word can_s = mn_le3 & mx_ge2;
                Word must_s = mn_le3 & mn1 & ~(mx3 | mx2) & mx1;

                Word om1 = ((sc_cur_m0[r] & can_b) | (sc_cur_m1[r] & can_s)) & h;
                Word om0 = ((sc_cur_m0[r] & ~must_b) | (sc_cur_m1[r] & ~must_s)) & h;

                Word confl = (~(om1 | om0)) & h;
                if (Traits::any(confl)) {
                    ++local_prunes_cons;
                    return false;
                }

                Word out_known = (om1 ^ om0) & h;
                Word bg_k = (bg_may1[r] ^ bg_may0[r]) & h;
                Word both_known = out_known & bg_k;

                Word chg_r = (om1 ^ bg_may1[r]) & both_known;
                if (Traits::any(chg_r & dont_change[r])) {
                    ++local_prunes_cons;
                    return false;
                }

                sc_next_chg[r] = chg_r;
                sc_unresolved[r] = h & ~both_known;
                Word uk = out_known & ~bg_k;
                sc_unk_known_out[r] = uk;
                if (out_tier1_r < 0 && Traits::any(uk)) {
                    out_tier1_r = r;
                    out_tier1_c = Traits::ctz(uk);
                }
                if (Traits::any(chg_r)) {
                    cminr = std::min(cminr, r);
                    cmaxr = r;
                    Word cr = chg_r & ~dont_count[r];
                    if (Traits::any(cr)) {
                        cnt += Traits::popcnt(cr);
                        chg_minr = std::min(chg_minr, r);
                        chg_maxr = r;
                        or_cols |= cr;
                    }
                }
            }
        } else {
            const auto& accel = shared.accel;
            const uint64_t* tri_ac = shared.tri->tri_ac.data();
            const Word all_ones = Traits::ones();
            const bool has_splits = accel.has_splits;
            const bool has_tri_fb = accel.has_tri_fallback;

            for (int r = rmin; r <= rmax; ++r) {
                Word h = sc_horizon[r];
                if (!Traits::any(h)) {
                    sc_next_chg[r] = Traits::zero();
                    sc_unresolved[r] = Traits::zero();
                    sc_unk_known_out[r] = Traits::zero();
                    continue;
                }

                Word mn3, mn2, mn1, mn0;
                Word mx3, mx2, mx1, mx0;
                sum8_cached(k_h1, k_h0, sc_cur_k1.data(), r, mn3, mn2, mn1, mn0);
                sum8_cached(m_h1, m_h0, sc_cur_m1.data(), r, mx3, mx2, mx1, mx0);

                Word n_mn3 = ~mn3, n_mn2 = ~mn2, n_mn1 = ~mn1, n_mn0 = ~mn0;
                Word ml[9];
                ml[0] = n_mn3 & n_mn2 & n_mn1 & n_mn0;
                ml[1] = n_mn3 & n_mn2 & n_mn1;
                ml[2] = n_mn3 & n_mn2 & (n_mn1 | n_mn0);
                ml[3] = n_mn3 & n_mn2;
                ml[4] = n_mn3 & (n_mn2 | (n_mn1 & n_mn0));
                ml[5] = n_mn3 & (n_mn2 | n_mn1);
                ml[6] = n_mn3 & (n_mn2 | n_mn1 | n_mn0);
                ml[7] = n_mn3;
                ml[8] = all_ones;

                Word mg[9];
                mg[0] = all_ones;
                mg[1] = mx3 | mx2 | mx1 | mx0;
                mg[2] = mx3 | mx2 | mx1;
                mg[3] = mx3 | mx2 | (mx1 & mx0);
                mg[4] = mx3 | mx2;
                mg[5] = mx3 | (mx2 & (mx1 | mx0));
                mg[6] = mx3 | (mx2 & mx1);
                mg[7] = mx3 | (mx2 & mx1 & mx0);
                mg[8] = mx3;

                auto eval_iv = [&](const std::array<RuleInterval, 5>& iv, uint8_t n) -> Word {
                    Word res = Traits::zero();
                    for (uint8_t i = 0; i < n; ++i) {
                        res |= mg[iv[i].lo] & ml[iv[i].hi];
                    }
                    return res;
                };

                Word can_b1 = eval_iv(accel.iv_b1, accel.n_b1);
                Word can_b0 = eval_iv(accel.iv_b0, accel.n_b0);
                Word can_s1 = eval_iv(accel.iv_s1, accel.n_s1);
                Word can_s0 = eval_iv(accel.iv_s0, accel.n_s0);

                if (has_splits) {
                    const auto* gptr = accel.groups.data();
                    const size_t ng = accel.groups.size();
                    if (ng == 1) {
                        const auto& g = gptr[0];
                        Word in_k = mg[g.k] & ml[g.k];
                        Word active_c = (g.center == 0) ? sc_cur_m0[r] : sc_cur_m1[r];
                        Word grp_h = h & in_k & active_c;
                        Word cur_can1 = (g.center == 0) ? can_b1 : can_s1;
                        Word cur_can0 = (g.center == 0) ? can_b0 : can_s0;
                        Word need_min = grp_h & ~(g.minority_is_1 ? cur_can1 : cur_can0);
                        Word need_maj = grp_h & ~(g.minority_is_1 ? cur_can0 : cur_can1);
                        Word need_any = need_min | need_maj;
                        if (Traits::any(need_any)) {
                            eval_split_one_group(r, g, ml, mg, in_k, need_any, need_maj, can_b1, can_b0, can_s1, can_s0);
                        }
                    } else {
                        bool any_need = false;
                        for (size_t gi = 0; gi < ng; ++gi) {
                            const auto& g = gptr[gi];
                            Word in_k = mg[g.k] & ml[g.k];
                            Word active_c = (g.center == 0) ? sc_cur_m0[r] : sc_cur_m1[r];
                            Word grp_h = h & in_k & active_c;
                            Word cur_can1 = (g.center == 0) ? can_b1 : can_s1;
                            Word cur_can0 = (g.center == 0) ? can_b0 : can_s0;
                            Word need = grp_h & (~cur_can1 | ~cur_can0);
                            if (Traits::any(need)) {
                                any_need = true;
                                break;
                            }
                        }
                        if (any_need) {
                            eval_split_groups_row(r, ml, mg, h, can_b1, can_b0, can_s1, can_s0);
                        }
                    }
                }

                Word om1 = ((sc_cur_m0[r] & can_b1) | (sc_cur_m1[r] & can_s1)) & h;
                Word om0 = ((sc_cur_m0[r] & can_b0) | (sc_cur_m1[r] & can_s0)) & h;

                if (has_tri_fb) {
                    eval_tri_fallback_row(r, ml, mg, h, tri_ac, om1, om0);
                }

                Word confl = (~(om1 | om0)) & h;
                if (Traits::any(confl)) {
                    ++local_prunes_cons;
                    return false;
                }

                Word out_known = (om1 ^ om0) & h;
                Word bg_k = (bg_may1[r] ^ bg_may0[r]) & h;
                Word both_known = out_known & bg_k;

                Word chg_r = (om1 ^ bg_may1[r]) & both_known;
                if (Traits::any(chg_r & dont_change[r])) {
                    ++local_prunes_cons;
                    return false;
                }

                sc_next_chg[r] = chg_r;
                sc_unresolved[r] = h & ~both_known;
                Word uk = out_known & ~bg_k;
                sc_unk_known_out[r] = uk;
                if (out_tier1_r < 0 && Traits::any(uk)) {
                    out_tier1_r = r;
                    out_tier1_c = Traits::ctz(uk);
                }
                if (Traits::any(chg_r)) {
                    cminr = std::min(cminr, r);
                    cmaxr = r;
                    Word cr = chg_r & ~dont_count[r];
                    if (Traits::any(cr)) {
                        cnt += Traits::popcnt(cr);
                        chg_minr = std::min(chg_minr, r);
                        chg_maxr = r;
                        or_cols |= cr;
                    }
                }
            }
        }

        out_chg_rmin = cminr;
        out_chg_rmax = cmaxr;

        if (gen + 1 >= static_cast<int>(shared.setup.req_chg_count.size())) {
            if (cnt > shared.setup.max_changed) {
                ++local_prunes_changed;
                return false;
            }
            if (chg_maxr >= chg_minr) {
                int bh = chg_maxr - chg_minr + 1;
                if (bh > shared.setup.max_height) {
                    ++local_prunes_changed;
                    return false;
                }
                int minc = Traits::ctz(or_cols);
                int maxc = (N - 1) - Traits::clz(or_cols);
                int bw = maxc - minc + 1;
                if (bw > shared.setup.max_width) {
                    ++local_prunes_changed;
                    return false;
                }
            }
        }
        return true;
    }

    // 4-Tier Bitmask MRV Branching (zero sorting):
    // 1) Unresolved cells with known output (handled inline in evaluate_wavefront via out_tier1_r/c)
    // 2) Unresolved cells with 1 unknown neighbor (immediate resolution!)
    // 3) Unknown neighbors ranked by active/unresolved density (>=3, 2, 1, 0) via CSA + tzcnt.
    bool pick_branch_cell(int gen,
                          int rmin,
                          int rmax,
                          int& out_r,
                          int& out_c) {
        if (rmax < rmin) return false;

        const int cr0 = std::max(1, rmin - 1);
        const int cr1 = std::min(H - 2, rmax + 1);
        const int er0 = std::max(0, cr0 - 1);
        const int er1 = std::min(H - 1, cr1 + 1);

        bool any_unres = false;
        Word* uk_h0 = sc_k_h0.data();
        Word* uk_h1 = sc_k_h1.data();
        for (int r = er0; r <= er1; ++r) {
            Word bu = bg_may1[r] & bg_may0[r];
            sc_bg_unk[r] = bu;
            Word ba = Traits::shl1(bu), bc = Traits::shr1(bu);
            Word bab = ba ^ bu;
            uk_h0[r] = bab ^ bc;
            uk_h1[r] = (ba & bu) | (bc & bab);
            if (r >= rmin && r <= rmax && Traits::any(sc_unresolved[r])) any_unres = true;
        }
        if (!any_unres) return false;

        auto sum8_local = [](const Word* h1, const Word* h0, const Word* pl, int rr,
                             Word& s3, Word& s2, Word& s1, Word& s0) {
            Word t0 = h0[rr - 1], t1 = h1[rr - 1];
            Word b0 = h0[rr + 1], b1 = h1[rr + 1];
            Word l = Traits::shl1(pl[rr]), r_ = Traits::shr1(pl[rr]);
            Word m0 = l ^ r_, m1 = l & r_;
            Word tb0 = t0 ^ b0;
            s0 = tb0 ^ m0;
            Word c1 = (t0 & b0) | (m0 & tb0);
            Word u1 = t1 ^ b1, c2a = t1 & b1;
            Word v1 = m1 ^ c1, c2b = m1 & c1;
            s1 = u1 ^ v1;
            Word c2c = u1 & v1;
            Word uv2 = c2a ^ c2b;
            s2 = uv2 ^ c2c;
            s3 = (c2a & c2b) | (c2c & uv2);
        };

        // Check for any unresolved cell with only 1 unknown neighbor in 3x3
        for (int r = rmin; r <= rmax; ++r) {
            Word un = sc_unresolved[r];
            if (!Traits::any(un)) continue;
            Word s3, s2, s1, s0;
            sum8_local(uk_h1, uk_h0, sc_bg_unk.data(), r, s3, s2, s1, s0);
            // Total unknown in 3x3 <= 1: (8-nbr == 0) or (8-nbr == 1 && center known)
            Word le1 = un & ~s3 & ~s2 & ~s1 & (~s0 | ~sc_bg_unk[r]);
            if (Traits::any(le1)) {
                int ur = r;
                int uc = Traits::ctz(le1);
                if (is_bg_unk(ur, uc)) {
                    out_r = ur; out_c = uc; return true;
                }
                for (int k = 0; k < 8; ++k) {
                    int nr = ur + kNbrDr[k];
                    int nc = uc + kNbrDc[k];
                    if (is_bg_unk(nr, nc)) {
                        out_r = nr; out_c = nc; return true;
                    }
                }
            }
        }

        bool any_cand = false;
        for (int r = cr0; r <= cr1; ++r) {
            Word um1 = (r - 1 >= rmin && r - 1 <= rmax) ? sc_unresolved[r - 1] : Traits::zero();
            Word u0 = (r >= rmin && r <= rmax) ? sc_unresolved[r] : Traits::zero();
            Word up1 = (r + 1 >= rmin && r + 1 <= rmax) ? sc_unresolved[r + 1] : Traits::zero();
            Word u_band = um1 | u0 | up1;
            Word u_dil = Traits::shl1(u_band) | u_band | Traits::shr1(u_band);
            Word cu = u_dil & sc_bg_unk[r] & playable[r];
            sc_cand_unk[r] = cu;
            if (Traits::any(cu)) any_cand = true;
        }
        if (!any_cand) return false;

        const int p_rmin = chg_rmin[gen];
        const int p_rmax = chg_rmax[gen];
        Word* sg_h0 = sc_m_h0.data();
        Word* sg_h1 = sc_m_h1.data();
        for (int r = er0; r <= er1; ++r) {
            Word u = (r >= rmin && r <= rmax) ? sc_unresolved[r] : Traits::zero();
            Word c = (r >= p_rmin && r <= p_rmax) ? changed_hist[gen][r] : Traits::zero();
            Word sg = u | c;
            sc_sig[r] = sg;
            Word sa = Traits::shl1(sg), sc_ = Traits::shr1(sg);
            Word sab = sa ^ sg;
            sg_h0[r] = sab ^ sc_;
            sg_h1[r] = (sa & sg) | (sc_ & sab);
        }

        int best_r[4] = {-1, -1, -1, -1};
        int best_c[4] = {-1, -1, -1, -1};
        for (int r = cr0; r <= cr1; ++r) {
            Word cu = sc_cand_unk[r];
            if (!Traits::any(cu)) continue;
            Word s3, s2, s1, s0;
            sum8_local(sg_h1, sg_h0, sc_sig.data(), r, s3, s2, s1, s0);
            Word ge3 = cu & (s3 | s2 | (s1 & s0));
            if (Traits::any(ge3)) {
                out_r = r;
                out_c = Traits::ctz(ge3);
                return true;
            }
            if (best_r[1] < 0) {
                Word eq2 = cu & (~s3 & ~s2 & s1 & ~s0);
                if (Traits::any(eq2)) { best_r[1] = r; best_c[1] = Traits::ctz(eq2); }
            }
            if (best_r[2] < 0) {
                Word eq1 = cu & (~s3 & ~s2 & ~s1 & s0);
                if (Traits::any(eq1)) { best_r[2] = r; best_c[2] = Traits::ctz(eq1); }
            }
            if (best_r[3] < 0) {
                best_r[3] = r; best_c[3] = Traits::ctz(cu);
            }
        }
        for (int t = 1; t < 4; ++t) {
            if (best_r[t] >= 0) {
                out_r = best_r[t];
                out_c = best_c[t];
                return true;
            }
        }
        return false;
    }

    bool is_bg_stable_on_dontcheck() const {
        const auto& lut = shared.rule->lut;
        for (int r = 1; r < H - 1; ++r) {
            Word dc = dont_check[r] & playable[r];
            while (Traits::any(dc)) {
                int c = Traits::ctz(dc);
                dc &= ~Traits::bit(c);
                if (is_bg_unk(r, c)) return false;
                // Check if all 9 neighbors are known and stable
                uint16_t mask9 = 0;
                for (int k = 0; k < 9; ++k) {
                    int nr = r + kNbrDr[k];
                    int nc = c + kNbrDc[k];
                    if (is_bg_unk(nr, nc)) return false;
                    if (bg_val(nr, nc)) mask9 |= static_cast<uint16_t>(1u << k);
                }
                if (lut[mask9] != bg_val(r, c)) return false;
            }
        }
        return true;
    }

    bool check_must_reach_satisfied(int final_gen) const {
        if (!shared.setup.has_must_reach) return true;
        for (int g = 0; g <= final_gen; ++g) {
            for (int r = 1; r < H - 1; ++r) {
                if (Traits::any(changed_hist[g][r] & must_reach[r])) return true;
            }
        }
        return false;
    }

    void emit_outcome(int final_gen, int period, int settle_gen, bool is_fizzle, bool is_stable) {
        if (shared.stop.load(std::memory_order_relaxed)) return;
        if (is_fizzle && shared.setup.skip_fizzle) return;
        if (is_stable && shared.setup.skip_stable) return;
        if (period >= 2 && period < shared.setup.min_period) return;
        if (final_gen == shared.setup.max_gen && !is_fizzle && !is_stable && period == 0 &&
            shared.setup.skip_maxgen) {
            return;
        }
        if (!check_must_reach_satisfied(final_gen)) return;

        // Build active reaction hash for deduplication
        uint64_t rhash = 0x243F6A8885A308D3ULL;
        for (int g = 0; g <= final_gen; ++g) {
            rhash = splitmix64(rhash ^ chg_zobrist_hist[g] ^ z_gen[static_cast<size_t>(g)]);
        }

        // Compute tight bounding box of all bg_known1 and changed[0..final_gen]
        std::array<Word, N> chg_union{};
        int minr = H, maxr = -1;
        Word or_cols = Traits::zero();
        for (int r = 1; r < H - 1; ++r) {
            Word cu = Traits::zero();
            for (int g = 0; g <= final_gen; ++g) cu |= changed_hist[g][r];
            chg_union[r] = cu;
            Word bg1 = bg_may1[r] & ~bg_may0[r];
            Word active = cu | bg1;
            if (Traits::any(active)) {
                minr = std::min(minr, r);
                maxr = r;
                or_cols |= active;
            }
        }
        if (maxr < minr) return;
        int minc = Traits::ctz(or_cols);
        int maxc = (N - 1) - Traits::clz(or_cols);

        // Also include 1-cell halo of chg_union for bg_off_in_box
        int box_r0 = std::max(1, minr - 1);
        int box_r1 = std::min(H - 2, maxr + 1);
        int box_c0 = std::max(1, minc - 1);
        int box_c1 = std::min(W - 2, maxc + 1);

        // Also fold active bg cells around chg_union into rhash so genuinely distinct stators aren't merged
        for (int r = box_r0; r <= box_r1; ++r) {
            Word active_halo = chg_union[r - 1] | chg_union[r] | chg_union[r + 1];
            active_halo = Traits::shl1(active_halo) | active_halo | Traits::shr1(active_halo);
            Word bg1_local = (bg_may1[r] & ~bg_may0[r]) & active_halo;
            if (Traits::any(bg1_local)) {
                rhash = splitmix64(rhash ^ Traits::hash_word(bg1_local) ^ (static_cast<uint64_t>(r) << 32));
            }
        }

        if (!local_seen_reactions.insert(rhash).second) return;
        if (shared.cfg->max_outcomes > 0 &&
            shared.emitted_count.load(std::memory_order_relaxed) >= shared.cfg->max_outcomes) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(shared.out_mtx);
            if (!shared.seen_reactions.insert(rhash).second) return;
        }
        ++local_outcomes;

        SharedDrifterOutcome out;
        out.reaction_hash = rhash;
        out.is_fizzle = is_fizzle;
        out.is_stable = is_stable;
        out.period = period;
        out.settle_gen = settle_gen;
        out.x0 = box_c0;
        out.y0 = box_r0;
        out.x1 = box_c1;
        out.y1 = box_r1;
        out.bbox_w = box_c1 - box_c0 + 1;
        out.bbox_h = box_r1 - box_r0 + 1;

        for (int r = box_r0; r <= box_r1; ++r) {
            for (int c = box_c0; c <= box_c1; ++c) {
                int rx = c - box_c0;
                int ry = r - box_r0;
                bool chg0 = Traits::test_bit(changed_hist[0][r], c);
                if (Traits::test_bit(dont_check[r], c)) {
                    out.dont_check_cells.emplace_back(rx, ry);
                }
                if (is_bg_unk(r, c)) {
                    out.bg_unk_in_box.emplace_back(rx, ry);
                } else if (bg_val(r, c) == 1) {
                    out.bg_on.emplace_back(rx, ry);
                    if (chg0) out.gen0_changed_off.emplace_back(rx, ry);
                } else {
                    out.bg_off_in_box.emplace_back(rx, ry);
                    if (chg0) out.gen0_changed_on.emplace_back(rx, ry);
                }
            }
        }

        SearchRecord rec = finalize_drifter_outcome(out, *shared.cfg, *shared.rule, *shared.compiled, symm);
        if (!rec.completed && shared.cfg->drop_incomplete) return;

        std::lock_guard<std::mutex> lk(shared.out_mtx);
        if (shared.stop.load(std::memory_order_relaxed)) return;
        if (shared.cfg->max_outcomes > 0 && shared.records.size() >= shared.cfg->max_outcomes) {
            shared.stop.store(true, std::memory_order_relaxed);
            return;
        }
        shared.records.push_back(std::move(rec));
        desktop::found(shared.records.back());
        size_t cur_n = shared.records.size();
        shared.emitted_count.store(cur_n, std::memory_order_relaxed);
        if (shared.cfg->max_outcomes > 0 && cur_n >= shared.cfg->max_outcomes) {
            shared.stop.store(true, std::memory_order_relaxed);
        }
    }

    static SearchRecord finalize_drifter_outcome(const SharedDrifterOutcome& out,
                                                 const ReactConfig& cfg,
                                                 const RuleSpec& rule,
                                                 const CompiledRule& compiled,
                                                 DrSymmetry /*symm*/) {
        SearchRecord rec;
        rec.type = "react";
        rec.rule = rule.canonical_name;
        rec.period = out.period;
        rec.completed = false;
        rec.verified = false;

        auto make_partial_rle = [&]() -> std::string {
            Pattern2D pat;
            pat.width = out.bbox_w;
            pat.height = out.bbox_h;
            std::vector<uint8_t> st(static_cast<size_t>(out.bbox_w * out.bbox_h), 0);
            for (auto [x, y] : out.bg_on) st[static_cast<size_t>(y * out.bbox_w + x)] = 1;
            for (auto [x, y] : out.gen0_changed_on) st[static_cast<size_t>(y * out.bbox_w + x)] = 2;
            for (auto [x, y] : out.gen0_changed_off) st[static_cast<size_t>(y * out.bbox_w + x)] = 3;
            for (auto [x, y] : out.bg_unk_in_box) st[static_cast<size_t>(y * out.bbox_w + x)] = 6;
            for (int y = 0; y < out.bbox_h; ++y) {
                for (int x = 0; x < out.bbox_w; ++x) {
                    uint8_t v = st[static_cast<size_t>(y * out.bbox_w + x)];
                    if (v != 0) {
                        pat.cells.emplace_back(x, y);
                        pat.lh_states.push_back(v);
                    }
                }
            }
            return to_rle(pat, rule.canonical_name);
        };

        if (!cfg.complete_background) {
            rec.rle = make_partial_rle();
            return rec;
        }

        // Complete partial background into finite still-life using MiniCDCL
        if (rule.lut[0] != 0) {
            // B0 rule cannot form finite still lifes in empty space
            rec.rle = make_partial_rle();
            return rec;
        }

        CellTransitionEncoder encoder(compiled);
        const int max_sim_check = std::max(cfg.max_gen + 64, 512);

        for (int margin : {4, 6, 8}) {
            const int bw = out.bbox_w + 2 * margin;
            const int bh = out.bbox_h + 2 * margin;
            if (bw > 144 || bh > 144) continue;

            // Grid including 1-cell dead border around bw x bh
            const int gw = bw + 2;
            const int gh = bh + 2;

            MiniCDCL solver;
            solver.set_conflict_limit(100000);
            int false_var = solver.new_var();
            solver.add_clause({-false_var});

            std::vector<int> vars(static_cast<size_t>(gw * gh), false_var);
            std::vector<uint8_t> is_dc(static_cast<size_t>(gw * gh), 0);
            for (int y = 1; y <= bh; ++y) {
                for (int x = 1; x <= bw; ++x) {
                    vars[static_cast<size_t>(y * gw + x)] = solver.new_var();
                }
            }

            const int off_x = margin + 1;
            const int off_y = margin + 1;
            for (auto [x, y] : out.bg_on) {
                int v = vars[static_cast<size_t>((y + off_y) * gw + (x + off_x))];
                solver.add_clause({v});
            }
            for (auto [x, y] : out.bg_off_in_box) {
                int v = vars[static_cast<size_t>((y + off_y) * gw + (x + off_x))];
                solver.add_clause({-v});
            }
            for (auto [x, y] : out.dont_check_cells) {
                is_dc[static_cast<size_t>((y + off_y) * gw + (x + off_x))] = 1;
            }

            // Encode next(bg) == bg for every cell (including 1-cell border) except dont_check
            for (int y = 0; y < gh; ++y) {
                for (int x = 0; x < gw; ++x) {
                    if (is_dc[static_cast<size_t>(y * gw + x)]) continue;
                    std::array<int, 9> in_lits{};
                    for (int k = 0; k < 9; ++k) {
                        int nx = x + kNbrDc[k];
                        int ny = y + kNbrDr[k];
                        if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) {
                            in_lits[k] = false_var;
                        } else {
                            in_lits[k] = vars[static_cast<size_t>(ny * gw + nx)];
                        }
                    }
                    int out_lit = vars[static_cast<size_t>(y * gw + x)];
                    encoder.encode(solver, in_lits, out_lit);
                }
            }

            if (!solver.solve()) continue;

            // Extract completed background and gen0
            std::vector<std::pair<int, int>> bg_cells;
            std::vector<std::pair<int, int>> gen0_cells;
            for (int y = 1; y <= bh; ++y) {
                for (int x = 1; x <= bw; ++x) {
                    int v = vars[static_cast<size_t>(y * gw + x)];
                    if (solver.value(v) == 1) {
                        bg_cells.emplace_back(x, y);
                    }
                }
            }

            // Build gen0 = bg ^ changed[0]
            std::vector<uint8_t> gen0_map(static_cast<size_t>(gw * gh), 0);
            for (auto [x, y] : bg_cells) gen0_map[static_cast<size_t>(y * gw + x)] = 1;
            for (auto [x, y] : out.gen0_changed_on) gen0_map[static_cast<size_t>((y + off_y) * gw + (x + off_x))] = 1;
            for (auto [x, y] : out.gen0_changed_off) gen0_map[static_cast<size_t>((y + off_y) * gw + (x + off_x))] = 0;

            for (int y = 1; y <= bh; ++y) {
                for (int x = 1; x <= bw; ++x) {
                    if (gen0_map[static_cast<size_t>(y * gw + x)]) {
                        gen0_cells.emplace_back(x, y);
                    }
                }
            }
            if (gen0_cells.empty()) continue;

            // Verify in SparseTileGrid!
            if (out.dont_check_cells.empty()) {
                Pattern2D bg_pat;
                bg_pat.width = gw;
                bg_pat.height = gh;
                bg_pat.cells = bg_cells;
                SparseTileGrid bg_grid(&compiled);
                bg_grid.load_pattern(bg_pat);
                uint64_t h0 = bg_grid.canonical_hash();
                uint64_t p0 = bg_grid.population();
                bg_grid.step(1);
                if (bg_grid.population() != p0 || bg_grid.canonical_hash() != h0) {
                    continue;
                }
            }

            Pattern2D gen0_pat;
            gen0_pat.width = gw;
            gen0_pat.height = gh;
            gen0_pat.cells = gen0_cells;

            SparseTileGrid sim(&compiled);
            sim.load_pattern(gen0_pat);

            if (out.period >= 2) {
                if (out.settle_gen > 0) {
                    sim.step(out.settle_gen);
                }
                Pattern2D osc_phase = sim.to_pattern();
                if (osc_phase.cells.empty()) continue;

                SparseTileGrid chk(&compiled);
                chk.load_pattern(osc_phase);
                auto pinfo = chk.detect_period_or_ship(compiled, std::max(out.period + 4, 64), out.period + 4);
                if (!pinfo.periodic || pinfo.period != out.period || pinfo.dx != 0 || pinfo.dy != 0) {
                    continue;
                }

                rec.rle = to_rle(osc_phase, rule.canonical_name);
                rec.period = out.period;
                rec.apgcode = encode_apgcode(osc_phase, compiled, std::max(out.period * 2, 64));
                rec.max_gen = std::max(cfg.max_gen, out.period + 4);
                rec.completed = true;
                rec.verified = true;
                return rec;
            } else {
                // Fizzle / stable / maxgen: verify gen0 stabilizes within max_sim_check
                auto pinfo = sim.detect_period_or_ship(compiled, 64, max_sim_check);
                if (!pinfo.periodic) {
                    continue;
                }
                Pattern2D final_pat = sim.to_pattern();
                // Normalize gen0_pat to tight bbox
                int gx0 = gen0_cells[0].first, gx1 = gx0;
                int gy0 = gen0_cells[0].second, gy1 = gy0;
                for (auto [cx, cy] : gen0_cells) {
                    gx0 = std::min(gx0, cx); gx1 = std::max(gx1, cx);
                    gy0 = std::min(gy0, cy); gy1 = std::max(gy1, cy);
                }
                Pattern2D norm_gen0;
                norm_gen0.width = gx1 - gx0 + 1;
                norm_gen0.height = gy1 - gy0 + 1;
                for (auto [cx, cy] : gen0_cells) {
                    norm_gen0.cells.emplace_back(cx - gx0, cy - gy0);
                }
                rec.rle = to_rle(norm_gen0, rule.canonical_name);
                // If already pure p-oscillator/still-life from gen 0 with dx=dy=0?
                // Set period=0 so verify_results.py simulates from gen 0 and confirms stabilization!
                rec.period = 0;
                rec.apgcode = final_pat.cells.empty()
                                  ? std::string("xs0_0")
                                  : encode_apgcode(final_pat, compiled, 64);
                rec.max_gen = max_sim_check;
                rec.completed = true;
                rec.verified = true;
                return rec;
            }
        }

        rec.rle = make_partial_rle();
        rec.completed = false;
        return rec;
    }

    inline bool should_stop() {
        if (shared.stop.load(std::memory_order_relaxed)) return true;
        if (enable_restarts && local_nodes >= slice_end_nodes) {
            if (local_outcomes >= last_local_outcomes + 6) {
                last_local_outcomes = local_outcomes;
                slice_end_nodes = local_nodes + 524288ULL;
            } else {
                slice_aborted = true;
                return true;
            }
        }
        if (shared.cfg->max_time_sec > 0.0 && (local_nodes & 1023ULL) == 0ULL) {
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - shared.start_time).count();
            if (elapsed >= shared.cfg->max_time_sec) {
                shared.stop.store(true, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    inline void maybe_donate_work() {
        if (choices.empty()) return;
        if (enable_restarts) {
            if (replay_idx < replay_prefix.size()) return;
            const uint64_t dnodes = local_nodes - slice_start_nodes;
            const int nth = shared.num_threads.load(std::memory_order_relaxed);
            if (nth <= 1) {
                if (dnodes < 128ULL || (dnodes & 127ULL) != 0ULL) return;
                if (local_round_donations >= 16 || local_queue.size() >= 24) return;
                size_t pushed = 0;
                for (size_t i = replay_prefix.size();
                     i < choices.size() && pushed < 4 && local_round_donations < 16 && local_queue.size() < 24;
                     ++i) {
                    if (!choices[i].tried_second && !choices[i].donated) {
                        choices[i].donated = true;
                        std::vector<uint8_t> path;
                        path.reserve(i + 1);
                        for (size_t j = 0; j < i; ++j) {
                            path.push_back(choices[j].active_val);
                        }
                        path.push_back(static_cast<uint8_t>(1 - choices[i].first_val));
                        local_queue.push_back(std::move(path));
                        ++local_round_donations;
                        ++pushed;
                    }
                }
                return;
            }

            int idle = shared.idle_workers.load(std::memory_order_relaxed);
            if (dnodes != 128ULL && idle <= 0) return;
            if ((dnodes & 127ULL) != 0ULL) return;
            size_t cap = static_cast<size_t>(nth) * 16;
            if (shared.queue_size.load(std::memory_order_relaxed) >= cap) return;

            std::lock_guard<std::mutex> lk(shared.pool_mtx);
            if (shared.task_queue.size() >= cap || shared.round_donations >= 64) return;
            bool donated_any = false;
            size_t pushed = 0;
            for (size_t i = replay_prefix.size();
                 i < choices.size() && pushed < 4 && shared.task_queue.size() < cap && shared.round_donations < 64;
                 ++i) {
                if (!choices[i].tried_second && !choices[i].donated) {
                    choices[i].donated = true;
                    std::vector<uint8_t> path;
                    path.reserve(i + 1);
                    for (size_t j = 0; j < i; ++j) {
                        path.push_back(choices[j].active_val);
                    }
                    path.push_back(static_cast<uint8_t>(1 - choices[i].first_val));
                    shared.task_queue.push_back(std::move(path));
                    ++shared.round_donations;
                    ++pushed;
                    donated_any = true;
                }
            }
            if (donated_any) {
                shared.queue_size.store(shared.task_queue.size(), std::memory_order_relaxed);
                shared.pool_cv.notify_all();
            }
            return;
        }
        if (shared.num_threads.load(std::memory_order_relaxed) <= 1) return;
        if ((local_nodes & 255ULL) != 0ULL) return;
        if (choices.empty()) return;
        int idle = shared.idle_workers.load(std::memory_order_relaxed);
        if (idle <= 0) return;
        if (shared.queue_size.load(std::memory_order_relaxed) >= static_cast<size_t>(idle)) return;

        std::lock_guard<std::mutex> lk(shared.pool_mtx);
        int cur_idle = shared.idle_workers.load(std::memory_order_relaxed);
        if (cur_idle <= 0) return;
        size_t want = static_cast<size_t>(cur_idle);
        if (shared.task_queue.size() >= want) return;

        // Donate shallowest unflipped, undonated choice(s) only for waiting workers
        bool donated_any = false;
        for (size_t i = 0; i < choices.size() && shared.task_queue.size() < want; ++i) {
            if (!choices[i].tried_second && !choices[i].donated) {
                choices[i].donated = true;
                std::vector<uint8_t> path;
                path.reserve(i + 1);
                for (size_t j = 0; j < i; ++j) {
                    path.push_back(choices[j].active_val);
                }
                path.push_back(static_cast<uint8_t>(1 - choices[i].first_val));
                shared.task_queue.push_back(std::move(path));
                donated_any = true;
            }
        }
        if (donated_any) {
            shared.queue_size.store(shared.task_queue.size(), std::memory_order_relaxed);
            shared.pool_cv.notify_all();
        }
    }

    inline uint64_t compute_state_sig1(int gen) const {
        return splitmix64(bg_zobrist ^ z_gen[static_cast<size_t>(gen)] ^ chg_zobrist_hist[gen]);
    }

    inline uint64_t compute_state_sig2(int gen) const {
        return splitmix64(bg_zobrist ^ 0xA5A5A5A55A5A5A5AULL) ^ rolling_sig2_hist[gen];
    }

    // Special replay-safe search wrapper: when a task starts with a donated replay_prefix,
    // each decision inside replay_prefix must NOT branch to its sibling.
    bool search_from_prefix(const std::vector<uint8_t>& prefix) {
        replay_prefix = prefix;
        replay_idx = 0;
        return search_dfs_clean(0);
    }

    bool search_dfs_clean(int gen) {
        if ((local_nodes & 63ULL) == 0ULL && should_stop()) return true;
        if (enable_restarts && shared.exhausted_done.load(std::memory_order_relaxed)) return true;
        ++local_nodes;
        if ((local_nodes & 255ULL) == 0) desktop::visit(256);
        maybe_donate_work();

        const bool use_ng = !enable_restarts || (local_nodes < 16384ULL) || (local_nogood_hits > 0);
        const bool check_nogood = use_ng && (gen >= 2) && (replay_idx >= replay_prefix.size()) && (choices.size() >= 3);
        uint64_t sig1 = 0, sig2 = 0;
        size_t ng_idx = 0;
        if (check_nogood) {
            sig1 = compute_state_sig1(gen);
            sig2 = compute_state_sig2(gen);
            ng_idx = static_cast<size_t>(sig1) & (kNogoodSize - 1);
            if (nogood[ng_idx].sig1 == sig1 && nogood[ng_idx].sig2 == sig2) {
                ++local_nogood_hits;
                return false;
            }
        }

        bool found_any = false;
        int rmin = H, rmax = -1;
        int next_chg_rmin = H, next_chg_rmax = -1;
        int br_r = -1, br_c = -1;

        if (!evaluate_wavefront(gen, rmin, rmax, next_chg_rmin, next_chg_rmax, br_r, br_c)) {
            if (check_nogood && !should_stop()) {
                nogood[ng_idx] = NogoodSlot{sig1, sig2};
            }
            return false;
        }

        if (br_r >= 0 || pick_branch_cell(gen, rmin, rmax, br_r, br_c)) {
            const bool forced_by_prefix = (replay_idx < replay_prefix.size());
            uint8_t first_v = forced_by_prefix ? replay_prefix[replay_idx++] : pick_branch_val();
            size_t saved_trail = trail.size();

            ChoiceFrame frame;
            frame.gen = gen;
            frame.trail_pos = saved_trail;
            frame.r = static_cast<uint16_t>(br_r);
            frame.c = static_cast<uint16_t>(br_c);
            frame.first_val = first_v;
            frame.active_val = first_v;
            frame.tried_second = forced_by_prefix;
            frame.donated = forced_by_prefix;
            frame.saved_rng = rng;
            choices.push_back(frame);

            if (set_bg_and_propagate(br_r, br_c, first_v)) {
                if (search_dfs_clean(gen)) found_any = true;
            } else {
                ++local_prunes_cons;
            }
            undo_to(saved_trail);
            if (slice_aborted) {
                bool any_donated = choices.back().donated || choices.back().descendant_donated;
                choices.pop_back();
                if (any_donated && !choices.empty()) choices.back().descendant_donated = true;
                return true;
            }

            bool was_donated = choices.back().donated;
            if (!forced_by_prefix && !was_donated && !should_stop()) {
                choices.back().tried_second = true;
                choices.back().active_val = static_cast<uint8_t>(1 - first_v);
                if (set_bg_and_propagate(br_r, br_c, static_cast<uint8_t>(1 - first_v))) {
                    if (search_dfs_clean(gen)) found_any = true;
                } else {
                    ++local_prunes_cons;
                }
                undo_to(saved_trail);
                if (slice_aborted) {
                    bool any_donated = choices.back().donated || choices.back().descendant_donated;
                    choices.pop_back();
                    if (any_donated && !choices.empty()) choices.back().descendant_donated = true;
                    return true;
                }
            }
            was_donated = choices.back().donated;
            bool desc_donated = choices.back().descendant_donated;
            choices.pop_back();
            if ((was_donated || desc_donated) && !choices.empty()) {
                choices.back().descendant_donated = true;
            }

            if (!found_any && check_nogood && !was_donated && !desc_donated && !forced_by_prefix && !should_stop()) {
                nogood[ng_idx] = NogoodSlot{sig1, sig2};
            }
            return found_any;
        }

        int next_gen = gen + 1;
        // Clear old active rows in changed_hist[next_gen], copy new active rows
        int old_r0 = chg_rmin[next_gen];
        int old_r1 = chg_rmax[next_gen];
        for (int r = old_r0; r <= old_r1; ++r) {
            changed_hist[next_gen][r] = Traits::zero();
        }
        for (int r = next_chg_rmin; r <= next_chg_rmax; ++r) {
            changed_hist[next_gen][r] = sc_next_chg[r];
        }
        chg_rmin[next_gen] = next_chg_rmin;
        chg_rmax[next_gen] = next_chg_rmax;

        uint64_t next_z = hash_changed_plane(changed_hist[next_gen], next_chg_rmin, next_chg_rmax);
        chg_zobrist_hist[next_gen] = next_z;
        rolling_sig2_hist[next_gen] =
            rolling_sig2_hist[gen] ^ splitmix64(next_z + static_cast<uint64_t>(next_gen) * 0x517cc1b727220a95ULL);

        if (next_gen < static_cast<int>(shared.setup.req_chg_count.size())) {
            int req = shared.setup.req_chg_count[static_cast<size_t>(next_gen)];
            int cnt = 0;
            for (int r = next_chg_rmin; r <= next_chg_rmax; ++r) {
                cnt += Traits::popcnt(changed_hist[next_gen][r]);
            }
            if ((req >= 0 && cnt != req) || (req < 0 && cnt == -req)) {
                ++local_prunes_changed;
                return false;
            }
        }

        const bool any_chg = (next_chg_rmax >= next_chg_rmin);

        if (!any_chg && is_bg_stable_on_dontcheck()) {
            emit_outcome(next_gen, 1, next_gen, true, false);
            return true;
        }

        int matched_g = -1;
        for (int g = next_gen - 1; g >= 0; --g) {
            if (chg_zobrist_hist[g] != next_z) continue;
            if (chg_rmin[g] != next_chg_rmin || chg_rmax[g] != next_chg_rmax) continue;
            bool eq = true;
            for (int r = next_chg_rmin; r <= next_chg_rmax; ++r) {
                if (!(changed_hist[g][r] == changed_hist[next_gen][r])) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                matched_g = g;
                break;
            }
        }

        if (matched_g >= 0) {
            int p = next_gen - matched_g;
            bool is_stab = (p == 1);
            emit_outcome(next_gen, p, matched_g, false, is_stab);
            return true;
        }

        if (next_gen >= eff_max_gen) {
            const bool suppress_maxgen = shared.setup.skip_maxgen;
            if (eff_max_gen >= shared.setup.max_gen && !suppress_maxgen) {
                emit_outcome(next_gen, 0, next_gen, false, false);
                return true;
            }
            return false;
        }

        return search_dfs_clean(next_gen);
    }

    void flush_stats() {
        desktop::visit(local_nodes & 255ULL);
        shared.nodes_explored.fetch_add(local_nodes, std::memory_order_relaxed);
        shared.prunes_changed.fetch_add(local_prunes_changed, std::memory_order_relaxed);
        shared.prunes_consistency.fetch_add(local_prunes_cons, std::memory_order_relaxed);
        shared.nogood_hits.fetch_add(local_nogood_hits, std::memory_order_relaxed);
        local_nodes = local_prunes_changed = local_prunes_cons = local_nogood_hits = 0;
    }
};

template <int N>
void run_drifter_with_dim(DrifterShared& shared, int H, int W, int shift_r, int shift_c) {
    const int nthreads = std::max(1, shared.cfg->threads);
    shared.num_threads.store(nthreads, std::memory_order_relaxed);
    const bool use_restarts = !shared.cfg->complete_background &&
                              (shared.cfg->max_time_sec > 0.0 || shared.cfg->max_outcomes > 0);
    constexpr uint64_t kRestartSliceNodes = 524288ULL;

    if (nthreads == 1) {
        DrifterWorker<N> worker(shared, H, W, shift_r, shift_c, shared.setup.seed);
        if (worker.initialize_board()) {
            // Check gen 0 req_chg_count if specified
            bool ok0 = true;
            if (!shared.setup.req_chg_count.empty()) {
                int req0 = shared.setup.req_chg_count[0];
                int cnt0 = 0;
                for (int r = 1; r < H - 1; ++r) cnt0 += GridTraits<N>::popcnt(worker.changed_hist[0][r]);
                if ((req0 >= 0 && cnt0 != req0) || (req0 < 0 && cnt0 == -req0)) ok0 = false;
            }
            if (ok0) {
                if (!use_restarts) {
                    worker.search_from_prefix({});
                } else {
                    const size_t base_trail = worker.trail.size();
                    worker.enable_restarts = true;
                    worker.eff_max_gen = shared.setup.max_gen;
                    uint64_t cur_slice_nodes = kRestartSliceNodes;
                    uint64_t round = 0;
                    size_t round_start_outcomes = 0;
                    bool any_round_abort = false;
                    worker.local_round_donations = 0;
                    worker.local_queue.push_back(std::vector<uint8_t>{});
                    while (!shared.stop.load(std::memory_order_relaxed)) {
                        if (worker.local_queue.empty()) {
                            if (!any_round_abort) {
                                shared.exhausted_done.store(true, std::memory_order_relaxed);
                                break;
                            }
                            any_round_abort = false;
                            if (worker.local_outcomes == round_start_outcomes && cur_slice_nodes < (1ULL << 24)) {
                                cur_slice_nodes <<= 1;
                            }
                            round_start_outcomes = worker.local_outcomes;
                            ++round;
                            worker.local_round_donations = 0;
                            uint64_t s = splitmix64(shared.setup.seed ^ (round * 0x9e3779b97f4a7c15ULL));
                            worker.rng = s ? s : 1;
                            worker.local_queue.push_back(std::vector<uint8_t>{});
                        }
                        std::vector<uint8_t> task = std::move(worker.local_queue.front());
                        worker.local_queue.pop_front();

                        worker.undo_to(base_trail);
                        worker.choices.clear();
                        worker.slice_aborted = false;
                        worker.restart_attempt = round;
                        const uint64_t init_slice = (round == 0 && task.empty()) ? 1048576ULL : cur_slice_nodes;
                        worker.cur_slice_len = cur_slice_nodes;
                        worker.slice_start_nodes = worker.local_nodes;
                        worker.last_local_outcomes = worker.local_outcomes;
                        worker.slice_end_nodes = worker.local_nodes + init_slice;
                        worker.search_from_prefix(task);
                        if (worker.slice_aborted) {
                            any_round_abort = true;
                            shared.any_slice_aborted.store(true, std::memory_order_relaxed);
                        }
                    }
                }
            }
        }
        worker.flush_stats();
        return;
    }

    // Multi-threaded work-stealing (FIFO + bounded slices for --complete 0; LIFO exact for --complete 1)
    {
        std::lock_guard<std::mutex> lk(shared.pool_mtx);
        shared.restart_slice_nodes = kRestartSliceNodes;
        shared.restart_round = 0;
        shared.round_donations = 0;
        shared.task_queue.push_back(std::vector<uint8_t>{});
        shared.queue_size.store(1, std::memory_order_relaxed);
    }

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nthreads));
    for (int tid = 0; tid < nthreads; ++tid) {
        threads.emplace_back([&, tid]() {
            uint64_t tseed = (tid == 0)
                                 ? shared.setup.seed
                                 : splitmix64(shared.setup.seed + static_cast<uint64_t>(tid) * 0x9e3779b97f4a7c15ULL);
            DrifterWorker<N> worker(shared, H, W, shift_r, shift_c, tseed);
            if (!worker.initialize_board()) {
                return;
            }
            if (!shared.setup.req_chg_count.empty()) {
                int req0 = shared.setup.req_chg_count[0];
                int cnt0 = 0;
                for (int r = 1; r < H - 1; ++r) cnt0 += GridTraits<N>::popcnt(worker.changed_hist[0][r]);
                if ((req0 >= 0 && cnt0 != req0) || (req0 < 0 && cnt0 == -req0)) return;
            }
            const size_t base_trail = worker.trail.size();
            if (use_restarts) {
                worker.enable_restarts = true;
                worker.eff_max_gen = shared.setup.max_gen;
            }

            while (!shared.stop.load(std::memory_order_relaxed)) {
                std::vector<uint8_t> task;
                uint64_t slice_len = kRestartSliceNodes;
                uint64_t cur_round = 0;
                {
                    std::unique_lock<std::mutex> lk(shared.pool_mtx);
                    shared.idle_workers.fetch_add(1, std::memory_order_relaxed);
                    while (shared.task_queue.empty() && !shared.all_done && !shared.stop.load(std::memory_order_relaxed)) {
                        if (shared.active_workers.load(std::memory_order_relaxed) == 0) {
                            if (use_restarts && shared.any_slice_aborted.exchange(false, std::memory_order_relaxed)) {
                                if (shared.emitted_count.load(std::memory_order_relaxed) == 0 &&
                                    shared.restart_slice_nodes < (1ULL << 24)) {
                                    shared.restart_slice_nodes <<= 1;
                                }
                                ++shared.restart_round;
                                shared.round_donations = 0;
                                shared.task_queue.push_back(std::vector<uint8_t>{});
                                shared.queue_size.store(1, std::memory_order_relaxed);
                                shared.pool_cv.notify_all();
                                break;
                            }
                            shared.all_done = true;
                            if (use_restarts) shared.exhausted_done.store(true, std::memory_order_relaxed);
                            shared.pool_cv.notify_all();
                            break;
                        }
                        shared.pool_cv.wait(lk);
                    }
                    shared.idle_workers.fetch_sub(1, std::memory_order_relaxed);
                    if (shared.all_done || shared.stop.load(std::memory_order_relaxed) || shared.task_queue.empty()) {
                        break;
                    }
                    if (use_restarts) {
                        task = std::move(shared.task_queue.front());
                        shared.task_queue.pop_front();
                    } else {
                        task = std::move(shared.task_queue.back());
                        shared.task_queue.pop_back();
                    }
                    slice_len = shared.restart_slice_nodes;
                    cur_round = shared.restart_round;
                    shared.queue_size.store(shared.task_queue.size(), std::memory_order_relaxed);
                    shared.active_workers.fetch_add(1, std::memory_order_relaxed);
                }

                worker.undo_to(base_trail);
                worker.choices.clear();
                if (use_restarts) {
                    worker.slice_aborted = false;
                    worker.restart_attempt = cur_round;
                    worker.cur_slice_len = slice_len;
                    worker.slice_start_nodes = worker.local_nodes;
                    worker.last_local_outcomes = worker.local_outcomes;
                    worker.slice_end_nodes = worker.local_nodes + slice_len;
                    uint64_t s = splitmix64(tseed ^ (cur_round * 0x9e3779b97f4a7c15ULL));
                    worker.rng = s ? s : 1;
                }
                worker.search_from_prefix(task);

                {
                    std::lock_guard<std::mutex> lk(shared.pool_mtx);
                    if (use_restarts && worker.slice_aborted) {
                        shared.any_slice_aborted.store(true, std::memory_order_relaxed);
                    }
                    int rem = shared.active_workers.fetch_sub(1, std::memory_order_relaxed) - 1;
                    if (rem == 0 && shared.task_queue.empty()) {
                        if (use_restarts && shared.any_slice_aborted.exchange(false, std::memory_order_relaxed)) {
                            if (shared.emitted_count.load(std::memory_order_relaxed) == 0 &&
                                shared.restart_slice_nodes < (1ULL << 24)) {
                                shared.restart_slice_nodes <<= 1;
                            }
                            ++shared.restart_round;
                            shared.round_donations = 0;
                            shared.task_queue.push_back(std::vector<uint8_t>{});
                            shared.queue_size.store(1, std::memory_order_relaxed);
                        } else {
                            shared.all_done = true;
                            if (use_restarts) shared.exhausted_done.store(true, std::memory_order_relaxed);
                        }
                    }
                    shared.pool_cv.notify_all();
                }
            }
            worker.flush_stats();
        });
    }
    for (auto& th : threads) th.join();
}

ReactResult run_drifter_engine(const ReactConfig& cfg,
                               const RuleSpec& passed_rule,
                               const CompiledRule& passed_compiled) {
    DrSetup setup = parse_dr_setup(cfg);

    RuleSpec local_rule;
    std::unique_ptr<CompiledRule> local_compiled;
    const RuleSpec* eff_rule = &passed_rule;
    const CompiledRule* eff_compiled = &passed_compiled;
    if (setup.has_rule_override && setup.rule_override != passed_rule.canonical_name) {
        local_rule = parse_rule(setup.rule_override);
        if (local_rule.canonical_name != passed_rule.canonical_name) {
            local_compiled = std::make_unique<CompiledRule>(local_rule, passed_compiled.cpu());
            eff_rule = &local_rule;
            eff_compiled = local_compiled.get();
        }
    }

    if (eff_rule->lut[0] != 0) {
        throw std::invalid_argument("react_engine does not support B0 rules (lut[0] == 1)");
    }

    // Force lazy tri_tables initialization once before spawning worker threads
    const TriRuleTables& tri = eff_compiled->tri_tables();

    // Decide 64x64 fast path vs 128x128 extended path (and exact symmetry-preserving shift)
    int H = setup.H;
    int W = setup.W;
    int shift_r = 0;
    int shift_c = 0;
    bool use_128 = false;

    if (H > 64 || W > 64) {
        // Try symmetry-preserving crop into 63x63 or 64x64 if ops & active margin fit comfortably!
        int target_h = (H & 1) ? 63 : 64;
        int target_w = (W & 1) ? 63 : 64;
        int sr = (H - target_h) / 2;
        int sc = (W - target_w) / 2;
        bool fits = (setup.max_height <= 32 && setup.max_width <= 32);
        if (fits) {
            for (const auto& op : setup.ops) {
                if (op.kind == PatternOp::ReadGrid) {
                    int r_end = op.r + static_cast<int>(op.lines.size());
                    int max_len = 0;
                    for (const auto& l : op.lines) max_len = std::max(max_len, static_cast<int>(l.size()));
                    if (op.r - sr < 10 || r_end - sr > target_h - 10 ||
                        op.c - sc < 10 || op.c + max_len - sc > target_w - 10) {
                        fits = false;
                        break;
                    }
                } else if (op.kind == PatternOp::ReadRLE) {
                    int pw = op.pat_w;
                    int ph = op.pat_h;
                    if (pw <= 0 || ph <= 0) {
                        Pattern2D p = parse_rle(op.rle_text);
                        pw = std::max(1, p.width);
                        ph = std::max(1, p.height);
                    }
                    if (op.r - sr < 10 || op.r + ph - sr > target_h - 10 ||
                        op.c - sc < 10 || op.c + pw - sc > target_w - 10) {
                        fits = false;
                        break;
                    }
                } else {
                    if (op.reg.minr - sr < 2 || op.reg.maxr - sr >= target_h - 2 ||
                        op.reg.minc - sc < 2 || op.reg.maxc - sc >= target_w - 2) {
                        fits = false;
                        break;
                    }
                }
            }
        }
        if (fits) {
            H = target_h;
            W = target_w;
            shift_r = sr;
            shift_c = sc;
            use_128 = false;
        } else {
            use_128 = true;
            H = std::min(H, 128);
            W = std::min(W, 128);
        }
    }

    DrifterShared shared;
    shared.cfg = &cfg;
    shared.rule = eff_rule;
    desktop::reset();
    desktop::send_rule(*eff_rule);
    shared.compiled = eff_compiled;
    shared.tri = &tri;
    shared.accel = build_rule_accel(*eff_rule);
    shared.setup = std::move(setup);
    shared.start_time = std::chrono::steady_clock::now();
    desktop::report("search", true);

    if (use_128) {
        run_drifter_with_dim<128>(shared, H, W, shift_r, shift_c);
    } else {
        run_drifter_with_dim<64>(shared, H, W, shift_r, shift_c);
    }

    auto end_time = std::chrono::steady_clock::now();
    ReactResult res;
    res.rule = eff_rule->canonical_name;
    res.mode = ReactMode::Drifter;
    res.nodes_explored = shared.nodes_explored.load();
    desktop::report("search", true);
    res.prunes_changed = shared.prunes_changed.load();
    res.prunes_consistency = shared.prunes_consistency.load();
    res.nogood_hits = shared.nogood_hits.load();
    res.elapsed_sec = std::chrono::duration<double>(end_time - shared.start_time).count();
    res.exhausted = !shared.stop.load() && (!shared.any_slice_aborted.load() || shared.exhausted_done.load());
    res.records = std::move(shared.records);
    return res;
}

// =============================================================================
// 4. Engine B: Sparse Dirty-Tile / Bitboard Catalyst Search (--mode catalyst)
// =============================================================================

std::vector<Pattern2D> parse_catalyst_library(const std::string& text) {
    std::vector<Pattern2D> out;
    std::istringstream iss(text);
    std::string line;
    std::string block;
    bool has_data = false;

    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        block += line + "\n";
        std::string t = trim_str(line);
        if (!t.empty() && t[0] != '#' && t[0] != 'x') {
            has_data = true;
        }
        if (has_data && t[0] != '#' && t.find('!') != std::string::npos) {
            Pattern2D pat = parse_rle(block);
            if (!pat.cells.empty()) {
                // Normalize to (0, 0)
                int minx = pat.cells[0].first, maxx = minx;
                int miny = pat.cells[0].second, maxy = miny;
                for (auto [x, y] : pat.cells) {
                    minx = std::min(minx, x); maxx = std::max(maxx, x);
                    miny = std::min(miny, y); maxy = std::max(maxy, y);
                }
                Pattern2D norm;
                norm.width = maxx - minx + 1;
                norm.height = maxy - miny + 1;
                for (auto [x, y] : pat.cells) {
                    norm.cells.emplace_back(x - minx, y - miny);
                }
                std::sort(norm.cells.begin(), norm.cells.end());
                norm.cells.erase(std::unique(norm.cells.begin(), norm.cells.end()), norm.cells.end());
                out.push_back(std::move(norm));
            }
            block.clear();
            has_data = false;
        }
    }
    if (has_data && !trim_str(block).empty()) {
        Pattern2D pat = parse_rle(block);
        if (!pat.cells.empty()) {
            int minx = pat.cells[0].first, maxx = minx;
            int miny = pat.cells[0].second, maxy = miny;
            for (auto [x, y] : pat.cells) {
                minx = std::min(minx, x); maxx = std::max(maxx, x);
                miny = std::min(miny, y); maxy = std::max(maxy, y);
            }
            Pattern2D norm;
            norm.width = maxx - minx + 1;
            norm.height = maxy - miny + 1;
            for (auto [x, y] : pat.cells) norm.cells.emplace_back(x - minx, y - miny);
            std::sort(norm.cells.begin(), norm.cells.end());
            norm.cells.erase(std::unique(norm.cells.begin(), norm.cells.end()), norm.cells.end());
            out.push_back(std::move(norm));
        }
    }
    return out;
}

std::vector<Pattern2D> generate_rule_orientations(const Pattern2D& pat, const RuleSymmetry& sym) {
    // D8 transforms: 0=id, 1=rot90, 2=rot180, 3=rot270, 4=flip_h, 5=flip_v, 6=flip_diag, 7=flip_anti
    std::array<bool, 8> allowed{};
    allowed[0] = true;
    if (sym.is_isotropic) {
        allowed.fill(true);
    } else {
        if (sym.rot90) { allowed[1] = true; allowed[2] = true; allowed[3] = true; }
        if (sym.rot180) { allowed[2] = true; }
        if (sym.flip_h) { allowed[4] = true; }
        if (sym.flip_v) { allowed[5] = true; }
        if (sym.flip_diag) { allowed[6] = true; }
        if (sym.flip_anti) { allowed[7] = true; }
    }

    std::vector<Pattern2D> res;
    for (int op = 0; op < 8; ++op) {
        if (!allowed[op]) continue;
        std::vector<std::pair<int, int>> pts;
        pts.reserve(pat.cells.size());
        int minx = std::numeric_limits<int>::max();
        int miny = std::numeric_limits<int>::max();
        int maxx = std::numeric_limits<int>::min();
        int maxy = std::numeric_limits<int>::min();
        for (auto [x, y] : pat.cells) {
            int nx = x, ny = y;
            switch (op) {
                case 0: nx = x; ny = y; break;
                case 1: nx = -y; ny = x; break;
                case 2: nx = -x; ny = -y; break;
                case 3: nx = y; ny = -x; break;
                case 4: nx = -x; ny = y; break;
                case 5: nx = x; ny = -y; break;
                case 6: nx = y; ny = x; break;
                case 7: nx = -y; ny = -x; break;
            }
            pts.emplace_back(nx, ny);
            minx = std::min(minx, nx); maxx = std::max(maxx, nx);
            miny = std::min(miny, ny); maxy = std::max(maxy, ny);
        }
        for (auto& p : pts) {
            p.first -= minx;
            p.second -= miny;
        }
        std::sort(pts.begin(), pts.end());
        bool dup = false;
        for (const auto& existing : res) {
            if (existing.cells == pts) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            Pattern2D ori;
            ori.width = maxx - minx + 1;
            ori.height = maxy - miny + 1;
            ori.cells = std::move(pts);
            res.push_back(std::move(ori));
        }
    }
    return res;
}

struct CatalystVariant {
    Pattern2D pat;
    std::array<uint64_t, 64> rows{};
    std::array<uint64_t, 64> halo{};
};

inline void dilate_64x64(const std::array<uint64_t, 64>& src, std::array<uint64_t, 64>& dst) {
    for (int y = 0; y < 64; ++y) {
        uint64_t b = src[y];
        if (y > 0) b |= src[y - 1];
        if (y + 1 < 64) b |= src[y + 1];
        dst[y] = (b << 1) | b | (b >> 1);
    }
}

inline void bbox_64x64(const uint64_t rows[64], int& out_w, int& out_h) {
    uint64_t all = 0;
    int miny = 64, maxy = -1;
    for (int y = 0; y < 64; ++y) {
        if (rows[y]) {
            all |= rows[y];
            if (y < miny) miny = y;
            maxy = y;
        }
    }
    if (!all) {
        out_w = out_h = 0;
        return;
    }
    int minx = std::countr_zero(all);
    int maxx = 63 - std::countl_zero(all);
    out_w = maxx - minx + 1;
    out_h = maxy - miny + 1;
}

ReactResult run_catalyst_engine(const ReactConfig& cfg,
                                const RuleSpec& rule,
                                const CompiledRule& compiled) {
    if (rule.lut[0] != 0) {
        throw std::invalid_argument("react_engine does not support B0 rules (lut[0] == 1)");
    }

    desktop::reset();
    auto t_start = std::chrono::steady_clock::now();
    desktop::report("search", true);
    ReactResult res;
    res.rule = rule.canonical_name;
    res.mode = ReactMode::Catalyst;

    std::string input_rule;
    Pattern2D active_pat = parse_rle(cfg.input_text, &input_rule);
    if (active_pat.cells.empty()) {
        res.exhausted = true;
        desktop::report("search", true);
        return res;
    }

    // Normalize active_pat to (0,0)
    int ax0 = active_pat.cells[0].first, ax1 = ax0;
    int ay0 = active_pat.cells[0].second, ay1 = ay0;
    for (auto [x, y] : active_pat.cells) {
        ax0 = std::min(ax0, x); ax1 = std::max(ax1, x);
        ay0 = std::min(ay0, y); ay1 = std::max(ay1, y);
    }
    Pattern2D norm_active;
    norm_active.width = ax1 - ax0 + 1;
    norm_active.height = ay1 - ay0 + 1;
    for (auto [x, y] : active_pat.cells) {
        norm_active.cells.emplace_back(x - ax0, y - ay0);
    }

    std::vector<Pattern2D> raw_cats = parse_catalyst_library(cfg.catalysts_text);
    if (raw_cats.empty()) {
        // Fallback default small B3/S23 catalyst library if empty
        raw_cats = parse_catalyst_library("2o$obo$2bo$2b2o!\n2o$2o!\nbo$obo$obo$bo!\n");
    }

    // Filter to valid still-lifes under `rule` and build allowed orientations
    std::vector<Pattern2D> oriented_cats;
    for (const Pattern2D& c : raw_cats) {
        SparseTileGrid chk(&compiled);
        chk.load_pattern(c);
        uint64_t h0 = chk.canonical_hash();
        uint64_t p0 = chk.population();
        chk.step(1);
        if (chk.population() != p0 || chk.canonical_hash() != h0) continue;

        auto oris = generate_rule_orientations(c, rule.sym);
        for (auto& o : oris) oriented_cats.push_back(std::move(o));
    }

    if (oriented_cats.empty()) {
        res.exhausted = true;
        return res;
    }

    const int max_gen = std::max(1, cfg.max_gen);
    const int max_restore = std::max(1, std::min(cfg.max_restore_gen, max_gen));
    const int ox_active = (64 - norm_active.width) / 2;
    const int oy_active = (64 - norm_active.height) / 2;

    // Pre-simulate unperturbed active reaction inside 64x64
    std::vector<std::array<uint64_t, 64>> active_traj(static_cast<size_t>(max_gen) + 1);
    std::vector<std::array<uint64_t, 64>> active_halo_traj(static_cast<size_t>(max_gen) + 1);
    std::array<uint64_t, 64> active_halo_union{};

    for (auto [x, y] : norm_active.cells) {
        int gx = ox_active + x;
        int gy = oy_active + y;
        if (gx >= 2 && gx < 62 && gy >= 2 && gy < 62) {
            active_traj[0][gy] |= (1ULL << gx);
        }
    }
    dilate_64x64(active_traj[0], active_halo_traj[0]);
    for (int y = 0; y < 64; ++y) active_halo_union[y] |= active_halo_traj[0][y];

    int valid_active_gens = 0;
    for (int t = 0; t < max_gen; ++t) {
        compiled.step_64x64_scalar(active_traj[t].data(), active_traj[t + 1].data());
        bool touch_border = false;
        if ((active_traj[t + 1][1] | active_traj[t + 1][62]) != 0) touch_border = true;
        for (int y = 0; y < 64; ++y) {
            if (active_traj[t + 1][y] & ((1ULL << 1) | (1ULL << 62))) touch_border = true;
        }
        if (touch_border) break;
        dilate_64x64(active_traj[t + 1], active_halo_traj[t + 1]);
        for (int y = 0; y < 64; ++y) active_halo_union[y] |= active_halo_traj[t + 1][y];
        valid_active_gens = t + 1;
    }

    // Build candidate 1-catalyst placements
    struct Candidate1 {
        int cat_idx = 0;
        int dx = 0;
        int dy = 0;
        int t_hit = 0;
        std::array<uint64_t, 64> cat_rows{};
        std::array<uint64_t, 64> cat_halo{};
    };
    std::vector<Candidate1> cands1;

    for (size_t ci = 0; ci < oriented_cats.size(); ++ci) {
        const Pattern2D& cat = oriented_cats[ci];
        for (int dy = 3; dy <= 60 - cat.height; ++dy) {
            for (int dx = 3; dx <= 60 - cat.width; ++dx) {
                std::array<uint64_t, 64> c_rows{};
                for (auto [cx, cy] : cat.cells) {
                    c_rows[dy + cy] |= (1ULL << (dx + cx));
                }
                // Require disjoint from gen-0 active_halo_traj[0] (clean initial separation)
                bool overlap0 = false;
                bool touches_union = false;
                for (int y = dy - 1; y <= dy + cat.height; ++y) {
                    if (c_rows[y] & active_halo_traj[0][y]) {
                        overlap0 = true;
                        break;
                    }
                    if (c_rows[y] & active_halo_union[y]) {
                        touches_union = true;
                    }
                }
                if (overlap0 || !touches_union) continue;

                // Find exact first interaction generation t_hit
                std::array<uint64_t, 64> c_halo{};
                dilate_64x64(c_rows, c_halo);
                int t_hit = -1;
                for (int t = 0; t <= valid_active_gens; ++t) {
                    for (int y = std::max(0, dy - 2); y <= std::min(63, dy + cat.height + 1); ++y) {
                        if (c_halo[y] & active_halo_traj[t][y]) {
                            t_hit = t;
                            break;
                        }
                    }
                    if (t_hit >= 0) break;
                }
                if (t_hit < 0) continue;

                Candidate1 cand;
                cand.cat_idx = static_cast<int>(ci);
                cand.dx = dx;
                cand.dy = dy;
                cand.t_hit = t_hit;
                cand.cat_rows = c_rows;
                cand.cat_halo = c_halo;
                cands1.push_back(std::move(cand));
            }
        }
    }

    // Order by earliest interaction time (closest catalysts first)
    std::stable_sort(cands1.begin(), cands1.end(), [](const Candidate1& a, const Candidate1& b) {
        return a.t_hit < b.t_hit;
    });

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> nodes{0};
    std::atomic<uint64_t> prunes_box{0};
    std::atomic<size_t> next_idx{0};
    std::mutex out_mtx;
    std::unordered_set<uint64_t> seen_outcomes;
    std::vector<SearchRecord> records;

    auto verify_and_record = [&](const std::array<uint64_t, 64>& init_rows,
                                 const std::array<uint64_t, 64>& cat_rows,
                                 const std::array<uint64_t, 64>& cat_halo,
                                 int restore_g,
                                 const std::vector<int>& cat_indices) {
        if (stop.load(std::memory_order_relaxed)) return;

        // Verify independently on unbounded SparseTileGrid!
        SparseTileGrid sim(&compiled);
        sim.load_64x64(init_rows.data());

        // Check catalyst restoration & outcome cleanly in unbounded grid
        int cat_pop = 0;
        for (int y = 0; y < 64; ++y) cat_pop += std::popcount(cat_rows[y]);

        bool restored_ok = false;
        int settled_p = 0;
        uint64_t h_init = sim.canonical_hash();
        uint64_t pop_init = sim.population();
        std::vector<std::pair<uint64_t, uint64_t>> seen_hashes;
        seen_hashes.emplace_back(h_init, pop_init);

        for (int g = 1; g <= max_gen; ++g) {
            sim.step(1);
            if (g <= max_restore && !restored_ok) {
                bool match = true;
                for (int y = 0; y < 64 && match; ++y) {
                    uint64_t hm = cat_halo[y];
                    if (!hm) continue;
                    while (hm) {
                        int x = std::countr_zero(hm);
                        hm &= (hm - 1);
                        bool expected = ((cat_rows[y] >> x) & 1ULL) != 0;
                        if (sim.get_cell(x, y) != expected) {
                            match = false;
                            break;
                        }
                    }
                }
                if (match) restored_ok = true;
            }
            if (g >= restore_g) {
                uint64_t hg = sim.canonical_hash();
                uint64_t pg = sim.population();
                // Check p1/p2/periodic
                for (int prev_g = g - 1; prev_g >= 0; --prev_g) {
                    if (seen_hashes[prev_g].first == hg && seen_hashes[prev_g].second == pg) {
                        // Confirm exact stationary periodicity if prev_g == 0 or stable
                        int p = g - prev_g;
                        settled_p = p;
                        break;
                    }
                }
                if (settled_p > 0) break;
                seen_hashes.emplace_back(hg, pg);
            } else {
                seen_hashes.emplace_back(sim.canonical_hash(), sim.population());
            }
        }
        if (!restored_ok) return;

        // Ensure catalyst is still intact at end of simulation
        for (int y = 0; y < 64; ++y) {
            uint64_t cm = cat_rows[y];
            while (cm) {
                int x = std::countr_zero(cm);
                cm &= (cm - 1);
                if (!sim.get_cell(x, y)) return;
            }
        }

        // Extract initial combined Pattern2D
        Pattern2D comb_pat;
        int minx = 64, maxx = -1, miny = 64, maxy = -1;
        for (int y = 0; y < 64; ++y) {
            uint64_t r = init_rows[y];
            while (r) {
                int x = std::countr_zero(r);
                r &= (r - 1);
                minx = std::min(minx, x); maxx = std::max(maxx, x);
                miny = std::min(miny, y); maxy = std::max(maxy, y);
            }
        }
        if (maxx < minx) return;
        comb_pat.width = maxx - minx + 1;
        comb_pat.height = maxy - miny + 1;
        for (int y = miny; y <= maxy; ++y) {
            uint64_t r = init_rows[y];
            while (r) {
                int x = std::countr_zero(r);
                r &= (r - 1);
                comb_pat.cells.emplace_back(x - minx, y - miny);
            }
        }

        // Check if initial pattern itself is strictly periodic (no transient)
        int claimed_period = 0;
        if (settled_p > 0) {
            SparseTileGrid pchk(&compiled);
            pchk.load_pattern(comb_pat);
            auto pinfo = pchk.detect_period_or_ship(compiled, settled_p, settled_p);
            if (pinfo.periodic && pinfo.period == settled_p && pinfo.dx == 0 && pinfo.dy == 0) {
                claimed_period = settled_p;
            }
        }

        // Ensure outcome stabilizes within 1024 gens in SparseTileGrid (so verify_results.py always passes)
        if (claimed_period == 0 && settled_p == 0) {
            auto pinfo = sim.detect_period_or_ship(compiled, 64, 512);
            if (!pinfo.periodic) return;
        }

        Pattern2D final_pat = sim.to_pattern();
        std::string apg = final_pat.cells.empty()
                              ? std::string("xs0_0")
                              : encode_apgcode(final_pat, compiled, 128);
        std::string rle = to_rle(comb_pat, rule.canonical_name);

        // Build shifted active_rle (exact coordinates matching comb_pat) and catalyst_rles
        Pattern2D shifted_active;
        shifted_active.width = comb_pat.width;
        shifted_active.height = comb_pat.height;
        shifted_active.cells.reserve(norm_active.cells.size());
        for (auto [ax, ay] : norm_active.cells) {
            shifted_active.cells.emplace_back(ox_active + ax - minx, oy_active + ay - miny);
        }
        std::string act_rle = to_rle(shifted_active, rule.canonical_name);
        std::vector<std::string> cat_rles_vec;
        cat_rles_vec.reserve(cat_indices.size());
        for (int ci : cat_indices) {
            cat_rles_vec.push_back(to_rle(oriented_cats[static_cast<size_t>(ci)], rule.canonical_name));
        }

        // Deduplicate by initial-combined canonical hash
        SparseTileGrid hgrid(&compiled);
        hgrid.load_pattern(comb_pat);
        uint64_t key = hgrid.canonical_hash();

        std::lock_guard<std::mutex> lk(out_mtx);
        if (stop.load(std::memory_order_relaxed)) return;
        if (!seen_outcomes.insert(key).second) return;
        if (cfg.max_outcomes > 0 && records.size() >= cfg.max_outcomes) {
            stop.store(true, std::memory_order_relaxed);
            return;
        }

        SearchRecord rec;
        rec.type = "catalyst";
        rec.rule = rule.canonical_name;
        rec.apgcode = std::move(apg);
        rec.rle = std::move(rle);
        rec.period = claimed_period;
        rec.active_rle = std::move(act_rle);
        rec.catalyst_rles = std::move(cat_rles_vec);
        rec.max_gen = max_gen;
        rec.completed = true;
        rec.verified = true;
        records.push_back(std::move(rec));
        desktop::found(records.back());
        if (cfg.max_outcomes > 0 && records.size() >= cfg.max_outcomes) {
            stop.store(true, std::memory_order_relaxed);
        }
    };

    const int nthreads = std::max(1, cfg.threads);
    const bool use_gpu_catalyst = cfg.use_gpu && cuda::is_cuda_available();
    cuda::GpuRulePlan gpu_plan{};
    if (use_gpu_catalyst) {
        gpu_plan = cuda::build_gpu_rule_plan(compiled);
    }

    auto eval_cand_64x64_cpu = [&](const cuda::CudaCatalystCandidate& cand,
                                   bool& out_pruned_box) -> int {
        out_pruned_box = false;
        std::array<uint64_t, 64> cur = cand.init_rows;
        std::array<uint64_t, 64> nxt{};
        std::array<uint64_t, 64> prev{};
        std::array<uint64_t, 64> prev2{};

        bool touched_cat = false;
        int restored_g = -1;
        bool settled = false;

        const int min_y = std::clamp(cand.cat_min_y, 0, 63);
        const int max_y = std::clamp(cand.cat_max_y, 0, 63);

        for (int g = cand.t_hit + 1; g <= max_gen; ++g) {
            prev2 = prev;
            prev = cur;
            compiled.step_64x64_scalar(cur.data(), nxt.data());
            cur = nxt;

            if ((cur[0] | cur[1] | cur[62] | cur[63]) != 0ULL) {
                out_pruned_box = true;
                return -1;
            }
            uint64_t edge_cols = 0;
            for (int y = 2; y < 62; ++y) edge_cols |= cur[y];
            if (edge_cols & (3ULL | (3ULL << 62))) {
                out_pruned_box = true;
                return -1;
            }

            if (cfg.max_width > 0 && cfg.max_height > 0) {
                int bw = 0, bh = 0;
                bbox_64x64(cur.data(), bw, bh);
                if (bw > std::max(cfg.max_width, 32) || bh > std::max(cfg.max_height, 32)) {
                    out_pruned_box = true;
                    return -1;
                }
            }

            bool cat_exact_isolated = true;
            bool cat_disturbed = false;
            for (int y = min_y; y <= max_y; ++y) {
                uint64_t diff = (cur[y] ^ cand.cat_rows[y]) & cand.cat_halo[y];
                if (diff != 0ULL) {
                    cat_exact_isolated = false;
                    if ((cur[y] ^ cand.cat_rows[y]) & cand.cat_rows[y]) {
                        cat_disturbed = true;
                    }
                }
            }
            if (cat_disturbed) touched_cat = true;

            if (g <= max_restore && cat_exact_isolated && (touched_cat || g > cand.t_hit + 1)) {
                restored_g = g;
            }

            if (restored_g > 0 && (cur == prev || cur == prev2)) {
                settled = true;
                break;
            }
        }

        if (restored_g > 0 && (settled || restored_g <= max_restore)) {
            return restored_g;
        }
        return -1;
    };

    auto eval_one_cand = [&](const Candidate1& cand) {
        if (stop.load(std::memory_order_relaxed)) return;
        nodes.fetch_add(1, std::memory_order_relaxed);
        desktop::visit(1);

        cuda::CudaCatalystCandidate cc;
        cc.init_rows = active_traj[static_cast<size_t>(cand.t_hit)];
        for (int y = 0; y < 64; ++y) cc.init_rows[y] |= cand.cat_rows[y];
        cc.cat_rows = cand.cat_rows;
        cc.cat_halo = cand.cat_halo;
        cc.t_hit = cand.t_hit;
        cc.cat_min_y = std::max(0, cand.dy - 1);
        cc.cat_max_y = std::min(63, cand.dy + oriented_cats[cand.cat_idx].height);

        bool pruned_box = false;
        int restored_g = eval_cand_64x64_cpu(cc, pruned_box);
        if (pruned_box) {
            prunes_box.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (restored_g > 0) {
            std::array<uint64_t, 64> init_rows = active_traj[0];
            for (int y = 0; y < 64; ++y) init_rows[y] |= cand.cat_rows[y];
            verify_and_record(init_rows, cand.cat_rows, cand.cat_halo, restored_g, {cand.cat_idx});
        }
    };

    if (use_gpu_catalyst && cands1.size() >= 64) {
        constexpr size_t kGpuChunk = 8192;
        for (size_t base = 0; base < cands1.size() && !stop.load(std::memory_order_relaxed);
             base += kGpuChunk) {
            if (cfg.max_time_sec > 0.0) {
                double el =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (el >= cfg.max_time_sec) {
                    stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            const size_t count = std::min(kGpuChunk, cands1.size() - base);
            std::vector<cuda::CudaCatalystCandidate> batch(count);
            for (size_t k = 0; k < count; ++k) {
                const auto& c = cands1[base + k];
                auto& bc = batch[k];
                bc.init_rows = active_traj[static_cast<size_t>(c.t_hit)];
                for (int y = 0; y < 64; ++y) bc.init_rows[y] |= c.cat_rows[y];
                bc.cat_rows = c.cat_rows;
                bc.cat_halo = c.cat_halo;
                bc.t_hit = c.t_hit;
                bc.cat_min_y = std::max(0, c.dy - 1);
                bc.cat_max_y = std::min(63, c.dy + oriented_cats[c.cat_idx].height);
            }

            std::vector<cuda::CudaCatalystOutcome> outcomes;
            const bool gpu_ok =
                (count >= 64) &&
                cuda::eval_catalyst_batch_cuda(
                    gpu_plan, batch, max_gen, max_restore, cfg.max_width, cfg.max_height, outcomes);

            if (gpu_ok) {
                for (size_t k = 0; k < count && !stop.load(std::memory_order_relaxed); ++k) {
                    if (cfg.max_time_sec > 0.0 && (k & 255u) == 0u) {
                        double el = std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - t_start)
                                        .count();
                        if (el >= cfg.max_time_sec) {
                            stop.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                    nodes.fetch_add(1, std::memory_order_relaxed);
                    desktop::visit(1);
                    if (!outcomes[k].passed) continue;
                    const auto& c = cands1[base + k];
                    std::array<uint64_t, 64> init_rows = active_traj[0];
                    for (int y = 0; y < 64; ++y) init_rows[y] |= c.cat_rows[y];
                    verify_and_record(
                        init_rows, c.cat_rows, c.cat_halo, outcomes[k].restored_gen, {c.cat_idx});
                }
            } else {
                for (size_t k = 0; k < count && !stop.load(std::memory_order_relaxed); ++k) {
                    if (cfg.max_time_sec > 0.0 && (k & 255u) == 0u) {
                        double el = std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - t_start)
                                        .count();
                        if (el >= cfg.max_time_sec) {
                            stop.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                    eval_one_cand(cands1[base + k]);
                }
            }
        }
    } else if (nthreads == 1 || cfg.use_gpu) {
        for (size_t i = 0; i < cands1.size() && !stop.load(std::memory_order_relaxed); ++i) {
            if (cfg.max_time_sec > 0.0 && (i & 255u) == 0u) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (el >= cfg.max_time_sec) {
                    stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            eval_one_cand(cands1[i]);
        }
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nthreads));
        for (int t = 0; t < nthreads; ++t) {
            threads.emplace_back([&]() {
                while (!stop.load(std::memory_order_relaxed)) {
                    size_t idx = next_idx.fetch_add(16, std::memory_order_relaxed);
                    if (idx >= cands1.size()) break;
                    size_t end = std::min(idx + 16, cands1.size());
                    for (size_t i = idx; i < end && !stop.load(std::memory_order_relaxed); ++i) {
                        if (cfg.max_time_sec > 0.0 && (i & 255u) == 0u) {
                            double el = std::chrono::duration<double>(
                                            std::chrono::steady_clock::now() - t_start)
                                            .count();
                            if (el >= cfg.max_time_sec) {
                                stop.store(true, std::memory_order_relaxed);
                                break;
                            }
                        }
                        eval_one_cand(cands1[i]);
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }

    // 2-catalyst search if max_outcomes not yet reached and time allows
    if (!stop.load(std::memory_order_relaxed) &&
        (cfg.max_outcomes == 0 || records.size() < cfg.max_outcomes) &&
        !cands1.empty()) {
        struct PairMeta {
            int cat_idx_1 = 0;
            int cat_idx_2 = 0;
        };
        std::vector<cuda::CudaCatalystCandidate> cands2_batch;
        std::vector<PairMeta> cands2_meta;

        const size_t max_first = std::min<size_t>(cands1.size(), 96);
        bool time_expired = false;
        for (size_t i = 0; i < max_first && !stop.load(std::memory_order_relaxed); ++i) {
            if (cfg.max_time_sec > 0.0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (el >= cfg.max_time_sec) {
                    time_expired = true;
                    stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            const auto& c1 = cands1[i];
            // Simulate active + c1 to get modified active_after_c1 trajectory
            std::vector<std::array<uint64_t, 64>> mod_traj(static_cast<size_t>(max_gen) + 1);
            mod_traj[c1.t_hit] = active_traj[static_cast<size_t>(c1.t_hit)];
            for (int y = 0; y < 64; ++y) mod_traj[c1.t_hit][y] |= c1.cat_rows[y];
            std::array<uint64_t, 64> diff_halo_union{};
            for (int t = c1.t_hit; t < std::min(max_gen, max_restore); ++t) {
                compiled.step_64x64_scalar(mod_traj[t].data(), mod_traj[t + 1].data());
                std::array<uint64_t, 64> diff{};
                for (int y = 0; y < 64; ++y) {
                    uint64_t base = (t + 1 <= valid_active_gens) ? active_traj[t + 1][y] : 0ULL;
                    diff[y] = (mod_traj[t + 1][y] ^ base) & ~c1.cat_rows[y];
                }
                std::array<uint64_t, 64> dh{};
                dilate_64x64(diff, dh);
                for (int y = 0; y < 64; ++y) diff_halo_union[y] |= dh[y];
            }

            // Pair with c2 in diff_halo_union (disjoint from c1's 1-cell halo!)
            for (size_t j = 0; j < max_first; ++j) {
                const auto& c2 = cands1[j];
                bool clash = false;
                bool touches_mod = false;
                for (int y = 0; y < 64; ++y) {
                    if (c2.cat_rows[y] & c1.cat_halo[y]) {
                        clash = true;
                        break;
                    }
                    if (c2.cat_halo[y] & diff_halo_union[y]) {
                        touches_mod = true;
                    }
                }
                if (clash || !touches_mod) continue;

                cuda::CudaCatalystCandidate cc;
                for (int y = 0; y < 64; ++y) {
                    cc.cat_rows[y] = c1.cat_rows[y] | c2.cat_rows[y];
                    cc.cat_halo[y] = c1.cat_halo[y] | c2.cat_halo[y];
                }
                const int t0 = std::min(c1.t_hit, c2.t_hit);
                cc.init_rows = active_traj[static_cast<size_t>(t0)];
                for (int y = 0; y < 64; ++y) cc.init_rows[y] |= cc.cat_rows[y];
                cc.t_hit = t0;
                cc.cat_min_y = std::min(std::max(0, c1.dy - 1), std::max(0, c2.dy - 1));
                cc.cat_max_y = std::max(
                    std::min(63, c1.dy + oriented_cats[c1.cat_idx].height),
                    std::min(63, c2.dy + oriented_cats[c2.cat_idx].height));
                cands2_batch.push_back(cc);
                cands2_meta.push_back({c1.cat_idx, c2.cat_idx});
            }
        }

        if (!time_expired && !cands2_batch.empty()) {
            std::vector<cuda::CudaCatalystOutcome> outcomes2;
            const bool gpu_ok2 =
                use_gpu_catalyst && (cands2_batch.size() >= 64) &&
                cuda::eval_catalyst_batch_cuda(
                    gpu_plan, cands2_batch, max_gen, max_restore, cfg.max_width, cfg.max_height, outcomes2);

            if (gpu_ok2) {
                for (size_t k = 0; k < cands2_batch.size() && !stop.load(std::memory_order_relaxed); ++k) {
                    if (cfg.max_time_sec > 0.0 && (k & 255u) == 0u) {
                        double el = std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - t_start)
                                        .count();
                        if (el >= cfg.max_time_sec) {
                            stop.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                    nodes.fetch_add(1, std::memory_order_relaxed);
                    desktop::visit(1);
                    if (!outcomes2[k].passed) continue;
                    std::array<uint64_t, 64> init_rows = active_traj[0];
                    for (int y = 0; y < 64; ++y) init_rows[y] |= cands2_batch[k].cat_rows[y];
                    verify_and_record(init_rows,
                                      cands2_batch[k].cat_rows,
                                      cands2_batch[k].cat_halo,
                                      outcomes2[k].restored_gen,
                                      {cands2_meta[k].cat_idx_1, cands2_meta[k].cat_idx_2});
                }
            } else {
                for (size_t k = 0; k < cands2_batch.size() && !stop.load(std::memory_order_relaxed); ++k) {
                    if (cfg.max_time_sec > 0.0 && (k & 255u) == 0u) {
                        double el = std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - t_start)
                                        .count();
                        if (el >= cfg.max_time_sec) {
                            stop.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                    nodes.fetch_add(1, std::memory_order_relaxed);
                    desktop::visit(1);
                    bool pruned_box = false;
                    int restored_g = eval_cand_64x64_cpu(cands2_batch[k], pruned_box);
                    if (pruned_box) {
                        prunes_box.fetch_add(1, std::memory_order_relaxed);
                    } else if (restored_g > 0) {
                        std::array<uint64_t, 64> init_rows = active_traj[0];
                        for (int y = 0; y < 64; ++y) init_rows[y] |= cands2_batch[k].cat_rows[y];
                        verify_and_record(init_rows,
                                          cands2_batch[k].cat_rows,
                                          cands2_batch[k].cat_halo,
                                          restored_g,
                                          {cands2_meta[k].cat_idx_1, cands2_meta[k].cat_idx_2});
                    }
                }
            }
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    res.nodes_explored = nodes.load();
    desktop::report("search", true);
    res.prunes_changed = prunes_box.load();
    res.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    res.exhausted = !stop.load();
    res.records = std::move(records);
    return res;
}

}  // namespace

ReactResult run_react_search(const ReactConfig& cfg,
                             const RuleSpec& rule,
                             const CompiledRule& compiled) {
    if (cfg.mode == ReactMode::Catalyst) {
        return run_catalyst_engine(cfg, rule, compiled);
    }
    return run_drifter_engine(cfg, rule, compiled);
}

}  // namespace golx
