// Modified for Gol Desktop: opt-in progress counters.
#include "golx/progress.hpp"
#include "golx/engines/ship_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "golx/common/rle.hpp"
#include "golx/core/apgcode.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/solver/mini_cdcl.hpp"

namespace golx {
namespace {

// =============================================================================
// String & Utility Helpers
// =============================================================================

inline std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

inline int parse_signed_int(const std::string& s, const std::string& ctx) {
    if (s.empty()) {
        throw std::invalid_argument("Expected integer in " + ctx);
    }
    size_t idx = 0;
    int val = 0;
    try {
        val = std::stoi(s, &idx, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid integer '" + s + "' in " + ctx);
    }
    if (idx != s.size()) {
        throw std::invalid_argument("Trailing characters in integer '" + s + "' in " + ctx);
    }
    return val;
}

inline int floor_div(int a, int b) {
    // b > 0 assumed
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        --q;
    }
    return q;
}

inline int floor_mod(int a, int b) {
    int r = a % b;
    return (r < 0) ? (r + b) : r;
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// =============================================================================
// D8 Symmetry & Rule-Aware Velocity Normalization
// =============================================================================
// Ops:
//   0: Identity    (x, y) -> ( x,  y)
//   1: Rot90       (x, y) -> (-y,  x)
//   2: Rot180      (x, y) -> (-x, -y)
//   3: Rot270      (x, y) -> ( y, -x)
//   4: FlipH       (x, y) -> (-x,  y)
//   5: FlipV       (x, y) -> ( x, -y)
//   6: FlipDiag    (x, y) -> ( y,  x)
//   7: FlipAnti    (x, y) -> (-y, -x)

inline std::pair<int, int> apply_d8(int op, int x, int y) {
    switch (op) {
        case 0: return {x, y};
        case 1: return {-y, x};
        case 2: return {-x, -y};
        case 3: return {y, -x};
        case 4: return {-x, y};
        case 5: return {x, -y};
        case 6: return {y, x};
        case 7: return {-y, -x};
        default: return {x, y};
    }
}

inline int inverse_d8(int op) {
    if (op == 1) return 3;
    if (op == 3) return 1;
    return op;
}

inline bool is_d8_allowed(const RuleSymmetry& sym, int op) {
    if (sym.is_isotropic) return true;
    switch (op) {
        case 0: return true;
        case 1: return sym.rot90;
        case 2: return sym.rot180 || sym.rot90;
        case 3: return sym.rot90;
        case 4: return sym.flip_h;
        case 5: return sym.flip_v;
        case 6: return sym.flip_diag;
        case 7: return sym.flip_anti;
        default: return false;
    }
}

// Canonical bit order in RuleSpec::lut:
//   0:se(+1,+1), 1:s(0,+1), 2:sw(-1,+1), 3:e(+1,0), 4:w(-1,0),
//   5:ne(+1,-1), 6:n(0,-1), 7:nw(-1,-1), 8:c(0,0)
constexpr int kNbDx[9] = {+1, 0, -1, +1, -1, +1, 0, -1, 0};
constexpr int kNbDy[9] = {+1, +1, +1, 0, 0, -1, -1, -1, 0};

inline int coord_to_canon_bit(int dx, int dy) {
    for (int k = 0; k < 9; ++k) {
        if (kNbDx[k] == dx && kNbDy[k] == dy) return k;
    }
    return 8;
}

RuleSpec transform_rule_by_d8(const RuleSpec& src, int op) {
    if (op == 0) return src;
    const int inv_op = inverse_d8(op);
    std::array<int, 9> src_bit_for_new{};
    for (int k = 0; k < 9; ++k) {
        auto [ox, oy] = apply_d8(inv_op, kNbDx[k], kNbDy[k]);
        src_bit_for_new[k] = coord_to_canon_bit(ox, oy);
    }
    RuleSpec dst = src;
    for (uint16_t m = 0; m < 512; ++m) {
        uint16_t old_m = 0;
        for (int k = 0; k < 9; ++k) {
            if ((m >> k) & 1u) {
                old_m |= static_cast<uint16_t>(1u << src_bit_for_new[k]);
            }
        }
        dst.lut[m] = src.lut[old_m];
    }
    // Recompute symmetry flags for transformed LUT
    dst.sym.rot90 = src.sym.rot90;
    dst.sym.rot180 = src.sym.rot180;
    dst.sym.is_isotropic = src.sym.is_isotropic;
    dst.sym.is_totalistic = src.sym.is_totalistic;
    // Flip flags swap under 90-degree rotations
    if (op == 1 || op == 3) {
        dst.sym.flip_h = src.sym.flip_v;
        dst.sym.flip_v = src.sym.flip_h;
        dst.sym.flip_diag = src.sym.flip_anti;
        dst.sym.flip_anti = src.sym.flip_diag;
    } else if (op == 6 || op == 7) {
        dst.sym.flip_h = src.sym.flip_v;
        dst.sym.flip_v = src.sym.flip_h;
    }
    return dst;
}

Pattern2D transform_pattern_by_d8(const Pattern2D& pat, int op) {
    if (pat.cells.empty()) return pat;
    Pattern2D out;
    out.cells.reserve(pat.cells.size());
    int min_x = std::numeric_limits<int>::max();
    int min_y = std::numeric_limits<int>::max();
    int max_x = std::numeric_limits<int>::min();
    int max_y = std::numeric_limits<int>::min();
    for (const auto& [x, y] : pat.cells) {
        auto [nx, ny] = apply_d8(op, x, y);
        min_x = std::min(min_x, nx);
        min_y = std::min(min_y, ny);
        max_x = std::max(max_x, nx);
        max_y = std::max(max_y, ny);
        out.cells.emplace_back(nx, ny);
    }
    for (auto& [x, y] : out.cells) {
        x -= min_x;
        y -= min_y;
    }
    std::sort(out.cells.begin(), out.cells.end(), [](const auto& a, const auto& b) {
        return std::tie(a.second, a.first) < std::tie(b.second, b.first);
    });
    out.width = max_x - min_x + 1;
    out.height = max_y - min_y + 1;
    return out;
}

// =============================================================================
// Lattice Geometry & Explicit 9-Predecessor Table
// =============================================================================

enum class MotionMode { Orthogonal, Diagonal, Oblique };

struct PredOffset {
    int8_t dr = 0;
    int8_t dc = 0;
    uint8_t prev_t = 0;
};

struct LatticeInfo {
    int dx = 0;
    int dy = 1;
    int period = 3;
    ShipSymmetry sym = ShipSymmetry::C1;
    MotionMode mode = MotionMode::Orthogonal;
    int period_mod = 1;
    int min_dr = 0;
    int max_dr = 0;
    int max_back_dr = 1;
    int max_fwd_dr = 1;
    int history_rows = 2;

    std::vector<int> sy;  // indexed by (t + 1), for t in [-1 .. period]
    std::vector<int> sx;  // indexed by (t + 1), for t in [-1 .. period]
    // pred[((t * period_mod) + r_mod) * 9 + k]
    std::vector<PredOffset> pred;

    int sy_at(int t) const { return sy[t + 1]; }
    int sx_at(int t) const { return sx[t + 1]; }

    const PredOffset& get_pred(int t, int r, int k) const {
        const int rm = floor_mod(r, period_mod);
        return pred[((t * period_mod + rm) * 9) + k];
    }

    int diag_parity(int r, int t) const {
        return (r - sy_at(t)) & 1;
    }

    void cell_to_world(int r, int c, int t, int& out_x, int& out_y) const {
        if (mode == MotionMode::Orthogonal) {
            out_x = c;
            out_y = sy_at(t) - r;
        } else if (mode == MotionMode::Diagonal) {
            const int rw = r - sy_at(t);
            const int p = rw & 1;
            out_x = c - ((rw - p) / 2);
            out_y = -c - ((rw + p) / 2);
        } else {
            out_y = sy_at(t) - r;
            out_x = c + sx_at(t) - floor_div(r * dx, dy);
        }
    }
};

LatticeInfo build_lattice(int dx, int dy, int period, ShipSymmetry sym) {
    LatticeInfo lat;
    lat.dx = dx;
    lat.dy = dy;
    lat.period = period;
    lat.sym = sym;

    if (dx == 0) {
        lat.mode = MotionMode::Orthogonal;
        lat.period_mod = 1;
    } else if (dx == dy) {
        lat.mode = MotionMode::Diagonal;
        lat.period_mod = 2;
    } else {
        lat.mode = MotionMode::Oblique;
        lat.period_mod = dy;
    }

    lat.sy.resize(static_cast<size_t>(period) + 2);
    lat.sx.resize(static_cast<size_t>(period) + 2);
    for (int t = -1; t <= period; ++t) {
        if (lat.mode == MotionMode::Diagonal) {
            lat.sy[t + 1] = floor_div(t * (dx + dy), period);
            lat.sx[t + 1] = 0;
        } else {
            lat.sy[t + 1] = floor_div(t * dy, period);
            lat.sx[t + 1] = floor_div(t * dx, period);
        }
    }

    lat.pred.resize(static_cast<size_t>(period) * lat.period_mod * 9);
    int min_dr = 0;
    int max_dr = 0;

    for (int t = 0; t < period; ++t) {
        const uint8_t prev_t = static_cast<uint8_t>((t - 1 + period) % period);
        for (int rm = 0; rm < lat.period_mod; ++rm) {
            for (int k = 0; k < 9; ++k) {
                int dr = 0;
                int dc = 0;
                if (lat.mode == MotionMode::Orthogonal) {
                    dr = (lat.sy_at(t - 1) - lat.sy_at(t)) - kNbDy[k];
                    dc = kNbDx[k];
                } else if (lat.mode == MotionMode::Diagonal) {
                    dr = (lat.sy_at(t - 1) - lat.sy_at(t)) - (kNbDx[k] + kNbDy[k]);
                    const int p = lat.diag_parity(rm, t);
                    const int p_prev = p ^ ((kNbDx[k] + kNbDy[k]) & 1);
                    dc = (p + (kNbDx[k] - kNbDy[k]) - p_prev) / 2;
                } else {
                    dr = (lat.sy_at(t - 1) - lat.sy_at(t)) - kNbDy[k];
                    const int r_prev = rm + dr;
                    dc = (lat.sx_at(t) - lat.sx_at(t - 1)) + kNbDx[k] +
                         (floor_div(r_prev * dx, dy) - floor_div(rm * dx, dy));
                }
                min_dr = std::min(min_dr, dr);
                max_dr = std::max(max_dr, dr);
                lat.pred[((t * lat.period_mod + rm) * 9) + k] = PredOffset{
                    static_cast<int8_t>(dr),
                    static_cast<int8_t>(dc),
                    prev_t,
                };
            }
        }
    }

    lat.min_dr = min_dr;
    lat.max_dr = max_dr;
    lat.max_back_dr = std::max(1, -min_dr);
    lat.max_fwd_dr = std::max(1, max_dr);
    lat.history_rows = lat.max_back_dr + lat.max_fwd_dr;
    return lat;
}

// =============================================================================
// TotalisticBS Compact Arc-Consistency Table (1.3 KiB, L1-resident)
// =============================================================================

struct BsAcTable {
    // Indexed by [c_tri (0..3)][out_tri (0..3)][m (0..8)][M (0..8)]
    // c_tri/out_tri: 0=conflict, 1=Known0(m1=0,m0=1), 2=Known1(m1=1,m0=0), 3=Unknown(m1=1,m0=1)
    // Entry bits:
    //   bit 0: conflict
    //   bit 1: new_out_m1
    //   bit 2: new_out_m0
    //   bit 3: new_c_m1
    //   bit 4: new_c_m0
    //   bit 5: force_nb_0 (all unknown neighbors must be 0)
    //   bit 6: force_nb_1 (all unknown neighbors must be 1)
    uint8_t tbl[4][4][9][9]{};

    void init(uint32_t birth_mask, uint32_t surv_mask) {
        for (int ct = 0; ct < 4; ++ct) {
            for (int ot = 0; ot < 4; ++ot) {
                for (int m = 0; m <= 8; ++m) {
                    for (int M = 0; M <= 8; ++M) {
                        if (ct == 0 || ot == 0 || m > M) {
                            tbl[ct][ot][m][M] = 1u;
                            continue;
                        }
                        const bool c_can0 = (ct & 1) != 0;
                        const bool c_can1 = (ct & 2) != 0;
                        const bool o_can0 = (ot & 1) != 0;
                        const bool o_can1 = (ot & 2) != 0;

                        bool c0_ok = false, c1_ok = false;
                        bool o0_ok = false, o1_ok = false;
                        bool can_have_unk0 = false;
                        bool can_have_unk1 = false;

                        const int unk = M - m;
                        for (int c_val = 0; c_val <= 1; ++c_val) {
                            if (c_val == 0 && !c_can0) continue;
                            if (c_val == 1 && !c_can1) continue;
                            const uint32_t mask = (c_val == 0) ? birth_mask : surv_mask;
                            for (int cnt = m; cnt <= M; ++cnt) {
                                const uint8_t y = static_cast<uint8_t>((mask >> cnt) & 1u);
                                if ((y == 0 && !o_can0) || (y == 1 && !o_can1)) continue;
                                if (c_val == 0) c0_ok = true;
                                else c1_ok = true;
                                if (y == 0) o0_ok = true;
                                else o1_ok = true;
                                if (unk > 0) {
                                    if (cnt > m) can_have_unk1 = true;
                                    if (cnt < M) can_have_unk0 = true;
                                }
                            }
                        }

                        if (!(c0_ok || c1_ok) || !(o0_ok || o1_ok)) {
                            tbl[ct][ot][m][M] = 1u;
                        } else {
                            uint8_t e = 0;
                            if (o1_ok) e |= (1u << 1);
                            if (o0_ok) e |= (1u << 2);
                            if (c1_ok) e |= (1u << 3);
                            if (c0_ok) e |= (1u << 4);
                            if (unk > 0 && !can_have_unk1) e |= (1u << 5);
                            if (unk > 0 && !can_have_unk0) e |= (1u << 6);
                            tbl[ct][ot][m][M] = e;
                        }
                    }
                }
            }
        }
    }
};

// =============================================================================
// Zobrist Frontier Nogood Cache (Shared Lockless Atomic 2-Way Set-Associative)
// =============================================================================

struct ZobristKeys {
    static constexpr int kMaxHist = 8;
    static constexpr int kMaxMod = 16;
    uint64_t mod_keys[kMaxMod]{};
    uint64_t width_keys[64]{};
    // table[row_rel][phase % 16][col_bit][val(0/1)]
    // Actually use per-byte lookup for super-fast hashing of uint64_t rows:
    // byte_hash[slot][byte_idx][byte_val]
    std::vector<uint64_t> row_byte_keys;  // [slot_idx * 8 * 256 + b * 256 + v]
    int num_slots = 0;

    void init(uint64_t seed, int hist_rows, int period) {
        num_slots = hist_rows * period;
        for (int i = 0; i < kMaxMod; ++i) {
            mod_keys[i] = splitmix64(seed + 0x1000ULL + static_cast<uint64_t>(i));
        }
        for (int i = 0; i < 64; ++i) {
            width_keys[i] = splitmix64(seed + 0x2000ULL + static_cast<uint64_t>(i));
        }
        row_byte_keys.resize(static_cast<size_t>(num_slots) * 8 * 256);
        uint64_t s = seed ^ 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < row_byte_keys.size(); ++i) {
            row_byte_keys[i] = splitmix64(s + static_cast<uint64_t>(i));
        }
    }

    std::pair<uint64_t, uint64_t> hash_frontier(const uint64_t* hist_rows_ptr,
                                              int avail_rows,
                                              int period,
                                              int r_mod,
                                              int cur_width) const {
        uint64_t h1 = mod_keys[r_mod % kMaxMod] ^ width_keys[cur_width & 63];
        uint64_t h2 = splitmix64(h1 ^ 0xfeedfacecafebeefULL);
        const int max_r = std::min(avail_rows, num_slots / period);
        const int offset_slots = (num_slots / period - max_r) * period;
        for (int r = 0; r < max_r; ++r) {
            for (int t = 0; t < period; ++t) {
                const uint64_t w = hist_rows_ptr[r * period + t];
                if (w == 0) continue;
                const int slot = offset_slots + r * period + t;
                const size_t base = static_cast<size_t>(slot) * 2048;
                for (int b = 0; b < 8; ++b) {
                    const uint8_t bv = static_cast<uint8_t>((w >> (b * 8)) & 0xFFu);
                    if (bv != 0) {
                        const uint64_t k = row_byte_keys[base + static_cast<size_t>(b) * 256 + bv];
                        h1 ^= k;
                        h2 ^= (k * 0x9e3779b97f4a7c15ULL) ^ (k >> 29);
                    }
                }
            }
        }
        return {h1, h2 | 1ULL};
    }
};

class SharedNogoodCache {
public:
    explicit SharedNogoodCache(size_t num_buckets_pow2 = 1 << 19)
        : slots_(num_buckets_pow2 * 2), mask_(num_buckets_pow2 - 1) {}

    bool contains(uint64_t h1, uint64_t tag) const {
        const size_t base = (static_cast<size_t>(h1) & mask_) * 2;
        if (slots_[base].load(std::memory_order_relaxed) == tag) return true;
        if (slots_[base + 1].load(std::memory_order_relaxed) == tag) return true;
        return false;
    }

    void insert(uint64_t h1, uint64_t tag) {
        const size_t base = (static_cast<size_t>(h1) & mask_) * 2;
        uint64_t s0 = slots_[base].load(std::memory_order_relaxed);
        if (s0 == tag) return;
        uint64_t s1 = slots_[base + 1].load(std::memory_order_relaxed);
        if (s1 == tag) return;
        if (s0 == 0) {
            slots_[base].store(tag, std::memory_order_relaxed);
        } else if (s1 == 0) {
            slots_[base + 1].store(tag, std::memory_order_relaxed);
        } else {
            // 2-way FIFO-like replacement
            slots_[base + 1].store(s0, std::memory_order_relaxed);
            slots_[base].store(tag, std::memory_order_relaxed);
        }
    }

private:
    std::vector<std::atomic<uint64_t>> slots_;
    size_t mask_ = 0;
};

// =============================================================================
// Bandit Adaptive Switch (Per Depth Bucket)
// =============================================================================

struct BanditStats {
    struct Bucket {
        std::atomic<uint64_t> native_us_sum{0};
        std::atomic<uint64_t> native_count{0};
        std::atomic<uint64_t> cdcl_us_sum{0};
        std::atomic<uint64_t> cdcl_count{0};
    };
    std::array<Bucket, 16> buckets;

    static int bucket_of(int depth) {
        return std::min(std::max(depth / 4, 0), 15);
    }

    bool prefer_cdcl_direct(int depth, uint64_t node_seq) const {
        const Bucket& b = buckets[bucket_of(depth)];
        const uint64_t nc = b.native_count.load(std::memory_order_relaxed);
        const uint64_t cc = b.cdcl_count.load(std::memory_order_relaxed);
        if (nc < 4 || cc < 2) return false;
        // Periodic 5% exploration so bandit adapts if width/frontier changes
        if ((node_seq % 20) == 0) return false;
        const double avg_nat = static_cast<double>(b.native_us_sum.load(std::memory_order_relaxed)) /
                               static_cast<double>(nc);
        const double avg_cdcl = static_cast<double>(b.cdcl_us_sum.load(std::memory_order_relaxed)) /
                                static_cast<double>(cc);
        return avg_nat > 1.25 * avg_cdcl;
    }

    void record_native(int depth, uint64_t us) {
        Bucket& b = buckets[bucket_of(depth)];
        b.native_us_sum.fetch_add(us, std::memory_order_relaxed);
        b.native_count.fetch_add(1, std::memory_order_relaxed);
    }

    void record_cdcl(int depth, uint64_t us) {
        Bucket& b = buckets[bucket_of(depth)];
        b.cdcl_us_sum.fetch_add(us, std::memory_order_relaxed);
        b.cdcl_count.fetch_add(1, std::memory_order_relaxed);
    }
};

// =============================================================================
// Search Context & Partial Node
// =============================================================================

struct Partial {
    int depth = 0;       // number of committed rows [0 .. depth-1]
    int live_cells = 0;  // popcount across committed rows (for priority ordering)
    uint64_t tie = 0;    // deterministic tie-breaker for single-thread reproducibility
    // Row-major bitmasks: rows[r * P + t], bits [0..W-1] correspond to cols [0..W-1]
    std::vector<uint64_t> rows;
};

struct PartialGreater {
    bool wide_deepest_first = false;
    bool operator()(const Partial& a, const Partial& b) const {
        if (a.depth != b.depth) {
            return wide_deepest_first ? (a.depth < b.depth) : (a.depth > b.depth);
        }
        if (a.live_cells != b.live_cells) return a.live_cells > b.live_cells;
        return a.tie > b.tie;
    }
};

struct SearchSharedContext {
    const RuleSpec* orig_rule = nullptr;
    const CompiledRule* orig_compiled = nullptr;
    const RuleSpec* search_rule = nullptr;
    const CompiledRule* search_compiled = nullptr;
    const TriRuleTables* tri_tables = nullptr;
    BsAcTable bs_ac_table{};
    CellTransitionEncoder cdcl_encoder;

    LatticeInfo lat;
    Velocity reported_vel;
    int inv_d8_op = 0;  // applied to found Pattern2D before verifying on orig_rule
    ShipSymmetry sym = ShipSymmetry::C1;
    int lookahead = 3;
    int jumpahead = 1;
    size_t max_solutions = 1;
    uint64_t native_conflict_budget = 256;
    bool exhaustive_wide = false;
    std::chrono::steady_clock::time_point start_time;
    double max_time_sec = 0.0;

    ZobristKeys zkeys;
    SharedNogoodCache nogoods;
    BanditStats bandit;

    std::atomic<bool> stop_flag{false};
    std::atomic<uint64_t> nodes_explored{0};
    std::atomic<uint64_t> native_solved{0};
    std::atomic<uint64_t> cdcl_escalations{0};
    std::atomic<uint64_t> nogood_hits{0};
    std::atomic<int> best_partial_depth{0};

    std::mutex result_mtx;
    std::vector<SearchRecord> records;
    std::set<std::string> seen_apgcodes;
    Partial best_partial;
    int best_partial_width = 0;

    explicit SearchSharedContext(const CompiledRule& sc)
        : cdcl_encoder(sc) {}

    bool time_exceeded() const {
        if (max_time_sec <= 0.0) return false;
        const auto now = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(now - start_time).count();
        return sec >= max_time_sec;
    }
};

// =============================================================================
// Level 1: TriStateLookahead Solver (Word-Parallel + Trail Undo)
// =============================================================================

class TriStateLookahead {
public:
    struct TrailEntry {
        uint16_t slot = 0;
        uint64_t old_m1 = 0;
        uint64_t old_m0 = 0;
    };

    void init_window(const SearchSharedContext& ctx,
                     int cur_width,
                     int depth,
                     int target_rows,
                     int lookahead_rows,
                     const uint64_t* partial_rows,
                     bool enforce_root_nonempty) {
        ctx_ = &ctx;
        W_ = cur_width;
        P_ = ctx.lat.period;
        sym_ = ctx.sym;
        depth_ = depth;
        J_ = target_rows;
        L_ = lookahead_rows;

        inner_mask_ = ((1ULL << W_) - 1ULL) << 1;
        known0_side_mask_ = 1ULL << (W_ + 1);
        if (sym_ == ShipSymmetry::C1 || sym_ == ShipSymmetry::Gutter) {
            known0_side_mask_ |= 1ULL;
            eval_mask_ = (1ULL << (W_ + 2)) - 1ULL;
        } else {
            eval_mask_ = inner_mask_ | (1ULL << (W_ + 1));
        }
        full_mask_ = (1ULL << (W_ + 2)) - 1ULL;

        r_min_ = std::min(-ctx.lat.max_back_dr, depth - ctx.lat.history_rows);
        if (depth == 0) {
            r_min_ = -ctx.lat.max_back_dr;
        }
        r_eval_min_ = std::max(-ctx.lat.max_back_dr, depth - ctx.lat.max_fwd_dr);
        r_max_ = depth + J_ + L_ - 1;
        num_rows_ = r_max_ - r_min_ + 1;

        const size_t total_slots = static_cast<size_t>(num_rows_) * P_;
        may1_.assign(total_slots, 0ULL);
        may0_.assign(total_slots, 0ULL);
        pending_.assign(total_slots, 0);
        dirty_q_.clear();
        trail_.clear();
        trail_lim_.clear();
        conflicts_ = 0;

        for (int r = r_min_; r <= r_max_; ++r) {
            const int r_idx = r - r_min_;
            for (int t = 0; t < P_; ++t) {
                const size_t s = static_cast<size_t>(r_idx) * P_ + t;
                if (r < 0) {
                    may1_[s] = 0ULL;
                    may0_[s] = full_mask_;
                } else if (r < depth) {
                    const uint64_t row_bits = (partial_rows[r * P_ + t] << 1) & inner_mask_;
                    may1_[s] = row_bits;
                    may0_[s] = (inner_mask_ ^ row_bits) | known0_side_mask_;
                    sync_left_mirror(r, t, s);
                } else {
                    may1_[s] = inner_mask_;
                    may0_[s] = inner_mask_ | known0_side_mask_;
                    sync_left_mirror(r, t, s);
                }
            }
        }

        // Break vertical/phase translation at root: (r=0, t=0) must be non-empty
        enforce_root_nonempty_ = enforce_root_nonempty && (depth == 0);
        // Enqueue all evaluable rows
        for (int r = r_eval_min_; r <= r_max_; ++r) {
            for (int t = 0; t < P_; ++t) {
                enqueue(r, t);
            }
        }
    }

    // Special initialization for closure check (all rows >= depth fixed to 0)
    void init_closure_check(const SearchSharedContext& ctx,
                            int cur_width,
                            int depth,
                            const uint64_t* partial_rows) {
        ctx_ = &ctx;
        W_ = cur_width;
        P_ = ctx.lat.period;
        sym_ = ctx.sym;
        depth_ = depth;
        J_ = 0;
        L_ = 0;

        inner_mask_ = ((1ULL << W_) - 1ULL) << 1;
        known0_side_mask_ = 1ULL << (W_ + 1);
        if (sym_ == ShipSymmetry::C1 || sym_ == ShipSymmetry::Gutter) {
            known0_side_mask_ |= 1ULL;
            eval_mask_ = (1ULL << (W_ + 2)) - 1ULL;
        } else {
            eval_mask_ = inner_mask_ | (1ULL << (W_ + 1));
        }
        full_mask_ = (1ULL << (W_ + 2)) - 1ULL;

        r_min_ = std::min(-ctx.lat.max_back_dr, depth - ctx.lat.history_rows);
        r_eval_min_ = std::max(-ctx.lat.max_back_dr, depth - ctx.lat.max_fwd_dr);
        r_max_ = depth + ctx.lat.max_back_dr + ctx.lat.max_fwd_dr;
        num_rows_ = r_max_ - r_min_ + 1;

        const size_t total_slots = static_cast<size_t>(num_rows_) * P_;
        may1_.assign(total_slots, 0ULL);
        may0_.assign(total_slots, 0ULL);
        pending_.assign(total_slots, 0);
        dirty_q_.clear();
        trail_.clear();
        trail_lim_.clear();
        conflicts_ = 0;
        enforce_root_nonempty_ = false;

        for (int r = r_min_; r <= r_max_; ++r) {
            const int r_idx = r - r_min_;
            for (int t = 0; t < P_; ++t) {
                const size_t s = static_cast<size_t>(r_idx) * P_ + t;
                if (r < 0 || r >= depth) {
                    may1_[s] = 0ULL;
                    may0_[s] = full_mask_;
                } else {
                    const uint64_t row_bits = (partial_rows[r * P_ + t] << 1) & inner_mask_;
                    may1_[s] = row_bits;
                    may0_[s] = (inner_mask_ ^ row_bits) | known0_side_mask_;
                    sync_left_mirror(r, t, s);
                }
            }
        }
        for (int r = r_eval_min_; r <= r_max_; ++r) {
            for (int t = 0; t < P_; ++t) {
                enqueue(r, t);
            }
        }
    }

    int slot_of(int r, int t) const {
        return (r - r_min_) * P_ + t;
    }

    uint64_t slot_m1(int r, int t) const {
        if (r < r_min_) return 0ULL;
        if (r > r_max_) return full_mask_;
        return may1_[slot_of(r, t)];
    }

    uint64_t slot_m0(int r, int t) const {
        if (r < r_min_) return full_mask_;
        if (r > r_max_) return full_mask_;
        return may0_[slot_of(r, t)];
    }

    uint64_t get_committed_row(int r, int t) const {
        const size_t s = static_cast<size_t>(slot_of(r, t));
        return (may1_[s] & inner_mask_) >> 1;
    }

    int width() const { return W_; }
    int period() const { return P_; }
    int depth() const { return depth_; }
    int target_rows() const { return J_; }
    int lookahead_rows() const { return L_; }
    int r_min() const { return r_min_; }
    int r_eval_min() const { return r_eval_min_; }
    int r_max() const { return r_max_; }
    uint64_t conflicts() const { return conflicts_; }

    uint64_t cell_state_mask(int r, int t, uint64_t& out_m0) const {
        if (r < 0) {
            out_m0 = full_mask_;
            return 0ULL;
        }
        if (r > r_max_) {
            out_m0 = full_mask_;
            return full_mask_;
        }
        const size_t s = static_cast<size_t>(slot_of(r, t));
        out_m0 = may0_[s];
        return may1_[s];
    }

    bool propagate() {
        const KernelTier tier = ctx_->search_compiled->tier();
        while (!dirty_q_.empty()) {
            const uint32_t item = dirty_q_.back();
            dirty_q_.pop_back();
            const uint64_t columns = pending_[item];
            pending_[item] = 0;

            const int r = r_min_ + static_cast<int>(item / static_cast<uint32_t>(P_));
            const int t = static_cast<int>(item % static_cast<uint32_t>(P_));
            if (r < r_eval_min_ || r > r_max_) continue;

            bool ok = true;
            if (tier == KernelTier::B3S23Fast) {
                ok = propagate_cell_b3s23(r, t);
            } else if (tier == KernelTier::TotalisticBS) {
                ok = propagate_cell_bs(r, t);
            } else {
                ok = ctx_->lat.mode == MotionMode::Orthogonal && W_ <= 60
                    ? propagate_cell_tri_ac<true>(r, t, columns)
                    : propagate_cell_tri_ac<false>(r, t, columns);
            }
            if (!ok) {
                clear_pending();
                ++conflicts_;
                return false;
            }
        }

        // Enforce (r=0, t=0) non-empty at root:
        if (enforce_root_nonempty_) {
            const size_t s0 = static_cast<size_t>(slot_of(0, 0));
            const uint64_t can1 = may1_[s0] & inner_mask_;
            if (can1 == 0) {
                ++conflicts_;
                return false;
            }
            if ((can1 & (can1 - 1ULL)) == 0 && (may0_[s0] & can1) != 0) {
                // Only one bit can be 1 -> force it to Known1!
                if (!update_slot(0, 0, may1_[s0], may0_[s0] & ~can1)) {
                    ++conflicts_;
                    return false;
                }
                return propagate();
            }
        }
        return true;
    }

    // Trail management
    void push_level() {
        trail_lim_.push_back(trail_.size());
    }

    void pop_level() {
        const size_t target = trail_lim_.back();
        trail_lim_.pop_back();
        while (trail_.size() > target) {
            const TrailEntry& e = trail_.back();
            may1_[e.slot] = e.old_m1;
            may0_[e.slot] = e.old_m0;
            trail_.pop_back();
        }
        clear_pending();
    }

    bool assign_bit(int r, int t, int col_bit, int val) {
        const int s = slot_of(r, t);
        const uint64_t bit = 1ULL << col_bit;
        uint64_t m1 = may1_[s];
        uint64_t m0 = may0_[s];
        if (val == 1) {
            if ((m1 & bit) == 0) return false;
            m0 &= ~bit;
        } else {
            if ((m0 & bit) == 0) return false;
            m1 &= ~bit;
        }
        return update_slot(r, t, m1, m0);
    }

    // Enumerate all valid target assignments (rows [depth .. depth+J-1])
    // that have at least one valid extension in lookahead rows [depth+J .. r_max].
    // Returns true if finished completely, false if native conflict budget exceeded.
    template <typename EmitFn>
    bool solve_and_enumerate(uint64_t conflict_budget,
                             std::vector<std::vector<uint64_t>>& emitted_targets,
                             EmitFn&& emit_fn,
                             size_t max_children = 0) {
        if (!propagate()) {
            return true;  // UNSAT at root
        }
        return dfs_target(conflict_budget, emitted_targets, emit_fn, max_children);
    }

private:
    const SearchSharedContext* ctx_ = nullptr;
    int W_ = 0;
    int P_ = 0;
    ShipSymmetry sym_ = ShipSymmetry::C1;
    int depth_ = 0;
    int J_ = 0;
    int L_ = 0;
    int r_min_ = 0;
    int r_eval_min_ = 0;
    int r_max_ = 0;
    int num_rows_ = 0;

    uint64_t inner_mask_ = 0;
    uint64_t known0_side_mask_ = 0;
    uint64_t eval_mask_ = 0;
    uint64_t full_mask_ = 0;
    bool enforce_root_nonempty_ = false;

    std::vector<uint64_t> may1_;
    std::vector<uint64_t> may0_;
    std::vector<uint64_t> pending_;
    std::vector<uint32_t> dirty_q_;
    std::vector<TrailEntry> trail_;
    std::vector<size_t> trail_lim_;
    uint64_t conflicts_ = 0;

    int left_mirror_bit(int r, int t) const {
        if (sym_ == ShipSymmetry::Even) return 1;
        if (sym_ == ShipSymmetry::Odd) return 2;
        if (sym_ == ShipSymmetry::Diag) {
            const int p = ctx_->lat.diag_parity(r, t);
            return 2 - p;
        }
        return -1;
    }

    void sync_left_mirror(int r, int t, size_t s) {
        const int mb = left_mirror_bit(r, t);
        if (mb >= 1) {
            may1_[s] = (may1_[s] & ~1ULL) | ((may1_[s] >> mb) & 1ULL);
            may0_[s] = (may0_[s] & ~1ULL) | ((may0_[s] >> mb) & 1ULL);
        }
    }

    void clear_pending() {
        for (uint32_t slot : dirty_q_) pending_[slot] = 0;
        dirty_q_.clear();
    }

    void enqueue(int r, int t, uint64_t columns = ~0ULL) {
        if (r < r_eval_min_ || r > r_max_) return;
        const uint32_t idx = static_cast<uint32_t>(slot_of(r, t));
        if (!pending_[idx]) {
            dirty_q_.push_back(idx);
        }
        pending_[idx] |= columns;
    }

    void enqueue_dependents_of(int r_changed, int t_changed, uint64_t changed) {
        // Orthogonal and diagonal lattice offsets are in [-1, 1]. The
        // changed mask already includes reflected bits. For oblique
        // motion the horizontal offset depends on the row and phase.
        const uint64_t affected = ctx_->lat.mode == MotionMode::Oblique
            ? ~0ULL : (changed | (changed << 1) | (changed >> 1));
        const int nxt_t = (t_changed + 1) % P_;
        // Check rows r around r_changed that have pred pointing to (r_changed, t_changed)
        const int r_lo = std::max(r_eval_min_, r_changed - ctx_->lat.max_fwd_dr);
        const int r_hi = std::min(r_max_, r_changed + ctx_->lat.max_back_dr);
        for (int r = r_lo; r <= r_hi; ++r) {
            enqueue(r, nxt_t, affected);
        }
        enqueue(r_changed, t_changed, changed);
    }

    bool update_slot(int r, int t, uint64_t new_m1, uint64_t new_m0) {
        if (r > r_max_) return true;
        if (r < 0) {
            // Negative rows are fixed Known0: conflict if any active bit loses may0
            if ((new_m0 & eval_mask_) != eval_mask_) {
                return false;
            }
            return true;
        }
        const int s = slot_of(r, t);
        const uint64_t old_m1 = may1_[s];
        const uint64_t old_m0 = may0_[s];

        new_m1 &= old_m1;
        new_m0 &= old_m0;

        const int mb = left_mirror_bit(r, t);
        if (mb >= 1) {
            // Reflect bit 0 narrowing onto mirror bit mb, and vice versa
            const uint64_t b0_1 = new_m1 & 1ULL;
            const uint64_t b0_0 = new_m0 & 1ULL;
            const uint64_t bm_1 = (new_m1 >> mb) & 1ULL;
            const uint64_t bm_0 = (new_m0 >> mb) & 1ULL;
            const uint64_t comb1 = b0_1 & bm_1;
            const uint64_t comb0 = b0_0 & bm_0;
            new_m1 = (new_m1 & ~1ULL & ~(1ULL << mb)) | comb1 | (comb1 << mb);
            new_m0 = (new_m0 & ~1ULL & ~(1ULL << mb)) | comb0 | (comb0 << mb);
        }

        // Fixed boundary bits must stay Known0
        if ((new_m0 & known0_side_mask_) != known0_side_mask_) {
            return false;
        }
        if (((new_m1 | new_m0) & full_mask_) != full_mask_) {
            return false;
        }
        if (new_m1 == old_m1 && new_m0 == old_m0) {
            return true;
        }

        if (!trail_lim_.empty()) {
            trail_.push_back(TrailEntry{static_cast<uint16_t>(s), old_m1, old_m0});
        }
        may1_[s] = new_m1;
        may0_[s] = new_m0;
        enqueue_dependents_of(r, t, (old_m1 ^ new_m1) | (old_m0 ^ new_m0));
        return true;
    }

    void fetch_neighbor_masks(int r_prev, int prev_t, int dc,
                              uint64_t& out_m1, uint64_t& out_m0) const {
        const uint64_t m1 = slot_m1(r_prev, prev_t);
        const uint64_t m0 = slot_m0(r_prev, prev_t);
        if (dc == 0) {
            out_m1 = m1;
            out_m0 = m0;
        } else if (dc > 0) {
            if (dc >= W_ + 2) {
                out_m1 = 0ULL;
                out_m0 = full_mask_;
            } else {
                const uint64_t fill_m0 = full_mask_ & ~((1ULL << (W_ + 2 - dc)) - 1ULL);
                out_m1 = (m1 >> dc);
                out_m0 = ((m0 >> dc) | fill_m0) & full_mask_;
            }
        } else {
            const int sh = -dc;
            if (sh >= W_ + 2) {
                out_m1 = 0ULL;
                out_m0 = full_mask_;
            } else if (sh == 1) {
                const uint64_t b1 = (sym_ == ShipSymmetry::Gutter) ? ((m1 >> 1) & 1ULL) : 0ULL;
                const uint64_t b0 = (sym_ == ShipSymmetry::Gutter) ? ((m0 >> 1) & 1ULL) : 1ULL;
                out_m1 = ((m1 << 1) | b1) & full_mask_;
                out_m0 = ((m0 << 1) | b0) & full_mask_;
            } else {
                // sh >= 2 (Oblique C1: columns < 0 are Known0)
                const uint64_t low_m0 = ((1ULL << sh) - 1ULL) & full_mask_;
                out_m1 = (m1 << sh) & full_mask_;
                out_m0 = ((m0 << sh) | low_m0) & full_mask_;
            }
        }
    }

    bool push_neighbor_narrowing(int r_prev, int prev_t, int dc,
                                 uint64_t drop_m1, uint64_t drop_m0) {
        drop_m1 &= eval_mask_;
        drop_m0 &= eval_mask_;
        if ((drop_m1 | drop_m0) == 0ULL) return true;
        if (r_prev > r_max_) return true;

        uint64_t p_drop1 = 0;
        uint64_t p_drop0 = 0;
        if (dc == 0) {
            p_drop1 = drop_m1;
            p_drop0 = drop_m0;
        } else if (dc > 0) {
            if (dc >= W_ + 2) {
                if (drop_m0 != 0ULL) return false;
                return true;
            }
            const uint64_t fill_m0 = full_mask_ & ~((1ULL << (W_ + 2 - dc)) - 1ULL);
            if ((drop_m0 & fill_m0) != 0ULL) return false;
            p_drop1 = (drop_m1 << dc) & full_mask_;
            p_drop0 = (drop_m0 << dc) & full_mask_;
        } else {
            const int sh = -dc;
            if (sh >= W_ + 2) {
                if (drop_m0 != 0ULL) return false;
                return true;
            } else if (sh == 1) {
                if (drop_m0 & 1ULL) {
                    if (sym_ == ShipSymmetry::Gutter) {
                        // c=-2 mirrors c=0 (bit 1)
                        p_drop0 |= 2ULL;
                    } else if (sym_ == ShipSymmetry::C1) {
                        return false;
                    }
                }
                if ((drop_m1 & 1ULL) && sym_ == ShipSymmetry::Gutter) {
                    p_drop1 |= 2ULL;
                }
                p_drop1 |= (drop_m1 >> 1);
                p_drop0 |= (drop_m0 >> 1);
            } else {
                // sh >= 2 (Oblique C1: bits [0 .. sh-1] read columns <= -2 which are Known0)
                const uint64_t low_m0 = ((1ULL << sh) - 1ULL) & full_mask_;
                if ((drop_m0 & low_m0) != 0ULL) return false;
                p_drop1 = (drop_m1 >> sh);
                p_drop0 = (drop_m0 >> sh);
            }
        }

        if (r_prev < 0) {
            // Negative rows are fixed Known0
            return (p_drop0 & full_mask_) == 0ULL;
        }
        const int s = slot_of(r_prev, prev_t);
        return update_slot(r_prev, prev_t, may1_[s] & ~p_drop1, may0_[s] & ~p_drop0);
    }

    static inline void ha(uint64_t a, uint64_t b, uint64_t& sum, uint64_t& carry) {
        sum = a ^ b;
        carry = a & b;
    }

    static inline void fa(uint64_t a, uint64_t b, uint64_t c, uint64_t& sum, uint64_t& carry) {
        const uint64_t ab = a ^ b;
        sum = ab ^ c;
        carry = (a & b) | (c & ab);
    }

    static inline void popcount8_lanes(const uint64_t x[8],
                                       uint64_t& b0, uint64_t& b1, uint64_t& b2, uint64_t& b3) {
        uint64_t s01, c01, s23, c23, s45, c45, s67, c67;
        ha(x[0], x[1], s01, c01);
        ha(x[2], x[3], s23, c23);
        ha(x[4], x[5], s45, c45);
        ha(x[6], x[7], s67, c67);

        uint64_t sA, cA, cB;
        fa(s01, s23, s45, sA, cA);
        ha(sA, s67, b0, cB);

        uint64_t sC, cC, sD, cD, cE;
        fa(c01, c23, c45, sC, cC);
        fa(c67, cA, cB, sD, cD);
        ha(sC, sD, b1, cE);

        fa(cC, cD, cE, b2, b3);
    }

    bool propagate_cell_b3s23(int r, int t) {
        uint64_t nb_m1[9], nb_m0[9];
        const PredOffset* preds[9];
        const uint64_t out_m1 = slot_m1(r, t);
        const uint64_t out_m0 = slot_m0(r, t);
        uint64_t active = out_m1;
        for (int k = 0; k < 9; ++k) {
            preds[k] = &ctx_->lat.get_pred(t, r, k);
            fetch_neighbor_masks(r + preds[k]->dr, preds[k]->prev_t, preds[k]->dc,
                                 nb_m1[k], nb_m0[k]);
            active |= nb_m1[k];
        }
        if ((active & eval_mask_) == 0ULL) return true;  // All-0 fast skip

        uint64_t must1[8], can1[8];
        for (int k = 0; k < 8; ++k) {
            must1[k] = nb_m1[k] & ~nb_m0[k];
            can1[k] = nb_m1[k];
        }

        uint64_t m0, m1, m2, m3;
        uint64_t x0, x1, x2, x3;
        popcount8_lanes(must1, m0, m1, m2, m3);
        popcount8_lanes(can1, x0, x1, x2, x3);

        const uint64_t m_eq1 = ~m3 & ~m2 & ~m1 & m0;
        const uint64_t m_eq2 = ~m3 & ~m2 & m1 & ~m0;
        const uint64_t m_eq3 = ~m3 & ~m2 & m1 & m0;
        const uint64_t m_le3 = ~m3 & ~m2;
        const uint64_t m_ge2 = m3 | m2 | m1;

        const uint64_t M_eq2 = ~x3 & ~x2 & x1 & ~x0;
        const uint64_t M_eq3 = ~x3 & ~x2 & x1 & x0;
        const uint64_t M_eq4 = ~x3 & x2 & ~x1 & ~x0;
        const uint64_t M_ge2 = x3 | x2 | x1;
        const uint64_t M_ge3 = x3 | x2 | (x1 & x0);
        const uint64_t M_le3 = ~x3 & ~x2;

        const uint64_t c_m1 = nb_m1[8];
        const uint64_t c_m0 = nb_m0[8];

        const uint64_t new_out_m1 =
            out_m1 & ((c_m0 & m_le3 & M_ge3) | (c_m1 & m_le3 & M_ge2));
        const uint64_t new_out_m0 =
            out_m0 & ((c_m0 & ~(m_eq3 & M_eq3)) | (c_m1 & ~(m_ge2 & M_le3)));
        if (((new_out_m1 | new_out_m0) & eval_mask_) != eval_mask_) return false;

        const uint64_t new_c_m0 =
            c_m0 & ((new_out_m1 & m_le3 & M_ge3) | (new_out_m0 & ~(m_eq3 & M_eq3)));
        const uint64_t new_c_m1 =
            c_m1 & ((new_out_m1 & m_le3 & M_ge2) | (new_out_m0 & ~(m_ge2 & M_le3)));
        if (((new_c_m1 | new_c_m0) & eval_mask_) != eval_mask_) return false;

        const uint64_t out_k1 = new_out_m1 & ~new_out_m0;
        const uint64_t out_k0 = ~new_out_m1 & new_out_m0;
        const uint64_t c_k1 = new_c_m1 & ~new_c_m0;
        const uint64_t c_k0 = ~new_c_m1 & new_c_m0;

        const uint64_t force_nb_0 =
            (out_k1 & m_eq3) |
            (out_k0 & c_k0 & m_eq2 & M_eq3) |
            (out_k0 & c_k1 & m_eq1 & M_le3);
        const uint64_t force_nb_1 =
            (out_k1 & ((c_k0 & M_eq3) | (new_c_m1 & M_eq2))) |
            (out_k0 & ((m_eq3 & M_eq4) | (c_k1 & m_ge2 & M_eq4)));

        const uint64_t has_unk = (m0 ^ x0) | (m1 ^ x1) | (m2 ^ x2) | (m3 ^ x3);
        if ((force_nb_0 & force_nb_1 & has_unk & eval_mask_) != 0ULL) return false;

        if (r >= 0) {
            if (!update_slot(r, t, new_out_m1 | ~eval_mask_, new_out_m0 | ~eval_mask_)) {
                return false;
            }
        } else {
            if ((new_out_m0 & eval_mask_) != eval_mask_) return false;
        }

        if (!push_neighbor_narrowing(r + preds[8]->dr, preds[8]->prev_t, preds[8]->dc,
                                     c_m1 & ~new_c_m1, c_m0 & ~new_c_m0)) {
            return false;
        }
        if ((force_nb_0 | force_nb_1) & eval_mask_) {
            for (int k = 0; k < 8; ++k) {
                const uint64_t unk = nb_m1[k] & nb_m0[k];
                const uint64_t d1 = force_nb_0 & unk;
                const uint64_t d0 = force_nb_1 & unk;
                if ((d1 | d0) & eval_mask_) {
                    if (!push_neighbor_narrowing(r + preds[k]->dr, preds[k]->prev_t,
                                                 preds[k]->dc, d1, d0)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool propagate_cell_bs(int r, int t) {
        uint64_t nb_m1[9], nb_m0[9];
        const PredOffset* preds[9];
        uint64_t active = 0;
        const uint64_t out_m1 = slot_m1(r, t);
        const uint64_t out_m0 = slot_m0(r, t);
        active |= out_m1;

        for (int k = 0; k < 9; ++k) {
            preds[k] = &ctx_->lat.get_pred(t, r, k);
            fetch_neighbor_masks(r + preds[k]->dr, preds[k]->prev_t, preds[k]->dc,
                                 nb_m1[k], nb_m0[k]);
            active |= nb_m1[k];
        }
        active &= eval_mask_;
        if (active == 0) return true;  // All inputs and output are Known0 (lut[0]==0)

        uint64_t must1[8], can1[8];
        for (int k = 0; k < 8; ++k) {
            must1[k] = nb_m1[k] & ~nb_m0[k];
            can1[k] = nb_m1[k];
        }
        uint64_t m0, m1, m2, m3;
        uint64_t x0, x1, x2, x3;
        popcount8_lanes(must1, m0, m1, m2, m3);
        popcount8_lanes(can1, x0, x1, x2, x3);

        uint64_t new_out_m1 = out_m1;
        uint64_t new_out_m0 = out_m0;
        uint64_t c_drop1 = 0;
        uint64_t c_drop0 = 0;
        uint64_t force_nb_0 = 0;
        uint64_t force_nb_1 = 0;

        uint64_t mask = active;
        while (mask) {
            const int b = std::countr_zero(mask);
            const uint64_t bit = 1ULL << b;
            mask &= (mask - 1ULL);

            const int ct = static_cast<int>((((nb_m1[8] >> b) & 1ULL) << 1) | ((nb_m0[8] >> b) & 1ULL));
            const int ot = static_cast<int>((((out_m1 >> b) & 1ULL) << 1) | ((out_m0 >> b) & 1ULL));
            const int m = static_cast<int>(((m3 >> b) & 1ULL) << 3 | ((m2 >> b) & 1ULL) << 2 |
                                           ((m1 >> b) & 1ULL) << 1 | ((m0 >> b) & 1ULL));
            const int M = static_cast<int>(((x3 >> b) & 1ULL) << 3 | ((x2 >> b) & 1ULL) << 2 |
                                           ((x1 >> b) & 1ULL) << 1 | ((x0 >> b) & 1ULL));
            const uint8_t e = ctx_->bs_ac_table.tbl[ct][ot][m][M];
            if (e & 1u) return false;
            if (!(e & (1u << 1))) new_out_m1 &= ~bit;
            if (!(e & (1u << 2))) new_out_m0 &= ~bit;
            if (!(e & (1u << 3)) && ((nb_m1[8] >> b) & 1ULL)) c_drop1 |= bit;
            if (!(e & (1u << 4)) && ((nb_m0[8] >> b) & 1ULL)) c_drop0 |= bit;
            if (e & (1u << 5)) force_nb_0 |= bit;
            if (e & (1u << 6)) force_nb_1 |= bit;
        }

        if (r >= 0) {
            if (!update_slot(r, t, new_out_m1 | ~eval_mask_, new_out_m0 | ~eval_mask_)) {
                return false;
            }
        } else {
            if ((new_out_m0 & eval_mask_) != eval_mask_) return false;
        }

        if (c_drop1 | c_drop0) {
            if (!push_neighbor_narrowing(r + preds[8]->dr, preds[8]->prev_t, preds[8]->dc,
                                         c_drop1, c_drop0)) {
                return false;
            }
        }
        if (force_nb_0 | force_nb_1) {
            for (int k = 0; k < 8; ++k) {
                const uint64_t unk = nb_m1[k] & nb_m0[k];
                const uint64_t d1 = force_nb_0 & unk;
                const uint64_t d0 = force_nb_1 & unk;
                if (d1 | d0) {
                    if (!push_neighbor_narrowing(r + preds[k]->dr, preds[k]->prev_t,
                                                 preds[k]->dc, d1, d0)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    template<bool Orthogonal>
    bool propagate_cell_tri_ac(int r, int t, uint64_t columns) {
        uint64_t nb_m1[9], nb_m0[9];
        const auto* preds = &ctx_->lat.get_pred(t, r, 0);
        uint64_t active = 0;
        const uint64_t out_m1 = slot_m1(r, t);
        const uint64_t out_m0 = slot_m0(r, t);
        active |= out_m1;

        if constexpr (Orthogonal) {
            // For straight motion each row contributes three consecutive
            // bits. Pad both ends before extracting a window at bit b.
            // At width 61 the right padding would need a 65th bit.
            const uint64_t right = uint64_t{1} << (W_ + 3);
            uint64_t live = 0;
            for (int i = 0; i < 3; ++i) {
                const auto& pred = preds[i * 3];
                const uint64_t m1 = slot_m1(r + pred.dr, pred.prev_t);
                const uint64_t m0 = slot_m0(r + pred.dr, pred.prev_t);
                const bool gutter = sym_ == ShipSymmetry::Gutter;
                nb_m1[i] = (m1 << 1) | (gutter ? ((m1 >> 1) & 1u) : 0u);
                nb_m0[i] = (m0 << 1) | (gutter ? ((m0 >> 1) & 1u) : 1u) | right;
                live |= nb_m1[i];
            }
            active |= live | (live >> 1) | (live >> 2);
        } else {
            for (int k = 0; k < 9; ++k) {
                fetch_neighbor_masks(r + preds[k].dr, preds[k].prev_t, preds[k].dc,
                                     nb_m1[k], nb_m0[k]);
                active |= nb_m1[k];
            }
        }
        active &= eval_mask_ & columns;
        if (active == 0) return true;

        const auto& tri_ac = ctx_->tri_tables->tri_ac;
        uint64_t new_out_m1 = out_m1;
        uint64_t new_out_m0 = out_m0;
        uint64_t nb_drop1[9]{};
        uint64_t nb_drop0[9]{};
        uint64_t any_nb_drop = 0;

        uint64_t mask = active;
        while (mask) {
            const int b = std::countr_zero(mask);
            const uint64_t bit = 1ULL << b;
            mask &= (mask - 1ULL);

            auto gather = [b](const uint64_t* masks) {
                if constexpr (Orthogonal) {
                    // LUT bit order is SE S SW E W NE N NW C.
                    static constexpr unsigned reverse[8] = {0, 4, 2, 6, 1, 5, 3, 7};
                    static constexpr unsigned middle[8] = {0, 16, 256, 272, 8, 24, 264, 280};
                    return reverse[(masks[0] >> b) & 7] | middle[(masks[1] >> b) & 7] |
                           (reverse[(masks[2] >> b) & 7] << 5);
                } else {
                    unsigned bits = 0;
                    for (int k = 0; k < 9; ++k) bits |= unsigned((masks[k] >> b) & 1u) << k;
                    return bits;
                }
            };
            const unsigned m1_9 = gather(nb_m1);
            const unsigned m0_9 = gather(nb_m0);
            const uint64_t e = tri_ac[(m1_9 << 9) | m0_9];
            const bool can1 = (out_m1 & bit) && (e & 1u);
            const bool can0 = (out_m0 & bit) && (e & 2u);
            if (!can1 && !can0) return false;
            // If both outputs are feasible, every allowed input has
            // support in at least one output of the deterministic rule.
            if (can1 && can0) continue;
            if (!can1) new_out_m1 &= ~bit;
            else new_out_m0 &= ~bit;

            const uint32_t forced = static_cast<uint32_t>(e >> (can1 ? 8 : 26));
            const uint32_t d0 = forced & m0_9;
            const uint32_t d1 = (forced >> 9) & m1_9;
            any_nb_drop |= d0 | d1;
            for (uint32_t bits = d0; bits; bits &= bits - 1) nb_drop0[std::countr_zero(bits)] |= bit;
            for (uint32_t bits = d1; bits; bits &= bits - 1) nb_drop1[std::countr_zero(bits)] |= bit;
        }

        if (r >= 0) {
            if (!update_slot(r, t, new_out_m1 | ~eval_mask_, new_out_m0 | ~eval_mask_)) {
                return false;
            }
        } else {
            if ((new_out_m0 & eval_mask_) != eval_mask_) return false;
        }

        if (any_nb_drop) {
            for (int k = 0; k < 9; ++k) {
                if (nb_drop1[k] | nb_drop0[k]) {
                    if (!push_neighbor_narrowing(r + preds[k].dr, preds[k].prev_t,
                                                 preds[k].dc, nb_drop1[k], nb_drop0[k])) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Pick next unknown variable inside [r_from .. r_to]
    // Uses MRV (fewest unknowns in row/phase + most constrained neighborhood).
    bool pick_branch_var(int r_from, int r_to, bool mrv_mode,
                         int& out_r, int& out_t, int& out_b) const {
        if (!mrv_mode) {
            for (int r = r_from; r <= r_to; ++r) {
                int best_t = -1;
                int best_b = -1;
                int min_unk = 1000;
                for (int t = 0; t < P_; ++t) {
                    const int s = slot_of(r, t);
                    const uint64_t unk = (may1_[s] & may0_[s]) & inner_mask_;
                    if (!unk) continue;
                    const int cnt = std::popcount(unk);
                    if (cnt < min_unk) {
                        min_unk = cnt;
                        best_t = t;
                        best_b = std::countr_zero(unk);
                    }
                }
                if (best_t >= 0) {
                    out_r = r;
                    out_t = best_t;
                    out_b = best_b;
                    return true;
                }
            }
            return false;
        }

        // MRV mode for lookahead witness: pick (r, t) with fewest unknowns, then
        // column bit adjacent to most Known1/Known cells.
        int best_r = -1;
        int best_t = -1;
        int best_b = -1;
        int min_slot_unk = 1000;
        for (int r = r_from; r <= r_to; ++r) {
            for (int t = 0; t < P_; ++t) {
                const int s = slot_of(r, t);
                const uint64_t unk = (may1_[s] & may0_[s]) & inner_mask_;
                if (!unk) continue;
                const int cnt = std::popcount(unk);
                if (cnt < min_slot_unk) {
                    min_slot_unk = cnt;
                    best_r = r;
                    best_t = t;
                    best_b = std::countr_zero(unk);
                    if (cnt == 1) {
                        out_r = best_r;
                        out_t = best_t;
                        out_b = best_b;
                        return true;
                    }
                }
            }
        }
        if (best_r >= 0) {
            const int s = slot_of(best_r, best_t);
            const uint64_t unk = (may1_[s] & may0_[s]) & inner_mask_;
            const uint64_t k1 = (may1_[s] & ~may0_[s]);
            const uint64_t adj_k1 = (k1 << 1) | (k1 >> 1);
            const uint64_t hot = unk & adj_k1;
            best_b = std::countr_zero(hot ? hot : unk);
            out_r = best_r;
            out_t = best_t;
            out_b = best_b;
            return true;
        }
        return false;
    }

    bool target_already_emitted(const std::vector<std::vector<uint64_t>>& emitted) const {
        const size_t sz = static_cast<size_t>(J_) * P_;
        for (const auto& prev : emitted) {
            if (prev.size() != sz) continue;
            bool eq = true;
            for (int r = 0; r < J_; ++r) {
                for (int t = 0; t < P_; ++t) {
                    if (get_committed_row(depth_ + r, t) != prev[r * P_ + t]) {
                        eq = false;
                        break;
                    }
                }
                if (!eq) break;
            }
            if (eq) return true;
        }
        return false;
    }

    bool exists_lookahead_witness(uint64_t conflict_budget) {
        if (L_ <= 0) return true;
        int br = 0, bt = 0, bb = 0;
        if (!pick_branch_var(depth_ + J_, r_max_, true, br, bt, bb)) {
            return true;  // All lookahead cells are already consistent!
        }
        if (conflicts_ >= conflict_budget) {
            return false;  // Budget exceeded inside lookahead
        }
        for (int val = 0; val <= 1; ++val) {
            push_level();
            if (assign_bit(br, bt, bb, val) && propagate()) {
                if (exists_lookahead_witness(conflict_budget)) {
                    pop_level();
                    return true;
                }
            }
            pop_level();
            if (conflicts_ >= conflict_budget) return false;
        }
        return false;
    }

    template <typename EmitFn>
    bool dfs_target(uint64_t conflict_budget,
                    std::vector<std::vector<uint64_t>>& emitted_targets,
                    EmitFn&& emit_fn,
                    size_t max_children = 0) {
        if (ctx_->stop_flag.load(std::memory_order_relaxed)) return true;
        if (max_children > 0 && emitted_targets.size() >= max_children) return true;

        const uint64_t total_cap = conflict_budget * 8ULL;
        int br = 0, bt = 0, bb = 0;
        if (!pick_branch_var(depth_, depth_ + J_ - 1, false, br, bt, bb)) {
            // Target rows [depth .. depth+J-1] are fully assigned!
            if (target_already_emitted(emitted_targets)) return true;

            // Check lookahead witness with dedicated per-witness budget
            const uint64_t before_conf = conflicts_;
            const uint64_t witness_cap = std::min(total_cap, before_conf + conflict_budget);
            const bool has_witness = exists_lookahead_witness(witness_cap);
            if (!has_witness) {
                if (conflicts_ >= witness_cap && conflicts_ > before_conf) {
                    return false;  // Escalate to MiniCDCL
                }
                return true;  // Proved dead end
            }

            std::vector<uint64_t> tgt(static_cast<size_t>(J_) * P_);
            for (int r = 0; r < J_; ++r) {
                for (int t = 0; t < P_; ++t) {
                    tgt[r * P_ + t] = get_committed_row(depth_ + r, t);
                }
            }
            emit_fn(tgt);
            emitted_targets.push_back(std::move(tgt));
            return true;
        }

        if (conflicts_ >= total_cap) {
            return false;
        }

        // Branch 0 first (sparser ships first), then 1
        for (int val = 0; val <= 1; ++val) {
            push_level();
            if (assign_bit(br, bt, bb, val) && propagate()) {
                if (!dfs_target(conflict_budget, emitted_targets, emit_fn, max_children)) {
                    pop_level();
                    return false;
                }
            }
            pop_level();
            if (conflicts_ >= total_cap) return false;
            if (ctx_->stop_flag.load(std::memory_order_relaxed)) return true;
            if (max_children > 0 && emitted_targets.size() >= max_children) return true;
        }
        return true;
    }
};

// =============================================================================
// Level 2: MiniCDCL Escalation Solver (Reuses Pre-Propagated TriState Bounds)
// =============================================================================

template <typename EmitFn>
void solve_with_minicdcl(SearchSharedContext& ctx,
                         const TriStateLookahead& tri,
                         const std::vector<std::vector<uint64_t>>& already_emitted,
                         EmitFn&& emit_fn,
                         size_t max_children = 0,
                         bool has_stage_deadline = false,
                         std::chrono::steady_clock::time_point stage_deadline = {}) {
    const int W = tri.width();
    const int P = tri.period();
    const int depth = tri.depth();
    const int J = tri.target_rows();
    const int r_min = tri.r_min();
    const int r_eval_min = tri.r_eval_min();
    const int r_max = tri.r_max();
    const ShipSymmetry sym = ctx.sym;

    MiniCDCL solver;
    const int true_var = solver.new_var();
    solver.add_clause({true_var});
    const int false_lit = -true_var;
    const int true_lit = true_var;

    // Include up to r_max + max_fwd_dr for future unconstrained variables
    const int r_var_max = r_max + ctx.lat.max_fwd_dr;
    const int num_var_rows = r_var_max - r_min + 1;
    std::vector<int> cell_lit(static_cast<size_t>(num_var_rows) * P * W, 0);

    auto var_idx = [&](int r, int t, int c) -> size_t {
        return (static_cast<size_t>(r - r_min) * P + t) * W + c;
    };

    for (int r = r_min; r <= r_var_max; ++r) {
        for (int t = 0; t < P; ++t) {
            uint64_t m0 = 0;
            const uint64_t m1 = tri.cell_state_mask(r, t, m0);
            for (int c = 0; c < W; ++c) {
                int lit = 0;
                if (r < 0) {
                    lit = false_lit;
                } else if (r > r_max) {
                    lit = solver.new_var();
                } else {
                    const int b = c + 1;
                    const bool can1 = ((m1 >> b) & 1ULL) != 0;
                    const bool can0 = ((m0 >> b) & 1ULL) != 0;
                    if (can1 && !can0) lit = true_lit;
                    else if (!can1 && can0) lit = false_lit;
                    else if (can1 && can0) lit = solver.new_var();
                    else return;  // Conflict already in tri
                }
                cell_lit[var_idx(r, t, c)] = lit;
            }
        }
    }

    auto get_lit = [&](int r, int c, int t) -> int {
        if (r < 0) return false_lit;
        if (c >= W) return false_lit;
        if (c < 0) {
            if (sym == ShipSymmetry::C1) return false_lit;
            if (sym == ShipSymmetry::Gutter) {
                if (c == -1) return false_lit;
                const int mc = -2 - c;
                if (mc >= W) return false_lit;
                return (r > r_var_max) ? solver.new_var() : cell_lit[var_idx(r, t, mc)];
            }
            if (sym == ShipSymmetry::Even) {
                const int mc = -1 - c;
                if (mc >= W) return false_lit;
                return (r > r_var_max) ? solver.new_var() : cell_lit[var_idx(r, t, mc)];
            }
            if (sym == ShipSymmetry::Odd) {
                const int mc = -c;
                if (mc >= W) return false_lit;
                return (r > r_var_max) ? solver.new_var() : cell_lit[var_idx(r, t, mc)];
            }
            // Diag
            const int p = ctx.lat.diag_parity(r, t);
            const int mc = -p - c;
            if (mc >= W) return false_lit;
            return (r > r_var_max) ? solver.new_var() : cell_lit[var_idx(r, t, mc)];
        }
        return cell_lit[var_idx(r, t, c)];
    };

    // Enforce root non-empty on (r=0, t=0) when depth == 0 and no initial partials
    if (depth == 0) {
        std::vector<int> ne_clause;
        bool already_sat = false;
        for (int c = 0; c < W; ++c) {
            const int l = get_lit(0, c, 0);
            if (l == true_lit) {
                already_sat = true;
                break;
            }
            if (l != false_lit) ne_clause.push_back(l);
        }
        if (!already_sat) {
            if (ne_clause.empty()) return;
            solver.add_clause(ne_clause);
        }
    }

    const int c_eval_start = (sym == ShipSymmetry::C1 || sym == ShipSymmetry::Gutter) ? -1 : 0;
    const auto& lut = ctx.search_rule->lut;

    for (int r = r_eval_min; r <= r_max; ++r) {
        for (int t = 0; t < P; ++t) {
            for (int c = c_eval_start; c <= W; ++c) {
                const int out_lit = get_lit(r, c, t);
                std::array<int, 9> in_lits{};
                bool all_const = (out_lit == true_lit || out_lit == false_lit);
                uint16_t const_mask = 0;
                for (int k = 0; k < 9; ++k) {
                    const auto& po = ctx.lat.get_pred(t, r, k);
                    const int il = get_lit(r + po.dr, c + po.dc, po.prev_t);
                    in_lits[k] = il;
                    if (il == true_lit) {
                        const_mask |= static_cast<uint16_t>(1u << k);
                    } else if (il != false_lit) {
                        all_const = false;
                    }
                }
                if (all_const) {
                    const uint8_t expected = (out_lit == true_lit) ? 1u : 0u;
                    if (lut[const_mask] != expected) return;
                    continue;
                }
                ctx.cdcl_encoder.encode(solver, in_lits, out_lit);
            }
        }
    }

    // Collect target decision/blocking literals for rows [depth .. depth + J - 1]
    struct TargetLitPos {
        int r_rel;
        int t;
        int c;
        int lit;
    };
    std::vector<TargetLitPos> dyn_targets;
    for (int r = 0; r < J; ++r) {
        for (int t = 0; t < P; ++t) {
            for (int c = 0; c < W; ++c) {
                const int l = cell_lit[var_idx(depth + r, t, c)];
                if (l != true_lit && l != false_lit) {
                    dyn_targets.push_back(TargetLitPos{r, t, c, l});
                }
            }
        }
    }

    // Block already-emitted target assignments (from partial native DFS before escalation)
    if (!already_emitted.empty()) {
        std::vector<int> block;
        block.reserve(dyn_targets.size());
        for (const auto& prev : already_emitted) {
            if (dyn_targets.empty()) return;
            block.clear();
            bool matches_fixed = true;
            for (int r = 0; r < J && matches_fixed; ++r) {
                for (int t = 0; t < P && matches_fixed; ++t) {
                    const uint64_t row_w = prev[r * P + t];
                    for (int c = 0; c < W; ++c) {
                        const int l = cell_lit[var_idx(depth + r, t, c)];
                        const int bit = static_cast<int>((row_w >> c) & 1ULL);
                        if (l == true_lit && bit == 0) {
                            matches_fixed = false;
                            break;
                        }
                        if (l == false_lit && bit == 1) {
                            matches_fixed = false;
                            break;
                        }
                    }
                }
            }
            if (!matches_fixed) continue;
            for (const auto& tl : dyn_targets) {
                const int bit = static_cast<int>((prev[tl.r_rel * P + tl.t] >> tl.c) & 1ULL);
                block.push_back(bit ? -tl.lit : tl.lit);
            }
            solver.add_clause(block);
        }
    }

    std::vector<int> block_clause;
    block_clause.reserve(dyn_targets.size());
    std::vector<uint64_t> tgt(static_cast<size_t>(J) * P, 0ULL);
    size_t emitted_total = already_emitted.size();

    while (!ctx.stop_flag.load(std::memory_order_relaxed)) {
        if (max_children > 0 && emitted_total >= max_children) break;
        if (ctx.time_exceeded()) {
            ctx.stop_flag.store(true, std::memory_order_relaxed);
            break;
        }
        if (has_stage_deadline && std::chrono::steady_clock::now() >= stage_deadline) {
            break;
        }
        if (max_children > 0 && emitted_total >= 1) {
            solver.set_conflict_limit(20000);
        }
        if (!solver.solve()) break;

        std::fill(tgt.begin(), tgt.end(), 0ULL);
        for (int r = 0; r < J; ++r) {
            for (int t = 0; t < P; ++t) {
                uint64_t w = 0;
                for (int c = 0; c < W; ++c) {
                    const int l = cell_lit[var_idx(depth + r, t, c)];
                    bool on = false;
                    if (l == true_lit) on = true;
                    else if (l != false_lit) on = (solver.value(l) > 0);
                    if (on) w |= (1ULL << c);
                }
                tgt[r * P + t] = w;
            }
        }
        emit_fn(tgt);
        ++emitted_total;

        if (dyn_targets.empty()) break;
        block_clause.clear();
        for (const auto& tl : dyn_targets) {
            const bool on = (solver.value(tl.lit) > 0);
            block_clause.push_back(on ? -tl.lit : tl.lit);
        }
        solver.add_clause(block_clause);
    }
}

// =============================================================================
// Solution Extraction & In-Memory SparseTileGrid Verification
// =============================================================================

Pattern2D extract_phase0_pattern(const SearchSharedContext& ctx,
                                 const Partial& p,
                                 int cur_width) {
    const int P = ctx.lat.period;
    std::vector<std::pair<int, int>> pts;
    pts.reserve(static_cast<size_t>(p.live_cells) * 2 + 8);

    for (int r = 0; r < p.depth; ++r) {
        uint64_t w = p.rows[static_cast<size_t>(r) * P + 0];
        while (w) {
            const int c = std::countr_zero(w);
            w &= (w - 1ULL);
            int x = 0, y = 0;
            ctx.lat.cell_to_world(r, c, 0, x, y);
            pts.emplace_back(x, y);

            if (ctx.sym == ShipSymmetry::Even) {
                ctx.lat.cell_to_world(r, -1 - c, 0, x, y);
                pts.emplace_back(x, y);
            } else if (ctx.sym == ShipSymmetry::Odd) {
                if (c != 0) {
                    ctx.lat.cell_to_world(r, -c, 0, x, y);
                    pts.emplace_back(x, y);
                }
            } else if (ctx.sym == ShipSymmetry::Gutter) {
                ctx.lat.cell_to_world(r, -2 - c, 0, x, y);
                pts.emplace_back(x, y);
            } else if (ctx.sym == ShipSymmetry::Diag) {
                const int par = ctx.lat.diag_parity(r, 0);
                const int cm = -par - c;
                if (cm != c) {
                    ctx.lat.cell_to_world(r, cm, 0, x, y);
                    pts.emplace_back(x, y);
                }
            }
        }
    }

    if (pts.empty()) return Pattern2D{};

    int min_x = std::numeric_limits<int>::max();
    int min_y = std::numeric_limits<int>::max();
    int max_x = std::numeric_limits<int>::min();
    int max_y = std::numeric_limits<int>::min();
    for (const auto& [x, y] : pts) {
        min_x = std::min(min_x, x);
        min_y = std::min(min_y, y);
        max_x = std::max(max_x, x);
        max_y = std::max(max_y, y);
    }

    Pattern2D pat;
    pat.width = max_x - min_x + 1;
    pat.height = max_y - min_y + 1;
    pat.cells.reserve(pts.size());
    for (const auto& [x, y] : pts) {
        pat.cells.emplace_back(x - min_x, y - min_y);
    }
    std::sort(pat.cells.begin(), pat.cells.end(), [](const auto& a, const auto& b) {
        return std::tie(a.second, a.first) < std::tie(b.second, b.first);
    });
    pat.cells.erase(std::unique(pat.cells.begin(), pat.cells.end()), pat.cells.end());

    if (ctx.inv_d8_op != 0) {
        pat = transform_pattern_by_d8(pat, ctx.inv_d8_op);
    }
    (void)cur_width;
    return pat;
}

bool try_close_and_verify_ship(SearchSharedContext& ctx,
                               const Partial& p,
                               int cur_width,
                               TriStateLookahead& checker) {
    if (p.depth <= 0 || p.live_cells == 0) return false;

    checker.init_closure_check(ctx, cur_width, p.depth, p.rows.data());
    if (!checker.propagate()) return false;

    Pattern2D pat = extract_phase0_pattern(ctx, p, cur_width);
    if (pat.cells.empty()) return false;

    SparseTileGrid grid(ctx.orig_compiled);
    grid.load_pattern(pat);
    const auto info = grid.detect_period_or_ship(
        *ctx.orig_compiled, ctx.reported_vel.period, ctx.reported_vel.period);

    if (info.empty || !info.periodic || info.period != ctx.reported_vel.period ||
        info.dx != ctx.reported_vel.dx || info.dy != ctx.reported_vel.dy) {
        return false;
    }

    std::string apg = encode_apgcode(pat, *ctx.orig_compiled, ctx.reported_vel.period);
    if (apg == "PATHOLOGICAL" || apg.rfind("xs", 0) == 0 || apg.rfind("xp", 0) == 0) {
        return false;
    }

    std::string rle = to_rle(pat, ctx.orig_rule->canonical_name);

    {
        std::lock_guard<std::mutex> lk(ctx.result_mtx);
        if (ctx.max_solutions > 0 && ctx.records.size() >= ctx.max_solutions) {
            ctx.stop_flag.store(true, std::memory_order_relaxed);
            return false;
        }
        if (!ctx.seen_apgcodes.insert(apg).second) {
            return false;  // Already recorded this distinct spaceship
        }
        SearchRecord rec;
        rec.type = "ship";
        rec.rule = ctx.orig_rule->canonical_name;
        rec.apgcode = std::move(apg);
        rec.rle = std::move(rle);
        rec.period = ctx.reported_vel.period;
        rec.dx = ctx.reported_vel.dx;
        rec.dy = ctx.reported_vel.dy;
        rec.completed = true;
        rec.verified = true;
        ctx.records.push_back(std::move(rec));
        desktop::found(ctx.records.back());
        if (ctx.max_solutions > 0 && ctx.records.size() >= ctx.max_solutions) {
            ctx.stop_flag.store(true, std::memory_order_relaxed);
        }
    }
    return true;
}

// =============================================================================
// Initial Partials Seeder (Exact P-Phase Forward Simulation + Lattice Inverse)
// =============================================================================

std::vector<std::pair<int, int>> extract_world_cells_sorted(const SparseTileGrid& g) {
    int64_t mx = 0, my = 0;
    Pattern2D pat = g.to_pattern(&mx, &my);
    std::vector<std::pair<int, int>> cells;
    cells.reserve(pat.cells.size());
    for (const auto& [x, y] : pat.cells) {
        cells.emplace_back(static_cast<int>(mx) + x, static_cast<int>(my) + y);
    }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    return cells;
}

std::vector<Partial> seed_from_initial_partials(SearchSharedContext& ctx,
                                                int cur_width,
                                                const std::vector<Pattern2D>& seed_pats,
                                                int fwd_d8_op,
                                                uint64_t& tie_counter) {
    std::vector<Partial> out;
    const int P = ctx.lat.period;
    const int dx = ctx.lat.dx;
    const int dy = ctx.lat.dy;
    const uint64_t wmask = (cur_width >= 64) ? ~0ULL : ((1ULL << cur_width) - 1ULL);

    // Precompute candidate D8 orientations preserving search_rule:
    // always prefer fwd_d8_op (exact orientation matching user's -v flag) first.
    std::vector<int> cand_ops;
    cand_ops.push_back(fwd_d8_op);
    for (int op = 0; op < 8; ++op) {
        if (op == fwd_d8_op) continue;
        if (transform_rule_by_d8(*ctx.orig_rule, op).lut == ctx.search_rule->lut) {
            cand_ops.push_back(op);
        }
    }

    struct SeedCandidate {
        bool valid = false;
        bool is_complete = false;
        int depth = 0;
        Partial partial;
    };

    auto build_seed_for_op = [&](const Pattern2D& raw_pat, int op) -> SeedCandidate {
        SeedCandidate res;
        Pattern2D pat = (op == 0) ? raw_pat : transform_pattern_by_d8(raw_pat, op);
        if (pat.cells.empty()) return res;

        // Forward-simulate exact phases 0 .. P on the search rule
        SparseTileGrid sim(ctx.search_compiled);
        sim.load_pattern(pat, 0, 0);
        std::vector<std::vector<std::pair<int, int>>> phases(static_cast<size_t>(P) + 1);
        phases[0] = extract_world_cells_sorted(sim);
        if (phases[0].empty()) return res;
        for (int t = 1; t <= P; ++t) {
            sim.step(1);
            phases[static_cast<size_t>(t)] = extract_world_cells_sorted(sim);
            if (phases[static_cast<size_t>(t)].empty()) return res;
        }

        // Map ALL P phases [0..P-1] into exact lattice (r, c) coordinates
        // ensuring r >= 0 across ALL phases (critical when t>0 advances ahead of t=0!).
        int y0 = 0;
        int sx0 = 0;
        int sy0 = 0;
        int x0_sym = 0;
        int max_r = 0;
        int min_c_all = std::numeric_limits<int>::max();
        int max_c_all = std::numeric_limits<int>::min();

        std::vector<std::vector<std::pair<int, int>>> rc_by_phase(static_cast<size_t>(P));

        if (ctx.lat.mode == MotionMode::Diagonal) {
            int max_s = std::numeric_limits<int>::min();
            for (int t = 0; t < P; ++t) {
                const int syt = ctx.lat.sy_at(t);
                for (const auto& [x, y] : phases[static_cast<size_t>(t)]) {
                    max_s = std::max(max_s, (x + y) - syt);
                }
            }
            if (ctx.sym == ShipSymmetry::Diag) {
                int min_d = std::numeric_limits<int>::max();
                int max_d = std::numeric_limits<int>::min();
                for (const auto& [x, y] : phases[0]) {
                    min_d = std::min(min_d, x - y);
                    max_d = std::max(max_d, x - y);
                }
                if (((min_d + max_d) & 1) != 0) return res;
                const int d_axis = (min_d + max_d) / 2;
                sx0 = floor_div(max_s + d_axis + 1, 2);
                sy0 = sx0 - d_axis;
            } else {
                sx0 = floor_div(max_s, 2);
                sy0 = max_s - sx0;
            }

            for (int t = 0; t < P; ++t) {
                const int syt = ctx.lat.sy_at(t);
                auto& rc = rc_by_phase[static_cast<size_t>(t)];
                rc.reserve(phases[static_cast<size_t>(t)].size());
                for (const auto& [x, y] : phases[static_cast<size_t>(t)]) {
                    const int xw = x - sx0;
                    const int yw = y - sy0;
                    const int r = syt - (xw + yw);
                    const int rw = -(xw + yw);
                    const int par = rw & 1;
                    const int c_raw = ((xw - yw) - par) / 2;
                    if (ctx.sym == ShipSymmetry::Diag && c_raw < 0) continue;
                    min_c_all = std::min(min_c_all, c_raw);
                    max_c_all = std::max(max_c_all, c_raw);
                    max_r = std::max(max_r, r);
                    rc.emplace_back(r, c_raw);
                }
            }
        } else {
            y0 = std::numeric_limits<int>::min();
            for (int t = 0; t < P; ++t) {
                const int syt = ctx.lat.sy_at(t);
                for (const auto& [x, y] : phases[static_cast<size_t>(t)]) {
                    y0 = std::max(y0, y - syt);
                }
            }

            if (ctx.sym != ShipSymmetry::C1) {
                // Orthogonal bilateral symmetry: determine symmetry axis from phase 0
                int min_x0 = std::numeric_limits<int>::max();
                int max_x0 = std::numeric_limits<int>::min();
                for (const auto& [x, y] : phases[0]) {
                    min_x0 = std::min(min_x0, x);
                    max_x0 = std::max(max_x0, x);
                }
                const int sum_x = min_x0 + max_x0;
                if (ctx.sym == ShipSymmetry::Even) {
                    if ((sum_x & 1) == 0) return res;
                    x0_sym = (sum_x + 1) / 2;
                } else if (ctx.sym == ShipSymmetry::Odd) {
                    if ((sum_x & 1) != 0) return res;
                    x0_sym = sum_x / 2;
                } else if (ctx.sym == ShipSymmetry::Gutter) {
                    if ((sum_x & 1) != 0) return res;
                    x0_sym = sum_x / 2 + 1;
                }
            }

            for (int t = 0; t < P; ++t) {
                const int syt = ctx.lat.sy_at(t);
                const int sxt = ctx.lat.sx_at(t);
                auto& rc = rc_by_phase[static_cast<size_t>(t)];
                rc.reserve(phases[static_cast<size_t>(t)].size());
                for (const auto& [x, y] : phases[static_cast<size_t>(t)]) {
                    const int r = y0 + syt - y;
                    int c_raw = 0;
                    if (ctx.lat.mode == MotionMode::Oblique) {
                        c_raw = x - sxt + floor_div(r * dx, dy);
                    } else {
                        c_raw = (ctx.sym == ShipSymmetry::C1) ? x : (x - x0_sym);
                    }
                    if (ctx.sym != ShipSymmetry::C1) {
                        if (ctx.sym == ShipSymmetry::Gutter && c_raw == -1) return res;
                        if (c_raw < 0) continue;
                    }
                    min_c_all = std::min(min_c_all, c_raw);
                    max_c_all = std::max(max_c_all, c_raw);
                    max_r = std::max(max_r, r);
                    rc.emplace_back(r, c_raw);
                }
            }
        }

        if (min_c_all > max_c_all) return res;

        int shift_c = 0;
        if (ctx.sym == ShipSymmetry::C1) {
            const int pat_w = max_c_all - min_c_all + 1;
            if (pat_w > cur_width) return res;
            shift_c = -min_c_all + (cur_width - pat_w) / 2;
        } else {
            if (max_c_all >= cur_width) return res;
        }

        const int total_rows = max_r + 1;
        std::vector<uint64_t> all_rows(static_cast<size_t>(total_rows) * P, 0ULL);
        for (int t = 0; t < P; ++t) {
            for (const auto& [r, c_raw] : rc_by_phase[static_cast<size_t>(t)]) {
                const int c = c_raw + shift_c;
                if (r < 0 || r >= total_rows || c < 0 || c >= cur_width) return res;
                all_rows[static_cast<size_t>(r) * P + t] |= (1ULL << c);
            }
        }

        // Compare phases[P] vs phases[0] shifted by (dx, dy)
        std::vector<std::pair<int, int>> shifted_p0;
        shifted_p0.reserve(phases[0].size());
        for (const auto& [x, y] : phases[0]) {
            shifted_p0.emplace_back(x + dx, y + dy);
        }
        // phases[0] is sorted so shifted_p0 is also sorted
        std::vector<std::pair<int, int>> diffs;
        {
            const auto& pP = phases[static_cast<size_t>(P)];
            size_t i = 0, j = 0;
            while (i < pP.size() && j < shifted_p0.size()) {
                if (pP[i] < shifted_p0[j]) {
                    diffs.push_back(pP[i++]);
                } else if (shifted_p0[j] < pP[i]) {
                    diffs.push_back(shifted_p0[j++]);
                } else {
                    ++i;
                    ++j;
                }
            }
            while (i < pP.size()) diffs.push_back(pP[i++]);
            while (j < shifted_p0.size()) diffs.push_back(shifted_p0[j++]);
        }

        auto make_partial = [&](int d) -> Partial {
            Partial part;
            part.depth = d;
            part.rows.assign(all_rows.begin(), all_rows.begin() + static_cast<size_t>(d) * P);
            int pop = 0;
            for (uint64_t w : part.rows) pop += std::popcount(w & wmask);
            part.live_cells = pop;
            return part;
        };

        // Case A: Exact complete ship (zero phase-P mismatches)
        if (diffs.empty()) {
            TriStateLookahead chk;
            chk.init_closure_check(ctx, cur_width, total_rows, all_rows.data());
            if (chk.propagate()) {
                Partial part = make_partial(total_rows);
                if (part.live_cells > 0) {
                    res.valid = true;
                    res.is_complete = true;
                    res.depth = total_rows;
                    res.partial = std::move(part);
                    return res;
                }
            }
        }

        // Case B: Unfinished partial — compute earliest phase-P mismatch row & causal tail bound
        int min_r_err = total_rows;
        for (const auto& [x, y] : diffs) {
            const int x0_cell = x - dx;
            const int y0_cell = y - dy;
            int r_err = 0;
            if (ctx.lat.mode == MotionMode::Diagonal) {
                r_err = (sx0 + sy0) + ctx.lat.sy_at(0) - (x0_cell + y0_cell);
            } else {
                r_err = y0 + ctx.lat.sy_at(0) - y0_cell;
            }
            min_r_err = std::min(min_r_err, r_err);
        }

        // Rows in [0 .. causal_safe_depth - 1] across ALL P phases are causally unaffected
        // by unknown cells beyond the trailing edge of phase 0.
        int causal_safe_depth = total_rows;
        if (ctx.lat.mode == MotionMode::Diagonal) {
            int min_s_p0 = std::numeric_limits<int>::max();
            for (const auto& [x, y] : phases[0]) {
                min_s_p0 = std::min(min_s_p0, x + y);
            }
            for (int t = 0; t < P; ++t) {
                const int r_corrupt = (sx0 + sy0) + ctx.lat.sy_at(t) - (min_s_p0 - 1 + 2 * t);
                causal_safe_depth = std::min(causal_safe_depth, r_corrupt);
            }
        } else {
            int min_y_p0 = std::numeric_limits<int>::max();
            for (const auto& [x, y] : phases[0]) {
                min_y_p0 = std::min(min_y_p0, y);
            }
            for (int t = 0; t < P; ++t) {
                const int r_corrupt = y0 + ctx.lat.sy_at(t) - (min_y_p0 - 1 + t);
                causal_safe_depth = std::min(causal_safe_depth, r_corrupt);
            }
        }

        int d_start = std::min(total_rows, min_r_err);
        if (causal_safe_depth >= 1) {
            d_start = std::min(d_start, causal_safe_depth);
        }
        if (d_start < 1) return res;

        // Pick the deepest prefix d <= d_start that propagates cleanly in TriStateLookahead
        const int d_min = std::max(1, d_start - std::max(P, ctx.lat.max_fwd_dr + 2));
        for (int d = d_start; d >= d_min; --d) {
            TriStateLookahead tri;
            tri.init_window(ctx, cur_width, d, ctx.jumpahead, ctx.lookahead, all_rows.data(), false);
            if (!tri.propagate()) continue;
            Partial part = make_partial(d);
            if (part.live_cells == 0) continue;
            res.valid = true;
            res.is_complete = false;
            res.depth = d;
            res.partial = std::move(part);
            return res;
        }
        return res;
    };

    for (const Pattern2D& raw_pat : seed_pats) {
        if (raw_pat.cells.empty()) continue;

        // 1. Try user's exact orientation first
        SeedCandidate best = build_seed_for_op(raw_pat, cand_ops[0]);

        // 2. If exact orientation didn't match (e.g. rotated RLE vs -v sign),
        //    auto-detect the rule-preserving orientation with deepest valid prefix.
        if (!best.valid || (!best.is_complete && best.depth < 3)) {
            for (size_t idx = 1; idx < cand_ops.size(); ++idx) {
                SeedCandidate c = build_seed_for_op(raw_pat, cand_ops[idx]);
                if (!c.valid) continue;
                const bool better =
                    !best.valid ||
                    (c.is_complete && !best.is_complete) ||
                    (c.is_complete == best.is_complete && c.depth > best.depth);
                if (better) {
                    best = std::move(c);
                }
            }
        }

        if (best.valid) {
            best.partial.tie = ++tie_counter;
            out.push_back(std::move(best.partial));
        }
    }
    return out;
}

// =============================================================================
// Node Expansion Engine (Hybrid Level 1 + Level 2 + Bandit + Zobrist Nogoods)
// =============================================================================

struct WorkerScratch {
    TriStateLookahead tri;
    TriStateLookahead close_chk;
    std::vector<std::vector<uint64_t>> emitted;
    std::vector<Partial> children;
};

bool expand_partial_node(SearchSharedContext& ctx,
                         int cur_width,
                         const Partial& p,
                         WorkerScratch& ws,
                         std::atomic<uint64_t>& tie_seq,
                         size_t max_children = 0,
                         bool has_stage_deadline = false,
                         std::chrono::steady_clock::time_point stage_deadline = {}) {
    if (ctx.stop_flag.load(std::memory_order_relaxed)) return false;
    if (ctx.time_exceeded()) {
        ctx.stop_flag.store(true, std::memory_order_relaxed);
        return false;
    }

    const int P = ctx.lat.period;
    const int J = ctx.jumpahead;
    const int L = ctx.lookahead;
    const uint64_t wmask = (cur_width >= 64) ? ~0ULL : ((1ULL << cur_width) - 1ULL);

    // 1. Track deepest partial & empty trailing check
    if (p.depth > 0) {
        if (p.depth > ctx.best_partial_depth.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(ctx.result_mtx);
            if (p.depth > ctx.best_partial.depth) {
                ctx.best_partial = p;
                ctx.best_partial_width = cur_width;
                ctx.best_partial_depth.store(p.depth, std::memory_order_relaxed);
            }
        }
        try_close_and_verify_ship(ctx, p, cur_width, ws.close_chk);
        if (ctx.stop_flag.load(std::memory_order_relaxed)) return false;
    }

    // 2. Zobrist Frontier Nogood Cache lookup (for depth >= 1)
    uint64_t z_h1 = 0, z_tag = 0;
    const bool check_nogood = (p.depth >= 1);
    if (check_nogood) {
        const int r_mod = floor_mod(p.depth, ctx.lat.period_mod);
        const int avail = std::min(p.depth, ctx.lat.history_rows);
        const uint64_t* ptr = p.rows.data() + static_cast<size_t>(p.depth - avail) * P;
        std::tie(z_h1, z_tag) = ctx.zkeys.hash_frontier(ptr, avail, P, r_mod, cur_width);
        if (ctx.nogoods.contains(z_h1, z_tag)) {
            ctx.nogood_hits.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }

    const uint64_t seq = ctx.nodes_explored.fetch_add(1, std::memory_order_relaxed);
    desktop::visit(1);

    ws.children.clear();
    ws.emitted.clear();

    auto emit_child = [&](const std::vector<uint64_t>& tgt) {
        Partial child;
        child.depth = p.depth + J;
        child.rows.resize(static_cast<size_t>(child.depth) * P);
        if (!p.rows.empty()) {
            std::memcpy(child.rows.data(), p.rows.data(), p.rows.size() * sizeof(uint64_t));
        }
        std::memcpy(child.rows.data() + static_cast<size_t>(p.depth) * P,
                    tgt.data(), tgt.size() * sizeof(uint64_t));
        int add_pop = 0;
        for (uint64_t w : tgt) add_pop += std::popcount(w & wmask);
        child.live_cells = p.live_cells + add_pop;
        child.tie = tie_seq.fetch_add(1, std::memory_order_relaxed);
        ws.children.push_back(std::move(child));
    };

    const bool enforce_root_ne = (p.depth == 0);
    ws.tri.init_window(ctx, cur_width, p.depth, J, L, p.rows.data(), enforce_root_ne);

    const bool use_cdcl_direct = ctx.bandit.prefer_cdcl_direct(p.depth, seq);
    const auto t0 = std::chrono::steady_clock::now();

    if (!use_cdcl_direct) {
        const bool finished = ws.tri.solve_and_enumerate(
            ctx.native_conflict_budget, ws.emitted, emit_child, max_children);
        if (finished) {
            ctx.native_solved.fetch_add(1, std::memory_order_relaxed);
            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
            ctx.bandit.record_native(p.depth, us + 1);
        } else {
            ctx.cdcl_escalations.fetch_add(1, std::memory_order_relaxed);
            const auto tc0 = std::chrono::steady_clock::now();
            solve_with_minicdcl(ctx, ws.tri, ws.emitted, emit_child,
                                max_children, has_stage_deadline, stage_deadline);
            const auto tc1 = std::chrono::steady_clock::now();
            const uint64_t us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(tc1 - tc0).count());
            ctx.bandit.record_cdcl(p.depth, us + 1);
        }
    } else {
        if (ws.tri.propagate()) {
            ctx.cdcl_escalations.fetch_add(1, std::memory_order_relaxed);
            solve_with_minicdcl(ctx, ws.tri, ws.emitted, emit_child,
                                max_children, has_stage_deadline, stage_deadline);
            const auto tc1 = std::chrono::steady_clock::now();
            const uint64_t us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(tc1 - t0).count());
            ctx.bandit.record_cdcl(p.depth, us + 1);
        } else {
            ctx.native_solved.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // Memoize dead-end frontier into Zobrist Nogood Cache when exhaustively empty
    if (check_nogood && ws.children.empty() && !ctx.stop_flag.load(std::memory_order_relaxed) &&
        !ctx.time_exceeded()) {
        ctx.nogoods.insert(z_h1, z_tag);
    }

    return !ws.children.empty();
}

// =============================================================================
// Stage Runner (Single-Thread Deterministic & Multi-Thread Work-Stealing)
// =============================================================================

struct StageOutcome {
    bool exhausted = false;
    bool hit_budget = false;
};

StageOutcome run_width_stage(SearchSharedContext& ctx,
                             int cur_width,
                             int num_threads,
                             bool allow_adaptive_cutoff,
                             const std::vector<Pattern2D>& seed_pats,
                             int fwd_d8_op,
                             double stage_time_cap_sec) {
    StageOutcome outcome;
    std::atomic<uint64_t> tie_seq{1};

    // Bootstrap initial frontier
    std::vector<Partial> init_nodes;
    if (!seed_pats.empty()) {
        uint64_t tmp_tie = 1;
        init_nodes = seed_from_initial_partials(ctx, cur_width, seed_pats, fwd_d8_op, tmp_tie);
        tie_seq.store(tmp_tie + 1, std::memory_order_relaxed);
    } else {
        Partial root;
        root.depth = 0;
        root.live_cells = 0;
        root.tie = tie_seq.fetch_add(1, std::memory_order_relaxed);
        init_nodes.push_back(std::move(root));
    }

    if (init_nodes.empty()) {
        outcome.exhausted = true;
        return outcome;
    }

    int max_init_depth = 0;
    for (const auto& n : init_nodes) {
        max_init_depth = std::max(max_init_depth, n.depth);
    }

    const auto stage_start = std::chrono::steady_clock::now();
    const uint64_t stage_start_nodes = ctx.nodes_explored.load(std::memory_order_relaxed);
    const int adaptive_depth_cap =
        std::max(22 + 4 * std::max(0, cur_width - 4), max_init_depth + 22);
    const uint64_t adaptive_node_cap = 32768ULL;
    // Unlimited / exhaustive-wide searches must not discard branches before reaching the requested count.
    const bool wide_mode = (ctx.max_solutions > 0) && (cur_width >= 12) &&
                           !ctx.exhaustive_wide &&
                           (!desktop::enabled.load(std::memory_order_relaxed) || ctx.max_time_sec > 0.0);
    const size_t max_children = wide_mode ? 4u : 0u;
    const bool has_stage_deadline = allow_adaptive_cutoff && (stage_time_cap_sec > 0.0);
    const auto stage_deadline =
        has_stage_deadline
            ? (stage_start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                 std::chrono::duration<double>(stage_time_cap_sec)))
            : std::chrono::steady_clock::time_point{};

    auto stage_budget_exceeded = [&](int depth) -> bool {
        if (!allow_adaptive_cutoff) return false;
        const uint64_t dn = ctx.nodes_explored.load(std::memory_order_relaxed) - stage_start_nodes;
        if (depth >= adaptive_depth_cap && dn >= adaptive_node_cap) return true;
        if (dn >= 262144ULL) return true;
        if (has_stage_deadline && std::chrono::steady_clock::now() >= stage_deadline) {
            return true;
        }
        return false;
    };

    const PartialGreater pq_cmp{wide_mode};

    // Deterministic single-thread path (zero thread/locking overhead)
    if (num_threads <= 1) {
        std::priority_queue<Partial, std::vector<Partial>, PartialGreater> pq(pq_cmp);
        for (auto& n : init_nodes) pq.push(std::move(n));
        WorkerScratch ws;
        bool st_wide_capped = false;

        while (!pq.empty()) {
            if (ctx.stop_flag.load(std::memory_order_relaxed) || ctx.time_exceeded()) {
                return outcome;
            }
            Partial p = pq.top();
            pq.pop();

            if (stage_budget_exceeded(p.depth)) {
                outcome.hit_budget = true;
                return outcome;
            }

            if (expand_partial_node(ctx, cur_width, p, ws, tie_seq,
                                    max_children, has_stage_deadline, stage_deadline)) {
                if (max_children > 0 && ws.children.size() >= max_children) {
                    st_wide_capped = true;
                }
                for (auto& ch : ws.children) {
                    pq.push(std::move(ch));
                }
            }
        }
        outcome.exhausted = !st_wide_capped;
        return outcome;
    }

    // Multi-threaded work-stealing path
    // Pre-expand shallow frontier until we have >= 4 * num_threads nodes or exhausted
    bool boot_wide_capped = false;
    {
        std::priority_queue<Partial, std::vector<Partial>, PartialGreater> boot_pq(pq_cmp);
        for (auto& n : init_nodes) boot_pq.push(std::move(n));
        init_nodes.clear();
        WorkerScratch ws;
        while (!boot_pq.empty() && boot_pq.size() < static_cast<size_t>(num_threads * 4)) {
            if (ctx.stop_flag.load(std::memory_order_relaxed) || ctx.time_exceeded()) {
                return outcome;
            }
            Partial p = boot_pq.top();
            boot_pq.pop();
            if (expand_partial_node(ctx, cur_width, p, ws, tie_seq,
                                    max_children, has_stage_deadline, stage_deadline)) {
                if (max_children > 0 && ws.children.size() >= max_children) {
                    boot_wide_capped = true;
                }
                for (auto& ch : ws.children) {
                    boot_pq.push(std::move(ch));
                }
            }
            if (stage_budget_exceeded(p.depth)) {
                outcome.hit_budget = true;
                return outcome;
            }
        }
        while (!boot_pq.empty()) {
            init_nodes.push_back(boot_pq.top());
            boot_pq.pop();
        }
        if (init_nodes.empty()) {
            outcome.exhausted = !boot_wide_capped;
            return outcome;
        }
    }

    struct WorkerQueue {
        std::mutex mtx;
        std::priority_queue<Partial, std::vector<Partial>, PartialGreater> pq;
        explicit WorkerQueue(PartialGreater cmp) : pq(cmp) {}
    };

    std::vector<std::unique_ptr<WorkerQueue>> queues;
    queues.reserve(static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        queues.push_back(std::make_unique<WorkerQueue>(pq_cmp));
    }
    for (size_t i = 0; i < init_nodes.size(); ++i) {
        queues[i % static_cast<size_t>(num_threads)]->pq.push(std::move(init_nodes[i]));
    }

    std::atomic<int> active_workers{num_threads};
    std::atomic<bool> stage_stop{false};
    std::atomic<bool> hit_budget_flag{false};
    std::atomic<bool> wide_capped{false};
    std::mutex wake_mtx;
    std::condition_variable wake_cv;

    auto worker_fn = [&](int tid) {
        WorkerScratch ws;
        uint64_t steal_rng = splitmix64(ctx.zkeys.mod_keys[0] + static_cast<uint64_t>(tid) + 1);
        bool is_active = true;

        while (!stage_stop.load(std::memory_order_relaxed) &&
               !ctx.stop_flag.load(std::memory_order_relaxed)) {
            Partial p;
            bool got_work = false;

            // Try local queue first
            {
                std::lock_guard<std::mutex> lk(queues[tid]->mtx);
                if (!queues[tid]->pq.empty()) {
                    p = queues[tid]->pq.top();
                    queues[tid]->pq.pop();
                    got_work = true;
                }
            }

            // Work-steal from another worker if local queue is empty
            if (!got_work) {
                steal_rng = splitmix64(steal_rng);
                const int start_v = static_cast<int>(steal_rng % static_cast<uint64_t>(num_threads));
                for (int off = 0; off < num_threads; ++off) {
                    const int v = (start_v + off) % num_threads;
                    if (v == tid) continue;
                    std::unique_lock<std::mutex> lk(queues[v]->mtx, std::try_to_lock);
                    if (lk.owns_lock() && !queues[v]->pq.empty()) {
                        p = queues[v]->pq.top();
                        queues[v]->pq.pop();
                        got_work = true;
                        // Steal a second node if victim has plenty
                        if (queues[v]->pq.size() >= 4) {
                            Partial extra = queues[v]->pq.top();
                            queues[v]->pq.pop();
                            lk.unlock();
                            std::lock_guard<std::mutex> my_lk(queues[tid]->mtx);
                            queues[tid]->pq.push(std::move(extra));
                        }
                        break;
                    }
                }
            }

            if (!got_work) {
                if (is_active) {
                    is_active = false;
                    if (active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        // Last worker became idle -> check if all queues are empty
                        bool any_left = false;
                        for (int i = 0; i < num_threads; ++i) {
                            std::lock_guard<std::mutex> lk(queues[i]->mtx);
                            if (!queues[i]->pq.empty()) {
                                any_left = true;
                                break;
                            }
                        }
                        if (!any_left) {
                            stage_stop.store(true, std::memory_order_release);
                            wake_cv.notify_all();
                            break;
                        }
                    }
                }
                std::unique_lock<std::mutex> wlk(wake_mtx);
                wake_cv.wait_for(wlk, std::chrono::milliseconds(1), [&]() {
                    return stage_stop.load(std::memory_order_acquire) ||
                           ctx.stop_flag.load(std::memory_order_acquire) ||
                           active_workers.load(std::memory_order_acquire) > 0;
                });
                if (!stage_stop.load(std::memory_order_acquire) &&
                    !ctx.stop_flag.load(std::memory_order_acquire)) {
                    active_workers.fetch_add(1, std::memory_order_acq_rel);
                    is_active = true;
                }
                continue;
            }

            if (stage_budget_exceeded(p.depth)) {
                hit_budget_flag.store(true, std::memory_order_relaxed);
                stage_stop.store(true, std::memory_order_release);
                wake_cv.notify_all();
                break;
            }

            if (expand_partial_node(ctx, cur_width, p, ws, tie_seq,
                                    max_children, has_stage_deadline, stage_deadline)) {
                if (max_children > 0 && ws.children.size() >= max_children) {
                    wide_capped.store(true, std::memory_order_relaxed);
                }
                {
                    std::lock_guard<std::mutex> lk(queues[tid]->mtx);
                    for (auto& ch : ws.children) {
                        queues[tid]->pq.push(std::move(ch));
                    }
                }
                if (active_workers.load(std::memory_order_relaxed) < num_threads) {
                    wake_cv.notify_all();
                }
            }
        }
        if (is_active) {
            active_workers.fetch_sub(1, std::memory_order_acq_rel);
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        workers.emplace_back(worker_fn, t);
    }
    for (auto& th : workers) {
        th.join();
    }

    outcome.hit_budget = hit_budget_flag.load(std::memory_order_relaxed);
    outcome.exhausted = !boot_wide_capped && !wide_capped.load(std::memory_order_relaxed) &&
                        !outcome.hit_budget && !ctx.stop_flag.load(std::memory_order_relaxed) &&
                        !ctx.time_exceeded();
    return outcome;
}

}  // namespace

// =============================================================================
// Public API Implementations
// =============================================================================

Velocity parse_velocity(const std::string& vel_str) {
    std::string s = trim_copy(vel_str);
    if (s.empty()) {
        throw std::invalid_argument("Velocity string cannot be empty");
    }

    // Strip spaces inside
    std::string clean;
    clean.reserve(s.size());
    for (char ch : s) {
        if (!std::isspace(static_cast<unsigned char>(ch))) {
            clean.push_back(ch);
        }
    }

    bool diag = false;
    if (!clean.empty() && (clean.back() == 'd' || clean.back() == 'D')) {
        diag = true;
        clean.pop_back();
    }

    const size_t slash = clean.find('/');
    if (slash == std::string::npos || clean.find('/', slash + 1) != std::string::npos) {
        throw std::invalid_argument("Invalid velocity format (expected 'num/period'): " + vel_str);
    }

    std::string lhs = clean.substr(0, slash);
    std::string rhs = clean.substr(slash + 1);
    const int period = parse_signed_int(rhs, "velocity period '" + vel_str + "'");
    if (period <= 0) {
        throw std::invalid_argument("Velocity period must be >= 1 in '" + vel_str + "'");
    }

    Velocity vel{};
    vel.period = period;

    // Check vector format: (dx,dy)c/P, (dx,dy)/P, dx,dy/P, dx,dyc/P
    const size_t comma = lhs.find(',');
    if (comma != std::string::npos) {
        if (!lhs.empty() && (lhs.back() == 'c' || lhs.back() == 'C')) {
            lhs.pop_back();
        }
        if (lhs.size() >= 2 && lhs.front() == '(' && lhs.back() == ')') {
            lhs = lhs.substr(1, lhs.size() - 2);
        }
        const size_t cpos = lhs.find(',');
        if (cpos == std::string::npos || lhs.find(',', cpos + 1) != std::string::npos) {
            throw std::invalid_argument("Invalid vector velocity: " + vel_str);
        }
        vel.dx = parse_signed_int(lhs.substr(0, cpos), "velocity dx '" + vel_str + "'");
        vel.dy = parse_signed_int(lhs.substr(cpos + 1), "velocity dy '" + vel_str + "'");
        if (diag && std::abs(vel.dx) != std::abs(vel.dy)) {
            throw std::invalid_argument("Diagonal 'd' suffix incompatible with vector: " + vel_str);
        }
    } else {
        if (!lhs.empty() && (lhs.back() == 'c' || lhs.back() == 'C')) {
            lhs.pop_back();
        }
        int mult = 1;
        if (lhs.empty() || lhs == "+") {
            mult = 1;
        } else if (lhs == "-") {
            mult = -1;
        } else {
            mult = parse_signed_int(lhs, "velocity multiplier '" + vel_str + "'");
        }
        if (diag) {
            vel.dx = mult;
            vel.dy = mult;
        } else {
            vel.dx = 0;
            vel.dy = mult;
        }
    }

    if (vel.dx == 0 && vel.dy == 0) {
        throw std::invalid_argument("Spaceship velocity cannot have zero displacement: " + vel_str);
    }
    return vel;
}

ShipSymmetry parse_ship_symmetry(const std::string& s) {
    const std::string low = to_lower_copy(trim_copy(s));
    if (low.empty() || low == "c1" || low == "asym" || low == "asymmetric" || low == "none") {
        return ShipSymmetry::C1;
    }
    if (low == "even" || low == "d2_+2" || low == "bilateral_even") {
        return ShipSymmetry::Even;
    }
    if (low == "odd" || low == "d2_+1" || low == "bilateral_odd") {
        return ShipSymmetry::Odd;
    }
    if (low == "gutter" || low == "d2_gutter") {
        return ShipSymmetry::Gutter;
    }
    if (low == "diag" || low == "diagonal" || low == "d2_x") {
        return ShipSymmetry::Diag;
    }
    throw std::invalid_argument("Unknown ship symmetry: " + s);
}

std::string ship_symmetry_name(ShipSymmetry sym) {
    switch (sym) {
        case ShipSymmetry::C1: return "C1";
        case ShipSymmetry::Even: return "Even";
        case ShipSymmetry::Odd: return "Odd";
        case ShipSymmetry::Gutter: return "Gutter";
        case ShipSymmetry::Diag: return "Diag";
    }
    return "C1";
}

ShipResult run_ship_search(const ShipConfig& cfg,
                           const RuleSpec& rule,
                           const CompiledRule& compiled) {
    desktop::reset();

    if (rule.lut[0] != 0) {
        throw std::invalid_argument(
            "B0 rules (lut[0]==1) flip infinite empty space and are unsupported in ship search: " +
            rule.canonical_name);
    }
    if (cfg.velocity.period <= 0 || (cfg.velocity.dx == 0 && cfg.velocity.dy == 0)) {
        throw std::invalid_argument("Invalid spaceship velocity (period <= 0 or zero displacement)");
    }
    if (cfg.width <= 0 || cfg.max_width < cfg.width || cfg.max_width > 61) {
        throw std::invalid_argument("Invalid width/max_width (must satisfy 1 <= width <= max_width <= 61)");
    }
    if (cfg.lookahead < 0 || cfg.jumpahead <= 0) {
        throw std::invalid_argument("Invalid lookahead/jumpahead (lookahead >= 0, jumpahead >= 1)");
    }

    // 1. Validate ShipSymmetry compatibility against BOTH Velocity and RuleSymmetry
    const int orig_dx = cfg.velocity.dx;
    const int orig_dy = cfg.velocity.dy;
    if (cfg.sym == ShipSymmetry::Even || cfg.sym == ShipSymmetry::Odd ||
        cfg.sym == ShipSymmetry::Gutter) {
        if (orig_dx != 0 && orig_dy != 0) {
            throw std::invalid_argument(
                "Symmetry '" + ship_symmetry_name(cfg.sym) +
                "' requires orthogonal velocity (dx==0 or dy==0), got (" +
                std::to_string(orig_dx) + "," + std::to_string(orig_dy) + ")");
        }
        if (orig_dx == 0 && !rule.sym.flip_h) {
            throw std::invalid_argument(
                "Symmetry '" + ship_symmetry_name(cfg.sym) +
                "' along vertical motion requires flip_h rule symmetry, not satisfied by " +
                rule.canonical_name);
        }
        if (orig_dy == 0 && !rule.sym.flip_v) {
            throw std::invalid_argument(
                "Symmetry '" + ship_symmetry_name(cfg.sym) +
                "' along horizontal motion requires flip_v rule symmetry, not satisfied by " +
                rule.canonical_name);
        }
    } else if (cfg.sym == ShipSymmetry::Diag) {
        if (std::abs(orig_dx) != std::abs(orig_dy)) {
            throw std::invalid_argument(
                "Diagonal symmetry 'Diag' requires |dx| == |dy|, got (" +
                std::to_string(orig_dx) + "," + std::to_string(orig_dy) + ")");
        }
        if (orig_dx == orig_dy && !rule.sym.flip_diag) {
            throw std::invalid_argument(
                "Diagonal symmetry 'Diag' along x==y requires flip_diag rule symmetry, not satisfied by " +
                rule.canonical_name);
        }
        if (orig_dx == -orig_dy && !rule.sym.flip_anti) {
            throw std::invalid_argument(
                "Diagonal symmetry 'Diag' along x==-y requires flip_anti rule symmetry, not satisfied by " +
                rule.canonical_name);
        }
    }

    // 2. Rule-Aware Velocity Normalization into canonical octant 0 <= dx <= dy, dy > 0
    //    ONLY rotate/reflect reported velocity when permitted by rule.sym!
    int allowed_op = -1;
    // Preferred op check order: identity, horizontal/vertical/180, then diagonal/rotations
    constexpr int kOpOrder[8] = {0, 4, 5, 2, 6, 7, 1, 3};
    for (int op : kOpOrder) {
        if (!is_d8_allowed(rule.sym, op)) continue;
        auto [ndx, ndy] = apply_d8(op, orig_dx, orig_dy);
        if (0 <= ndx && ndx <= ndy && ndy > 0) {
            allowed_op = op;
            break;
        }
    }

    Velocity reported_vel = cfg.velocity;
    int search_dx = 0;
    int search_dy = 0;
    int fwd_d8_op = 0;
    int inv_d8_op = 0;

    std::unique_ptr<RuleSpec> owned_rule;
    std::unique_ptr<CompiledRule> owned_compiled;
    const RuleSpec* search_rule = &rule;
    const CompiledRule* search_compiled = &compiled;

    if (allowed_op >= 0) {
        auto [ndx, ndy] = apply_d8(allowed_op, orig_dx, orig_dy);
        reported_vel.dx = ndx;
        reported_vel.dy = ndy;
        search_dx = ndx;
        search_dy = ndy;
        fwd_d8_op = allowed_op;
        inv_d8_op = 0;  // Search already in normalized reported orientation!
    } else {
        // Non-isotropic MAP rule without needed symmetry: preserve exact (dx, dy)
        int internal_op = 0;
        for (int op : kOpOrder) {
            auto [ndx, ndy] = apply_d8(op, orig_dx, orig_dy);
            if (0 <= ndx && ndx <= ndy && ndy > 0) {
                internal_op = op;
                search_dx = ndx;
                search_dy = ndy;
                break;
            }
        }
        fwd_d8_op = internal_op;
        inv_d8_op = inverse_d8(internal_op);
        owned_rule = std::make_unique<RuleSpec>(transform_rule_by_d8(rule, internal_op));
        owned_compiled = std::make_unique<CompiledRule>(*owned_rule, compiled.cpu());
        search_rule = owned_rule.get();
        search_compiled = owned_compiled.get();
    }

    // Ensure tri_tables built if Tier 2
    if (search_compiled->tier() == KernelTier::IntPatch ||
        search_compiled->tier() == KernelTier::Robdd3Lut) {
        (void)search_compiled->tri_tables();
    }

    SearchSharedContext ctx(*search_compiled);
    ctx.orig_rule = &rule;
    ctx.orig_compiled = &compiled;
    ctx.search_rule = search_rule;
    ctx.search_compiled = search_compiled;
    if (search_compiled->tier() == KernelTier::IntPatch ||
        search_compiled->tier() == KernelTier::Robdd3Lut) {
        ctx.tri_tables = &search_compiled->tri_tables();
    } else if (search_compiled->tier() == KernelTier::TotalisticBS) {
        ctx.bs_ac_table.init(search_compiled->base_birth_mask(),
                             search_compiled->base_surv_mask());
    }

    ctx.lat = build_lattice(search_dx, search_dy, cfg.velocity.period, cfg.sym);
    ctx.reported_vel = reported_vel;
    ctx.inv_d8_op = inv_d8_op;
    ctx.sym = cfg.sym;
    ctx.lookahead = cfg.lookahead;
    ctx.jumpahead = cfg.jumpahead;
    ctx.max_solutions = cfg.max_solutions;
    ctx.native_conflict_budget = std::max<uint64_t>(1, cfg.native_conflict_budget);
    ctx.exhaustive_wide = cfg.exhaustive_wide;
    ctx.start_time = std::chrono::steady_clock::now();
    desktop::report("search", true);
    ctx.max_time_sec = cfg.max_time_sec;
    ctx.zkeys.init(cfg.seed, ctx.lat.history_rows, ctx.lat.period);

    const int threads = std::max(1, cfg.threads);
    bool overall_exhausted = false;

    // 3. Adaptive Widening from cfg.width to cfg.max_width
    //    If max_solutions == 0 (exhaust all up to max_width), search directly at max_width
    //    (or exhaust each width without heuristic cutoff); when max_solutions > 0, use
    //    adaptive stage budget to widen quickly if narrow widths hit deep wicks.
    const int start_w = (cfg.max_solutions == 0) ? cfg.max_width : cfg.width;
    for (int w = start_w; w <= cfg.max_width; ++w) {
        if (ctx.stop_flag.load(std::memory_order_relaxed) || ctx.time_exceeded()) break;

        const bool is_last_width = (w == cfg.max_width);
        const bool allow_cutoff = (cfg.max_solutions > 0) && !is_last_width;
        double stage_cap = 0.0;
        if (allow_cutoff && cfg.max_time_sec > 0.0) {
            const int rem_widths = cfg.max_width - w + 1;
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - ctx.start_time).count();
            const double rem_t = std::max(0.05, cfg.max_time_sec - elapsed);
            stage_cap = rem_t / static_cast<double>(rem_widths);
        }

        const StageOutcome out = run_width_stage(
            ctx, w, threads, allow_cutoff, cfg.initial_partials, fwd_d8_op, stage_cap);

        if (is_last_width && out.exhausted) {
            overall_exhausted = true;
        }
        if (ctx.stop_flag.load(std::memory_order_relaxed)) break;
    }

    const auto end_time = std::chrono::steady_clock::now();

    ShipResult res;
    res.rule = rule.canonical_name;
    res.velocity = reported_vel;
    res.nodes_explored = ctx.nodes_explored.load(std::memory_order_relaxed);
    desktop::report("search", true);
    res.native_solved = ctx.native_solved.load(std::memory_order_relaxed);
    res.cdcl_escalations = ctx.cdcl_escalations.load(std::memory_order_relaxed);
    res.nogood_hits = ctx.nogood_hits.load(std::memory_order_relaxed);
    res.elapsed_sec = std::chrono::duration<double>(end_time - ctx.start_time).count();
    res.exhausted = overall_exhausted;
    if (ctx.best_partial.depth > 0) {
        res.best_partial_depth = ctx.best_partial.depth;
        Pattern2D bp = extract_phase0_pattern(ctx, ctx.best_partial, ctx.best_partial_width);
        if (!bp.cells.empty()) {
            res.best_partial_rle = to_rle(bp, rule.canonical_name);
        }
    }
    res.records = std::move(ctx.records);
    return res;
}

}  // namespace golx
