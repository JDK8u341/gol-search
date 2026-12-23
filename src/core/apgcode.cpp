#include "golx/core/apgcode.hpp"
#include "grid_snapshot.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>

#include "golx/core/bit_sim.hpp"

namespace golx {
namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t splitmix64_alt(uint64_t x) {
    x += 0x517cc1b727220a95ULL;
    x = (x ^ (x >> 29)) * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 32)) * 0xbf58476d1ce4e5b9ULL;
    return x ^ (x >> 28);
}

constexpr char kBase36Chars[] = "0123456789abcdefghijklmnopqrstuvwxyz";

// Returns bitmask of D8 transforms (0..7) permitted by `sym`:
//   0: identity
//   1: flip_h  (x -> W-1-x, y -> y)
//   2: flip_v  (x -> x, y -> H-1-y)
//   3: rot180  (x -> W-1-x, y -> H-1-y)
//   4: flip_diag (x <-> y)
//   5: rot270  (x -> W-1-y', y -> x')
//   6: rot90   (x -> y', y -> H-1-x')
//   7: flip_anti (x -> W-1-y', y -> H-1-x')
inline uint8_t allowed_d8_mask(const RuleSymmetry& sym) {
    if (sym.is_isotropic) return 0xFFu;
    uint8_t mask = 1u << 0;  // Identity always valid
    if (sym.flip_h) mask |= (1u << 1);
    if (sym.flip_v) mask |= (1u << 2);
    if (sym.rot180 || sym.rot90) mask |= (1u << 3);
    if (sym.flip_diag) mask |= (1u << 4);
    if (sym.rot90) mask |= (1u << 5) | (1u << 6);
    if (sym.flip_anti) mask |= (1u << 7);
    return mask;
}

inline const std::string& comprep(const std::string& a, const std::string& b) {
    if (a == "#") return b;
    if (b == "#") return a;
    if (a.size() != b.size()) return (a.size() < b.size()) ? a : b;
    return (a < b) ? a : b;
}

// Each byte encodes a vertical group of five cells in a chosen orientation.
// A horizontal reflection simply visits the same bytes in reverse order.
template<bool Reverse>
void consider_strips(const uint8_t* strips, int width, int count, std::string& best) {
    const size_t limit = best == "#" ? 1280 : best.size();
    // A zero-run can add two bytes, followed by one nonzero character.
    char text[1280 + 3];
    size_t n = 0;
    for (int v = 0; v < count; ++v, strips += width) {
        if (v != 0) {
            if (n >= limit) return;
            text[n++] = 'z';
        }
        int zeroes = 0;
        for (int u = 0; u < width; ++u) {
            const uint8_t code = strips[Reverse ? width - 1 - u : u];
            if (code == 0) {
                ++zeroes;
                continue;
            }
            if (zeroes) {
                while (zeroes >= 40) {
                    if (n + 2 > limit) return;
                    text[n++] = 'y';
                    text[n++] = 'z';
                    zeroes -= 39;
                }
                if (zeroes < 4) {
                    text[n++] = " 0wx"[zeroes];
                } else {
                    text[n++] = 'y';
                    text[n++] = kBase36Chars[zeroes - 4];
                }
                zeroes = 0;
            }
            text[n++] = kBase36Chars[code];
            if (n > limit) return;
        }
    }
    // The bounding box is tight, so its last strip always ends in a
    // nonzero character. Trailing zeroes were never emitted.
    if (n < limit || best == "#" || std::memcmp(text, best.data(), n) < 0) {
        best.assign(text, n);
    }
}

// Both directions of a strip have the same internal gaps. Only the
// leading gap is encoded; the trailing one is dropped. Measure all eight
// orientations first, then expand only those tied for the shortest text.
struct StripPlan64 {
    const uint64_t* columns;  // perpendicular to each five-row strip
    uint64_t occupied[13];
    int extent, width, count, length[2];
    bool backwards;
};

inline int gap_length64(int n) {
    if (n < 4) return n != 0;
    if (n < 40) return 2;
    return n < 43 ? 3 : 4;
}

StripPlan64 measure_strips64(const uint64_t* rows, const uint64_t* columns,
                              int width, int extent, bool backwards) {
    StripPlan64 plan{};
    plan.columns = columns;
    plan.backwards = backwards;
    plan.extent = extent;
    plan.width = width;
    plan.count = (extent + 4) / 5;
    plan.length[0] = plan.length[1] = plan.count - 1;  // 'z' separators
    for (int v = 0; v < plan.count; ++v) {
        const int bottom = backwards ? extent - 5 * v : std::min(extent, 5 * v + 5);
        const int top = backwards ? std::max(0, bottom - 5) : 5 * v;
        uint64_t m = 0;
        for (int y = top; y < bottom; ++y) m |= rows[y];
        plan.occupied[v] = m;
        if (!m) continue;
        const int lo = std::countr_zero(m), hi = 63 - std::countl_zero(m);
        // Each occupied column costs one character. Every internal zero
        // run costs one more; lengths 4, 40, 43 cost one extra each.
        const uint64_t gap = (m << 1) & ~m & ((uint64_t(1) << hi) - 1);
        const uint64_t z = ~m, z2 = z & (z >> 1), z4 = z2 & (z2 >> 2);
        int shared = std::popcount(m) + std::popcount(gap) + std::popcount(gap & z4);
        if (width > 40 && gap) {
            const uint64_t z8 = z4 & (z4 >> 4), z16 = z8 & (z8 >> 8), z32 = z16 & (z16 >> 16);
            const uint64_t z40 = z32 & (z8 >> 32), z43 = z40 & (z2 >> 40) & (z >> 42);
            shared += std::popcount(gap & z40) + std::popcount(gap & z43);
        }
        plan.length[0] += shared + gap_length64(lo);
        plan.length[1] += shared + gap_length64(width - hi - 1);
    }
    return plan;
}

inline char* append_gap64(char* out, int n) {
    if (n >= 40) {
        *out++ = 'y'; *out++ = 'z'; n -= 39;
    }
    if (n > 3) {
        *out++ = 'y'; *out++ = kBase36Chars[n - 4];
    } else if (n) {
        *out++ = " 0wx"[n];
    }
    return out;
}

constexpr auto reverse5_table() {
    std::array<uint8_t, 32> a{};
    for (int i = 0; i < 32; ++i) {
        for (int k = 0; k < 5; ++k) a[i] |= ((i >> k) & 1) << (4 - k);
    }
    return a;
}
constexpr auto kReverse5 = reverse5_table();

template <bool Reverse>
void emit_strips64(const StripPlan64& plan, std::string& best) {
    char text[13 * (64 + 1)];
    char* out = text;
    for (int v = 0; v < plan.count; ++v) {
        if (v) *out++ = 'z';
        uint64_t m = plan.occupied[v];
        int last = Reverse ? plan.width : -1;
        const int shift = plan.backwards ? plan.extent - 5 * (v + 1) : 5 * v;
        const int drop = std::max(0, shift), pad = std::max(0, -shift);
        while (m) {
            const int x = Reverse ? 63 - std::countl_zero(m) : std::countr_zero(m);
            out = append_gap64(out, Reverse ? last - x - 1 : x - last - 1);
            const unsigned symbol = static_cast<unsigned>((plan.columns[x] >> drop) << pad) & 31u;
            *out++ = kBase36Chars[plan.backwards ? kReverse5[symbol] : symbol];
            if constexpr (Reverse) m ^= uint64_t(1) << x;
            else m &= m - 1;
            last = x;
        }
    }
    const auto n = static_cast<size_t>(out - text);
    if (n < best.size() || (n == best.size() && std::memcmp(text, best.data(), n) < 0) ||
        best == "#") best.assign(text, n);
}

// rows and columns are two transposed views of the same normalized board.
// A strip's occupied columns are just five rows ORed together. The symbol
// at x is a five-bit extraction from columns[x]. No byte scatter or 4x
// orientation buffer is necessary for a compact, fully isotropic object.
void shortest_strips64(const uint64_t* rows, const uint64_t* cols, int w, int h,
                       std::string& best) {
    const StripPlan64 sets[]{measure_strips64(rows, cols, w, h, false),
                             measure_strips64(rows, cols, w, h, true),
                             measure_strips64(cols, rows, h, w, false),
                             measure_strips64(cols, rows, h, w, true)};
    int best_size = best == "#" ? 13 * (64 + 1) : static_cast<int>(best.size());
    for (const auto& s : sets) best_size = std::min({best_size, s.length[0], s.length[1]});
    for (const auto& s : sets) {
        if (s.length[0] == best_size) emit_strips64<false>(s, best);
        if (s.length[1] == best_size) emit_strips64<true>(s, best);
    }
}

void encode_board64(const uint64_t board[64], std::string& best) {
    int lo = 0, hi = 63;
    while (lo <= hi && !board[lo]) ++lo;
    if (lo > hi) {
        if (best == "#" || best.size() > 1 || best[0] > '0') best = "0";
        return;
    }
    while (!board[hi]) --hi;
    uint64_t used = 0;
    for (int y = lo; y <= hi; ++y) used |= board[y];
    const auto left = std::countr_zero(used);
    const int w = 64 - std::countl_zero(used) - left, h = hi - lo + 1;
    uint64_t rows[64], cols[64]{};
    for (int y = 0; y < h; ++y) {
        const uint64_t r = rows[y] = board[y + lo] >> left;
        for (uint64_t m = r; m; m &= m - 1) cols[std::countr_zero(m)] |= uint64_t(1) << y;
    }
    shortest_strips64(rows, cols, w, h, best);
}

// Most isolated components fit in one tile. Cache both coordinate
// contributions, independent of the rule and of the allowed transforms.
struct CoordinateHashes {
    struct Pair { uint64_t primary, secondary; };
    Pair at[64][64];

    CoordinateHashes() {
        for (uint64_t y = 0; y < 64; ++y) {
            for (uint64_t x = 0; x < 64; ++x) {
                const uint64_t coord = (y << 20) | x;
                at[y][x] = {splitmix64(coord), splitmix64_alt(coord)};
            }
        }
    }
};

const CoordinateHashes& coordinate_hashes() {
    static const CoordinateHashes hashes;
    return hashes;
}

template<bool Both = true>
void compute_canon_hashes(const Pattern2D& pat,
                          const RuleSymmetry& sym,
                          uint64_t& out_h1,
                          uint64_t& out_h2,
                          uint32_t& out_pop) {
    if (pat.cells.empty()) {
        out_h1 = 0;
        out_h2 = 0;
        out_pop = 0;
        return;
    }

    int min_x = pat.cells[0].first;
    int max_x = min_x;
    int min_y = pat.cells[0].second;
    int max_y = min_y;
    for (const auto& c : pat.cells) {
        min_x = std::min(min_x, c.first);
        max_x = std::max(max_x, c.first);
        min_y = std::min(min_y, c.second);
        max_y = std::max(max_y, c.second);
    }

    const int W = max_x - min_x + 1;
    const int H = max_y - min_y + 1;
    const uint32_t pop = static_cast<uint32_t>(pat.cells.size());
    const uint8_t d8_mask = allowed_d8_mask(sym);

    uint64_t sum1[8] = {};
    uint64_t sum2[8] = {};

    const auto& hashes = coordinate_hashes();
    auto accumulate = [&]<bool Small>(uint8_t mask) {
        for (const auto& cell : pat.cells) {
            const int x = cell.first - min_x;
            const int y = cell.second - min_y;

            auto acc = [&](int t, int xt, int yt) {
                if constexpr (Small) {
                    const auto& pair = hashes.at[yt][xt];
                    sum1[t] += pair.primary;
                    if constexpr (Both) sum2[t] += pair.secondary;
                } else {
                    const uint64_t coord = (uint64_t(uint32_t(yt)) << 20) | uint32_t(xt);
                    sum1[t] += splitmix64(coord);
                    if constexpr (Both) sum2[t] += splitmix64_alt(coord);
                }
            };

            if (mask & (1u << 0)) acc(0, x, y);
            if (mask & (1u << 1)) acc(1, W - 1 - x, y);
            if (mask & (1u << 2)) acc(2, x, H - 1 - y);
            if (mask & (1u << 3)) acc(3, W - 1 - x, H - 1 - y);
            if (mask & (1u << 4)) acc(4, y, x);
            if (mask & (1u << 5)) acc(5, y, W - 1 - x);
            if (mask & (1u << 6)) acc(6, H - 1 - y, x);
            if (mask & (1u << 7)) acc(7, H - 1 - y, W - 1 - x);
        }
    };
    if (int64_t(max_x) - min_x < 64 && int64_t(max_y) - min_y < 64) {
        if (d8_mask == 0xff) accumulate.template operator()<true>(0xff);
        else accumulate.template operator()<true>(d8_mask);
    } else {
        accumulate.template operator()<false>(d8_mask);
    }

    uint64_t best_h1 = std::numeric_limits<uint64_t>::max();
    uint64_t best_h2 = 0;

    for (int t = 0; t < 8; ++t) {
        if ((d8_mask & (1u << t)) == 0) continue;
        const int nw = (t < 4) ? W : H;
        const int nh = (t < 4) ? H : W;
        const uint64_t meta = (static_cast<uint64_t>(nw) << 32) ^
                              (static_cast<uint64_t>(nh) << 16) ^
                              static_cast<uint64_t>(pop);
        const uint64_t h1 = splitmix64(sum1[t] ^ splitmix64(meta));
        const uint64_t h2 = Both ? splitmix64_alt(sum2[t] ^ splitmix64_alt(meta)) : 0;
        if (h1 < best_h1 || (h1 == best_h1 && h2 < best_h2)) {
            best_h1 = h1;
            best_h2 = h2;
        }
    }

    out_h1 = best_h1;
    out_h2 = best_h2;
    out_pop = pop;
}

std::string still_code(const Pattern2D& p, const RuleSymmetry& sym) {
    std::string w = encode_wechsler(p, sym);
    if (w == "#") return "ov_s" + std::to_string(p.cells.size());
    return "xs" + std::to_string(p.cells.size()) + "_" + w;
}

std::string periodic_code(int period, bool ship, const std::string& w) {
    if (w == "#") {
        return std::string(ship ? "ov_q" : "ov_p") + std::to_string(period);
    }
    return std::string(ship ? "xq" : "xp") + std::to_string(period) + "_" + w;
}

// Many ash components have small, stationary cycles. Keep their first
// phases as bitmaps so we need neither a sparse grid nor a second traversal
// of the cycle. A translated copy cannot precede an exact return to the
// original bitmap: every repetition would have the same displacement.
template<bool DeferredBoards>
std::optional<std::string> short_cycle(const Pattern2D& obj, const CompiledRule& rule, int limit) {
    constexpr int max_steps = 12;
    int min_x = obj.cells[0].first, max_x = min_x;
    int min_y = obj.cells[0].second, max_y = min_y;
    for (auto [x, y] : obj.cells) {
        min_x = std::min(min_x, x);
        min_y = std::min(min_y, y);
        max_x = std::max(max_x, x);
        max_y = std::max(max_y, y);
    }
    if (int64_t(max_x) - min_x > 61 || int64_t(max_y) - min_y > 61) return {};
    const int left = (63 - (max_x - min_x)) / 2;
    const int top = (63 - (max_y - min_y)) / 2;
    alignas(64) uint64_t boards[max_steps + 1][64];
    std::memset(boards[0], 0, sizeof(boards[0]));
    for (auto [x, y] : obj.cells) {
        boards[0][top + (y - min_y)] |= 1ULL << (left + (x - min_x));
    }

    for (int t = 1; t <= std::min(limit, max_steps); ++t) {
        rule.step_64x64(boards[t - 1], boards[t]);
        if (std::memcmp(boards[t], boards[0], sizeof(boards[0])) == 0) {
            if (DeferredBoards && allowed_d8_mask(rule.spec().sym) == 0xff) {
                std::string best = "#";
                for (int phase = 0; phase < t; ++phase) encode_board64(boards[phase], best);
                if (t == 1) {
                    uint32_t pop = 0;
                    for (uint64_t r : boards[0]) pop += std::popcount(r);
                    return "xs" + std::to_string(pop) + "_" + best;
                }
                return periodic_code(t, false, best);
            }
            Pattern2D p;
            p.cells.reserve(obj.cells.size());
            std::string best = "#";
            for (int phase = 0; phase < t; ++phase) {
                p.cells.clear();
                for (int y = 0; y < 64; ++y) {
                    for (uint64_t row = boards[phase][y]; row; row &= row - 1) {
                        p.cells.emplace_back(std::countr_zero(row), y);
                    }
                }
                if (t == 1) return still_code(p, rule.spec().sym);
                best = comprep(best, encode_wechsler(p, rule.spec().sym));
            }
            return periodic_code(t, false, best);
        }
        // An exact stationary cycle entered after phase zero excludes
        // any later return to the input, even up to translation. At this
        // point there are too few generations for a growth classification.
        if (t > 2 && std::memcmp(boards[t], boards[t - 2], sizeof(boards[0])) == 0) {
            return "PATHOLOGICAL";
        }
        // Restart on the unbounded grid before any cell could escape.
        uint64_t cols = 0;
        for (uint64_t row : boards[t]) cols |= row;
        if (!cols) return "PATHOLOGICAL";
        if (boards[t][0] || boards[t][63] || (cols & 0x8000000000000001ULL)) break;
    }
    return {};
}

}  // namespace

template<bool DeferredBoards>
static std::string encode_phase_layout(const Pattern2D& pat, const RuleSymmetry& sym) {
    if (pat.cells.empty()) return "0";

    int min_x = pat.cells[0].first;
    int max_x = min_x;
    int min_y = pat.cells[0].second;
    int max_y = min_y;
    for (const auto& c : pat.cells) {
        min_x = std::min(min_x, c.first);
        max_x = std::max(max_x, c.first);
        min_y = std::min(min_y, c.second);
        max_y = std::max(max_y, c.second);
    }

    const int64_t width = int64_t(max_x) - min_x + 1;
    const int64_t height = int64_t(max_y) - min_y + 1;
    if (width > 40000 || height > 40000 || (width + 2) * (height + 2) > 40000) return "#";

    const int w = static_cast<int>(width), h = static_cast<int>(height);
    const int nx = (w + 4) / 5, ny = (h + 4) / 5;
    const auto mask = allowed_d8_mask(sym);
    if (DeferredBoards && w <= 64 && h <= 64 && mask == 0xff) {
        uint64_t rows[64]{}, cols[64]{};
        for (auto [px, py] : pat.cells) {
            const int x = px - min_x, y = py - min_y;
            rows[y] |= uint64_t(1) << x;
            cols[x] |= uint64_t(1) << y;
        }
        std::string best = "#";
        shortest_strips64(rows, cols, w, h, best);
        return best;
    }
    const int size = 2 * (w * ny + h * nx);
    uint8_t small[4 * 64 * 13];
    std::vector<uint8_t> large;
    if (size > int(sizeof(small))) large.resize(size);
    else std::memset(small, 0, size);
    uint8_t* const top = large.empty() ? small : large.data();
    uint8_t* const bottom = top + w * ny;
    uint8_t* const left = bottom + w * ny;
    uint8_t* const right = left + h * nx;
    for (auto [px, py] : pat.cells) {
        const int x = px - min_x, y = py - min_y;
        const int rx = w - 1 - x, ry = h - 1 - y;
        top[(y / 5) * w + x] |= 1u << (y % 5);
        bottom[(ry / 5) * w + x] |= 1u << (ry % 5);
        left[(x / 5) * h + y] |= 1u << (x % 5);
        right[(rx / 5) * h + y] |= 1u << (rx % 5);
    }

    std::string best = "#";
    if (mask & (1u << 0)) consider_strips<false>(top, w, ny, best);
    if (mask & (1u << 1)) consider_strips<true>(top, w, ny, best);
    if (mask & (1u << 2)) consider_strips<false>(bottom, w, ny, best);
    if (mask & (1u << 3)) consider_strips<true>(bottom, w, ny, best);
    if (mask & (1u << 4)) consider_strips<false>(left, h, nx, best);
    if (mask & (1u << 5)) consider_strips<false>(right, h, nx, best);
    if (mask & (1u << 6)) consider_strips<true>(left, h, nx, best);
    if (mask & (1u << 7)) consider_strips<true>(right, h, nx, best);
    return best;
}

std::string encode_wechsler(const Pattern2D& pat, const RuleSymmetry& sym) {
    return encode_phase_layout<false>(pat, sym);
}
std::string encode_deferred_wechsler(const Pattern2D& pat, const RuleSymmetry& sym) {
    return encode_phase_layout<true>(pat, sym);
}

std::string encode_apgcode(const Pattern2D& obj, const RuleSpec& rule, int max_period) {
    CompiledRule compiled(rule);
    return encode_apgcode(obj, compiled, max_period);
}

template<bool DeferredBoards>
static std::string encode_apg_layout(const Pattern2D& obj,
                                     const CompiledRule& compiled,
                                     int max_period) {
    if (obj.cells.empty()) return "xs0_0";

    const RuleSpec& rule = compiled.spec();
    if (!rule.lut[0] && detail::fixed_kernels(compiled.cpu()) &&
        (compiled.tier() == KernelTier::B3S23Fast || compiled.orbit_table())) {
        if (auto code = short_cycle<DeferredBoards>(obj, compiled, std::max(1, max_period))) return std::move(*code);
    }
    SparseTileGrid grid(&compiled);
    grid.load_pattern(obj, 0, 0);

    const detail::GridSnapshot gen0(grid);
    const uint64_t initial_pop = gen0.pattern.cells.size();

    bool found = false;
    int period = 0;
    int64_t dx = 0;
    int64_t dy = 0;

    // Linear growth detector: circular 512-gen history for exact gun/puffer periods
    // d in [1..127], plus coarse 256-gen trend window for larger periods.
    const bool detect_linear = (max_period >= 1024);
    std::vector<uint64_t> pop_hist;
    std::vector<int64_t> span_hist;
    std::array<uint64_t, 4> coarse_pop{};
    std::array<int64_t, 4> coarse_span{};
    int coarse_count = 0;
    if (detect_linear) {
        pop_hist.resize(512, 0);
        span_hist.resize(512, 0);
        pop_hist[0] = initial_pop;
        span_hist[0] = static_cast<int64_t>(gen0.pattern.width) + static_cast<int64_t>(gen0.pattern.height);
    }

    const int limit = std::max(1, max_period);
    for (int t = 1; t <= limit; ++t) {
        grid.step(1);

        int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        if (grid.population() == 0) {
            // Non-empty at t=0 that died out is an unstabilized transient, not xs0_0.
            return "PATHOLOGICAL";
        }

        // The linear-growth checks read span only at multiples of four
        // (t and t-4*d for t divisible by 64). Other generations only need
        // bounds when a return to the initial state is still possible.
        if (grid.population() == initial_pop || (detect_linear && (t & 3) == 0)) {
            grid.bounding_box(x0, y0, x1, y1);
        }
        if (gen0.matches(grid, x0, y0, x1, y1)) {
            found = true;
            period = t;
            dx = x0 - gen0.min_x;
            dy = y0 - gen0.min_y;
            break;
        }

        if (detect_linear) {
            const uint64_t p_now = grid.population();
            const int64_t s_now = (x1 - x0 + 1) + (y1 - y0 + 1);
            pop_hist[t & 511] = p_now;
            if ((t & 3) == 0) span_hist[t & 511] = s_now;

            if (t >= 512 && (t & 63) == 0) {
                for (int d = 1; d <= 127; ++d) {
                    const uint64_t p1 = pop_hist[(t - d) & 511];
                    if (p_now <= p1) continue;
                    const uint64_t delta = p_now - p1;
                    const uint64_t p2 = pop_hist[(t - 2 * d) & 511];
                    const uint64_t p3 = pop_hist[(t - 3 * d) & 511];
                    const uint64_t p4 = pop_hist[(t - 4 * d) & 511];
                    if (p1 > p2 && (p1 - p2) == delta &&
                        p2 > p3 && (p2 - p3) == delta &&
                        p3 > p4 && (p3 - p4) == delta &&
                        s_now > span_hist[(t - 4 * d) & 511]) {
                        return "zz_LINEAR";
                    }
                }
            }

            if ((t & 255) == 0) {
                if (coarse_count < 4) {
                    coarse_pop[coarse_count] = p_now;
                    coarse_span[coarse_count] = s_now;
                    ++coarse_count;
                } else {
                    for (int i = 0; i < 3; ++i) {
                        coarse_pop[i] = coarse_pop[i + 1];
                        coarse_span[i] = coarse_span[i + 1];
                    }
                    coarse_pop[3] = p_now;
                    coarse_span[3] = s_now;
                }
                if (coarse_count == 4 &&
                    coarse_pop[1] > coarse_pop[0] &&
                    coarse_pop[2] > coarse_pop[1] &&
                    coarse_pop[3] > coarse_pop[2] &&
                    coarse_span[1] > coarse_span[0] &&
                    coarse_span[2] > coarse_span[1] &&
                    coarse_span[3] > coarse_span[2]) {
                    const uint64_t d0 = coarse_pop[1] - coarse_pop[0];
                    const uint64_t d1 = coarse_pop[2] - coarse_pop[1];
                    const uint64_t d2 = coarse_pop[3] - coarse_pop[2];
                    const uint64_t dmin = std::min({d0, d1, d2});
                    const uint64_t dmax = std::max({d0, d1, d2});
                    if (dmin > 0 && dmax * 10 <= dmin * 12 && p_now > initial_pop + 20) {
                        return "zz_LINEAR";
                    }
                }
            }
        }
    }

    if (!found) {
        return "PATHOLOGICAL";
    }

    // Current `grid` state is guaranteed to be on the periodic cycle!
    if (period == 1 && dx == 0 && dy == 0) {
        if constexpr (DeferredBoards) {
            auto w = encode_phase_layout<true>(gen0.pattern, rule.sym);
            return (w == "#" ? "ov_s" : "xs") + std::to_string(gen0.pattern.cells.size()) +
                   (w == "#" ? "" : "_" + w);
        } else {
            return still_code(gen0.pattern, rule.sym);
        }
    }

    std::string best_rep = "#";
    for (int phase = 0; phase < period; ++phase) {
        if (phase > 0) grid.step(1);
        Pattern2D p = grid.to_pattern();
        std::string w = encode_phase_layout<DeferredBoards>(p, rule.sym);
        best_rep = comprep(best_rep, w);
    }

    return periodic_code(period, dx != 0 || dy != 0, best_rep);
}
std::string encode_apgcode(const Pattern2D& obj, const CompiledRule& compiled, int max_period) {
    return encode_apg_layout<false>(obj, compiled, max_period);
}


// =============================================================================
// FastAshCache
// =============================================================================

FastAshCache::FastAshCache(size_t num_buckets_pow2) {
    size_t cap = 1024;
    while (cap < num_buckets_pow2) cap <<= 1;
    slots_.resize(cap * 2);
    bucket_mask_ = cap - 1;
}

uint64_t FastAshCache::canonical_hash(const Pattern2D& pat, const RuleSymmetry& sym) {
    uint64_t h1 = 0, h2 = 0;
    uint32_t pop = 0;
    compute_canon_hashes<false>(pat, sym, h1, h2, pop);
    return h1;
}

void FastAshCache::clear() {
    for (auto& e : slots_) {
        e.occupied = false;
        e.apgcode.clear();
    }
    clock_ = 1;
    hits_ = 0;
    misses_ = 0;
}

std::optional<std::string_view> FastAshCache::find(uint64_t canonical_h) const {
    const size_t base = (static_cast<size_t>(canonical_h) & bucket_mask_) * 2;
    for (size_t i = 0; i < 2; ++i) {
        const Entry& e = slots_[base + i];
        if (e.occupied && e.hash1 == canonical_h) {
            return std::string_view(e.apgcode);
        }
    }
    return std::nullopt;
}

void FastAshCache::insert(uint64_t canonical_h, std::string apgcode) {
    const size_t base = (static_cast<size_t>(canonical_h) & bucket_mask_) * 2;
    for (size_t i = 0; i < 2; ++i) {
        Entry& e = slots_[base + i];
        if (!e.occupied || e.hash1 == canonical_h) {
            e.hash1 = canonical_h;
            e.hash2 = 0;
            e.pop = 0;
            e.stamp = clock_++;
            e.occupied = true;
            e.apgcode = std::move(apgcode);
            return;
        }
    }
    const size_t victim = (slots_[base].stamp <= slots_[base + 1].stamp) ? base : (base + 1);
    slots_[victim].hash1 = canonical_h;
    slots_[victim].hash2 = 0;
    slots_[victim].pop = 0;
    slots_[victim].stamp = clock_++;
    slots_[victim].occupied = true;
    slots_[victim].apgcode = std::move(apgcode);
}

const std::string& FastAshCache::get_or_encode(const Pattern2D& pat,
                                               const RuleSpec& rule,
                                               const CompiledRule* compiled,
                                               int max_period) {
    return get_or_encode_impl(pat, rule, compiled, max_period, false);
}
const std::string& FastAshCache::get_or_encode_deferred(const Pattern2D& pat, const RuleSpec& rule,
                                                       const CompiledRule& compiled, int max_period) {
    return get_or_encode_impl(pat, rule, &compiled, max_period, true);
}

const std::string& FastAshCache::get_or_encode_impl(const Pattern2D& pat, const RuleSpec& rule,
                                                   const CompiledRule* compiled, int max_period,
                                                   bool deferred_boards) {
    uint64_t h1 = 0, h2 = 0;
    uint32_t pop = 0;
    compute_canon_hashes(pat, rule.sym, h1, h2, pop);

    const size_t base = (static_cast<size_t>(h1) & bucket_mask_) * 2;
    for (size_t i = 0; i < 2; ++i) {
        Entry& e = slots_[base + i];
        if (e.occupied && e.hash1 == h1 && e.hash2 == h2 && e.pop == pop) {
            e.stamp = clock_++;
            ++hits_;
            return e.apgcode;
        }
    }

    ++misses_;
    std::string code = !compiled ? encode_apgcode(pat, rule, max_period) :
        deferred_boards ? encode_apg_layout<true>(pat, *compiled, max_period) :
                          encode_apg_layout<false>(pat, *compiled, max_period);

    size_t dst = base;
    if (slots_[base].occupied && !(slots_[base].hash1 == h1 && slots_[base].hash2 == h2)) {
        if (!slots_[base + 1].occupied ||
            (slots_[base + 1].hash1 == h1 && slots_[base + 1].hash2 == h2)) {
            dst = base + 1;
        } else {
            dst = (slots_[base].stamp <= slots_[base + 1].stamp) ? base : (base + 1);
        }
    }

    Entry& out = slots_[dst];
    out.hash1 = h1;
    out.hash2 = h2;
    out.pop = pop;
    out.stamp = clock_++;
    out.occupied = true;
    out.apgcode = std::move(code);
    return out.apgcode;
}

void FastAshCache::preseed(const RuleSpec& rule, const CompiledRule* compiled) {
    CompiledRule local_cr(rule);
    const CompiledRule& cr = compiled ? *compiled : local_cr;

    // Common small ash seeds: block, blinker, beehive, loaf, boat, tub, pond,
    // ship, toad, beacon, glider, lwss.
    const std::vector<std::vector<std::pair<int, int>>> seeds = {
        {{0,0},{1,0},{0,1},{1,1}},                                                     // block
        {{0,0},{1,0},{2,0}},                                                           // blinker
        {{1,0},{2,0},{0,1},{3,1},{1,2},{2,2}},                                         // beehive
        {{1,0},{2,0},{0,1},{3,1},{1,2},{3,2},{2,3}},                                   // loaf
        {{0,0},{1,0},{0,1},{2,1},{1,2}},                                               // boat
        {{1,0},{0,1},{2,1},{1,2}},                                                     // tub
        {{1,0},{2,0},{0,1},{3,1},{0,2},{3,2},{1,3},{2,3}},                             // pond
        {{0,0},{1,0},{0,1},{2,1},{1,2},{2,2}},                                         // ship
        {{1,0},{2,0},{3,0},{0,1},{1,1},{2,1}},                                         // toad
        {{0,0},{1,0},{0,1},{3,2},{2,3},{3,3}},                                         // beacon
        {{1,0},{2,1},{0,2},{1,2},{2,2}},                                               // glider
        {{1,0},{4,0},{0,1},{0,2},{4,2},{0,3},{1,3},{2,3},{3,3}},                       // lwss
    };

    for (const auto& cells : seeds) {
        Pattern2D p;
        p.cells = cells;
        SparseTileGrid g(&cr);
        g.load_pattern(p, 0, 0);
        auto pinfo = g.detect_period_or_ship(cr, 32, 32);
        if (pinfo.periodic && !pinfo.empty && pinfo.period > 0 && pinfo.period <= 16) {
            std::string code = encode_apgcode(p, cr, 64);
            SparseTileGrid sim(&cr);
            sim.load_pattern(p, 0, 0);
            for (int ph = 0; ph < pinfo.period; ++ph) {
                if (ph > 0) sim.step(1);
                Pattern2D phase_pat = sim.to_pattern();
                uint64_t h1 = 0, h2 = 0;
                uint32_t pop = 0;
                compute_canon_hashes(phase_pat, rule.sym, h1, h2, pop);
                const size_t base = (static_cast<size_t>(h1) & bucket_mask_) * 2;
                size_t dst = slots_[base].occupied ? (base + 1) : base;
                slots_[dst].hash1 = h1;
                slots_[dst].hash2 = h2;
                slots_[dst].pop = pop;
                slots_[dst].stamp = clock_++;
                slots_[dst].occupied = true;
                slots_[dst].apgcode = code;
            }
        }
    }
}

}  // namespace golx
