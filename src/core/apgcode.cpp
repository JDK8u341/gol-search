#include "golx/core/apgcode.hpp"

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

template <typename GetCellFn>
std::string encode_orientation(int length,
                               int breadth,
                               int ox,
                               int oy,
                               int a,
                               int b,
                               int c,
                               int d,
                               GetCellFn&& getcell) {
    std::string rep;
    rep.reserve(static_cast<size_t>(length) * ((breadth + 4) / 5 + 1));

    const int num_strips = ((breadth - 1) / 5) + 1;
    for (int v = 0; v < num_strips; ++v) {
        if (v != 0) rep.push_back('z');
        int zeroes = 0;
        for (int u = 0; u < length; ++u) {
            int baudot = 0;
            for (int w = 0; w < 5; ++w) {
                const int bw = 5 * v + w;
                const int x = ox + a * u + b * bw;
                const int y = oy + c * u + d * bw;
                const int bit = (bw < breadth) ? getcell(x, y) : 0;
                baudot = (baudot >> 1) + 16 * bit;
            }
            if (baudot == 0) {
                ++zeroes;
            } else {
                while (zeroes >= 40) {
                    rep += "yz";
                    zeroes -= 39;
                }
                if (zeroes > 0) {
                    if (zeroes == 1) {
                        rep.push_back('0');
                    } else if (zeroes == 2) {
                        rep.push_back('w');
                    } else if (zeroes == 3) {
                        rep.push_back('x');
                    } else {
                        rep.push_back('y');
                        rep.push_back(kBase36Chars[zeroes - 4]);
                    }
                    zeroes = 0;
                }
                rep.push_back(kBase36Chars[baudot]);
            }
        }
    }

    while (!rep.empty() && rep.back() == 'z') {
        rep.pop_back();
    }
    if (rep.empty()) return "0";
    return rep;
}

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

    for (const auto& cell : pat.cells) {
        const int x = cell.first - min_x;
        const int y = cell.second - min_y;

        auto acc = [&](int t, int xt, int yt) {
            const uint64_t coord = (static_cast<uint64_t>(static_cast<uint32_t>(yt)) << 20) |
                                   static_cast<uint64_t>(static_cast<uint32_t>(xt));
            sum1[t] += splitmix64(coord);
            sum2[t] += splitmix64_alt(coord);
        };

        if (d8_mask & (1u << 0)) acc(0, x, y);
        if (d8_mask & (1u << 1)) acc(1, W - 1 - x, y);
        if (d8_mask & (1u << 2)) acc(2, x, H - 1 - y);
        if (d8_mask & (1u << 3)) acc(3, W - 1 - x, H - 1 - y);
        if (d8_mask & (1u << 4)) acc(4, y, x);
        if (d8_mask & (1u << 5)) acc(5, y, W - 1 - x);
        if (d8_mask & (1u << 6)) acc(6, H - 1 - y, x);
        if (d8_mask & (1u << 7)) acc(7, H - 1 - y, W - 1 - x);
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
        const uint64_t h2 = splitmix64_alt(sum2[t] ^ splitmix64_alt(meta));
        if (h1 < best_h1 || (h1 == best_h1 && h2 < best_h2)) {
            best_h1 = h1;
            best_h2 = h2;
        }
    }

    out_h1 = best_h1;
    out_h2 = best_h2;
    out_pop = pop;
}

}  // namespace

std::string encode_wechsler(const Pattern2D& pat, const RuleSymmetry& sym) {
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

    const int W = max_x - min_x + 1;
    const int H = max_y - min_y + 1;
    if (static_cast<int64_t>(W + 2) * static_cast<int64_t>(H + 2) > 40000) {
        return "#";
    }

    const uint8_t d8_mask = allowed_d8_mask(sym);
    std::string best = "#";

    auto try_orient = [&](int length, int breadth, int ox, int oy, int a, int b, int c, int d,
                          auto&& getcell) {
        std::string cand = encode_orientation(length, breadth, ox, oy, a, b, c, d, getcell);
        if (cand.size() <= 1280) {
            best = comprep(best, cand);
        }
    };

    if (W <= 64 && H <= 64) {
        uint64_t rows[64] = {};
        for (const auto& c : pat.cells) {
            rows[c.second - min_y] |= (1ULL << (c.first - min_x));
        }
        auto get64 = [&](int x, int y) -> int {
            if (x < 0 || x >= W || y < 0 || y >= H) return 0;
            return static_cast<int>((rows[y] >> x) & 1ULL);
        };
        if (d8_mask & (1u << 0)) try_orient(W, H, 0, 0, 1, 0, 0, 1, get64);
        if (d8_mask & (1u << 1)) try_orient(W, H, W - 1, 0, -1, 0, 0, 1, get64);
        if (d8_mask & (1u << 2)) try_orient(W, H, 0, H - 1, 1, 0, 0, -1, get64);
        if (d8_mask & (1u << 3)) try_orient(W, H, W - 1, H - 1, -1, 0, 0, -1, get64);
        if (d8_mask & (1u << 4)) try_orient(H, W, 0, 0, 0, 1, 1, 0, get64);
        if (d8_mask & (1u << 5)) try_orient(H, W, W - 1, 0, 0, -1, 1, 0, get64);
        if (d8_mask & (1u << 6)) try_orient(H, W, 0, H - 1, 0, 1, -1, 0, get64);
        if (d8_mask & (1u << 7)) try_orient(H, W, W - 1, H - 1, 0, -1, -1, 0, get64);
    } else {
        std::vector<uint8_t> dense(static_cast<size_t>(W) * static_cast<size_t>(H), 0);
        for (const auto& c : pat.cells) {
            dense[static_cast<size_t>(c.second - min_y) * W + static_cast<size_t>(c.first - min_x)] = 1;
        }
        auto get_dense = [&](int x, int y) -> int {
            if (x < 0 || x >= W || y < 0 || y >= H) return 0;
            return static_cast<int>(dense[static_cast<size_t>(y) * W + static_cast<size_t>(x)]);
        };
        if (d8_mask & (1u << 0)) try_orient(W, H, 0, 0, 1, 0, 0, 1, get_dense);
        if (d8_mask & (1u << 1)) try_orient(W, H, W - 1, 0, -1, 0, 0, 1, get_dense);
        if (d8_mask & (1u << 2)) try_orient(W, H, 0, H - 1, 1, 0, 0, -1, get_dense);
        if (d8_mask & (1u << 3)) try_orient(W, H, W - 1, H - 1, -1, 0, 0, -1, get_dense);
        if (d8_mask & (1u << 4)) try_orient(H, W, 0, 0, 0, 1, 1, 0, get_dense);
        if (d8_mask & (1u << 5)) try_orient(H, W, W - 1, 0, 0, -1, 1, 0, get_dense);
        if (d8_mask & (1u << 6)) try_orient(H, W, 0, H - 1, 0, 1, -1, 0, get_dense);
        if (d8_mask & (1u << 7)) try_orient(H, W, W - 1, H - 1, 0, -1, -1, 0, get_dense);
    }

    return best;
}

std::string encode_apgcode(const Pattern2D& obj, const RuleSpec& rule, int max_period) {
    CompiledRule compiled(rule);
    return encode_apgcode(obj, compiled, max_period);
}

std::string encode_apgcode(const Pattern2D& obj,
                           const CompiledRule& compiled,
                           int max_period) {
    if (obj.cells.empty()) return "xs0_0";

    const RuleSpec& rule = compiled.spec();
    SparseTileGrid grid(&compiled);
    grid.load_pattern(obj, 0, 0);

    // Track population periodically to catch linear growth (zz_LINEAR).
    struct Snap {
        uint64_t gen = 0;
        uint64_t hash = 0;
        uint64_t pop = 0;
        int64_t min_x = 0;
        int64_t min_y = 0;
        int width = 0;
        int height = 0;
        std::vector<std::pair<int, int>> cells;
    };

    auto capture = [&](Snap& s) {
        s.gen = grid.generation();
        Pattern2D p = grid.to_pattern(&s.min_x, &s.min_y);
        s.width = p.width;
        s.height = p.height;
        s.pop = p.cells.size();
        s.hash = grid.canonical_hash();
        s.cells = std::move(p.cells);
    };

    auto matches = [&](const Snap& s) -> bool {
        if (s.pop == 0) return false;
        int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        if (!grid.bounding_box(x0, y0, x1, y1)) return false;
        if (static_cast<int>(x1 - x0 + 1) != s.width ||
            static_cast<int>(y1 - y0 + 1) != s.height) {
            return false;
        }
        if (grid.population() != s.pop) return false;
        if (grid.canonical_hash() != s.hash) return false;
        return grid.to_pattern().cells == s.cells;
    };

    Snap gen0;
    capture(gen0);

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
        pop_hist[0] = gen0.pop;
        span_hist[0] = static_cast<int64_t>(gen0.width) + static_cast<int64_t>(gen0.height);
    }

    const int limit = std::max(1, max_period);
    for (int t = 1; t <= limit; ++t) {
        grid.step(1);

        int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        if (!grid.bounding_box(x0, y0, x1, y1)) {
            // Non-empty at t=0 that died out is an unstabilized transient, not xs0_0.
            return "PATHOLOGICAL";
        }

        if (matches(gen0)) {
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
            span_hist[t & 511] = s_now;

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
                    if (dmin > 0 && dmax * 10 <= dmin * 12 && p_now > gen0.pop + 20) {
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
        Pattern2D p = grid.to_pattern();
        std::string w = encode_wechsler(p, rule.sym);
        if (w == "#") {
            return "ov_s" + std::to_string(p.cells.size());
        }
        return "xs" + std::to_string(p.cells.size()) + "_" + w;
    }

    std::string best_rep = "#";
    for (int phase = 0; phase < period; ++phase) {
        if (phase > 0) grid.step(1);
        Pattern2D p = grid.to_pattern();
        std::string w = encode_wechsler(p, rule.sym);
        best_rep = comprep(best_rep, w);
    }

    const bool is_ship = (dx != 0 || dy != 0);
    if (best_rep == "#") {
        return std::string(is_ship ? "ov_q" : "ov_p") + std::to_string(period);
    }
    return std::string(is_ship ? "xq" : "xp") + std::to_string(period) + "_" + best_rep;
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
    compute_canon_hashes(pat, sym, h1, h2, pop);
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
    std::string code = compiled ? encode_apgcode(pat, *compiled, max_period)
                                : encode_apgcode(pat, rule, max_period);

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
