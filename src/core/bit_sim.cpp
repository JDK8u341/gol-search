// Modified for Gol Desktop: opt-in progress counters.
#include "golx/progress.hpp"
#include "golx/core/bit_sim.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace golx {
namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline int ctz64(uint64_t x) {
    return std::countr_zero(x);
}

inline int clz64(uint64_t x) {
    return std::countl_zero(x);
}

inline int ctz32(uint32_t x) {
    return std::countr_zero(x);
}

inline int clz32(uint32_t x) {
    return std::countl_zero(x);
}

// Count only changed bits of a tile, including when restoring an old
// phase. POPCNT is separately dispatched for portable baseline builds.
inline int changed_population(const uint32_t* before, const uint32_t* after) {
    int delta = 0;
    for (int i = 0; i < 32; i += 2) {
        uint64_t a, b;
        std::memcpy(&a, before + i, sizeof(a));
        std::memcpy(&b, after + i, sizeof(b));
        if (a != b) delta += std::popcount(b) - std::popcount(a);
    }
    return delta;
}

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("popcnt")))
int changed_population_fast(const uint32_t* before, const uint32_t* after) {
    int delta = 0;
    for (int i = 0; i < 32; i += 2) {
        uint64_t a, b;
        std::memcpy(&a, before + i, sizeof(a));
        std::memcpy(&b, after + i, sizeof(b));
        delta += __builtin_popcountll(b) - __builtin_popcountll(a);
    }
    return delta;
}
#endif

inline void step_dispatch_8x64(const CompiledRule& rule,
                               const CpuFeatures& cpu,
                               uint8_t active_mask,
                               const uint64_t* in_soa,
                               uint64_t* out_soa) {
    if (cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl) {
        rule.step_8x64_avx512(in_soa, out_soa);
        return;
    }
    if (cpu.avx2) {
        alignas(32) uint64_t in4[64 * 4];
        alignas(32) uint64_t out4[64 * 4];

        const bool do_lo = (active_mask & 0x0Fu) != 0;
        const bool do_hi = (active_mask & 0xF0u) != 0;

        if (do_lo) {
            for (int y = 0; y < 64; ++y) {
                std::memcpy(in4 + y * 4, in_soa + y * 8, 4 * sizeof(uint64_t));
            }
            rule.step_4x64_avx2(in4, out4);
            for (int y = 0; y < 64; ++y) {
                std::memcpy(out_soa + y * 8, out4 + y * 4, 4 * sizeof(uint64_t));
            }
        } else {
            for (int y = 0; y < 64; ++y) {
                std::memset(out_soa + y * 8, 0, 4 * sizeof(uint64_t));
            }
        }

        if (do_hi) {
            for (int y = 0; y < 64; ++y) {
                std::memcpy(in4 + y * 4, in_soa + y * 8 + 4, 4 * sizeof(uint64_t));
            }
            rule.step_4x64_avx2(in4, out4);
            for (int y = 0; y < 64; ++y) {
                std::memcpy(out_soa + y * 8 + 4, out4 + y * 4, 4 * sizeof(uint64_t));
            }
        } else {
            for (int y = 0; y < 64; ++y) {
                std::memset(out_soa + y * 8 + 4, 0, 4 * sizeof(uint64_t));
            }
        }
        return;
    }

    const bool b0 = (rule.spec().lut[0] != 0);
    for (int l = 0; l < 8; ++l) {
        if ((active_mask & (1u << l)) == 0) {
            for (int y = 0; y < 64; ++y) out_soa[y * 8 + l] = 0;
            continue;
        }
        uint64_t in_rows[64];
        uint64_t out_rows[64];
        uint64_t any = 0;
        for (int y = 0; y < 64; ++y) {
            uint64_t r = in_soa[y * 8 + l];
            in_rows[y] = r;
            any |= r;
        }
        if (any == 0 && !b0) {
            for (int y = 0; y < 64; ++y) out_soa[y * 8 + l] = 0;
        } else {
            rule.step_64x64_scalar(in_rows, out_rows);
            for (int y = 0; y < 64; ++y) out_soa[y * 8 + l] = out_rows[y];
        }
    }
}

constexpr int32_t kNbrDx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
constexpr int32_t kNbrDy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

Pattern2D pattern_from_sorted_cells(const std::vector<std::pair<int64_t, int64_t>>& abs_cells,
                                      int64_t min_x,
                                      int64_t min_y,
                                      int64_t max_x,
                                      int64_t max_y) {
    Pattern2D pat;
    if (abs_cells.empty()) return pat;
    pat.width = static_cast<int>(max_x - min_x + 1);
    pat.height = static_cast<int>(max_y - min_y + 1);
    pat.cells.reserve(abs_cells.size());
    for (const auto& c : abs_cells) {
        pat.cells.emplace_back(static_cast<int>(c.first - min_x),
                               static_cast<int>(c.second - min_y));
    }
    return pat;
}

}  // namespace

// =============================================================================
// BatchGrid8x64
// =============================================================================

void BatchGrid8x64::clear() {
    std::memset(lanes, 0, sizeof(lanes));
    std::memset(prev, 0, sizeof(prev));
    std::memset(prev2, 0, sizeof(prev2));
    lane_gen.fill(0);
    active_mask = 0;
}

void BatchGrid8x64::clear_lane(int lane) {
    if (lane < 0 || lane >= 8) return;
    for (int y = 0; y < 64; ++y) {
        lanes[y * 8 + lane] = 0;
        prev[y * 8 + lane] = 0;
        prev2[y * 8 + lane] = 0;
    }
    lane_gen[lane] = 0;
    active_mask &= static_cast<uint8_t>(~(1u << lane));
}

void BatchGrid8x64::set_lane_active(int lane, bool active) {
    if (lane < 0 || lane >= 8) return;
    if (active) {
        active_mask |= static_cast<uint8_t>(1u << lane);
    } else {
        active_mask &= static_cast<uint8_t>(~(1u << lane));
    }
}

void BatchGrid8x64::load_seed(int lane, const SoupSeed& seed) {
    clear_lane(lane);
    if (lane < 0 || lane >= 8) return;
    const int w = std::clamp(seed.width, 0, 64);
    const int h = std::clamp(seed.height, 0, 32);
    const int ox = (64 - w) / 2;
    const int oy = (64 - h) / 2;
    const uint64_t mask = (w == 64) ? ~0ULL : ((w == 0) ? 0ULL : ((1ULL << w) - 1ULL));

    for (int y = 0; y < h; ++y) {
        lanes[(oy + y) * 8 + lane] = (seed.rows[y] & mask) << ox;
    }
    lane_gen[lane] = 0;
    active_mask |= static_cast<uint8_t>(1u << lane);
}

void BatchGrid8x64::load_pattern(int lane, const Pattern2D& pat, bool center) {
    clear_lane(lane);
    if (lane < 0 || lane >= 8) return;
    if (pat.cells.empty()) {
        active_mask |= static_cast<uint8_t>(1u << lane);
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
    const int pw = max_x - min_x + 1;
    const int ph = max_y - min_y + 1;
    const int ox = center ? (64 - pw) / 2 : 0;
    const int oy = center ? (64 - ph) / 2 : 0;

    for (const auto& c : pat.cells) {
        const int x = ox + (c.first - min_x);
        const int y = oy + (c.second - min_y);
        if (x >= 0 && x < 64 && y >= 0 && y < 64) {
            lanes[y * 8 + lane] |= (1ULL << x);
        }
    }
    lane_gen[lane] = 0;
    active_mask |= static_cast<uint8_t>(1u << lane);
}

void BatchGrid8x64::step(const CompiledRule& rule, const CpuFeatures& cpu, int gens) {
    if (active_mask == 0 || gens <= 0) return;
    while (gens >= 2) {
        std::memcpy(prev2, lanes, sizeof(lanes));
        step_dispatch_8x64(rule, cpu, active_mask, lanes, prev);
        step_dispatch_8x64(rule, cpu, active_mask, prev, lanes);
        for (int l = 0; l < 8; ++l) {
            if ((active_mask & (1u << l)) != 0) {
                lane_gen[l] += 2;
            }
        }
        gens -= 2;
    }
    if (gens == 1) {
        std::memcpy(prev2, prev, sizeof(prev));
        std::memcpy(prev, lanes, sizeof(lanes));
        step_dispatch_8x64(rule, cpu, active_mask, prev, lanes);
        for (int l = 0; l < 8; ++l) {
            if ((active_mask & (1u << l)) != 0) {
                lane_gen[l] += 1;
            }
        }
    }
}

void BatchGrid8x64::check_status(uint8_t& out_p2_stable,
                                uint8_t& out_border_touched,
                                uint8_t& out_empty) const {
    uint64_t diff[8] = {};
    uint64_t col_or[8] = {};
    uint64_t row_border_or[8] = {};

    for (int y = 0; y < 64; ++y) {
        const uint64_t* cur_r = lanes + y * 8;
        const uint64_t* prv_r = prev + y * 8;
        const uint64_t* p2_r = prev2 + y * 8;
        const bool is_border_row = (y <= 1 || y >= 62);
        for (int l = 0; l < 8; ++l) {
            diff[l] |= (cur_r[l] ^ p2_r[l]);
            const uint64_t both = cur_r[l] | prv_r[l];
            col_or[l] |= both;
            if (is_border_row) {
                row_border_or[l] |= both;
            }
        }
    }

    constexpr uint64_t kColBorderMask = 0xC000000000000003ULL;  // cols 0,1,62,63
    uint8_t p2 = 0;
    uint8_t border = 0;
    uint8_t empty = 0;

    for (int l = 0; l < 8; ++l) {
        if (lane_gen[l] >= 2 && diff[l] == 0) {
            p2 |= static_cast<uint8_t>(1u << l);
        }
        if (row_border_or[l] != 0 || (col_or[l] & kColBorderMask) != 0) {
            border |= static_cast<uint8_t>(1u << l);
        }
        if (col_or[l] == 0) {
            empty |= static_cast<uint8_t>(1u << l);
        }
    }

    out_p2_stable = p2;
    out_border_touched = border;
    out_empty = empty;
}

uint8_t BatchGrid8x64::p2_stable_mask() const {
    uint8_t p2 = 0, border = 0, empty = 0;
    check_status(p2, border, empty);
    return p2;
}

uint8_t BatchGrid8x64::border_touched_mask(bool include_prev) const {
    if (include_prev) {
        uint8_t p2 = 0, border = 0, empty = 0;
        check_status(p2, border, empty);
        return border;
    }
    constexpr uint64_t kColBorderMask = 0xC000000000000003ULL;
    uint64_t col_or[8] = {};
    uint64_t row_or[8] = {};
    for (int y = 0; y < 64; ++y) {
        const uint64_t* cur_r = lanes + y * 8;
        const bool is_border_row = (y <= 1 || y >= 62);
        for (int l = 0; l < 8; ++l) {
            col_or[l] |= cur_r[l];
            if (is_border_row) row_or[l] |= cur_r[l];
        }
    }
    uint8_t border = 0;
    for (int l = 0; l < 8; ++l) {
        if (row_or[l] != 0 || (col_or[l] & kColBorderMask) != 0) {
            border |= static_cast<uint8_t>(1u << l);
        }
    }
    return border;
}

uint8_t BatchGrid8x64::empty_mask() const {
    uint8_t p2 = 0, border = 0, empty = 0;
    check_status(p2, border, empty);
    return empty;
}

void BatchGrid8x64::extract_lane(int lane, uint64_t out_rows[64]) const {
    if (lane < 0 || lane >= 8) {
        std::memset(out_rows, 0, 64 * sizeof(uint64_t));
        return;
    }
    for (int y = 0; y < 64; ++y) {
        out_rows[y] = lanes[y * 8 + lane];
    }
}

void BatchGrid8x64::extract_lane_prev(int lane, uint64_t out_rows[64]) const {
    if (lane < 0 || lane >= 8) {
        std::memset(out_rows, 0, 64 * sizeof(uint64_t));
        return;
    }
    for (int y = 0; y < 64; ++y) {
        out_rows[y] = prev[y * 8 + lane];
    }
}

Pattern2D BatchGrid8x64::to_pattern(int lane, int* out_min_x, int* out_min_y) const {
    Pattern2D pat;
    if (lane < 0 || lane >= 8) return pat;

    int min_x = 64, max_x = -1;
    int min_y = 64, max_y = -1;
    for (int y = 0; y < 64; ++y) {
        const uint64_t r = lanes[y * 8 + lane];
        if (r != 0) {
            min_y = std::min(min_y, y);
            max_y = std::max(max_y, y);
            min_x = std::min(min_x, ctz64(r));
            max_x = std::max(max_x, 63 - clz64(r));
        }
    }
    if (max_x < min_x) {
        if (out_min_x) *out_min_x = 0;
        if (out_min_y) *out_min_y = 0;
        return pat;
    }
    if (out_min_x) *out_min_x = min_x;
    if (out_min_y) *out_min_y = min_y;

    pat.width = max_x - min_x + 1;
    pat.height = max_y - min_y + 1;
    for (int y = min_y; y <= max_y; ++y) {
        uint64_t r = lanes[y * 8 + lane];
        while (r != 0) {
            const int x = ctz64(r);
            pat.cells.emplace_back(x - min_x, y - min_y);
            r &= (r - 1);
        }
    }
    return pat;
}

// =============================================================================
// SparseTileGrid
// =============================================================================

SparseTileGrid::SparseTileGrid(const CompiledRule* rule) : rule_(rule) {
    buckets_.resize(64);
}

void SparseTileGrid::clear() {
    gen_ = 0;
    phase_population_[0] = phase_population_[1] = 0;
    struct_epoch_ = 1;
    tiles_.clear();
    if (buckets_.size() > 1024) {
        buckets_.assign(64, Bucket{});
    } else {
        std::fill(buckets_.begin(), buckets_.end(), Bucket{});
    }
    num_buckets_filled_ = 0;
    active_tiles_.clear();
    next_active_tiles_.clear();
    wake_.clear();
}

void SparseTileGrid::rehash(size_t new_cap) {
    std::vector<Bucket> new_buckets(new_cap);
    const size_t mask = new_cap - 1;
    for (const Bucket& b : buckets_) {
        if (b.dist == 0) continue;
        uint64_t key = b.key;
        uint32_t tile_idx = b.tile_idx;
        uint32_t dist = 1;
        size_t pos = static_cast<size_t>(splitmix64(key)) & mask;
        while (new_buckets[pos].dist != 0) {
            if (new_buckets[pos].dist < dist) {
                std::swap(key, new_buckets[pos].key);
                std::swap(tile_idx, new_buckets[pos].tile_idx);
                std::swap(dist, new_buckets[pos].dist);
            }
            pos = (pos + 1) & mask;
            ++dist;
        }
        new_buckets[pos] = Bucket{key, tile_idx, dist};
    }
    buckets_.swap(new_buckets);
}

int32_t SparseTileGrid::find_tile_index(int32_t tx, int32_t ty) const {
    if (buckets_.empty() || num_buckets_filled_ == 0) return -1;
    const uint64_t key = pack_key(tx, ty);
    const size_t mask = buckets_.size() - 1;
    size_t pos = static_cast<size_t>(splitmix64(key)) & mask;
    uint32_t dist = 1;
    while (true) {
        const Bucket& b = buckets_[pos];
        if (b.dist == 0 || b.dist < dist) {
            return -1;
        }
        if (b.key == key) {
            return static_cast<int32_t>(b.tile_idx);
        }
        pos = (pos + 1) & mask;
        ++dist;
    }
}

uint32_t SparseTileGrid::get_or_create_tile(int32_t tx, int32_t ty) {
    const int32_t existing = find_tile_index(tx, ty);
    if (existing >= 0) return static_cast<uint32_t>(existing);

    if ((num_buckets_filled_ + 1) * 10 >= buckets_.size() * 7) {
        rehash(buckets_.empty() ? 64 : buckets_.size() * 2);
    }

    const uint32_t new_idx = static_cast<uint32_t>(tiles_.size());
    Tile t;
    t.tx = tx;
    t.ty = ty;
    tiles_.push_back(t);
    // Coordinates and indices never change. Link the new tile once instead
    // of invalidating every neighbour cache when an object crosses a seam.
    tiles_[new_idx].nbr_epoch = ++struct_epoch_;
    for (int d = 0; d < 8; ++d) {
        const int32_t ni = find_tile_index(tx + kNbrDx[d], ty + kNbrDy[d]);
        if (ni >= 0) {
            tiles_[new_idx].nbr[d] = ni;
            tiles_[static_cast<uint32_t>(ni)].nbr[7 - d] = static_cast<int32_t>(new_idx);
        }
    }

    uint64_t key = pack_key(tx, ty);
    uint32_t tile_idx = new_idx;
    uint32_t dist = 1;
    const size_t mask = buckets_.size() - 1;
    size_t pos = static_cast<size_t>(splitmix64(key)) & mask;
    while (buckets_[pos].dist != 0) {
        if (buckets_[pos].dist < dist) {
            std::swap(key, buckets_[pos].key);
            std::swap(tile_idx, buckets_[pos].tile_idx);
            std::swap(dist, buckets_[pos].dist);
        }
        pos = (pos + 1) & mask;
        ++dist;
    }
    buckets_[pos] = Bucket{key, tile_idx, dist};
    ++num_buckets_filled_;
    return new_idx;
}

void SparseTileGrid::mark_active(uint32_t tile_idx) {
    Tile& t = tiles_[tile_idx];
    t.active = true;
    t.stable_streak = 0;
    if (!t.queued) {
        t.queued = true;
        active_tiles_.push_back(tile_idx);
    }
}

void SparseTileGrid::mark_next_active(uint32_t tile_idx) {
    Tile& t = tiles_[tile_idx];
    t.active = true;
    t.stable_streak = 0;
    if (!t.queued) {
        t.queued = true;
        next_active_tiles_.push_back(tile_idx);
    }
}

uint32_t SparseTileGrid::ensure_neighbor(uint32_t idx, int d) {
    const Tile& t = tiles_[idx];
    if (t.nbr[d] >= 0) return static_cast<uint32_t>(t.nbr[d]);
    return get_or_create_tile(t.tx + kNbrDx[d], t.ty + kNbrDy[d]);
}

void SparseTileGrid::set_cell(int64_t x, int64_t y, bool alive) {
    edited_ = true;
    const int32_t tx = static_cast<int32_t>(x >> 5);
    const int32_t ty = static_cast<int32_t>(y >> 5);
    const uint32_t lx = static_cast<uint32_t>(x) & 31u;
    const uint32_t ly = static_cast<uint32_t>(y) & 31u;
    const uint32_t bit = 1u << lx;
    const int p_cur = static_cast<int>(gen_ & 1u);

    if (!alive) {
        const int32_t idx = find_tile_index(tx, ty);
        if (idx < 0) return;
        Tile& t = tiles_[static_cast<uint32_t>(idx)];
        if ((t.phase_rows[p_cur][ly] & bit) == 0) return;
        t.phase_rows[p_cur][ly] &= ~bit;
        --phase_population_[p_cur];
        mark_active(static_cast<uint32_t>(idx));
        for (int d = 0; d < 8; ++d) {
            const int32_t ni = find_tile_index(tx + kNbrDx[d], ty + kNbrDy[d]);
            if (ni >= 0) mark_active(static_cast<uint32_t>(ni));
        }
        return;
    }

    const uint32_t idx = get_or_create_tile(tx, ty);
    if (!(tiles_[idx].phase_rows[p_cur][ly] & bit)) ++phase_population_[p_cur];
    tiles_[idx].phase_rows[p_cur][ly] |= bit;
    mark_active(idx);

    if (gen_ > 0) {
        for (int d = 0; d < 8; ++d) {
            const int32_t ni = find_tile_index(tx + kNbrDx[d], ty + kNbrDy[d]);
            if (ni >= 0) mark_active(static_cast<uint32_t>(ni));
        }
    }
}

bool SparseTileGrid::get_cell(int64_t x, int64_t y) const {
    const int32_t tx = static_cast<int32_t>(x >> 5);
    const int32_t ty = static_cast<int32_t>(y >> 5);
    const int32_t idx = find_tile_index(tx, ty);
    if (idx < 0) return false;
    const uint32_t lx = static_cast<uint32_t>(x) & 31u;
    const uint32_t ly = static_cast<uint32_t>(y) & 31u;
    const int p_cur = static_cast<int>(gen_ & 1u);
    return ((tiles_[static_cast<uint32_t>(idx)].phase_rows[p_cur][ly] >> lx) & 1u) != 0;
}

void SparseTileGrid::load_pattern(const Pattern2D& pat, int64_t offset_x, int64_t offset_y) {
    for (const auto& c : pat.cells) {
        set_cell(offset_x + c.first, offset_y + c.second, true);
    }
}

void SparseTileGrid::load_64x64(const uint64_t rows[64], int64_t offset_x, int64_t offset_y) {
    for (int y = 0; y < 64; ++y) {
        uint64_t r = rows[y];
        while (r != 0) {
            const int x = ctz64(r);
            set_cell(offset_x + x, offset_y + y, true);
            r &= (r - 1);
        }
    }
}

uint64_t SparseTileGrid::population() const {
    return phase_population_[gen_ & 1u];
}

bool SparseTileGrid::bounding_box(int64_t& min_x,
                                  int64_t& min_y,
                                  int64_t& max_x,
                                  int64_t& max_y) const {
    bool any = false;
    int64_t x0 = std::numeric_limits<int64_t>::max();
    int64_t y0 = std::numeric_limits<int64_t>::max();
    int64_t x1 = std::numeric_limits<int64_t>::min();
    int64_t y1 = std::numeric_limits<int64_t>::min();

    const int p_cur = static_cast<int>(gen_ & 1u);
    for (const Tile& t : tiles_) {
        const uint32_t* rows = t.phase_rows[p_cur];
        uint32_t or_all = 0;
        int first_y = 32;
        int last_y = -1;
        for (int y = 0; y < 32; ++y) {
            if (rows[y] != 0) {
                or_all |= rows[y];
                if (first_y == 32) first_y = y;
                last_y = y;
            }
        }
        if (or_all == 0) continue;
        any = true;
        const int64_t bx = static_cast<int64_t>(t.tx) * 32;
        const int64_t by = static_cast<int64_t>(t.ty) * 32;
        x0 = std::min(x0, bx + ctz32(or_all));
        x1 = std::max(x1, bx + (31 - clz32(or_all)));
        y0 = std::min(y0, by + first_y);
        y1 = std::max(y1, by + last_y);
    }

    if (!any) return false;
    min_x = x0;
    min_y = y0;
    max_x = x1;
    max_y = y1;
    return true;
}

Pattern2D SparseTileGrid::to_pattern(int64_t* out_min_x, int64_t* out_min_y) const {
    int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
    if (!bounding_box(min_x, min_y, max_x, max_y)) {
        if (out_min_x) *out_min_x = 0;
        if (out_min_y) *out_min_y = 0;
        return Pattern2D{};
    }
    if (out_min_x) *out_min_x = min_x;
    if (out_min_y) *out_min_y = min_y;

    std::vector<std::pair<int64_t, int64_t>> abs_cells;
    const int p_cur = static_cast<int>(gen_ & 1u);
    for (const Tile& t : tiles_) {
        const uint32_t* rows = t.phase_rows[p_cur];
        const int64_t bx = static_cast<int64_t>(t.tx) * 32;
        const int64_t by = static_cast<int64_t>(t.ty) * 32;
        for (int y = 0; y < 32; ++y) {
            uint32_t r = rows[y];
            while (r != 0) {
                const int lx = ctz32(r);
                abs_cells.emplace_back(bx + lx, by + y);
                r &= (r - 1);
            }
        }
    }
    std::sort(abs_cells.begin(), abs_cells.end(),
              [](const auto& a, const auto& b) {
                  return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
              });
    return pattern_from_sorted_cells(abs_cells, min_x, min_y, max_x, max_y);
}

uint64_t SparseTileGrid::canonical_hash() const {
    int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
    if (!bounding_box(min_x, min_y, max_x, max_y)) return 0;

    uint64_t cell_sum = 0;
    uint64_t pop = 0;
    const int p_cur = static_cast<int>(gen_ & 1u);

    for (const Tile& t : tiles_) {
        const uint32_t* rows = t.phase_rows[p_cur];
        const int64_t bx = static_cast<int64_t>(t.tx) * 32 - min_x;
        const int64_t by = static_cast<int64_t>(t.ty) * 32 - min_y;
        for (int y = 0; y < 32; ++y) {
            uint32_t r = rows[y];
            if (r == 0) continue;
            const uint64_t y_hi = static_cast<uint64_t>(by + y) << 32;
            while (r != 0) {
                const int lx = ctz32(r);
                const uint64_t x_lo = static_cast<uint32_t>(bx + lx);
                cell_sum += splitmix64(y_hi | x_lo);
                ++pop;
                r &= (r - 1);
            }
        }
    }

    uint64_t h = splitmix64(static_cast<uint64_t>(max_x - min_x + 1));
    h ^= splitmix64(static_cast<uint64_t>(max_y - min_y + 1) ^ 0x517cc1b727220a95ULL);
    h ^= splitmix64(pop ^ 0x94d049bb133111ebULL);
    h ^= splitmix64(cell_sum);
    return h;
}

void SparseTileGrid::step_one(const CompiledRule& rule) {
    if (active_tiles_.empty()) {
        ++gen_;
        return;
    }

    const int p_cur = static_cast<int>(gen_ & 1u);
    const int p_nxt = static_cast<int>((gen_ + 1u) & 1u);

    // Phase 1: Ensure neighbors touching live border cells exist and are queued.
    // After initialisation (or an edit), a neighbour only needs waking
    // if its input strip differs from two generations ago. Phase 3 already
    // propagates these changes, including into newly allocated tiles.
    const size_t orig_count = edited_ ? active_tiles_.size() : 0;
    edited_ = false;
    for (size_t i = 0; i < orig_count; ++i) {
        const uint32_t idx = active_tiles_[i];
        const Tile& t = tiles_[idx];
        const uint32_t* rows = t.phase_rows[p_cur];

        uint32_t col_or = 0;
        for (int y = 0; y < 32; ++y) col_or |= rows[y];
        if (col_or == 0) continue;

        const uint32_t r0 = rows[0];
        const uint32_t r31 = rows[31];
        const bool touch_w = (col_or & 1u) != 0;
        const bool touch_e = (col_or >> 31) != 0;
        const bool touch_n = (r0 != 0);
        const bool touch_s = (r31 != 0);

        if (!(touch_w || touch_e || touch_n || touch_s)) continue;

        uint8_t exp_mask = 0;
        if (r0 & 1u) exp_mask |= (1u << 0);
        if (touch_n) exp_mask |= (1u << 1);
        if (r0 >> 31) exp_mask |= (1u << 2);
        if (touch_w) exp_mask |= (1u << 3);
        if (touch_e) exp_mask |= (1u << 4);
        if (r31 & 1u) exp_mask |= (1u << 5);
        if (touch_s) exp_mask |= (1u << 6);
        if (r31 >> 31) exp_mask |= (1u << 7);

        while (exp_mask) {
            const int d = ctz32(exp_mask);
            exp_mask &= exp_mask - 1;
            mark_active(ensure_neighbor(idx, d));
        }
    }

    // Phase 2: All inputs live in p_cur. Commit p_nxt immediately, but
    // defer queuing until every current tile has cleared its queued bit.
    const size_t n_active = active_tiles_.size();
    wake_.resize(n_active);
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    const auto count_delta = cpu_has_popcnt() ? changed_population_fast : changed_population;
#else
    const auto count_delta = changed_population;
#endif
    const auto* life = rule.tier() == KernelTier::B3S23Fast ? detail::fixed_kernels(rule.cpu()) : nullptr;
    static const uint32_t kZeroRows[32] = {};
    for (size_t k = 0; k < n_active; ++k) {
        const uint32_t idx = active_tiles_[k];
        Tile& t = tiles_[idx];
        t.queued = false;
        const uint32_t* c_rows = t.phase_rows[p_cur];

        auto get_rows = [&](int d) -> const uint32_t* {
            const int32_t ni = t.nbr[d];
            return (ni >= 0) ? tiles_[static_cast<uint32_t>(ni)].phase_rows[p_cur] : kZeroRows;
        };

        const uint32_t* nw_rows = get_rows(0);
        const uint32_t* n_rows = get_rows(1);
        const uint32_t* ne_rows = get_rows(2);
        const uint32_t* w_rows = get_rows(3);
        const uint32_t* e_rows = get_rows(4);
        const uint32_t* sw_rows = get_rows(5);
        const uint32_t* s_rows = get_rows(6);
        const uint32_t* se_rows = get_rows(7);

        const uint64_t top = (nw_rows[31] >> 31) |
                             (static_cast<uint64_t>(n_rows[31]) << 1) |
                             (static_cast<uint64_t>(ne_rows[31] & 1u) << 33);
        const uint64_t bottom = (sw_rows[0] >> 31) |
                                (static_cast<uint64_t>(s_rows[0]) << 1) |
                                (static_cast<uint64_t>(se_rows[0] & 1u) << 33);
        uint32_t out[32];
        if (life) {
            life->tile32(w_rows, c_rows, e_rows, top, bottom, out);
        } else {
            uint64_t halo[34];
            halo[0] = top;
            halo[33] = bottom;
            for (int y = 0; y < 32; ++y) {
                halo[y + 1] = (w_rows[y] >> 31) |
                              (static_cast<uint64_t>(c_rows[y]) << 1) |
                              (static_cast<uint64_t>(e_rows[y] & 1u) << 33);
            }
            rule.step_tile32x32(halo, out);
        }
        uint32_t* prev_p = t.phase_rows[p_nxt];

        uint32_t diff_any = 0;
        for (int y = 0; y < 32; ++y) {
            const uint32_t d = out[y] ^ prev_p[y];
            diff_any |= d;
        }
        const uint32_t diff_r0 = out[0] ^ prev_p[0];
        const uint32_t diff_r31 = out[31] ^ prev_p[31];

        if (diff_any) {
            phase_population_[p_nxt] += count_delta(prev_p, out);
            std::memcpy(prev_p, out, sizeof(out));
        }

        if (gen_ > 0 && diff_any == 0) {
            if (t.stable_streak < 4) ++t.stable_streak;
        } else {
            t.stable_streak = 0;
        }

        t.active = t.stable_streak < 2;
        uint32_t flags = t.active ? 0x100u : 0u;

        if (diff_any != 0) {
            uint8_t wm = 0;
            if (diff_r0 & 1u) wm |= (1u << 0);
            if (diff_r0 != 0) wm |= (1u << 1);
            if (diff_r0 >> 31) wm |= (1u << 2);
            if (diff_any & 1u) wm |= (1u << 3);
            if (diff_any >> 31) wm |= (1u << 4);
            if (diff_r31 & 1u) wm |= (1u << 5);
            if (diff_r31 != 0) wm |= (1u << 6);
            if (diff_r31 >> 31) wm |= (1u << 7);
            flags |= wm;
        }
        wake_[k] = flags;
    }

    // Phase 3: Populate next_active_tiles_ without queued-flag races.
    next_active_tiles_.clear();
    for (size_t k = 0; k < n_active; ++k) {
        const uint32_t idx = active_tiles_[k];
        if (wake_[k] & 0x100u) {
            Tile& t = tiles_[idx];
            t.active = true;
            if (!t.queued) {
                t.queued = true;
                next_active_tiles_.push_back(idx);
            }
        }
        uint32_t wm = wake_[k] & 0xffu;
        while (wm) {
            const int d = ctz32(wm);
            wm &= wm - 1;
            mark_next_active(ensure_neighbor(idx, d));
        }
    }

    active_tiles_.swap(next_active_tiles_);
    ++gen_;
}

void SparseTileGrid::step(int gens) {
    if (!rule_) return;
    step(*rule_, gens);
}

void SparseTileGrid::step(const CompiledRule& rule, int gens) {
    for (int g = 0; g < gens; ++g) {
        if (active_tiles_.empty()) {
            gen_ += static_cast<uint64_t>(gens - g);
            return;
        }
        step_one(rule);
    }
}

SparseTileGrid::PeriodInfo SparseTileGrid::detect_period_or_ship(const CompiledRule& rule,
                                                                   int max_period,
                                                                   int max_steps) {
    PeriodInfo res;
    int64_t min_x0 = 0, min_y0 = 0, max_x0 = 0, max_y0 = 0;
    if (!bounding_box(min_x0, min_y0, max_x0, max_y0)) {
        res.empty = true;
        res.periodic = true;
        res.period = 1;
        return res;
    }

    struct Snapshot {
        uint64_t gen = 0;
        uint64_t hash = 0;
        uint64_t pop = 0;
        int64_t min_x = 0;
        int64_t min_y = 0;
        int width = 0;
        int height = 0;
        std::vector<std::pair<int, int>> cells;
    };

    auto take_snapshot = [&](Snapshot& s) {
        s.gen = gen_;
        int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        if (!bounding_box(x0, y0, x1, y1)) {
            s.pop = 0;
            s.width = 0;
            s.height = 0;
            s.hash = 0;
            s.cells.clear();
            return;
        }
        Pattern2D pat = to_pattern(&s.min_x, &s.min_y);
        s.width = pat.width;
        s.height = pat.height;
        s.pop = pat.cells.size();
        s.hash = canonical_hash();
        s.cells = std::move(pat.cells);
    };

    auto matches_snapshot = [&](const Snapshot& s) -> bool {
        if (s.pop == 0) return false;
        int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        if (!bounding_box(x0, y0, x1, y1)) return false;
        if (static_cast<int>(x1 - x0 + 1) != s.width ||
            static_cast<int>(y1 - y0 + 1) != s.height) {
            return false;
        }
        if (population() != s.pop) return false;
        if (canonical_hash() != s.hash) return false;
        Pattern2D cur = to_pattern();
        return cur.cells == s.cells;
    };

    Snapshot gen0_snap;
    take_snapshot(gen0_snap);

    Snapshot brent_snap = gen0_snap;
    uint64_t brent_power = 1;
    uint64_t brent_lam = 0;

    const int limit = std::max(1, max_steps);
    for (int t = 1; t <= limit; ++t) {
        step(rule, 1);
        if (desktop::verifying) desktop::advance("verify", 1, limit);

        int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        if (!bounding_box(x0, y0, x1, y1)) {
            res.empty = true;
            res.periodic = true;
            res.period = 1;
            return res;
        }

        // First check direct match against gen 0 (fast path for periodic objects).
        if (t <= max_period && matches_snapshot(gen0_snap)) {
            res.periodic = true;
            res.period = t;
            res.dx = x0 - gen0_snap.min_x;
            res.dy = y0 - gen0_snap.min_y;
            return res;
        }

        // Also check Brent's anchor for objects with transient prefixes.
        ++brent_lam;
        if (brent_lam <= static_cast<uint64_t>(max_period) &&
            brent_snap.gen > 0 &&
            matches_snapshot(brent_snap)) {
            res.periodic = true;
            res.period = static_cast<int>(brent_lam);
            res.dx = x0 - brent_snap.min_x;
            res.dy = y0 - brent_snap.min_y;
            return res;
        }

        if (brent_lam == brent_power || brent_lam >= static_cast<uint64_t>(max_period)) {
            take_snapshot(brent_snap);
            brent_power <<= 1;
            brent_lam = 0;
        }
    }

    res.pathological = true;
    return res;
}

// =============================================================================
// Moore Halo Component Extraction (Chebyshev distance <= 2)
// =============================================================================

std::vector<MooreComponent> extract_moore_components(const uint64_t rows[64],
                                                     int64_t origin_x,
                                                     int64_t origin_y) {
    uint64_t rem[64];
    std::memcpy(rem, rows, 64 * sizeof(uint64_t));

    std::vector<MooreComponent> result;
    uint64_t hd[64] = {};
    uint64_t front[64] = {};
    uint64_t comp[64] = {};

    for (int start_y = 0; start_y < 64; ++start_y) {
        while (rem[start_y] != 0) {
            const uint64_t seed = rem[start_y] & (~rem[start_y] + 1ULL);
            rem[start_y] ^= seed;

            int ay0 = std::max(0, start_y - 2);
            int ay1 = std::min(63, start_y + 2);
            for (int y = 0; y < 64; ++y) {
                front[y] = 0;
                comp[y] = 0;
            }
            front[start_y] = seed;
            comp[start_y] = seed;

            bool any_front = true;
            while (any_front) {
                any_front = false;
                int ny0 = 64, ny1 = -1;
                for (int y = ay0; y <= ay1; ++y) {
                    const uint64_t r = front[y];
                    if (r != 0) {
                        hd[y] = r | (r << 1) | (r >> 1) | (r << 2) | (r >> 2);
                    } else {
                        hd[y] = 0;
                    }
                }
                const int scan0 = std::max(0, ay0 - 2);
                const int scan1 = std::min(63, ay1 + 2);
                for (int y = scan0; y <= scan1; ++y) {
                    uint64_t v = 0;
                    const int k0 = std::max(ay0, y - 2);
                    const int k1 = std::min(ay1, y + 2);
                    for (int k = k0; k <= k1; ++k) v |= hd[k];

                    const uint64_t nf = v & rem[y];
                    front[y] = nf;
                    if (nf != 0) {
                        rem[y] ^= nf;
                        comp[y] |= nf;
                        any_front = true;
                        ny0 = std::min(ny0, y);
                        ny1 = std::max(ny1, y);
                    }
                }
                ay0 = ny0;
                ay1 = ny1;
            }

            int min_x = 64, max_x = -1;
            int min_y = 64, max_y = -1;
            for (int y = 0; y < 64; ++y) {
                const uint64_t r = comp[y];
                if (r != 0) {
                    min_y = std::min(min_y, y);
                    max_y = std::max(max_y, y);
                    min_x = std::min(min_x, ctz64(r));
                    max_x = std::max(max_x, 63 - clz64(r));
                }
            }

            MooreComponent mc;
            mc.min_x = origin_x + min_x;
            mc.min_y = origin_y + min_y;
            mc.max_x = origin_x + max_x;
            mc.max_y = origin_y + max_y;
            mc.pattern.width = max_x - min_x + 1;
            mc.pattern.height = max_y - min_y + 1;
            for (int y = min_y; y <= max_y; ++y) {
                uint64_t r = comp[y];
                while (r != 0) {
                    const int x = ctz64(r);
                    mc.pattern.cells.emplace_back(x - min_x, y - min_y);
                    r &= (r - 1);
                }
            }
            result.push_back(std::move(mc));
        }
    }
    return result;
}

std::vector<MooreComponent> extract_moore_components(const SparseTileGrid& grid) {
    int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
    if (!grid.bounding_box(min_x, min_y, max_x, max_y)) {
        return {};
    }

    // Fast 64x64 bitboard path
    if ((max_x - min_x + 1) <= 64 && (max_y - min_y + 1) <= 64) {
        uint64_t rows[64] = {};
        const int p_cur = static_cast<int>(grid.generation() & 1u);
        for (const auto& t : grid.tiles()) {
            const int64_t bx = static_cast<int64_t>(t.tx) * 32 - min_x;
            const int64_t by = static_cast<int64_t>(t.ty) * 32 - min_y;
            for (int y = 0; y < 32; ++y) {
                uint32_t r = t.phase_rows[p_cur][y];
                if (r == 0) continue;
                const int64_t gy = by + y;
                if (bx >= 0 && bx <= 32) {
                    rows[gy] |= (static_cast<uint64_t>(r) << bx);
                } else {
                    while (r != 0) {
                        const int lx = ctz32(r);
                        rows[gy] |= (1ULL << (bx + lx));
                        r &= (r - 1);
                    }
                }
            }
        }
        return extract_moore_components(rows, min_x, min_y);
    }

    // General bit-parallel 32x32 sparse tile flood-fill
    auto pack_tile_key = [](int32_t tx, int32_t ty) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(tx)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(ty));
    };

    struct TileBits {
        int32_t tx = 0;
        int32_t ty = 0;
        uint32_t rows[32]{};
    };

    std::unordered_map<uint64_t, TileBits> rem_map;
    std::vector<uint64_t> non_empty_keys;
    const int p_cur = static_cast<int>(grid.generation() & 1u);

    for (const auto& t : grid.tiles()) {
        uint32_t any = 0;
        for (int y = 0; y < 32; ++y) any |= t.phase_rows[p_cur][y];
        if (any == 0) continue;
        const uint64_t key = pack_tile_key(t.tx, t.ty);
        TileBits tb;
        tb.tx = t.tx;
        tb.ty = t.ty;
        std::memcpy(tb.rows, t.phase_rows[p_cur], sizeof(tb.rows));
        rem_map.emplace(key, tb);
        non_empty_keys.push_back(key);
    }

    std::sort(non_empty_keys.begin(), non_empty_keys.end());

    std::vector<MooreComponent> result;

    for (uint64_t seed_key : non_empty_keys) {
        while (true) {
            auto seed_it = rem_map.find(seed_key);
            if (seed_it == rem_map.end()) break;

            int seed_y = -1;
            uint32_t seed_bit = 0;
            for (int y = 0; y < 32; ++y) {
                if (seed_it->second.rows[y] != 0) {
                    seed_y = y;
                    seed_bit = seed_it->second.rows[y] & (~seed_it->second.rows[y] + 1u);
                    seed_it->second.rows[y] ^= seed_bit;
                    break;
                }
            }
            if (seed_y < 0) {
                rem_map.erase(seed_it);
                break;
            }

            std::unordered_map<uint64_t, TileBits> front_map;
            std::unordered_map<uint64_t, TileBits> comp_map;

            TileBits init_tb;
            init_tb.tx = seed_it->second.tx;
            init_tb.ty = seed_it->second.ty;
            init_tb.rows[seed_y] = seed_bit;
            front_map.emplace(seed_key, init_tb);
            comp_map.emplace(seed_key, init_tb);

            while (!front_map.empty()) {
                std::unordered_map<uint64_t, TileBits> next_front;
                for (const auto& kv : front_map) {
                    const TileBits& ft = kv.second;

                    // Dilate 32x32 horizontally by +-2 into bits [0..35] (2..33 = center).
                    uint64_t hd[32];
                    for (int y = 0; y < 32; ++y) {
                        const uint64_t r = static_cast<uint64_t>(ft.rows[y]) << 2;
                        hd[y] = r | (r << 1) | (r >> 1) | (r << 2) | (r >> 2);
                    }
                    // Dilate vertically by +-2 into 36 rows (2..33 = center).
                    uint64_t dil[36]{};
                    for (int y = 0; y < 32; ++y) {
                        const uint64_t v = hd[y];
                        if (v == 0) continue;
                        dil[y + 0] |= v;
                        dil[y + 1] |= v;
                        dil[y + 2] |= v;
                        dil[y + 3] |= v;
                        dil[y + 4] |= v;
                    }

                    // Distribute 36x36 mask across 3x3 neighbor tiles (dx, dy in -1..1).
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int ry0 = (dy == -1) ? 0 : (dy == 0 ? 2 : 34);
                        const int ry_cnt = (dy == 0) ? 32 : 2;
                        const int dst_y0 = (dy == -1) ? 30 : 0;

                        for (int dx = -1; dx <= 1; ++dx) {
                            const uint64_t nkey = pack_tile_key(ft.tx + dx, ft.ty + dy);
                            auto rit = rem_map.find(nkey);
                            if (rit == rem_map.end()) continue;

                            TileBits* dst_nf = nullptr;
                            TileBits* dst_cm = nullptr;
                            for (int i = 0; i < ry_cnt; ++i) {
                                const uint64_t row64 = dil[ry0 + i];
                                uint32_t mask32 = 0;
                                if (dx == -1) {
                                    mask32 = static_cast<uint32_t>((row64 & 3ULL) << 30);
                                } else if (dx == 0) {
                                    mask32 = static_cast<uint32_t>((row64 >> 2) & 0xFFFFFFFFULL);
                                } else {
                                    mask32 = static_cast<uint32_t>((row64 >> 34) & 3ULL);
                                }
                                const int ty_row = dst_y0 + i;
                                const uint32_t hit = mask32 & rit->second.rows[ty_row];
                                if (hit != 0) {
                                    rit->second.rows[ty_row] ^= hit;
                                    if (!dst_nf) {
                                        auto& nf_ref = next_front[nkey];
                                        nf_ref.tx = ft.tx + dx;
                                        nf_ref.ty = ft.ty + dy;
                                        dst_nf = &nf_ref;

                                        auto& cm_ref = comp_map[nkey];
                                        cm_ref.tx = ft.tx + dx;
                                        cm_ref.ty = ft.ty + dy;
                                        dst_cm = &cm_ref;
                                    }
                                    dst_nf->rows[ty_row] |= hit;
                                    dst_cm->rows[ty_row] |= hit;
                                }
                            }
                        }
                    }
                }
                front_map.swap(next_front);
            }

            std::vector<std::pair<int64_t, int64_t>> abs_cells;
            int64_t cx0 = std::numeric_limits<int64_t>::max();
            int64_t cy0 = std::numeric_limits<int64_t>::max();
            int64_t cx1 = std::numeric_limits<int64_t>::min();
            int64_t cy1 = std::numeric_limits<int64_t>::min();

            for (const auto& kv : comp_map) {
                const TileBits& tb = kv.second;
                const int64_t bx = static_cast<int64_t>(tb.tx) * 32;
                const int64_t by = static_cast<int64_t>(tb.ty) * 32;
                for (int y = 0; y < 32; ++y) {
                    uint32_t r = tb.rows[y];
                    if (r == 0) continue;
                    const int64_t gy = by + y;
                    cy0 = std::min(cy0, gy);
                    cy1 = std::max(cy1, gy);
                    while (r != 0) {
                        const int lx = ctz32(r);
                        const int64_t gx = bx + lx;
                        cx0 = std::min(cx0, gx);
                        cx1 = std::max(cx1, gx);
                        abs_cells.emplace_back(gx, gy);
                        r &= (r - 1);
                    }
                }
            }

            std::sort(abs_cells.begin(), abs_cells.end(),
                      [](const auto& a, const auto& b) {
                          return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
                      });

            MooreComponent mc;
            mc.min_x = cx0;
            mc.min_y = cy0;
            mc.max_x = cx1;
            mc.max_y = cy1;
            mc.pattern = pattern_from_sorted_cells(abs_cells, cx0, cy0, cx1, cy1);
            result.push_back(std::move(mc));
        }
    }

    return result;
}

std::vector<MooreComponent> extract_moore_components(const Pattern2D& pat) {
    if (pat.cells.empty()) return {};
    SparseTileGrid grid(nullptr);
    grid.load_pattern(pat, 0, 0);
    return extract_moore_components(grid);
}

// =============================================================================
// Pseudo-Object / Separable Sub-Object Splitting
// =============================================================================

std::vector<Pattern2D> split_pseudo_components(const Pattern2D& comp,
                                               const RuleSpec& rule,
                                               const CompiledRule* compiled,
                                               int max_period) {
    if (comp.cells.size() <= 1) {
        if (comp.cells.empty()) return {};
        return {comp};
    }

    // Step 1: Partition into Chebyshev <= 1 (8-connected / 3x3 adjacent) islands.
    std::vector<std::pair<int, int>> sorted_cells = comp.cells;
    std::sort(sorted_cells.begin(), sorted_cells.end());
    sorted_cells.erase(std::unique(sorted_cells.begin(), sorted_cells.end()), sorted_cells.end());

    std::unordered_map<uint64_t, size_t> cell_to_idx;
    cell_to_idx.reserve(sorted_cells.size() * 2);
    auto pack_xy = [](int x, int y) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(y));
    };
    for (size_t i = 0; i < sorted_cells.size(); ++i) {
        cell_to_idx[pack_xy(sorted_cells[i].first, sorted_cells[i].second)] = i;
    }

    std::vector<int> island_id(sorted_cells.size(), -1);
    std::vector<std::vector<std::pair<int, int>>> islands;
    std::vector<size_t> bfs_q;

    for (size_t i = 0; i < sorted_cells.size(); ++i) {
        if (island_id[i] >= 0) continue;
        const int iid = static_cast<int>(islands.size());
        islands.emplace_back();
        bfs_q.clear();
        island_id[i] = iid;
        bfs_q.push_back(i);

        for (size_t head = 0; head < bfs_q.size(); ++head) {
            const size_t cur = bfs_q[head];
            const auto [cx, cy] = sorted_cells[cur];
            islands.back().emplace_back(cx, cy);
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    auto it = cell_to_idx.find(pack_xy(cx + dx, cy + dy));
                    if (it != cell_to_idx.end() && island_id[it->second] < 0) {
                        island_id[it->second] = iid;
                        bfs_q.push_back(it->second);
                    }
                }
            }
        }
    }

    if (islands.size() <= 1) {
        return {comp};
    }

    CompiledRule local_compiled(rule);
    const CompiledRule& cr = compiled ? *compiled : local_compiled;

    // Step 2: Detect exact period of the whole component.
    SparseTileGrid full_grid(&cr);
    full_grid.load_pattern(comp, 0, 0);
    auto pinfo = full_grid.detect_period_or_ship(cr, max_period, max_period);
    if (!pinfo.periodic || pinfo.period <= 0 || pinfo.period > max_period) {
        return {comp};
    }

    const int P = pinfo.period;

    auto to_norm_pattern = [](std::vector<std::pair<int, int>> cells) -> Pattern2D {
        if (cells.empty()) return Pattern2D{};
        std::sort(cells.begin(), cells.end(),
                  [](const auto& a, const auto& b) {
                      return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
                  });
        int x0 = cells[0].first, x1 = x0, y0 = cells[0].second, y1 = y0;
        for (const auto& c : cells) {
            x0 = std::min(x0, c.first);
            x1 = std::max(x1, c.first);
            y0 = std::min(y0, c.second);
            y1 = std::max(y1, c.second);
        }
        Pattern2D p;
        p.width = x1 - x0 + 1;
        p.height = y1 - y0 + 1;
        p.cells.reserve(cells.size());
        for (const auto& c : cells) {
            p.cells.emplace_back(c.first - x0, c.second - y0);
        }
        return p;
    };

    // Greedily peel off any island that is 100% causally decoupled from the remainder
    // across all P steps (i.e., I_k(t) and (rem)(t) are disjoint, within ref_phases[t],
    // and their union equals ref_phases[t] for all t = 1..P).
    std::vector<bool> alive_island(islands.size(), true);
    std::vector<Pattern2D> out;

    bool peeled_any = true;
    while (peeled_any) {
        peeled_any = false;
        int remaining_count = 0;
        for (bool a : alive_island) {
            if (a) ++remaining_count;
        }
        if (remaining_count <= 1) break;

        for (size_t k = 0; k < islands.size(); ++k) {
            if (!alive_island[k]) continue;

            // Build candidate island and remainder patterns in shared coordinates.
            SparseTileGrid g_iso(&cr);
            for (const auto& c : islands[k]) g_iso.set_cell(c.first, c.second, true);

            SparseTileGrid g_rem(&cr);
            for (size_t j = 0; j < islands.size(); ++j) {
                if (j == k || !alive_island[j]) continue;
                for (const auto& c : islands[j]) g_rem.set_cell(c.first, c.second, true);
            }

            // Build reference phases for currently remaining islands together if any were already peeled.
            SparseTileGrid g_cur_full(&cr);
            for (size_t j = 0; j < islands.size(); ++j) {
                if (!alive_island[j]) continue;
                for (const auto& c : islands[j]) g_cur_full.set_cell(c.first, c.second, true);
            }

            bool decoupled = true;
            for (int t = 1; t <= P; ++t) {
                g_iso.step(1);
                g_rem.step(1);
                g_cur_full.step(1);

                int64_t ix = 0, iy = 0, rx = 0, ry = 0, fx = 0, fy = 0;
                Pattern2D pi = g_iso.to_pattern(&ix, &iy);
                Pattern2D pr = g_rem.to_pattern(&rx, &ry);
                Pattern2D pf = g_cur_full.to_pattern(&fx, &fy);

                if (pi.cells.size() + pr.cells.size() != pf.cells.size()) {
                    decoupled = false;
                    break;
                }

                std::unordered_map<uint64_t, uint8_t> seen_union;
                seen_union.reserve(pf.cells.size() * 2 + 1);
                for (const auto& c : pi.cells) {
                    seen_union[pack_xy(static_cast<int>(ix) + c.first,
                                       static_cast<int>(iy) + c.second)] = 1;
                }
                for (const auto& c : pr.cells) {
                    const uint64_t pk = pack_xy(static_cast<int>(rx) + c.first,
                                                static_cast<int>(ry) + c.second);
                    if (seen_union.find(pk) != seen_union.end()) {
                        decoupled = false;
                        break;
                    }
                    seen_union[pk] = 2;
                }
                if (!decoupled) break;

                for (const auto& c : pf.cells) {
                    if (seen_union.find(pack_xy(static_cast<int>(fx) + c.first,
                                                static_cast<int>(fy) + c.second)) == seen_union.end()) {
                        decoupled = false;
                        break;
                    }
                }
                if (!decoupled) break;
            }

            if (decoupled) {
                out.push_back(to_norm_pattern(islands[k]));
                alive_island[k] = false;
                peeled_any = true;
                break;
            }
        }
    }

    std::vector<std::pair<int, int>> rem_cells;
    for (size_t k = 0; k < islands.size(); ++k) {
        if (alive_island[k]) {
            rem_cells.insert(rem_cells.end(), islands[k].begin(), islands[k].end());
        }
    }
    if (!rem_cells.empty()) {
        out.push_back(to_norm_pattern(std::move(rem_cells)));
    }
    if (out.empty()) return {comp};
    return out;
}

}  // namespace golx
