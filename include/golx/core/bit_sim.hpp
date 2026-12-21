#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "golx/common/cpu_features.hpp"
#include "golx/common/types.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"

namespace golx {

// -----------------------------------------------------------------------------
// BatchGrid8x64: 8 independent 64x64 lanes in Structure-of-Arrays (SoA) layout.
//   row y of lane l (0..7) is at lanes[y * 8 + l].
//   Fits in 4 KiB per generation plane (L1d resident).
// -----------------------------------------------------------------------------
struct alignas(64) BatchGrid8x64 {
    alignas(64) uint64_t lanes[64 * 8]{};
    alignas(64) uint64_t prev[64 * 8]{};
    alignas(64) uint64_t prev2[64 * 8]{};
    std::array<int, 8> lane_gen{};
    uint8_t active_mask = 0;

    void clear();
    void clear_lane(int lane);

    // Load a SoupSeed centered at ((64 - width) / 2, (64 - height) / 2).
    void load_seed(int lane, const SoupSeed& seed);

    // Load a Pattern2D into a lane (centered by default, or at (0,0) if center=false).
    void load_pattern(int lane, const Pattern2D& pat, bool center = true);

    // Set/query active mask for lane compaction.
    void set_lane_active(int lane, bool active);
    bool is_lane_active(int lane) const { return (active_mask & (1u << lane)) != 0; }

    // Advance all lanes by `gens` generations using best ISA in `cpu`.
    void step(const CompiledRule& rule, const CpuFeatures& cpu, int gens = 1);

    // Per-lane status bitmasks (bit l = lane l).
    uint8_t p2_stable_mask() const;
    uint8_t border_touched_mask(bool include_prev = true) const;
    uint8_t empty_mask() const;

    // Single-pass status evaluation across all 64 rows.
    void check_status(uint8_t& out_p2_stable, uint8_t& out_border_touched, uint8_t& out_empty) const;

    // Extract lane bitboards or bounding-box-normalized Pattern2D.
    void extract_lane(int lane, uint64_t out_rows[64]) const;
    void extract_lane_prev(int lane, uint64_t out_rows[64]) const;
    Pattern2D to_pattern(int lane, int* out_min_x = nullptr, int* out_min_y = nullptr) const;
};

// -----------------------------------------------------------------------------
// SparseTileGrid: Unbounded sparse grid of 32x32 tiles stored in a flat
// open-addressing Robin-Hood hash table with active-tile & p2-stable caching.
// -----------------------------------------------------------------------------
class SparseTileGrid {
public:
    static constexpr int kTileSize = 32;

    struct Tile {
        int32_t tx = 0;
        int32_t ty = 0;
        uint32_t phase_rows[2][32]{};
        int32_t nbr[8]{-1, -1, -1, -1, -1, -1, -1, -1};
        uint32_t nbr_epoch = 0;
        uint8_t stable_streak = 0;
        bool active = false;
        bool queued = false;
        uint16_t phase_pop[2]{};
    };

    struct PeriodInfo {
        bool periodic = false;
        int period = 0;
        int64_t dx = 0;
        int64_t dy = 0;
        bool empty = false;
        bool pathological = false;
    };

    explicit SparseTileGrid(const CompiledRule* rule = nullptr);

    void set_rule(const CompiledRule* rule) { rule_ = rule; }
    const CompiledRule* rule() const { return rule_; }

    void clear();
    void set_cell(int64_t x, int64_t y, bool alive);
    bool get_cell(int64_t x, int64_t y) const;

    void load_pattern(const Pattern2D& pat, int64_t offset_x = 0, int64_t offset_y = 0);
    void load_64x64(const uint64_t rows[64], int64_t offset_x = 0, int64_t offset_y = 0);

    // Extracts all live cells normalized to (0, 0) in (y, x) sorted order.
    Pattern2D to_pattern(int64_t* out_min_x = nullptr, int64_t* out_min_y = nullptr) const;

    uint64_t population() const;
    bool bounding_box(int64_t& min_x, int64_t& min_y, int64_t& max_x, int64_t& max_y) const;

    uint64_t generation() const { return gen_; }
    size_t active_tile_count() const { return active_tiles_.size(); }
    size_t total_tile_count() const { return tiles_.size(); }

    // Translation-invariant 64-bit hash of the live pattern relative to bounding box.
    uint64_t canonical_hash() const;

    void step(int gens = 1);
    void step(const CompiledRule& rule, int gens = 1);

    // Simulates until period/displacement detected or bounds exceeded.
    PeriodInfo detect_period_or_ship(const CompiledRule& rule,
                                     int max_period = 4096,
                                     int max_steps = 1048576);

    // Read-only access to internal tile array and hash lookup (for bitboard extractors).
    const std::vector<Tile>& tiles() const { return tiles_; }
    int32_t find_tile_index(int32_t tx, int32_t ty) const;

private:
    struct Bucket {
        uint64_t key = 0;
        uint32_t tile_idx = 0;
        uint32_t dist = 0;  // 0 == empty, >= 1 == probe distance + 1
    };

    const CompiledRule* rule_ = nullptr;
    uint64_t gen_ = 0;
    // Each phase also contains dormant tiles, which may have period two.
    uint64_t phase_population_[2]{};
    uint32_t struct_epoch_ = 1;
    bool edited_ = false;

    std::vector<Tile> tiles_;
    std::vector<Bucket> buckets_;
    size_t num_buckets_filled_ = 0;

    std::vector<uint32_t> active_tiles_;
    std::vector<uint32_t> next_active_tiles_;
    // Bits 0..7 wake neighbours, bit 8 keeps this tile active.
    std::vector<uint32_t> wake_;

    static uint64_t pack_key(int32_t tx, int32_t ty) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(tx)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(ty));
    }

    void rehash(size_t new_cap);
    uint32_t get_or_create_tile(int32_t tx, int32_t ty);
    void mark_active(uint32_t tile_idx);
    void mark_next_active(uint32_t tile_idx);
    uint32_t ensure_neighbor(uint32_t idx, int direction);
    void step_one(const CompiledRule& rule);
};

// -----------------------------------------------------------------------------
// Exact 1-Cell Moore Halo Separation (Chebyshev distance <= 2) +
// Pseudo-Object / Cleanly-Separable Still-Life & Oscillator Splitting
// -----------------------------------------------------------------------------
struct MooreComponent {
    Pattern2D pattern;
    int64_t min_x = 0;
    int64_t min_y = 0;
    int64_t max_x = 0;
    int64_t max_y = 0;
};

std::vector<MooreComponent> extract_moore_components(const SparseTileGrid& grid);
std::vector<MooreComponent> extract_moore_components(const uint64_t rows[64],
                                                     int64_t origin_x = 0,
                                                     int64_t origin_y = 0);
std::vector<MooreComponent> extract_moore_components(const Pattern2D& pat);

// Splits a Chebyshev<=2 component into truly independent sub-objects when
// its 3x3-adjacent (Chebyshev<=1) islands do not interact across the period.
std::vector<Pattern2D> split_pseudo_components(const Pattern2D& comp,
                                               const RuleSpec& rule,
                                               const CompiledRule* compiled = nullptr,
                                               int max_period = 1024);

}  // namespace golx
