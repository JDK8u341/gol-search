#pragma once

#include "golx/cuda/gpu_rule_plan.hpp"

namespace golx::cuda::detail {

// The anchor is the leftmost live cell in the first row. The next two
// columns on that row and the five nearest columns on each of the next
// two rows are all within Moore distance two of the anchor. Their 12 bits
// must match the object even when unrelated objects are nearby.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr unsigned shape_key(uint32_t top, uint32_t mid, uint32_t low) {
    return ((top >> 8) & 3u) | (((mid >> 5) & 31u) << 2) | (((low >> 5) & 31u) << 7);
}

constexpr uint32_t widen(uint32_t row) {
    return (row >> 2) | (row >> 1) | row | (row << 1) | (row << 2);
}

template<int Capacity, int Size>
struct ShapeIndex {
    static_assert(Capacity <= 255 && Size <= 6);
    uint8_t first[4096], next[Capacity], anchor[Capacity];
    // High 16 bits hold the cells to check. Low 16 bits hold the expected row.
    uint32_t stencil[Capacity][Size + 4];

    // The 16-bit window has enough room for any anchor position and its
    // two-cell halo. The union of local halos leaves space for unrelated ash.
    constexpr void add(int i, unsigned x, const uint32_t (&rows)[Size + 4]) {
        for (int y = 2; y < Size + 2; ++y) {
            stencil[i][y] |= rows[y];
            const uint32_t mask = widen(rows[y]) << 16;
            for (int r = y - 2; r <= y + 2; ++r) stencil[i][r] |= mask;
        }
        const unsigned key = shape_key(rows[2], rows[3], rows[4]);
        anchor[i] = static_cast<uint8_t>(x);
        next[i] = first[key];
        first[key] = static_cast<uint8_t>(i + 1);
    }

    template<class ReadRow>
#ifdef __CUDACC__
    __device__ __forceinline__
#endif
    int match(ReadRow row) const {
        const unsigned key = shape_key(row(2), row(3), row(4));
        for (int slot = first[key]; slot; slot = next[slot - 1]) {
            const int i = slot - 1;
            unsigned diff = 0;
#ifdef __CUDACC__
            #pragma unroll
#endif
            for (int r = 0; r < Size + 4; ++r) {
                const uint32_t test = stencil[i][r];
                diff |= (row(r) ^ test) & (test >> 16);
            }
            if (!diff) return i;
        }
        return -1;
    }
};

struct DeviceShipTable : GpuShipPeelTable {
    ShapeIndex<kMaxEntries, 6> index;
};
static_assert(std::is_trivially_copyable_v<DeviceShipTable>);

inline DeviceShipTable make_device_ships(const GpuShipPeelTable* ships) {
    DeviceShipTable out{};
    if (!ships || ships->num_entries > GpuShipPeelTable::kMaxEntries) return out;
    static_cast<GpuShipPeelTable&>(out) = *ships;
    // One-based links, in original order for duplicate or colliding entries.
    for (int i = int(ships->num_entries) - 1; i >= 0; --i) {
        const auto& e = ships->entries[i];
        if (!e.w || !e.h || e.w > 6 || e.h > 6 || !(e.bb & 255u)) continue;
        unsigned anchor = 0;
        while (((e.bb >> anchor) & 1u) == 0u) ++anchor;
        uint32_t rows[10]{}, cols = 0;
        for (int y = 0; y < e.h; ++y) {
            const unsigned row = unsigned(e.bb >> (8 * y)) & 255u;
            rows[y + 2] = row << (7 - anchor);
            cols |= row;
        }
        if (!(cols & 1u) || (cols >> (e.w - 1)) != 1u || !rows[e.h + 1] ||
            (e.bb >> (8 * e.h)) != 0) continue;

        // Retain the old six expansion rounds for caller-supplied tables.
        // They are now run once per shape rather than once per candidate.
        uint32_t reached[10]{};
        reached[2] = 1u << 7;
        for (int step = 0; step < 6; ++step) {
            uint32_t grown[10]{};
            for (int y = 2; y < 8; ++y) {
                grown[y] = rows[y] & widen(reached[y - 2] | reached[y - 1] |
                                           reached[y] | reached[y + 1] | reached[y + 2]);
            }
            for (int y = 2; y < 8; ++y) reached[y] = grown[y];
        }
        bool connected = true;
        for (int y = 2; y < 8; ++y) connected &= rows[y] == reached[y];
        if (!connected) continue;

        out.index.add(i, anchor, rows);
    }
    return out;
}

// Masks are row-major 4x4 patterns with the IDs used by GpuAshStripPlan.
struct AshTable {
    struct Pattern { uint16_t bits; uint8_t id; };
    static constexpr int count = 17;
    Pattern patterns[count];
    ShapeIndex<count, 4> index;
};

constexpr AshTable make_ash_table() {
    AshTable table{{
        {0x0033, 0},                         // block
        {0x0007, 1}, {0x0111, 1},            // blinker
        {0x0696, 2}, {0x2552, 2},            // beehive
        {0x4A96, 3}, {0x2596, 3}, {0x69A4, 3}, {0x6952, 3},  // loaf
        {0x0253, 4}, {0x0256, 4}, {0x0352, 4}, {0x0652, 4},  // boat
        {0x0252, 5},                         // tub
        {0x0653, 6}, {0x0356, 6},            // ship
        {0x6996, 7}                          // pond
    }, {}};
    for (int i = 0; i < AshTable::count; ++i) {
        const unsigned bits = table.patterns[i].bits;
        unsigned x = 0;
        while (((bits >> x) & 1u) == 0u) ++x;
        uint32_t rows[8]{};
        for (int y = 0; y < 4; ++y) rows[y + 2] = ((bits >> (4 * y)) & 15u) << (7 - x);
        table.index.add(i, x, rows);
    }
    return table;
}

}  // namespace golx::cuda::detail
