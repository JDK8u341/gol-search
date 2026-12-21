#pragma once

#include "golx/cuda/gpu_rule_plan.hpp"

namespace golx::cuda::detail {

// The seed is the leftmost live cell of the first row. The next two
// columns on that row and the five nearest columns on each of the next
// two rows are all within Moore distance two of the seed. Their 12 bits
// must agree with the ship even when unrelated objects are nearby.
struct DeviceShipTable : GpuShipPeelTable {
    uint8_t first[4096], next[kMaxEntries], anchor[kMaxEntries];
    // High 16 bits: cells that must be checked. Low 16 bits: expected row.
    uint32_t stencil[kMaxEntries][10];
};
static_assert(std::is_trivially_copyable_v<DeviceShipTable>);
static_assert(GpuShipPeelTable::kMaxEntries <= 255);

#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned ship_key(uint32_t top, uint32_t mid, uint32_t low) {
    return ((top >> 8) & 3u) | (((mid >> 5) & 31u) << 2) | (((low >> 5) & 31u) << 7);
}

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
        auto dilate = [](uint32_t row) {
            return (row >> 2) | (row >> 1) | row | (row << 1) | (row << 2);
        };
        uint32_t reached[10]{};
        reached[2] = 1u << 7;
        for (int step = 0; step < 6; ++step) {
            uint32_t grown[10]{};
            for (int y = 2; y < 8; ++y) {
                grown[y] = rows[y] & dilate(reached[y - 2] | reached[y - 1] |
                                           reached[y] | reached[y + 1] | reached[y + 2]);
            }
            for (int y = 2; y < 8; ++y) reached[y] = grown[y];
        }
        bool connected = true;
        for (int y = 2; y < 8; ++y) connected &= rows[y] == reached[y];
        if (!connected) continue;

        // A 6x6 ship and its two-cell halo fit in the original 16x10
        // window for every possible anchor. The union of local halos
        // leaves space for nearby, unrelated ash.
        for (int y = 2; y < 8; ++y) {
            out.stencil[i][y] |= rows[y];
            const uint32_t mask = dilate(rows[y]) << 16;
            for (int r = y - 2; r <= y + 2; ++r) out.stencil[i][r] |= mask;
        }
        const unsigned key = ship_key(rows[2], rows[3], rows[4]);
        out.anchor[i] = static_cast<uint8_t>(anchor);
        out.next[i] = out.first[key];
        out.first[key] = static_cast<uint8_t>(i + 1);
    }
    return out;
}

template<class ReadRow>
#ifdef __CUDACC__
__device__ __forceinline__
#endif
int match_ship_window(const DeviceShipTable& ships, ReadRow row) {
    const unsigned key = ship_key(row(2), row(3), row(4));
    for (int slot = ships.first[key]; slot; slot = ships.next[slot - 1]) {
        const int i = slot - 1;
        unsigned diff = 0;
#ifdef __CUDACC__
        #pragma unroll
#endif
        for (int r = 0; r < 10; ++r) {
            const uint32_t test = ships.stencil[i][r];
            diff |= (row(r) ^ test) & (test >> 16);
        }
        if (!diff) return i;
    }
    return -1;
}

}  // namespace golx::cuda::detail
