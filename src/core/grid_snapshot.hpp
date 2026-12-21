#pragma once

#include "golx/core/bit_sim.hpp"

namespace golx::detail {

// to_pattern() returns the distinct live cells relative to the minimum
// coordinates. With equal cardinality, containment is an exact comparison.
// Only the saved state needs a sorted copy, even for moving objects.
struct GridSnapshot {
    uint64_t gen = 0;
    int64_t min_x = 0, min_y = 0;
    Pattern2D pattern;

    explicit GridSnapshot(const SparseTileGrid& grid) : gen(grid.generation()) {
        pattern = grid.to_pattern(&min_x, &min_y);
    }

    bool matches(const SparseTileGrid& grid, int64_t x0, int64_t y0, int64_t x1, int64_t y1) const {
        if (pattern.cells.size() != grid.population() ||
            x1 - x0 + 1 != pattern.width || y1 - y0 + 1 != pattern.height) {
            return false;
        }
        for (const auto& [x, y] : pattern.cells) {
            if (!grid.get_cell(x0 + x, y0 + y)) return false;
        }
        return true;
    }
};

}  // namespace golx::detail
