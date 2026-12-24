#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

#include "golx/common/types.hpp"

namespace golx::detail {

// GPU terminal grids already have row-major words and no outstanding phase.
// Classify their radius-two components directly instead of constructing 48x48
// simulation tiles, four temporary tile maps, and a second copy of the field.
class PackedSoupComponents {
    struct Front { int pos; uint64_t bits; };
    std::vector<uint64_t> remaining_, component_;
    std::vector<int> touched_;
    std::vector<Front> queue_;
    Pattern2D pattern_;

public:
    template <int Words, class Emit>
    void for_each(const uint64_t* rows, int min_y, int max_y, Emit emit) {
        static_assert(Words == 4 || Words == 8);
        constexpr int width = 64 * Words;
        if (max_y < min_y) return;
        const int height = max_y - min_y + 1;
        remaining_.assign(rows, rows + static_cast<size_t>(height) * Words);
        component_.assign(remaining_.size(), 0);

        auto enqueue = [&](int pos, uint64_t mask) {
            const uint64_t hit = remaining_[pos] & mask;
            if (!hit) return;
            remaining_[pos] ^= hit;
            if (!component_[pos]) touched_.push_back(pos);
            component_[pos] |= hit;
            queue_.push_back({pos, hit});
        };
        auto consume = [&](int pos, uint64_t seed) {
            touched_.clear();
            queue_.clear();
            enqueue(pos, seed);
            for (size_t i = 0; i < queue_.size(); ++i) {
                // Read a copy before enqueueing: the vector may grow.
                const auto [p, b] = queue_[i];
                const int y = p / Words, w = p % Words;
                const uint64_t in_word = b | (b << 1) | (b >> 1) | (b << 2) | (b >> 2);
                const uint64_t prev = (b << 62) | (b << 63);
                const uint64_t next = (b >> 62) | (b >> 63);
                const int lo = std::max(0, y - 2), hi = std::min(height - 1, y + 2);
                for (int yy = lo; yy <= hi; ++yy) {
                    const int q = yy * Words + w;
                    enqueue(q, in_word);
                    if (prev && w) enqueue(q - 1, prev);
                    if (next && w + 1 < Words) enqueue(q + 1, next);
                }
            }
            int x0 = width, y0 = height, x1 = -1, y1 = -1;
            for (int p : touched_) {
                const uint64_t b = component_[p];
                const int base = 64 * (p % Words), y = p / Words;
                x0 = std::min(x0, base + std::countr_zero(b));
                x1 = std::max(x1, base + 63 - std::countl_zero(b));
                y0 = std::min(y0, y);
                y1 = std::max(y1, y);
            }
            const int w = x1 - x0 + 1, h = y1 - y0 + 1;
            if (w <= 8 && h <= 8) {
                uint64_t bb = 0;
                for (int p : touched_) {
                    const int shift = 64 * (p % Words) - x0;
                    const uint64_t bits = component_[p];
                    const uint64_t aligned = shift < 0 ? bits >> -shift : bits << shift;
                    bb |= aligned << (8 * (p / Words - y0));
                    component_[p] = 0;
                }
                emit(x0, min_y + y0, w, h, bb, static_cast<const Pattern2D*>(nullptr));
            } else {
                pattern_.width = w; pattern_.height = h;
                pattern_.cells.clear(); pattern_.lh_states.clear();
                std::sort(touched_.begin(), touched_.end());
                for (int p : touched_) {
                    const int base = 64 * (p % Words) - x0, y = p / Words - y0;
                    uint64_t b = component_[p];
                    while (b) {
                        pattern_.cells.emplace_back(base + std::countr_zero(b), y);
                        b &= b - 1;
                    }
                    component_[p] = 0;
                }
                emit(x0, min_y + y0, w, h, 0, &pattern_);
            }
        };

        // Keep the exact old seed order (48x48 input tile, then row, then
        // column). This also preserves insertion order in the ash caches.
        for (int ty = min_y / 48; ty <= max_y / 48; ++ty) {
            for (int tx = 0; tx * 48 < width; ++tx) {
                const int x0 = tx * 48, x1 = std::min(width, x0 + 48) - 1;
                for (int y = std::max(min_y, ty * 48); y <= std::min(max_y, ty * 48 + 47); ++y) {
                    for (int w = x0 / 64; w <= x1 / 64; ++w) {
                        uint64_t mask = ~uint64_t(0);
                        if (w == x0 / 64) mask &= ~uint64_t(0) << (x0 & 63);
                        if (w == x1 / 64) mask &= ~uint64_t(0) >> (63 - (x1 & 63));
                        const int pos = (y - min_y) * Words + w;
                        while (uint64_t pending = remaining_[pos] & mask)
                            consume(pos, pending & (uint64_t(0) - pending));
                    }
                }
            }
        }
    }
};

}  // namespace golx::detail
