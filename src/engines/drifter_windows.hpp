#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "golx/rules/rule_compiler.hpp"

namespace golx::detail {

// Index the 3^9 valid neighbourhoods by three base-27 row digits.
// An impossible cell maps to the final conflict entry. Background
// forces are masked to unknown inputs once, before starting workers.
struct DrifterWindows {
    static constexpr unsigned count = 19683;
    static constexpr unsigned conflict = 1u << 18;
    std::vector<uint32_t> entries;

    void build(const TriRuleTables& tri) {
        entries.assign(count + 1, conflict);
        // For every may1 mask the only free may0 bits are the
        // unknown subset of may1. This enumerates exactly 3^9 inputs.
        for (unsigned m1 = 0; m1 < 512; ++m1) {
            for (unsigned unk = m1; ; unk = (unk - 1) & m1) {
                const unsigned m0 = (511u ^ m1) | unk;
                auto row = [&](int left, int mid, int right) {
                    auto bits = [&](unsigned m) {
                        return ((m >> left) & 1u) | (((m >> mid) & 1u) << 1) |
                               (((m >> right) & 1u) << 2);
                    };
                    return (bits(m1) << 3) | bits(m0);
                };
                const unsigned i = index(row(7, 6, 5), row(4, 8, 3), row(2, 1, 0));
                const uint64_t ac = tri.tri_ac[(m1 << 9) | m0];
                entries[i] = (unsigned(ac >> 44) & (conflict | unk | (unk << 9))) |
                             ((unsigned(ac) & 3u) << output_shift);
                if (unk == 0) break;
            }
        }
    }

    static constexpr unsigned output_shift = 19;

    unsigned read(unsigned top, unsigned mid, unsigned bot) const {
        return entries[index(top, mid, bot)];
    }

private:
    static unsigned index(unsigned top, unsigned mid, unsigned bot) {
        static constexpr auto weights = [] {
            std::array<std::array<unsigned, 64>, 3> lut{};
            for (unsigned i = 0; i < 64; ++i) {
                const unsigned m1 = i >> 3, m0 = i & 7;
                unsigned digit = 0;
                for (int k = 2; k >= 0; --k) {
                    digit = 3 * digit + ((m1 >> k) & 1u) + (((m1 & m0) >> k) & 1u);
                }
                for (unsigned j = 0, w = 1; j < 3; ++j, w *= 27) {
                    lut[j][i] = (m0 | m1) == 7 ? digit * w : count;
                }
            }
            return lut;
        }();
        return std::min(weights[0][top] + weights[1][mid] + weights[2][bot], count);
    }
};

}  // namespace golx::detail
