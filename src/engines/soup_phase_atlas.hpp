#pragma once

#include "golx/common/types.hpp"
#include "golx/rules/rule_ir.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>

namespace golx::detail::phase_atlas {

// Literal phase lookup only. The small integer key chooses a bucket; actual
// bits, bounding box and rule/symmetry equality, not the key, prove a hit.
struct Entry {
    std::uint64_t key;
    std::array<std::uint16_t, 12> rows;
    std::uint8_t width, height, code;
};

#include "soup_phase_atlas_data.inc"

inline std::uint64_t shape_key(unsigned w, unsigned h,
                               const std::array<std::uint16_t, 12>& rows) {
    std::uint64_t key = std::uint64_t(w) * 65537u + h;
    for (unsigned y = 0; y < h; ++y) key = key * 1099511628211ull + rows[y] + 1u;
    return key;
}

inline int find_in(const Entry* begin, const Entry* end, std::uint64_t key,
                   unsigned w, unsigned h, const std::array<std::uint16_t, 12>& rows) {
    const auto* it = std::lower_bound(begin, end, key,
        [](const Entry& e, std::uint64_t k) { return e.key < k; });
    for (; it != end && it->key == key; ++it)
        if (it->width == w && it->height == h && it->rows == rows) return it->code;
    return -1;
}

inline int lookup(const Pattern2D& p) {
    if (p.width < 1 || p.width > 12 || p.height < 1 || p.height > 12 ||
        p.cells.empty() || !p.lh_states.empty()) return -1;
    std::array<std::uint16_t, 12> rows{};
    for (auto [x, y] : p.cells) {
        if (unsigned(x) >= unsigned(p.width) || unsigned(y) >= unsigned(p.height)) return -1;
        const auto bit = std::uint16_t(1u << x);
        if (rows[y] & bit) return -1;
        rows[y] |= bit;
    }
    return find_in(std::begin(entries), std::end(entries), shape_key(p.width, p.height, rows),
                   p.width, p.height, rows);
}

inline bool supported(const RuleSpec& r) {
    static const RuleSpec reference = parse_rule("B3/S2-i34q");
    const auto& a = r.sym;
    const auto& b = reference.sym;
    return r.kind == reference.kind && r.lut == reference.lut &&
           a.is_totalistic == b.is_totalistic && a.is_isotropic == b.is_isotropic &&
           a.rot90 == b.rot90 && a.rot180 == b.rot180 && a.flip_h == b.flip_h &&
           a.flip_v == b.flip_v && a.flip_diag == b.flip_diag && a.flip_anti == b.flip_anti;
}

} // namespace golx::detail::phase_atlas
