#pragma once

#include "golx/core/apgcode.hpp"
#include "golx/rules/rule_compiler.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

// This bounded exhaustive construction takes a rule as its only input; it
// never consumes soup seeds, benchmark outputs, APG catalogs, or user data.
namespace golx::phase_enumeration {

using Shape = std::vector<std::uint64_t>; // normalized binary rows
using Codes = std::map<Shape, std::string>;
struct Evidence { unsigned starts = 0, cycles = 0; };

inline int width(const Shape& p) {
    std::uint64_t cols = 0;
    for (auto row : p) cols |= row;
    return 64 - std::countl_zero(cols);
}

inline bool connected2(Shape todo) {
    std::vector<std::pair<int, int>> search;
    search.emplace_back(std::countr_zero(todo[0]), 0);
    todo[0] &= todo[0] - 1;
    for (std::size_t j = 0; j < search.size(); ++j) {
        const auto [x, y] = search[j];
        std::uint64_t m = 1ull << x;
        m |= m >> 1 | m << 1; m |= m >> 1 | m << 1;
        for (int yy = std::max(y - 2, 0); yy <= std::min(y + 2, int(todo.size()) - 1); ++yy) {
            auto bits = todo[yy] & m; todo[yy] &= ~bits;
            while (bits) {
                search.emplace_back(std::countr_zero(bits), yy);
                bits &= bits - 1;
            }
        }
    }
    return std::all_of(todo.begin(), todo.end(), [](auto row) { return !row; });
}

inline Pattern2D pattern(const Shape& r) {
    Pattern2D p;
    p.width = width(r); p.height = int(r.size());
    for (int y = 0; y < p.height; ++y) {
        auto v = r[y];
        while (v) { p.cells.emplace_back(std::countr_zero(v), y); v &= v - 1; }
    }
    return p;
}

// Both planes include eight blank rows/columns before the shape. Therefore
// each one-generation update is a literal unbounded step while the next
// normalized shape fits 48x48, even for moving/recentering motifs.
inline Shape step(const Shape& r, const CompiledRule& compiled) {
    alignas(64) std::array<std::uint64_t, 64> a{}, b{};
    for (std::size_t y = 0; y < r.size(); ++y) a[y + 8] = r[y] << 8;
    compiled.step_64x64(a.data(), b.data());
    std::uint64_t cols = 0;
    int lo = 64, hi = -1;
    for (int y = 0; y < 64; ++y) if (b[y]) {
        cols |= b[y]; lo = std::min(lo, y); hi = y;
    }
    if (!cols || hi - lo >= 48) return {};
    const int left = std::countr_zero(cols);
    if (64 - std::countl_zero(cols) - left > 48) return {};
    Shape n;
    for (int y = lo; y <= hi; ++y) n.push_back(b[y] >> left);
    return n;
}

inline Codes enumerate(const CompiledRule& cr, Evidence& e) {
    Codes result;
    if (cr.spec().lut[0]) return result; // quiescent background required
    for (int h = 1; h <= 10; ++h) for (int w = 1; w * h <= 10; ++w) {
        for (unsigned mask = 1; mask < (1u << (w * h)); ++mask) {
            Shape initial; std::uint64_t cols = 0;
            for (int y = 0; y < h; ++y) {
                auto row = (mask >> (y * w)) & ((1u << w) - 1);
                initial.push_back(row); cols |= row;
            }
            if (!initial.front() || !initial.back() || !(cols & 1) || !(cols >> (w - 1)) ||
                !connected2(initial)) continue;
            ++e.starts;
            if (result.count(initial)) continue;
            std::vector<Shape> phases{initial};
            for (int t = 1; t <= 160; ++t) {
                auto n = step(phases.back(), cr);
                if (n.empty()) break;
                if (n == initial) {
                    ++e.cycles;
                    for (const auto& p : phases) {
                        if (p.size() > 12 || width(p) > 12 || result.count(p)) continue;
                        // Canonicalize THIS complete literal input normally.
                        // No assumption about APG of an oscillator fragment.
                        const auto code = encode_apgcode(pattern(p), cr, 4096);
                        if (code != "PATHOLOGICAL") result.emplace(p, code);
                    }
                    break;
                }
                if (std::find(phases.begin(), phases.end(), n) != phases.end()) break;
                phases.push_back(std::move(n));
            }
        }
    }
    return result;
}

} // namespace golx::phase_enumeration
