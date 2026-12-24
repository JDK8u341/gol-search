// Build eight spatial transforms independently. The identity-only encoder
// remains the general scalar implementation, including its long-gap rules.
#include "golx/core/apgcode.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>

using namespace golx;

bool agrees(const Pattern2D& pattern) {
    RuleSymmetry identity{}, dihedral{};
    dihedral.is_isotropic = true;
    const auto got = encode_wechsler(pattern, dihedral);
    std::string best;
    for (int t = 0; t < 8; ++t) {
        Pattern2D p;
        for (auto [x, y] : pattern.cells) {
            if (t & 4) std::swap(x, y);
            if (t & 2) x = -x;
            if (t & 1) y = -y;
            p.cells.emplace_back(x, y);
        }
        auto s = encode_wechsler(p, identity);
        if (best.empty() || s.size() < best.size() || (s.size() == best.size() && s < best)) best = s;
    }
    if (best == got) return true;
    std::fprintf(stderr, "shortlex expected %s, got %s\n", best.c_str(), got.c_str());
    return false;
}

int main() {
    for (int width = 1; width <= 64; ++width) {
        for (int y : {0, 1, 4, 5, 16, 63}) {
            Pattern2D p;
            p.cells = {{-3, 0}, {width - 4, y}, {width - 4, y}};
            if (!agrees(p)) return 1;
            p.cells.emplace_back(width - 4, 0);
            if (!agrees(p)) return 1;
        }
    }
    std::mt19937 rng(5387);
    for (int i = 0; i < 600; ++i) {
        const int w = 1 + rng() % 64, h = 1 + rng() % 64;
        const int denominator = 1 + rng() % 41;
        Pattern2D p;
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
            if (rng() % denominator == 0) p.cells.emplace_back(x - 30, y + 4);
        }
        if (!agrees(p)) return 1;
    }
}
