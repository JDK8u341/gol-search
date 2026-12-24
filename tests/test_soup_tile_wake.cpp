// Check every changed cell against a geometric two-generation dependency
// cone, including both sides of each word, warp and exterior boundary.
#include <array>
#include <cstdint>
#include <cstdio>

#include "../src/cuda/soup_tile_wake.hpp"

template <int Tiles>
bool check() {
    using namespace golx::cuda::detail;
    constexpr int dim = Tiles * 32;
    constexpr uint32_t domain = (1u << Tiles) - 1u;
    for (int y = 0; y < dim; ++y) {
        for (int x = 0; x < dim; ++x) {
            std::array<uint32_t, Tiles> expected{};
            for (int yy = y - 2; yy <= y + 2; ++yy) {
                if (yy < 0 || yy >= dim) continue;
                for (int xx = x - 2; xx <= x + 2; ++xx) {
                    if (xx >= 0 && xx < dim) expected[yy / 32] |= (1u << (xx / 32));
                }
            }
            const uint32_t columns = pair_column_wake(1u << (x % 32), 1u << (x / 32));
            std::array<uint32_t, Tiles> got{};
            const int ty = y / 32, lane = y % 32;
            if constexpr (Tiles <= 8) {
                std::array<uint32_t, Tiles> groups{};
                groups[ty] = pack_column_wake<Tiles>(columns, lane);
                for (int t = 0; t < Tiles; ++t)
                    got[t] = merge_column_wake<Tiles>(groups[t],
                        t ? groups[t - 1] : 0u, t + 1 < Tiles ? groups[t + 1] : 0u);
            } else {
                got[ty] = columns & domain;
                if (lane < 2 && ty) got[ty - 1] = columns & domain;
                if (lane >= 30 && ty + 1 < Tiles) got[ty + 1] = columns & domain;
            }
            if (got != expected) {
                std::fprintf(stderr, "%dx%d wake mismatch at (%d,%d)\n", dim, dim, x, y);
                return false;
            }
        }
    }
    return true;
}

int main() {
    return (check<4>() && check<8>() && check<16>()) ? 0 : 1;
}
