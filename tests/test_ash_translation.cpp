#include "../src/cuda/ash_translation.hpp"
#include <array>
#include <cstdint>
#include <random>

int main() {
    using golx::cuda::detail::translated_row64;
    std::mt19937_64 rng(62);
    std::array<uint64_t,64> original{};
    for (auto& r : original) r = rng();
    for (int dy = -63; dy <= 63; ++dy) for (int dx = -63; dx <= 63; ++dx) {
        for (int y = 0; y < 64; ++y) {
            uint64_t want = 0;
            const int sy = y - dy;
            if (sy >= 0 && sy < 64) {
                for (int x = 0; x < 64; ++x) {
                    const int sx = x - dx;
                    if (sx >= 0 && sx < 64 && ((original[sy] >> sx) & 1u)) want |= uint64_t(1) << x;
                }
            }
            if (translated_row64(original.data(), y, dx, dy) != want) return 1;
        }
    }
}
