#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define GOLX_ASH_HD __host__ __device__ __forceinline__
#else
#define GOLX_ASH_HD inline
#endif
namespace golx::cuda::detail {
// Compare in a common frame, without rotating a spaceship or wrapping its
// live cells from a different row. Call only with both tight boxes equal.
GOLX_ASH_HD uint64_t translated_row64(const uint64_t* original, int target_y, int dx, int dy) {
    const int sy = target_y - dy;
    if (sy < 0 || sy >= 64 || dx < -63 || dx > 63) return 0;
    return dx < 0 ? (original[sy] >> -dx) : (original[sy] << dx);
}
}  // namespace golx::cuda::detail
#undef GOLX_ASH_HD
