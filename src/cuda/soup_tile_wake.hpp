#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define GOLX_SOUP_HD __host__ __device__
#else
#define GOLX_SOUP_HD
#endif

namespace golx::cuda::detail {

// A difference in an even phase can affect the next even phase at Chebyshev
// distance at most two. The open exterior of the board is discarded by the
// consumer's word-count mask.
GOLX_SOUP_HD constexpr uint32_t pair_column_wake(uint32_t diff, uint32_t word_bit) {
    return (diff ? word_bit : 0u) |
           ((diff & 3u) ? word_bit >> 1 : 0u) |
           ((diff & 0xc0000000u) ? word_bit << 1 : 0u);
}

// Pack the three strips of a register-resident board for one warp OR.
// OR distributes over both horizontal and vertical expansion.
template <unsigned Words>
GOLX_SOUP_HD constexpr uint32_t pack_column_wake(uint32_t columns, unsigned lane) {
    static_assert(Words > 0 && 3 * Words <= 32);
    const uint32_t c = columns & ((1u << Words) - 1u);
    return c | (lane < 2 ? c << Words : 0u) | (lane >= 30 ? c << (2 * Words) : 0u);
}

template <unsigned Words>
GOLX_SOUP_HD constexpr uint32_t merge_column_wake(uint32_t own, uint32_t north, uint32_t south) {
    return (own | (north >> (2 * Words)) | (south >> Words)) & ((1u << Words) - 1u);
}

}  // namespace golx::cuda::detail

#undef GOLX_SOUP_HD
