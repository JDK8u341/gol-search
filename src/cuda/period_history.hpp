#pragma once

#include <cstdint>
#ifndef __CUDACC__
#include <bit>
#endif

namespace golx::cuda::detail {

// Each bit names one of the last 32 slots. The index only prefilters the
// candidates. For a match we always compare both hash halves and population.
// Initialise buckets and h0 once per block. After that one thread owns the
// entire history, including insertions, wraparound and the candidate period.
struct PeriodHistory {
    uint64_t h0[32], h1[32];
    uint32_t population[32], buckets[128];

#ifdef __CUDACC__
    __device__ __forceinline__
#endif
    bool append(uint64_t a, uint64_t b, uint32_t pop, int& count, int& candidate) {
        const int slot = count & 31;
        const uint32_t mask = 1u << slot;
        const unsigned key = static_cast<unsigned>(a) & 127u;
        const unsigned old_key = static_cast<unsigned>(h0[slot]) & 127u;
        auto matches = [&](int i) {
            return h0[i] == a && h1[i] == b && population[i] == pop;
        };
        const bool found = candidate > 0 && candidate <= count &&
                           matches((count - candidate) & 31);
        if (!found) {
            candidate = 0;
            const uint32_t slots = buckets[key];
            // Rotate so that the most recent entry occupies bit 31. Ignore
            // slots older than the current soup or the latest ship removal.
#ifdef __CUDACC__
            uint32_t pending = __funnelshift_r(slots, slots, slot);
#else
            uint32_t pending = std::rotr(slots, slot);
#endif
            while (pending) {
#ifdef __CUDACC__
                const int d = __clz(pending) + 1;
#else
                const int d = std::countl_zero(pending) + 1;
#endif
                if (d > count) break;
                if (matches((count - d) & 31)) {
                    candidate = d;
                    break;
                }
                pending &= ~(1u << (32 - d));
            }
        }
        buckets[old_key] &= ~mask;
        buckets[key] |= mask;
        h0[slot] = a;
        h1[slot] = b;
        population[slot] = pop;
        ++count;
        return found;
    }
};

}  // namespace golx::cuda::detail
