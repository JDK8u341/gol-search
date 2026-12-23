#pragma once

// Count columns of three bits before shifting their bit-sliced sums. The
// inclusive nine-cell total is three, or four with the centre set, exactly
// B3/S23 on the eight neighbours. Inactive words retain their old phase.
namespace golx::cuda::detail {

template <int W>
__device__ __forceinline__ void vertical_life_masked(const uint32_t (&north)[W],
                                                     const uint32_t (&center)[W],
                                                     const uint32_t (&south)[W],
                                                     uint32_t (&out)[W], uint32_t active) {
    uint32_t sums[W], carry[W];
    #pragma unroll
    for (int i = 0; i < W; ++i) {
        sums[i] = lop3<0x96>(north[i], center[i], south[i]);
        carry[i] = lop3<0xE8>(north[i], center[i], south[i]);
    }
    #pragma unroll
    for (int i = 0; i < W; ++i) {
        if ((active & (1u << i)) == 0u) continue;
        const uint32_t x = sums[i], h = carry[i];
        const uint32_t l = i ? __funnelshift_l(sums[i - 1], x, 1) : x << 1;
        const uint32_t r = i + 1 < W ? __funnelshift_r(x, sums[i + 1], 1) : x >> 1;
        const uint32_t hl = i ? __funnelshift_l(carry[i - 1], h, 1) : h << 1;
        const uint32_t hr = i + 1 < W ? __funnelshift_r(h, carry[i + 1], 1) : h >> 1;
        out[i] = eval_b3s23_from_hshc(center[i], l, x, r, hl, h, hr);
    }
}

template <int W>
__device__ __forceinline__ void vertical_life(const uint32_t (&north)[W],
                                              const uint32_t (&center)[W],
                                              const uint32_t (&south)[W], uint32_t (&out)[W]) {
    vertical_life_masked(north, center, south, out, (1u << W) - 1u);
}

__device__ __forceinline__ uint2 vertical_life64(uint2 n, uint2 c, uint2 s) {
    const uint32_t north[2] = {n.x, n.y}, center[2] = {c.x, c.y}, south[2] = {s.x, s.y};
    uint32_t out[2];
    vertical_life(north, center, south, out);
    return make_uint2(out[0], out[1]);
}

__device__ __forceinline__ void vertical_life256(uint4 nl, uint4 nh, uint4 cl, uint4 ch,
                                                uint4 sl, uint4 sh, uint4& lo, uint4& hi, uint32_t columns) {
    const uint32_t north[8] = {nl.x, nl.y, nl.z, nl.w, nh.x, nh.y, nh.z, nh.w};
    const uint32_t center[8] = {cl.x, cl.y, cl.z, cl.w, ch.x, ch.y, ch.z, ch.w};
    const uint32_t south[8] = {sl.x, sl.y, sl.z, sl.w, sh.x, sh.y, sh.z, sh.w};
    uint32_t out[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    vertical_life_masked(north, center, south, out, columns);
    lo = make_uint4(out[0], out[1], out[2], out[3]);
    hi = make_uint4(out[4], out[5], out[6], out[7]);
}

}  // namespace golx::cuda::detail
