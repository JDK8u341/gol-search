#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define GOLX_COL_HD __host__ __device__ __forceinline__
#else
#define GOLX_COL_HD inline
#endif

namespace golx::cuda::detail {
#ifdef __CUDACC__
__device__ __forceinline__ uint32_t eval_b3s23_from_hshc(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
#endif
GOLX_COL_HD uint32_t col_right1(uint32_t a, uint32_t b) {
#ifdef __CUDA_ARCH__
    return __funnelshift_r(a, b, 1);
#else
    return (a >> 1) | (b << 31);
#endif
}
GOLX_COL_HD uint32_t col_left1(uint32_t a, uint32_t b) {
#ifdef __CUDA_ARCH__
    return __funnelshift_l(a, b, 1);
#else
    return (b << 1) | (a >> 31);
#endif
}

// The rule selector has verified all 512 entries: this is Life with both
// the opposite-edge 2i and the chiral-pair 4q outcomes flipped for live
// centres only. Everything here is an exact per-word Boolean operation.
template<int W>
GOLX_COL_HD void center_orbit_columns(const uint32_t* n, const uint32_t* c,
                                      const uint32_t* s, uint32_t* out,
                                      uint32_t active) {
    uint32_t par[W], sum[W], hi[W];
#pragma unroll
    for (int i = 0; i < W; ++i) {
        par[i] = n[i] ^ s[i];
        sum[i] = par[i] ^ c[i];
        hi[i] = (n[i] & s[i]) | (par[i] & c[i]);
    }
#pragma unroll
    for (int i = 0; i < W; ++i) {
        if (!(active & (1u << i))) continue;
        const uint32_t sl = col_left1(i ? sum[i-1] : 0u, sum[i]);
        const uint32_t sr = col_right1(sum[i], i+1 < W ? sum[i+1] : 0u);
        const uint32_t hl = col_left1(i ? hi[i-1] : 0u, hi[i]);
        const uint32_t hr = col_right1(hi[i], i+1 < W ? hi[i+1] : 0u);
#ifdef __CUDA_ARCH__
        const uint32_t life = eval_b3s23_from_hshc(c[i], sl, sum[i], sr, hl, hi[i], hr);
#else
        const uint32_t b0 = sl ^ sum[i] ^ sr;
        const uint32_t ma = (sl & sr) | ((sl ^ sr) & sum[i]);
        const uint32_t mb = hl ^ hi[i] ^ hr;
        const uint32_t mc = (hl & hr) | ((hl ^ hr) & hi[i]);
        const uint32_t eq1 = ~mc & (mb ^ ma);
        const uint32_t eq2 = (~mc & mb & ma) | (mc & ~(mb | ma));
        const uint32_t life = (b0 & eq1) | (~b0 & eq2 & c[i]);
#endif
        const uint32_t e = col_right1(c[i], i+1 < W ? c[i+1] : 0u);
        const uint32_t w = col_left1(i ? c[i-1] : 0u, c[i]);
        const uint32_t ne = col_right1(n[i], i+1 < W ? n[i+1] : 0u);
        const uint32_t nw = col_left1(i ? n[i-1] : 0u, n[i]);
        const uint32_t ep = col_right1(par[i], i+1 < W ? par[i+1] : 0u);
        const uint32_t wp = col_left1(i ? par[i-1] : 0u, par[i]);
        const uint32_t h = e ^ w, cross = n[i] ^ e;
        // Zero corner bits iff both outer columns have zero top and parity.
        const uint32_t two_i = cross & ~(par[i] | h | nw | ne | ep | wp);
        // Both diagonal columns have odd parity, with opposite top bits;
        // which diagonal is live must agree with the adjacent-edge orientation.
        const uint32_t four_q = par[i] & h & ep & wp & (ne ^ nw) & ~(nw ^ cross);
        out[i] = life ^ (c[i] & (two_i | four_q));
    }
}
}  // namespace golx::cuda::detail
#undef GOLX_COL_HD
