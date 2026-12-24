#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define GOLX_RAY_SLACK_HD __host__ __device__ __forceinline__
#else
#define GOLX_RAY_SLACK_HD inline
#endif

namespace golx::cuda::detail {
// Signed Chebyshev separation from the forbidden prefix/suffix rectangle
// (half-plane for an orthogonal ship), for one NONEMPTY row. gap<=0 matches
// the original kSep==10 predicate exactly. max(xgap,ygap) is exact here:
// y is fixed across a row and the nearest x is one of its two extremal bits.
template<class Ship>
GOLX_RAY_SLACK_HD int peeled_ray_row_gap(int y, int lo, int hi, const Ship& p, int gen) {
    const int dt = gen - p.gen_peeled;
    const int steps = p.period==4 ? dt/4 : dt/static_cast<int>(p.period);
    const int x = static_cast<int>(p.x0) + steps*static_cast<int>(p.dx);
    const int sy = static_cast<int>(p.y0) + steps*static_cast<int>(p.dy);
    const int gx=p.dx>0 ? x-9-hi : lo-(x+static_cast<int>(p.w)-1+9);
    const int gy=p.dy>0 ? sy-9-y : y-(sy+static_cast<int>(p.h)-1+9);
    return p.dx==0 ? gy : (p.dy==0 ? gx : (gx>gy?gx:gy));
}
// A radius-one quiescent automaton can spread at most one cell per
// generation. The forbidden set of a monotonically outward track only
// shrinks. Every sampled future time d<gap is therefore certainly clear.
GOLX_RAY_SLACK_HD int safe_four_checks(int gap) {
    return gap<=0 ? -1 : (gap>=33 ? 8 : ((gap-1)/4));
}
}
#undef GOLX_RAY_SLACK_HD
