#include "golx/cuda/soup_cuda.hpp"
#include "soup_pipeline_topology.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

#include "golx/common/hashsoup.hpp"
#include "gpu_kernels_common.cuh"
#include "stream_parking.cuh"
#ifdef GOLX_HAS_RESIDENT24
#include "resident24/producer_prefix.hpp"
#endif
#include "soup_vertical_life.cuh"
#include "soup_tile_wake.hpp"
#include "ash_translation.hpp"
#include "soup_ray_slack.hpp"
#include "period_history.hpp"
#include "orbit_fleet64.hpp"
#include <cstdlib>

namespace golx::cuda {
namespace {

__constant__ detail::DeviceRulePlan c_soup_plan{};
__constant__ detail::DeviceShipTable c_soup_ships{};
__constant__ detail::AshTable c_soup_ash = detail::make_ash_table();

// A pair of generations has radius two. If the inputs match the preceding
// even phase over all 32 rows plus a two-row halo, both outputs can be
// reused. Keep bits 0..3 for the existing block status and bit 4 as padding
// so even warp zero can signal its (nonexistent) northern neighbour.
__device__ __forceinline__ uint32_t pair_change_flags(uint32_t changed, unsigned warp) {
    const uint32_t wake = ((changed & 3u) != 0u) | ((changed != 0u) << 1) |
                          (((changed & 0xc0000000u) != 0u) << 2);
    return ((changed != 0u) ? 2u : 0u) | (wake << (4u + warp));
}


// =============================================================================
// Device Data Structures & Helpers
// =============================================================================

struct alignas(8) StageBMeta {
    uint32_t local_idx;
    int32_t gen;
};

struct alignas(16) BatchCounters {
    uint32_t empty_stage_a;
    uint32_t empty_maxgen_a;
    uint32_t empty_stage_b;
    uint32_t n_a_items;
    uint32_t n_a_u64;
    uint32_t n_b_in;
    uint32_t n_b_items;
    uint32_t n_b_u128;
    uint32_t n_b2_in;
    uint32_t n_b2_items;
    uint32_t n_b2_u256;
    uint32_t n_b3_in;
    uint32_t n_b3_items;
    uint32_t n_b3_u512;
    uint32_t n_peeled_out;
    uint32_t next_b;
    uint32_t next_b2;
    uint32_t next_b3;
    uint32_t ash_counts[GpuAshStripPlan::kNumShapes];
    uint32_t ship_counts[GpuShipPeelTable::kMaxClasses];
    uint32_t n_sparse48;
};

// A Stage-A promotion still counts as a Stage-B job. Only complete,
// non-sampled, permanently separated catalogue fleets can be published here.
// Every successful match covers one entire radius-two-connected component.
__global__ void fleet64_kernel(const uint64_t* __restrict__ inputs,
                               StageBMeta* __restrict__ meta,uint64_t base,
                               uint64_t samples,BatchCounters* __restrict__ counts,
                               const detail::FleetTable* __restrict__ fleet) {
    constexpr unsigned mask=0xffffffffu;
    const unsigned id=blockIdx.x*4u+threadIdx.x/32u;
    if(id>=counts->n_b_in || base+meta[id].local_idx<samples)return;
    const int lane=int(threadIdx.x&31u),warp=int(threadIdx.x>>5);
    const uint64_t* src=inputs+size_t(id)*64u;
    __shared__ uint64_t planes[4][64];
    __shared__ unsigned actors[4][32];
    uint64_t* board=planes[warp];unsigned* list=actors[warp];
    const uint64_t u=src[lane],v=src[lane+32];
    int population=__popcll(u)+__popcll(v);
    for(int d=16;d;d>>=1)population+=__shfl_xor_sync(mask,population,d);
    if(!population||population>64)return;
    board[lane]=u;board[lane+32]=v;__syncwarp(mask);
    auto row=[&](int y){return y>=0&&y<64?board[y]:0ull;};
    int placed=0,covered=0;
    #pragma unroll
    for(int half=0;half<2;++half){
        const int y=lane+32*half;
        const uint64_t r=half?v:u;
        uint64_t cand=r&~(r<<1)&~(r<<2)&~detail::fleet_widen(row(y-1)|row(y-2));
        while(__any_sync(mask,cand!=0ull)){
            int fi=-1,ax=0;
            if(cand){
                const int sx=__ffsll(static_cast<long long>(cand))-1;cand&=cand-1;
                fi=fleet->index.match([&](int j){return detail::fleet_window(row(y+j-2),sx);});
                if(fi>=0)ax=sx-fleet->index.anchor[fi];
            }
            const unsigned has=__ballot_sync(mask,fi>=0); const int n=__popc(has);
            if(placed+n>32)return;
            if(fi>=0){
                const int offset=__popc(has&((1u<<lane)-1));
                list[placed+offset]=unsigned(ax)|(unsigned(y)<<6)|(unsigned(fi)<<12);
                covered+=fleet->items[fi].pop;
            }
            placed+=n;
        }
    }
    __syncwarp(mask);
    for(int d=16;d;d>>=1)covered+=__shfl_xor_sync(mask,covered,d);
    if(covered!=population)return;
    unsigned category=0;
    bool ok=true;
    if(lane<placed){
        const unsigned a=list[lane];const auto o=fleet->items[a>>12];category=o.category;
        for(int j=0;j<lane;++j){
            const unsigned b=list[j];
            if(!detail::fleet_separate(o,int(a&63),int(a>>6&63),fleet->items[b>>12],
                                       int(b&63),int(b>>6&63))){ok=false;break;}
        }
    }
    if(!__all_sync(mask,ok))return;
    if(lane<placed){
        if(category<GpuAshStripPlan::kNumShapes)atomicAdd(&counts->ash_counts[category],1u);
        else atomicAdd(&counts->ship_counts[category-GpuAshStripPlan::kNumShapes],1u);
    }
    if(!lane){atomicAdd(&counts->empty_stage_b,1u);meta[id].gen=-1;}
}

static constexpr uint32_t kMaxPeeledShips = 24u;
static constexpr uint32_t kMaxCandShips = 8u;
static constexpr uint32_t kMaxB3WorkBlocks = 128u;

struct GpuSeedOut {
    int32_t width;
    int32_t height;
    uint32_t rows[32];
};

struct PeeledSoupShip {
    int16_t x0;
    int16_t y0;
    int8_t dx;
    int8_t dy;
    uint8_t w;
    uint8_t h;
    uint8_t period;
    uint8_t ship_class;
    int32_t gen_peeled;
};

struct alignas(8) B2PeeledCarry {
    uint32_t orig_b_idx;
    uint32_t n_peeled;
    PeeledSoupShip ships[kMaxPeeledShips];
};

struct CandSoupShip {
    int16_t x0;
    int16_t y0;
    int8_t dx;
    int8_t dy;
    uint8_t w;
    uint8_t h;
    uint8_t period;
    uint8_t ship_class;
    uint32_t rows6[6];
};

__device__ __forceinline__ uint32_t eval_fast_word(const GpuRulePlan& plan,
                                                   uint32_t se, uint32_t s, uint32_t sw,
                                                   uint32_t e,  uint32_t w,
                                                   uint32_t ne, uint32_t n, uint32_t nw,
                                                   uint32_t c) {
    if (plan.tier == GpuRuleTier::B3S23Fast) {
        return detail::eval_b3s23_word(se, s, sw, e, w, ne, n, nw, c);
    }
    if (plan.tier == GpuRuleTier::TotalisticBS) {
        return detail::eval_totalistic_word(plan.birth_mask, plan.surv_mask,
                                            se, s, sw, e, w, ne, n, nw, c);
    }
    return detail::eval_lut512_word(plan.lut_words, se, s, sw, e, w, ne, n, nw, c);
}

__device__ __forceinline__ uint2 eval_fast_row64(const GpuRulePlan& plan,
                                                 uint2 rn, uint2 rc, uint2 rs) {
    uint2 out;
    out.x = eval_fast_word(
        plan,
        __funnelshift_r(rs.x, rs.y, 1), rs.x, rs.x << 1,
        __funnelshift_r(rc.x, rc.y, 1), rc.x << 1,
        __funnelshift_r(rn.x, rn.y, 1), rn.x, rn.x << 1,
        rc.x);
    out.y = eval_fast_word(
        plan,
        rs.y >> 1, rs.y, __funnelshift_l(rs.x, rs.y, 1),
        rc.y >> 1, __funnelshift_l(rc.x, rc.y, 1),
        rn.y >> 1, rn.y, __funnelshift_l(rn.x, rn.y, 1),
        rc.y);
    return out;
}

__device__ __forceinline__ uint64_t soup_hash_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t warp_xor_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v ^= __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

template <int W_WORDS>
__device__ __forceinline__ bool soup_row_has_bits(const uint32_t row[W_WORDS], int x_lo, int x_hi) {
    constexpr int W_BITS = W_WORDS * 32;
    if (x_lo > x_hi || x_hi < 0 || x_lo >= W_BITS) return false;
    if (x_lo < 0) x_lo = 0;
    if (x_hi >= W_BITS) x_hi = W_BITS - 1;
    const int w0 = x_lo >> 5;
    const int w1 = x_hi >> 5;
    const uint32_t m0 = 0xFFFFFFFFu << (x_lo & 31);
    const uint32_t m1 = 0xFFFFFFFFu >> (31 - (x_hi & 31));
    if (w0 == w1) return (row[w0] & (m0 & m1)) != 0u;
    if ((row[w0] & m0) != 0u) return true;
    for (int w = w0 + 1; w < w1; ++w) {
        if (row[w] != 0u) return true;
    }
    return (row[w1] & m1) != 0u;
}

// Speed-of-light strict soundness check (kSep = 10, verified every 4 gens -> 10 - 4 - 1 = 5 > 2):
// returns true if ANY live cell in `row` (outside the candidate ship's own [x0..x1] x [y0..y1] box)
// violates the 10-cell forward ray separation invariant.
template <int W_WORDS>
__device__ __forceinline__ bool soup_ship_sep_violated(int y, const uint32_t row[W_WORDS], const CandSoupShip& sh) {
    constexpr int W_BITS = W_WORDS * 32;
    constexpr int kSep = 10;
    const int x0 = sh.x0;
    const int y0 = sh.y0;
    const int x1 = x0 + static_cast<int>(sh.w) - 1;
    const int y1 = y0 + static_cast<int>(sh.h) - 1;

    if (sh.dx != 0 && sh.dy != 0) {
        const bool y_bad = (sh.dy > 0) ? (y > y0 - kSep) : (y < y1 + kSep);
        if (!y_bad) return false;
        const int bx_lo = (sh.dx > 0) ? (x0 - (kSep - 1)) : 0;
        const int bx_hi = (sh.dx > 0) ? (W_BITS - 1) : (x1 + (kSep - 1));
        if (y >= y0 && y <= y1) {
            if (soup_row_has_bits<W_WORDS>(row, bx_lo, x0 - 1)) return true;
            if (soup_row_has_bits<W_WORDS>(row, x1 + 1, bx_hi)) return true;
            return false;
        }
        return soup_row_has_bits<W_WORDS>(row, bx_lo, bx_hi);
    } else if (sh.dx != 0) {
        const int bx_lo = (sh.dx > 0) ? (x0 - (kSep - 1)) : 0;
        const int bx_hi = (sh.dx > 0) ? (W_BITS - 1) : (x1 + (kSep - 1));
        if (y >= y0 && y <= y1) {
            if (soup_row_has_bits<W_WORDS>(row, bx_lo, x0 - 1)) return true;
            if (soup_row_has_bits<W_WORDS>(row, x1 + 1, bx_hi)) return true;
            return false;
        }
        return soup_row_has_bits<W_WORDS>(row, bx_lo, bx_hi);
    } else {
        const bool y_bad = (sh.dy > 0) ? (y > y0 - kSep) : (y < y1 + kSep);
        if (!y_bad) return false;
        if (y >= y0 && y <= y1) {
            if (soup_row_has_bits<W_WORDS>(row, 0, x0 - 1)) return true;
            if (soup_row_has_bits<W_WORDS>(row, x1 + 1, W_BITS - 1)) return true;
            return false;
        }
        uint32_t any = 0u;
        #pragma unroll
        for (int w = 0; w < W_WORDS; ++w) any |= row[w];
        return any != 0u;
    }
}

template <int W_WORDS>
__device__ __forceinline__ bool soup_peeled_quadrant_violated(int y,
                                                              const uint32_t row[W_WORDS],
                                                              const PeeledSoupShip& p,
                                                              int cur_gen) {
    constexpr int W_BITS = W_WORDS * 32;
    constexpr int kSep = 10;
    const int steps = (cur_gen - p.gen_peeled) / static_cast<int>(p.period);
    const int px0 = static_cast<int>(p.x0) + steps * static_cast<int>(p.dx);
    const int py0 = static_cast<int>(p.y0) + steps * static_cast<int>(p.dy);
    const int px1 = px0 + static_cast<int>(p.w) - 1;
    const int py1 = py0 + static_cast<int>(p.h) - 1;

    if (p.dx != 0 && p.dy != 0) {
        const bool y_bad = (p.dy > 0) ? (y > py0 - kSep) : (y < py1 + kSep);
        if (!y_bad) return false;
        const int bx_lo = (p.dx > 0) ? (px0 - (kSep - 1)) : 0;
        const int bx_hi = (p.dx > 0) ? (W_BITS - 1) : (px1 + (kSep - 1));
        return soup_row_has_bits<W_WORDS>(row, bx_lo, bx_hi);
    } else if (p.dx != 0) {
        const int bx_lo = (p.dx > 0) ? (px0 - (kSep - 1)) : 0;
        const int bx_hi = (p.dx > 0) ? (W_BITS - 1) : (px1 + (kSep - 1));
        return soup_row_has_bits<W_WORDS>(row, bx_lo, bx_hi);
    } else {
        const bool y_bad = (p.dy > 0) ? (y > py0 - kSep) : (y < py1 + kSep);
        if (!y_bad) return false;
        uint32_t any = 0u;
        #pragma unroll
        for (int w = 0; w < W_WORDS; ++w) any |= row[w];
        return any != 0u;
    }
}

__device__ __forceinline__ bool soup_ships_pairwise_clear(const CandSoupShip& cand,
                                                          const PeeledSoupShip& p,
                                                          int cur_gen) {
    constexpr int kSep = 10;
    const int steps = (cur_gen - p.gen_peeled) / static_cast<int>(p.period);
    const int px0 = static_cast<int>(p.x0) + steps * static_cast<int>(p.dx);
    const int py0 = static_cast<int>(p.y0) + steps * static_cast<int>(p.dy);
    const int px1 = px0 + static_cast<int>(p.w) - 1;
    const int py1 = py0 + static_cast<int>(p.h) - 1;
    const int cx0 = cand.x0;
    const int cy0 = cand.y0;
    const int cx1 = cx0 + static_cast<int>(cand.w) - 1;
    const int cy1 = cy0 + static_cast<int>(cand.h) - 1;

    const int gx = (cx0 > px1) ? (cx0 - px1) : ((px0 > cx1) ? (px0 - cx1) : 0);
    const int gy = (cy0 > py1) ? (cy0 - py1) : ((py0 > cy1) ? (py0 - cy1) : 0);
    if (gx < kSep && gy < kSep) return false;

    const int rdx = static_cast<int>(cand.dx) * static_cast<int>(p.period) -
                    static_cast<int>(p.dx) * static_cast<int>(cand.period);
    const int rdy = static_cast<int>(cand.dy) * static_cast<int>(p.period) -
                    static_cast<int>(p.dy) * static_cast<int>(cand.period);
    if (rdx == 0 && rdy == 0) return true;
    return (rdx > 0 && cx0 > px1 + 7) ||
           (rdx < 0 && cx1 < px0 - 7) ||
           (rdy > 0 && cy0 > py1 + 7) ||
           (rdy < 0 && cy1 < py0 - 7);
}

// -----------------------------------------------------------------------------
// Test Seam Kernels
// -----------------------------------------------------------------------------

__global__ void eval_lut_masks_kernel(const detail::DeviceRulePlan* __restrict__ d_plan,
                                      uint32_t* __restrict__ d_out_words) {
    __shared__ uint32_t s_regs[GpuRulePlan::kMaxGpuRegs][128];
    const uint32_t tid = threadIdx.x;
    const uint32_t se = 0xAAAAAAAAu;
    const uint32_t s  = 0xCCCCCCCCu;
    const uint32_t sw = 0xF0F0F0F0u;
    const uint32_t e  = 0xFF00FF00u;
    const uint32_t w  = 0xFFFF0000u;
    const uint32_t ne = (tid & 1u) ? 0xFFFFFFFFu : 0u;
    const uint32_t n  = (tid & 2u) ? 0xFFFFFFFFu : 0u;
    const uint32_t nw = (tid & 4u) ? 0xFFFFFFFFu : 0u;
    const uint32_t c  = (tid & 8u) ? 0xFFFFFFFFu : 0u;

    const uint32_t res = detail::eval_rule_word(*d_plan, s_regs, tid,
                                                se, s, sw, e, w, ne, n, nw, c);
    if (tid < 16u) {
        d_out_words[tid] = res;
    }
}

__global__ void hashsoup_batch_kernel(const uint8_t* __restrict__ d_prefix,
                                      uint32_t prefix_len,
                                      detail::GpuSoupSymSpec sym_spec,
                                      uint64_t start_idx,
                                      uint32_t count,
                                      GpuSeedOut* __restrict__ d_out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t rows[32];
    int width = 16;
    int height = 16;
    detail::hashsoup_to_seed_device(d_prefix, prefix_len, start_idx + i, sym_spec,
                                    rows, width, height);
    GpuSeedOut out{};
    out.width = width;
    out.height = (height > 32) ? 32 : height;
    for (int y = 0; y < 32; ++y) {
        out.rows[y] = rows[y];
    }
    d_out[i] = out;
}

// -----------------------------------------------------------------------------
// Stage 0: Seed Generation directly to 64x64 device grids
// -----------------------------------------------------------------------------

__global__ void generate_soup_seeds_kernel(const uint8_t* __restrict__ d_prefix,
                                           uint32_t prefix_len,
                                           detail::GpuSoupSymSpec sym_spec,
                                           bool use_hashsoup,
                                           uint64_t prng_seed_hash,
                                           uint64_t start_idx,
                                           uint32_t count,
                                           uint64_t* __restrict__ d_init_64) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    uint64_t rows64[64];
    if (use_hashsoup) {
        detail::hashsoup_to_64x64_device(d_prefix, prefix_len, start_idx + i, sym_spec, rows64);
    } else {
        detail::fast_prng_soup_to_64x64_device(start_idx + i, prng_seed_hash, rows64);
    }

    uint64_t* dst = d_init_64 + static_cast<size_t>(i) * 64;
    for (int y = 0; y < 64; ++y) {
        dst[y] = rows64[y];
    }
}

// -----------------------------------------------------------------------------
// Backward-Compatible Stage A Kernel (eval_soups_stage_a_cuda)
// -----------------------------------------------------------------------------

__global__ void stage_a_compat_kernel(const GpuRulePlan* __restrict__ d_plan,
                                      const uint64_t* __restrict__ d_init_rows,
                                      uint64_t* __restrict__ d_out_rows,
                                      uint64_t* __restrict__ d_out_prev,
                                      int* __restrict__ d_out_gen,
                                      uint8_t* __restrict__ d_out_flags,
                                      int num_soups,
                                      int max_gen) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= num_soups) return;

    const uint2* src = reinterpret_cast<const uint2*>(
        d_init_rows + static_cast<size_t>(warp_id) * 64);
    uint2 cur_t = src[lane];
    uint2 cur_b = src[lane + 32];
    uint2 prv_t = make_uint2(0u, 0u);
    uint2 prv_b = make_uint2(0u, 0u);

    auto step_pair = [&](uint2 in_t, uint2 in_b, uint2& out_t, uint2& out_b) {
        constexpr unsigned mask = 0xFFFFFFFFu;
        const uint32_t up_tx = __shfl_up_sync(mask, in_t.x, 1);
        const uint32_t up_ty = __shfl_up_sync(mask, in_t.y, 1);
        const uint32_t dn_tx = __shfl_down_sync(mask, in_t.x, 1);
        const uint32_t dn_ty = __shfl_down_sync(mask, in_t.y, 1);
        const uint32_t up_bx = __shfl_up_sync(mask, in_b.x, 1);
        const uint32_t up_by = __shfl_up_sync(mask, in_b.y, 1);
        const uint32_t dn_bx = __shfl_down_sync(mask, in_b.x, 1);
        const uint32_t dn_by = __shfl_down_sync(mask, in_b.y, 1);

        const uint32_t b0x = __shfl_sync(mask, in_b.x, 0);
        const uint32_t b0y = __shfl_sync(mask, in_b.y, 0);
        const uint32_t t31x = __shfl_sync(mask, in_t.x, 31);
        const uint32_t t31y = __shfl_sync(mask, in_t.y, 31);

        const uint2 tn = (lane == 0) ? make_uint2(0u, 0u) : make_uint2(up_tx, up_ty);
        const uint2 ts = (lane == 31) ? make_uint2(b0x, b0y) : make_uint2(dn_tx, dn_ty);
        const uint2 bn = (lane == 0) ? make_uint2(t31x, t31y) : make_uint2(up_bx, up_by);
        const uint2 bs = (lane == 31) ? make_uint2(0u, 0u) : make_uint2(dn_bx, dn_by);

        out_t = eval_fast_row64(*d_plan, tn, in_t, ts);
        out_b = eval_fast_row64(*d_plan, bn, in_b, bs);
    };

    int gen = 0;
    bool p2 = false;
    bool border = false;
    constexpr uint32_t kColBorderLo = 0x00000003u;
    constexpr uint32_t kColBorderHi = 0xC0000000u;

    while (gen + 2 <= max_gen) {
        uint2 p1_new_t, p1_new_b, cur_new_t, cur_new_b;
        step_pair(cur_t, cur_b, p1_new_t, p1_new_b);
        step_pair(p1_new_t, p1_new_b, cur_new_t, cur_new_b);
        gen += 2;

        const uint32_t both_tx = cur_new_t.x | p1_new_t.x;
        const uint32_t both_ty = cur_new_t.y | p1_new_t.y;
        const uint32_t both_bx = cur_new_b.x | p1_new_b.x;
        const uint32_t both_by = cur_new_b.y | p1_new_b.y;

        const bool lane_border =
            (((both_tx | both_bx) & kColBorderLo) != 0u) ||
            (((both_ty | both_by) & kColBorderHi) != 0u) ||
            (lane <= 1 && (both_tx | both_ty) != 0u) ||
            (lane >= 30 && (both_bx | both_by) != 0u);

        if (__any_sync(0xFFFFFFFFu, lane_border)) {
            border = true;
            cur_t = cur_new_t;
            cur_b = cur_new_b;
            prv_t = p1_new_t;
            prv_b = p1_new_b;
            break;
        }

        const bool lane_diff =
            (cur_new_t.x != cur_t.x) || (cur_new_t.y != cur_t.y) ||
            (cur_new_b.x != cur_b.x) || (cur_new_b.y != cur_b.y);
        cur_t = cur_new_t;
        cur_b = cur_new_b;
        prv_t = p1_new_t;
        prv_b = p1_new_b;
        if (!__any_sync(0xFFFFFFFFu, lane_diff)) {
            p2 = true;
            break;
        }
    }

    uint2* dst = reinterpret_cast<uint2*>(d_out_rows + static_cast<size_t>(warp_id) * 64);
    uint2* dst_p = reinterpret_cast<uint2*>(d_out_prev + static_cast<size_t>(warp_id) * 64);
    dst[lane] = cur_t;
    dst[lane + 32] = cur_b;
    dst_p[lane] = prv_t;
    dst_p[lane + 32] = prv_b;

    if (lane == 0) {
        d_out_gen[warp_id] = gen;
        d_out_flags[warp_id] = static_cast<uint8_t>((p2 ? 1 : 0) | (border ? 2 : 0));
    }
}

// -----------------------------------------------------------------------------
// Stage A: Warp-Per-Soup 64x64 + Warp-Local Exact 8-Shape GPU Ash Stripping
// -----------------------------------------------------------------------------

template <GpuRuleTier Tier, bool Columns = false>
__global__ void stage_a_pipeline_kernel(const uint64_t* __restrict__ d_init_64,
                                        uint32_t cnt,
                                        uint64_t base_soup_idx,
                                        uint64_t sample_count,
                                        int eff_stage_a_max,
                                        int max_gen,
                                        uint32_t ash_enable_mask,
                                        BatchCounters* __restrict__ d_counts,
                                        GpuSoupCompactHeader* __restrict__ d_a_headers,
                                        uint64_t* __restrict__ d_a_payload,
                                        uint64_t* __restrict__ d_b_in_cur,
                                        uint64_t* __restrict__ d_b_in_prev,
                                        StageBMeta* __restrict__ d_b_in_meta) {
    extern __shared__ uint32_t s_dyn_regs[];
    __shared__ uint32_t s_a_grid[4][66][2];
    __shared__ uint32_t s_a_d5[4][66][2];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_in_blk = tid >> 5;
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t soup_local_idx = blockIdx.x * 4u + warp_in_blk;
    if (soup_local_idx >= cnt) return;

    const uint2* src = reinterpret_cast<const uint2*>(
        d_init_64 + static_cast<size_t>(soup_local_idx) * 64);
    // Each lane owns *adjacent* rows. Their interior edge stays in
    // registers, leaving only two packed rows per lane to fetch by shuffle.
    uint2 cur_t = src[2 * lane];
    uint2 cur_b = src[2 * lane + 1];
    uint2 p1_t = make_uint2(0u, 0u), p1_b = p1_t;
    constexpr unsigned mask = 0xFFFFFFFFu;
    auto step_pair = [&](uint2 a, uint2 b, uint2& at, uint2& bt) {
        uint2 n = make_uint2(__shfl_up_sync(mask, b.x, 1), __shfl_up_sync(mask, b.y, 1));
        uint2 s = make_uint2(__shfl_down_sync(mask, a.x, 1), __shfl_down_sync(mask, a.y, 1));
        if (lane == 0) n = make_uint2(0u, 0u);
        if (lane == 31) s = make_uint2(0u, 0u);
        if constexpr (Tier == GpuRuleTier::B3S23Fast) {
            at = detail::vertical_life64(n, a, b);
            bt = detail::vertical_life64(a, b, s);
        } else {
            at = detail::eval_rule_row64_tier<Tier, Columns>(c_soup_plan, s_dyn_regs, 128u, tid, n, a, b);
            bt = detail::eval_rule_row64_tier<Tier, Columns>(c_soup_plan, s_dyn_regs, 128u, tid, a, b, s);
        }
    };

    int gen = 0;
    bool p2_eq = false;
    bool border = false;
    bool odd_phase = false;
    constexpr uint32_t kColBorderLo = 0x00000003u;
    constexpr uint32_t kColBorderHi = 0xC0000000u;

    // Most seeds occupy only the middle of the board. Until either phase
    // enters the two-cell guard, a whole 32x32 island fits in one warp, one
    // 32-bit row per lane. A radius-one update cannot see outside this box
    // during the next pair. This is only a representation switch: Stage A
    // retains its original 64x64 stopping rules and generation count.
    const uint32_t initial_lo = cur_t.x | cur_b.x;
    const uint32_t initial_hi = cur_t.y | cur_b.y;
    const bool compact_input = ((initial_lo & 0x0003ffffu) | (initial_hi & 0xffffc000u)) == 0u &&
        ((lane >= 9 && lane <= 22) || (initial_lo | initial_hi) == 0u);
    if ((c_soup_plan.lut_words[0] & 1u) == 0u && __all_sync(mask, compact_input)) {
        const uint2 orig = src[lane + 16];
        uint32_t c = __funnelshift_r(orig.x, orig.y, 16), p = 0u;
        auto step32 = [&](uint32_t row) {
            uint32_t n = __shfl_up_sync(mask, row, 1);
            uint32_t s = __shfl_down_sync(mask, row, 1);
            if (lane == 0) n = 0u;
            if (lane == 31) s = 0u;
            if constexpr (Tier == GpuRuleTier::B3S23Fast) {
                uint32_t out[1];
                const uint32_t north[1] = {n}, center[1] = {row}, south[1] = {s};
                detail::vertical_life(north, center, south, out);
                return out[0];
            } else {
                if constexpr (Columns) {
                    const uint32_t nr[1]={n}, cr[1]={row}, sr[1]={s};
                    uint32_t out[1];
                    detail::center_orbit_columns<1>(nr, cr, sr, out, 1u);
                    return out[0];
                }
                return detail::eval_rule_word_tier<Tier>(c_soup_plan, s_dyn_regs, 128u, tid,
                    s >> 1, s, s << 1, row >> 1, row << 1, n >> 1, n, n << 1, row);
            }
        };
        while (gen + 2 <= eff_stage_a_max) {
            const uint32_t new_p = step32(c), new_c = step32(new_p);
            gen += 2;
            p2_eq = __all_sync(mask, new_c == c);
            if (p2_eq && gen >= 4) odd_phase = __all_sync(mask, new_p == p);
            const uint32_t active = new_c | new_p;
            const bool guard = (active & 0xc0000003u) != 0u ||
                               ((lane < 2 || lane >= 30) && active != 0u);
            p = new_p;
            c = new_c;
            if (p2_eq || __any_sync(mask, guard)) break;
        }
        // Zero-extend both phases to the exact rows and columns from which
        // the seed was read. Also restore the odd phase on max-gen exits.
        const int i = (2 * lane + 16) & 31;  // (2*lane - 16) modulo warp width
        uint32_t ct = __shfl_sync(mask, c, i), cb = __shfl_sync(mask, c, i + 1);
        uint32_t pt = __shfl_sync(mask, p, i), pb = __shfl_sync(mask, p, i + 1);
        if (lane < 8 || lane >= 24) ct = cb = pt = pb = 0u;
        cur_t = make_uint2(ct << 16, ct >> 16);
        cur_b = make_uint2(cb << 16, cb >> 16);
        p1_t = make_uint2(pt << 16, pt >> 16);
        p1_b = make_uint2(pb << 16, pb >> 16);
    }

    while (!p2_eq && gen + 2 <= eff_stage_a_max) {
        uint2 p1_new_t, p1_new_b, cur_new_t, cur_new_b;
        step_pair(cur_t, cur_b, p1_new_t, p1_new_b);
        step_pair(p1_new_t, p1_new_b, cur_new_t, cur_new_b);
        gen += 2;

        const uint32_t both_tx = cur_new_t.x | p1_new_t.x;
        const uint32_t both_ty = cur_new_t.y | p1_new_t.y;
        const uint32_t both_bx = cur_new_b.x | p1_new_b.x;
        const uint32_t both_by = cur_new_b.y | p1_new_b.y;

        const bool lane_border =
            (((both_tx | both_bx) & kColBorderLo) != 0u) ||
            (((both_ty | both_by) & kColBorderHi) != 0u) ||
            ((lane == 0 || lane == 31) && (both_tx | both_ty | both_bx | both_by) != 0u);

        if (__any_sync(mask, lane_border)) {
            border = true;
            cur_t = cur_new_t;
            cur_b = cur_new_b;
            p1_t = p1_new_t;
            p1_b = p1_new_b;
            break;
        }

        const bool lane_diff =
            (cur_new_t.x != cur_t.x) || (cur_new_t.y != cur_t.y) ||
            (cur_new_b.x != cur_b.x) || (cur_new_b.y != cur_b.y);

        if (!__any_sync(mask, lane_diff)) {
            p2_eq = true;
            if (gen >= 4) {
                const bool lane_diff_odd =
                    (p1_new_t.x != p1_t.x) || (p1_new_t.y != p1_t.y) ||
                    (p1_new_b.x != p1_b.x) || (p1_new_b.y != p1_b.y);
                if (!__any_sync(mask, lane_diff_odd)) {
                    odd_phase = true;
                }
            }
            cur_t = cur_new_t;
            cur_b = cur_new_b;
            p1_t = p1_new_t;
            p1_b = p1_new_b;
            break;
        }

        cur_t = cur_new_t;
        cur_b = cur_new_b;
        p1_t = p1_new_t;
        p1_b = p1_new_b;
    }

    const bool empty_ok =
        p2_eq && !border &&
        !__any_sync(mask,
                    (cur_t.x | cur_t.y | cur_b.x | cur_b.y |
                     p1_t.x | p1_t.y | p1_b.x | p1_b.y) != 0u);

    const bool is_sample = (base_soup_idx + static_cast<uint64_t>(soup_local_idx)) < sample_count;

    if (empty_ok) {
        if (lane == 0) {
            if (!is_sample) {
                atomicAdd(&d_counts->empty_stage_a, 1u);
            } else {
                const uint32_t slot = atomicAdd(&d_counts->n_a_items, 1u);
                d_a_headers[slot] = GpuSoupCompactHeader{
                    soup_local_idx, GPU_SOUP_EMPTY_64, gen, 0, -1, 0u};
            }
        }
        return;
    }

    // The packing used by the unchanged ash/promotion path is rows y/y+32.
    // Reuse its scratch only once, after simulation. All live lanes in this
    // warp arrive here; empty soups took the uniform early return above.
    auto& trans_c = s_a_grid[warp_in_blk];
    auto& trans_p = s_a_d5[warp_in_blk];
    trans_c[2 * lane + 1][0] = cur_t.x; trans_c[2 * lane + 1][1] = cur_t.y;
    trans_c[2 * lane + 2][0] = cur_b.x; trans_c[2 * lane + 2][1] = cur_b.y;
    trans_p[2 * lane + 1][0] = p1_t.x;  trans_p[2 * lane + 1][1] = p1_t.y;
    trans_p[2 * lane + 2][0] = p1_b.x;  trans_p[2 * lane + 2][1] = p1_b.y;
    __syncwarp();
    cur_t = make_uint2(trans_c[lane + 1][0], trans_c[lane + 1][1]);
    cur_b = make_uint2(trans_c[lane + 33][0], trans_c[lane + 33][1]);
    p1_t  = make_uint2(trans_p[lane + 1][0], trans_p[lane + 1][1]);
    p1_b  = make_uint2(trans_p[lane + 33][0], trans_p[lane + 33][1]);
    __syncwarp();

    if ((p2_eq && !border) || (gen >= max_gen)) {
        uint2 out_t = (p2_eq && !border && odd_phase) ? p1_t : cur_t;
        uint2 out_b = (p2_eq && !border && odd_phase) ? p1_b : cur_b;

        // GPU-side exact 8-shape ash stripping for non-sample soups!
        if (!is_sample && ash_enable_mask != 0u) {
            if (lane == 0) {
                s_a_grid[warp_in_blk][0][0] = s_a_grid[warp_in_blk][0][1] = 0u;
                s_a_grid[warp_in_blk][65][0] = s_a_grid[warp_in_blk][65][1] = 0u;
                s_a_d5[warp_in_blk][0][0] = s_a_d5[warp_in_blk][0][1] = 0u;
                s_a_d5[warp_in_blk][65][0] = s_a_d5[warp_in_blk][65][1] = 0u;
            }
            s_a_grid[warp_in_blk][lane + 1][0] = out_t.x;
            s_a_grid[warp_in_blk][lane + 1][1] = out_t.y;
            s_a_grid[warp_in_blk][lane + 33][0] = out_b.x;
            s_a_grid[warp_in_blk][lane + 33][1] = out_b.y;
            const uint32_t rt[2] = {out_t.x, out_t.y};
            const uint32_t rb[2] = {out_b.x, out_b.y};
            detail::dilate5_row<2>(rt, s_a_d5[warp_in_blk][lane + 1]);
            detail::dilate5_row<2>(rb, s_a_d5[warp_in_blk][lane + 33]);
            __syncwarp();

            uint32_t local_ash[GpuAshStripPlan::kNumShapes]{};
            auto scan_row64 = [&](int ry, uint2 rv) {
                if ((rv.x | rv.y) == 0u) return;
                const uint32_t* d5_m1 = (ry >= 1) ? s_a_d5[warp_in_blk][ry] : s_a_d5[warp_in_blk][0];
                const uint32_t* d5_m2 = (ry >= 2) ? s_a_d5[warp_in_blk][ry - 1] : s_a_d5[warp_in_blk][0];
                const uint32_t r_arr[2] = {rv.x, rv.y};
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const uint32_t v = r_arr[w];
                    if (v == 0u) continue;
                    const uint32_t l1 = (w > 0) ? __funnelshift_l(r_arr[0], v, 1) : (v << 1);
                    const uint32_t l2 = (w > 0) ? __funnelshift_l(r_arr[0], v, 2) : (v << 2);
                    uint32_t cand = v & ~d5_m1[w] & ~d5_m2[w] & ~l1 & ~l2;
                    while (cand != 0u) {
                        const int bit = __ffs(static_cast<int>(cand)) - 1;
                        cand &= (cand - 1u);
                        const int sx = (w << 5) + bit;
                        int ax0 = 0, ay0 = 0;
                        uint32_t arows[4]{};
                        const int sid = detail::try_match_isolated_ash4<64, 2>(
                            s_a_grid[warp_in_blk], c_soup_ash, sx, ry, ash_enable_mask, ax0, ay0, arows);
                        if (sid >= 0) {
                            ++local_ash[sid];
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                if (arows[r] != 0u && (ay0 + r) < 64) {
                                    detail::clear_row_bits_atomic<2>(
                                        s_a_grid[warp_in_blk][ay0 + r + 1], ax0, arows[r]);
                                }
                            }
                        }
                    }
                }
            };
            scan_row64(lane, out_t);
            scan_row64(lane + 32, out_b);
            __syncwarp();

            #pragma unroll
            for (int s = 0; s < GpuAshStripPlan::kNumShapes; ++s) {
                uint32_t c = local_ash[s];
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    c += __shfl_xor_sync(mask, c, off);
                }
                if (lane == 0 && c != 0u) {
                    atomicAdd(&d_counts->ash_counts[s], c);
                }
            }

            out_t = make_uint2(s_a_grid[warp_in_blk][lane + 1][0], s_a_grid[warp_in_blk][lane + 1][1]);
            out_b = make_uint2(s_a_grid[warp_in_blk][lane + 33][0], s_a_grid[warp_in_blk][lane + 33][1]);

            if (!__any_sync(mask, (out_t.x | out_t.y | out_b.x | out_b.y) != 0u)) {
                if (lane == 0) {
                    if (p2_eq && !border) {
                        atomicAdd(&d_counts->empty_stage_a, 1u);
                    } else {
                        atomicAdd(&d_counts->empty_maxgen_a, 1u);
                    }
                }
                return;
            }
        }

        const unsigned mask_t = __ballot_sync(mask, (out_t.x | out_t.y) != 0u);
        const unsigned mask_b = __ballot_sync(mask, (out_b.x | out_b.y) != 0u);

        int min_y = 0;
        int max_y = -1;
        if (mask_t != 0u) {
            min_y = __ffs(mask_t) - 1;
        } else if (mask_b != 0u) {
            min_y = 32 + (__ffs(mask_b) - 1);
        }
        if (mask_b != 0u) {
            max_y = 32 + (31 - __clz(mask_b));
        } else if (mask_t != 0u) {
            max_y = 31 - __clz(mask_t);
        }

        const uint32_t nrows = (max_y >= min_y) ? static_cast<uint32_t>(max_y - min_y + 1) : 0u;
        uint32_t off64 = 0u;
        if (lane == 0) {
            const uint32_t slot = atomicAdd(&d_counts->n_a_items, 1u);
            off64 = (nrows > 0u) ? atomicAdd(&d_counts->n_a_u64, nrows) : 0u;
            const uint32_t flags = (p2_eq && !border)
                ? (GPU_SOUP_STABLE_64 | (odd_phase ? GPU_SOUP_ODD_PHASE : 0u))
                : GPU_SOUP_MAXGEN_64;
            d_a_headers[slot] = GpuSoupCompactHeader{
                soup_local_idx, flags, gen, min_y, max_y, off64};
        }
        off64 = __shfl_sync(mask, off64, 0);
        if (max_y >= min_y) {
            if (lane >= min_y && lane <= max_y) {
                d_a_payload[off64 + static_cast<uint32_t>(lane - min_y)] =
                    (static_cast<uint64_t>(out_t.y) << 32) | out_t.x;
            }
            if ((lane + 32) >= min_y && (lane + 32) <= max_y) {
                d_a_payload[off64 + static_cast<uint32_t>(lane + 32 - min_y)] =
                    (static_cast<uint64_t>(out_b.y) << 32) | out_b.x;
            }
        }
        return;
    }

    // Promote to Stage B-GPU (128x128)
    uint32_t b_slot = 0u;
    if (lane == 0) {
        b_slot = atomicAdd(&d_counts->n_b_in, 1u);
        d_b_in_meta[b_slot] = StageBMeta{soup_local_idx, gen};
    }
    b_slot = __shfl_sync(mask, b_slot, 0);
    uint2* dst_cur = reinterpret_cast<uint2*>(d_b_in_cur + static_cast<size_t>(b_slot) * 64);
    uint2* dst_prv = reinterpret_cast<uint2*>(d_b_in_prev + static_cast<size_t>(b_slot) * 64);
    dst_cur[lane] = cur_t;
    dst_cur[lane + 32] = cur_b;
    dst_prv[lane] = p1_t;
    dst_prv[lane + 32] = p1_b;
}

// -----------------------------------------------------------------------------
// Stage B-GPU: Persistent Grid-Stride 128x128 Continuation (128 threads/block)
//   - Double-buffered s_plane[2][130][4] (~4.16 KiB shmem)
//   - Sound Rim Ship Peeling (verified ships <= 6x6 with exact ray-clear check!)
//   - Exact 8-shape GPU Ash Stripping on stabilized & max_gen soups!
//   - Clean Stage B2 (256x256) promotion on border_128 (or exact Stage-A fallback
//     if a peeled-ship soup ever aborts!)
// -----------------------------------------------------------------------------

template <GpuRuleTier Tier, bool Columns = false>
__global__ __launch_bounds__(128, 6) void stage_b_128_kernel(const uint64_t* __restrict__ d_init_64,
                                   const uint64_t* __restrict__ d_b_in_cur,
                                   const uint64_t* __restrict__ d_b_in_prev,
                                   const StageBMeta* __restrict__ d_b_in_meta,
                                   uint32_t cnt,
                                   bool bypass_stage_a,
                                   uint64_t base_soup_idx,
                                   uint64_t sample_count,
                                   int max_gen,
                                   int limit_gen,
                                   uint32_t ash_enable_mask,
                                   bool allow_odd_phase,
                                   bool enable_stage_b2,
                                   uint32_t b2_cap,
                                   BatchCounters* __restrict__ d_counts,
                                   GpuSoupCompactHeader* __restrict__ d_a_headers,
                                   uint64_t* __restrict__ d_a_payload,
                                   GpuSoupCompactHeader* __restrict__ d_b_headers,
                                   uint4* __restrict__ d_b_payload,
                                   uint4* __restrict__ d_b2_in_cur,
                                   uint4* __restrict__ d_b2_in_prev,
                                   StageBMeta* __restrict__ d_b2_in_meta,
                                   B2PeeledCarry* __restrict__ d_b2_in_peeled,
                                   GpuExportedShip* __restrict__ d_peeled_out,
                                   uint32_t peeled_cap) {
    extern __shared__ uint32_t s_dyn_regs[];
    __shared__ uint32_t s_plane[130][4];
    __shared__ uint4 s_halo[2][8];
    __shared__ uint32_t s_warp_red[4];
    __shared__ uint32_t s_changed_cols[2][4];
    __shared__ uint32_t s_loop_flags[2];
    __shared__ uint32_t s_work_idx;
    __shared__ uint32_t s_block_flag;
    __shared__ detail::PeriodHistory history;
    __shared__ uint64_t s_w_h0[4];
    __shared__ uint64_t s_w_h1[4];
    __shared__ uint32_t s_w_pop[4];
    __shared__ int s_min_y;
    __shared__ int s_max_y;
    __shared__ uint32_t s_item_slot;
    __shared__ uint32_t s_payload_off;
    __shared__ uint32_t s_peeled_off;
    __shared__ uint32_t s_peeled_cnt;
    __shared__ CandSoupShip s_cands[kMaxCandShips];
    __shared__ uint32_t s_ncands;
    __shared__ uint32_t s_cand_blocked[kMaxCandShips];
    __shared__ PeeledSoupShip s_peeled[kMaxPeeledShips];
    __shared__ uint32_t s_npeeled;
    __shared__ uint32_t s_peel_aborted;
    __shared__ uint32_t s_seek_target;
    __shared__ int s_seek_rem;
    __shared__ uint32_t s_ash_tot[GpuAshStripPlan::kNumShapes];

    const uint32_t tid = threadIdx.x;  // 0..127
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int y = static_cast<int>(tid);

    const uint32_t total_b = bypass_stage_a ? cnt : d_counts->n_b_in;
    const bool has_ships = (c_soup_ships.num_entries > 0u);

    auto load_row = [&](int row_slot) -> uint4 {
        return make_uint4(s_plane[row_slot][0], s_plane[row_slot][1],
                          s_plane[row_slot][2], s_plane[row_slot][3]);
    };
    auto store_row = [&](int row_slot, uint4 v) {
        s_plane[row_slot][0] = v.x;
        s_plane[row_slot][1] = v.y;
        s_plane[row_slot][2] = v.z;
        s_plane[row_slot][3] = v.w;
    };
    auto eval_row_128_from_halo = [&](uint4 in_row, int hslot, uint32_t columns, uint4 old) -> uint4 {
        uint4 rn = make_uint4(
            __shfl_up_sync(0xFFFFFFFFu, in_row.x, 1),
            __shfl_up_sync(0xFFFFFFFFu, in_row.y, 1),
            __shfl_up_sync(0xFFFFFFFFu, in_row.z, 1),
            __shfl_up_sync(0xFFFFFFFFu, in_row.w, 1));
        if (lane == 0) {
            rn = (warp_id > 0) ? s_halo[hslot][(warp_id - 1) * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 rs = make_uint4(
            __shfl_down_sync(0xFFFFFFFFu, in_row.x, 1),
            __shfl_down_sync(0xFFFFFFFFu, in_row.y, 1),
            __shfl_down_sync(0xFFFFFFFFu, in_row.z, 1),
            __shfl_down_sync(0xFFFFFFFFu, in_row.w, 1));
        if (lane == 31) {
            rs = (warp_id < 3) ? s_halo[hslot][(warp_id + 1) * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
        }
        // The centred row and its two neighbours are already in registers.
        // Unlike skipping an entire row-band, this can reuse columns even
        // when there is an oscillator elsewhere in the very same warp.
        const uint32_t n[4] = {rn.x, rn.y, rn.z, rn.w};
        const uint32_t c[4] = {in_row.x, in_row.y, in_row.z, in_row.w};
        const uint32_t s[4] = {rs.x, rs.y, rs.z, rs.w};
        uint32_t out[4] = {old.x, old.y, old.z, old.w};
        if constexpr (Tier == GpuRuleTier::B3S23Fast) {
            detail::vertical_life_masked(n, c, s, out, columns);
        } else if constexpr (Columns) {
            detail::center_orbit_columns<4>(n, c, s, out, columns);
        } else {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if ((columns & (1u << w)) == 0u) continue;
                const uint32_t sl = w ? s[w - 1] : 0u, sr = w < 3 ? s[w + 1] : 0u;
                const uint32_t cl = w ? c[w - 1] : 0u, cr = w < 3 ? c[w + 1] : 0u;
                const uint32_t nl = w ? n[w - 1] : 0u, nr = w < 3 ? n[w + 1] : 0u;
                out[w] = detail::eval_rule_word_tier<Tier>(c_soup_plan, s_dyn_regs, 128u, tid,
                    __funnelshift_r(s[w], sr, 1), s[w], __funnelshift_l(sl, s[w], 1),
                    __funnelshift_r(c[w], cr, 1), __funnelshift_l(cl, c[w], 1),
                    __funnelshift_r(n[w], nr, 1), n[w], __funnelshift_l(nl, n[w], 1), c[w]);
            }
        }
        return make_uint4(out[0], out[1], out[2], out[3]);
    };
    auto step_row_128 = [&](uint4 in_row, int hslot) -> uint4 {
        if (lane == 0)  s_halo[hslot][warp_id * 2 + 0] = in_row;
        if (lane == 31) s_halo[hslot][warp_id * 2 + 1] = in_row;
        __syncthreads();
        return eval_row_128_from_halo(in_row, hslot, 15u, make_uint4(0u, 0u, 0u, 0u));
    };

    if (tid < 128u) history.buckets[tid] = 0;
    if (tid < 32u) history.h0[tid] = 0;
    while (true) {
        if (tid == 0u) s_work_idx = atomicAdd(&d_counts->next_b, 1u);
        __syncthreads();
        const uint32_t b_idx = s_work_idx;
        if (b_idx >= total_b) break;

        if constexpr (Columns) {
            if (!bypass_stage_a && d_b_in_meta[b_idx].gen < 0) {
                __syncthreads();
                continue;
            }
        }

        if (tid == 0u) {
            for (int w = 0; w < 4; ++w) {
                s_plane[0][w] = 0u;
                s_plane[129][w] = 0u;
            }
            s_npeeled = 0u;
            s_peel_aborted = 0u;
            s_seek_rem = 0;
            s_seek_target = 0u;
            s_loop_flags[0] = 0u;
            s_loop_flags[1] = 0u;
        }

        uint32_t soup_local_idx = 0u;
        int gen = 0;
        uint4 cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 p1 = make_uint4(0u, 0u, 0u, 0u);

        if (bypass_stage_a) {
            soup_local_idx = b_idx;
            gen = 0;
            if (tid >= 32u && tid < 96u) {
                const uint2 r = reinterpret_cast<const uint2*>(
                    d_init_64 + static_cast<size_t>(b_idx) * 64)[tid - 32u];
                cur = make_uint4(0u, r.x, r.y, 0u);
            }
        } else {
            const StageBMeta meta = d_b_in_meta[b_idx];
            soup_local_idx = meta.local_idx;
            gen = meta.gen;
            if (tid >= 32u && tid < 96u) {
                const uint2 r = reinterpret_cast<const uint2*>(
                    d_b_in_cur + static_cast<size_t>(b_idx) * 64)[tid - 32u];
                const uint2 pr = reinterpret_cast<const uint2*>(
                    d_b_in_prev + static_cast<size_t>(b_idx) * 64)[tid - 32u];
                cur = make_uint4(0u, r.x, r.y, 0u);
                p1 = make_uint4(0u, pr.x, pr.y, 0u);
            }
        }

        if (lane == 0)  s_halo[0][warp_id * 2 + 0] = cur;
        if (lane == 31) s_halo[0][warp_id * 2 + 1] = cur;
        __syncthreads();

        const bool is_sample = (base_soup_idx + static_cast<uint64_t>(soup_local_idx)) < sample_count;
        const bool can_peel = has_ships && !is_sample && !bypass_stage_a;
        const bool enable_hash_period = !is_sample && (max_gen >= 2048);

        bool p2_eq = false;
        bool border_128 = false;
        bool empty_128 = false;
        bool odd_phase = false;
        bool hash_periodic = false;
        bool hash_use_p1 = false;
        int steps_in_b = 0;
        int steps_since_peel = 1000000;
        int hash_cnt = 0;
        int cand_period_slots = 0;

        constexpr uint32_t kColBorderLo = 0x00000003u;
        constexpr uint32_t kColBorderHi = 0xC0000000u;

        auto verify_all_peeled_rays = [&](uint4 cur_row, int cur_g) -> bool {
            const uint32_t r4[4] = {cur_row.x, cur_row.y, cur_row.z, cur_row.w};
            bool bad = false;
            const uint32_t np = s_npeeled;
            for (uint32_t pi = 0u; pi < np; ++pi) {
                if (soup_peeled_quadrant_violated<4>(y, r4, s_peeled[pi], cur_g)) {
                    bad = true;
                    break;
                }
            }
            return !__syncthreads_or(bad);
        };

        uint32_t awake_cols = 15u;
        while (gen + 2 <= limit_gen) {
            // Ship removal edits the current phase after the votes. Always
            // recompute the following pair. All lanes still publish halos
            // and reach both block barriers, including sleeping warps.
            const uint32_t evolve = steps_since_peel == 0 ? 15u : awake_cols;
            const uint4 p1_new = evolve ? eval_row_128_from_halo(cur, 0, evolve, p1) : p1;
            if (lane == 0)  s_halo[1][warp_id * 2 + 0] = p1_new;
            if (lane == 31) s_halo[1][warp_id * 2 + 1] = p1_new;
            __syncthreads();
            const uint4 cur_new = evolve ? eval_row_128_from_halo(p1_new, 1, evolve, cur) : cur;

            const int fslot = (steps_in_b >> 1) & 1;
            gen += 2;
            steps_in_b += 2;
            steps_since_peel += 2;

            const uint32_t both_x = cur_new.x | p1_new.x;
            const uint32_t both_y = cur_new.y | p1_new.y;
            const uint32_t both_z = cur_new.z | p1_new.z;
            const uint32_t both_w = cur_new.w | p1_new.w;

            const bool lane_border =
                ((both_x & kColBorderLo) != 0u) ||
                ((both_w & kColBorderHi) != 0u) ||
                ((tid <= 1u || tid >= 126u) && ((both_x | both_y | both_z | both_w) != 0u));
            const uint32_t dv[4] = {cur_new.x ^ cur.x, cur_new.y ^ cur.y,
                                    cur_new.z ^ cur.z, cur_new.w ^ cur.w};
            uint32_t changes = 0u;
            #pragma unroll
            for (unsigned w = 0; w < 4; ++w) {
                changes |= detail::pair_column_wake(dv[w], 1u << w);
            }
            uint32_t grouped = detail::pack_column_wake<4>(changes, static_cast<unsigned>(lane));
            #pragma unroll
            for (int delta = 16; delta >= 1; delta >>= 1)
                grouped |= __shfl_down_sync(0xffffffffu, grouped, delta);
            if (lane == 0) s_changed_cols[fslot][warp_id] = grouped;
            const bool lane_nonempty = ((both_x | both_y | both_z | both_w) != 0u);
            const bool lane_diff_odd =
                (p1_new.x != p1.x) || (p1_new.y != p1.y) ||
                (p1_new.z != p1.z) || (p1_new.w != p1.w);

            uint32_t warp_bits = 0u;
            if (__any_sync(0xFFFFFFFFu, lane_border)) warp_bits |= 1u;
            if (grouped & 15u) warp_bits |= 2u;
            if (__any_sync(0xFFFFFFFFu, lane_nonempty)) warp_bits |= 4u;
            if (__any_sync(0xFFFFFFFFu, lane_diff_odd)) warp_bits |= 8u;
            if (lane == 0)  s_halo[0][warp_id * 2 + 0] = cur_new;
            if (lane == 31) s_halo[0][warp_id * 2 + 1] = cur_new;
            if (tid == 0u)  s_loop_flags[fslot ^ 1] = 0u;
            if (lane == 0 && warp_bits != 0u) atomicOr(&s_loop_flags[fslot], warp_bits);
            __syncthreads();

            const uint32_t bflags = s_loop_flags[fslot];
            awake_cols = detail::merge_column_wake<4>(s_changed_cols[fslot][warp_id],
                warp_id > 0 ? s_changed_cols[fslot][warp_id - 1] : 0u,
                warp_id < 3 ? s_changed_cols[fslot][warp_id + 1] : 0u);
            border_128 = (bflags & 1u) != 0u;
            p2_eq = (steps_since_peel >= 4) && ((bflags & 2u) == 0u);
            empty_128 = ((bflags & 4u) == 0u) && !border_128;
            odd_phase = p2_eq && !border_128 &&
                        allow_odd_phase && (s_npeeled == 0u) &&
                        (gen >= 4) && ((bflags & 8u) == 0u);

            const uint4 prev2 = cur;
            cur = cur_new;
            p1 = p1_new;

            if (border_128 || p2_eq || empty_128) {
                if (s_npeeled > 0u) {
                    const uint4 both_row = make_uint4(cur.x | p1.x, cur.y | p1.y, cur.z | p1.z, cur.w | p1.w);
                    if (!verify_all_peeled_rays(both_row, gen)) {
                        if (tid == 0u) s_peel_aborted = 1u;
                        __syncthreads();
                    }
                }
                break;
            }

            // Speed-of-light strict ray verification every 4 gens (kSep = 10 -> 10 - 4 - 1 = 5 > 2)
            if (s_npeeled > 0u && ((steps_in_b & 3) == 0)) {
                if (!verify_all_peeled_rays(cur, gen)) {
                    if (tid == 0u) s_peel_aborted = 1u;
                    __syncthreads();
                    break;
                }
            }

            // Deterministic Multi-Ship Sound Rim Peeling every 8 gens when ACTIVE (diff2!=0) cells enter outer band
            if (can_peel && ((gen & 7) == 0)) {
                const uint32_t dx_r = cur.x ^ prev2.x;
                const uint32_t dy_r = cur.y ^ prev2.y;
                const uint32_t dz_r = cur.z ^ prev2.z;
                const uint32_t dw_r = cur.w ^ prev2.w;
                const bool rim_row =
                    ((dx_r & 0x00FFFFF0u) != 0u) ||
                    ((dw_r & 0x0FFFFF00u) != 0u) ||
                    ((y >= 4 && y <= 23) && ((dx_r | dy_r | dz_r | dw_r) != 0u)) ||
                    ((y >= 104 && y <= 123) && ((dx_r | dy_r | dz_r | dw_r) != 0u));

                if (__syncthreads_or(rim_row)) {
                    store_row(y + 1, cur);
                    const uint4 d5 = detail::dilate5_u4(cur);
                    if (lane == 30) s_halo[1][warp_id * 2 + 0] = d5;
                    if (lane == 31) s_halo[1][warp_id * 2 + 1] = d5;
                    if (tid == 0u) s_ncands = 0u;
                    __syncthreads();

                    uint4 dm1 = make_uint4(
                        __shfl_up_sync(0xFFFFFFFFu, d5.x, 1), __shfl_up_sync(0xFFFFFFFFu, d5.y, 1),
                        __shfl_up_sync(0xFFFFFFFFu, d5.z, 1), __shfl_up_sync(0xFFFFFFFFu, d5.w, 1));
                    uint4 dm2 = make_uint4(
                        __shfl_up_sync(0xFFFFFFFFu, d5.x, 2), __shfl_up_sync(0xFFFFFFFFu, d5.y, 2),
                        __shfl_up_sync(0xFFFFFFFFu, d5.z, 2), __shfl_up_sync(0xFFFFFFFFu, d5.w, 2));
                    if (lane == 0) {
                        dm1 = (warp_id > 0) ? s_halo[1][(warp_id - 1) * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
                        dm2 = (warp_id > 0) ? s_halo[1][(warp_id - 1) * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
                    } else if (lane == 1) {
                        dm2 = (warp_id > 0) ? s_halo[1][(warp_id - 1) * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
                    }
                    const uint32_t r4[4] = {cur.x, cur.y, cur.z, cur.w};
                    const uint32_t d5_m1[4] = {dm1.x, dm1.y, dm1.z, dm1.w};
                    const uint32_t d5_m2[4] = {dm2.x, dm2.y, dm2.z, dm2.w};

                    if (y >= 4 && y <= 123) {
                        const bool full_row_rim = (y <= 23 || y >= 104);
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            if (!full_row_rim && w != 0 && w != 3) continue;
                            const uint32_t rv = r4[w];
                            if (rv == 0u) continue;
                            const uint32_t l1 = (w > 0) ? __funnelshift_l(r4[w - 1], rv, 1) : (rv << 1);
                            const uint32_t l2 = (w > 0) ? __funnelshift_l(r4[w - 1], rv, 2) : (rv << 2);
                            uint32_t cand = rv & ~d5_m1[w] & ~d5_m2[w] & ~l1 & ~l2;
                            if (!full_row_rim) {
                                cand &= (w == 0) ? 0x00FFFFF0u : 0x0FFFFF00u;
                            } else if (w == 0) {
                                cand &= 0xFFFFFFF0u;
                            } else if (w == 3) {
                                cand &= 0x0FFFFFFFu;
                            }
                            while (cand != 0u) {
                                const int bit = __ffs(static_cast<int>(cand)) - 1;
                                cand &= (cand - 1u);
                                const int sx = (w << 5) + bit;
                                int sx0 = 0, sy0 = 0;
                                uint8_t sw = 0, sh = 0;
                                uint32_t srows[6]{};
                                const int eidx = detail::try_match_isolated_ship6<128, 4>(
                                    s_plane, c_soup_ships, sx, y, sx0, sy0, sw, sh, srows);
                                if (eidx >= 0) {
                                    const GpuShipEntry& se = c_soup_ships.entries[eidx];
                                    const bool near_outward =
                                        (se.dx > 0 && sx0 >= 100) ||
                                        (se.dx < 0 && sx0 + static_cast<int>(sw) <= 28) ||
                                        (se.dy > 0 && sy0 >= 100) ||
                                        (se.dy < 0 && sy0 + static_cast<int>(sh) <= 28);
                                    if (near_outward) {
                                        const uint32_t slot = atomicAdd(&s_ncands, 1u);
                                        if (slot < kMaxCandShips) {
                                            CandSoupShip cs{};
                                            cs.x0 = static_cast<int16_t>(sx0);
                                            cs.y0 = static_cast<int16_t>(sy0);
                                            cs.dx = se.dx;
                                            cs.dy = se.dy;
                                            cs.w = sw;
                                            cs.h = sh;
                                            cs.period = se.period;
                                            cs.ship_class = se.ship_class;
                                            for (int k = 0; k < 6; ++k) cs.rows6[k] = srows[k];
                                            s_cands[slot] = cs;
                                            s_cand_blocked[slot] = 0u;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();

                    const uint32_t nc = (s_ncands > kMaxCandShips) ? kMaxCandShips : s_ncands;
                    if (nc > 0u) {
                        for (uint32_t k = 0u; k < nc; ++k) {
                            if (soup_ship_sep_violated<4>(y, r4, s_cands[k])) {
                                atomicOr(&s_cand_blocked[k], 1u);
                            }
                        }
                        __syncthreads();

                        if (tid == 0u) {
                            uint32_t order[kMaxCandShips];
                            for (uint32_t i = 0u; i < nc; ++i) order[i] = i;
                            for (uint32_t i = 1u; i < nc; ++i) {
                                const uint32_t key = order[i];
                                const int ky = s_cands[key].y0;
                                const int kx = s_cands[key].x0;
                                uint32_t j = i;
                                while (j > 0u) {
                                    const uint32_t prev = order[j - 1u];
                                    if (s_cands[prev].y0 < ky || (s_cands[prev].y0 == ky && s_cands[prev].x0 <= kx)) break;
                                    order[j] = prev;
                                    --j;
                                }
                                order[j] = key;
                            }
                            uint32_t peeled_now = 0u;
                            for (uint32_t oi = 0u; oi < nc; ++oi) {
                                const uint32_t k = order[oi];
                                if (s_cand_blocked[k] != 0u) continue;
                                if (s_npeeled >= kMaxPeeledShips) break;
                                bool ok_prev = true;
                                for (uint32_t pi = 0u; pi < s_npeeled; ++pi) {
                                    if (!soup_ships_pairwise_clear(s_cands[k], s_peeled[pi], gen)) {
                                        ok_prev = false;
                                        break;
                                    }
                                }
                                if (ok_prev) {
                                    const CandSoupShip& cs = s_cands[k];
                                    s_peeled[s_npeeled++] = PeeledSoupShip{
                                        cs.x0, cs.y0, cs.dx, cs.dy, cs.w, cs.h, cs.period, cs.ship_class, gen};
                                    for (int r = 0; r < static_cast<int>(cs.h); ++r) {
                                        detail::clear_row_bits_atomic<4>(s_plane[cs.y0 + r + 1], cs.x0, cs.rows6[r]);
                                    }
                                    ++peeled_now;
                                }
                            }
                            s_block_flag = peeled_now;
                        }
                        __syncthreads();

                        if (s_block_flag > 0u) {
                            cur = load_row(y + 1);
                            steps_since_peel = 0;
                            hash_cnt = 0;
                            cand_period_slots = 0;
                            if (!__syncthreads_or((cur.x | cur.y | cur.z | cur.w) != 0u)) {
                                empty_128 = true;
                                break;
                            }
                            if (lane == 0)  s_halo[0][warp_id * 2 + 0] = cur;
                            if (lane == 31) s_halo[0][warp_id * 2 + 1] = cur;
                            __syncthreads();
                        }
                    }
                }
            }

            // If periodic cycle detected, seek the minimum-population phase over one period
            if (enable_hash_period && s_seek_rem > 0) {
                uint32_t pc = static_cast<uint32_t>(__popc(cur.x) + __popc(cur.y) + __popc(cur.z) + __popc(cur.w));
                uint32_t pp = static_cast<uint32_t>(__popc(p1.x) + __popc(p1.y) + __popc(p1.z) + __popc(p1.w));
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    pc += __shfl_xor_sync(0xFFFFFFFFu, pc, off);
                    pp += __shfl_xor_sync(0xFFFFFFFFu, pp, off);
                }
                if (lane == 0) {
                    s_w_pop[warp_id] = pc;
                    s_warp_red[warp_id] = pp;
                }
                __syncthreads();
                if (tid == 0u) {
                    const uint32_t tot_c = s_w_pop[0] + s_w_pop[1] + s_w_pop[2] + s_w_pop[3];
                    const uint32_t tot_p = s_warp_red[0] + s_warp_red[1] + s_warp_red[2] + s_warp_red[3];
                    s_seek_rem -= 2;
                    if (tot_p <= s_seek_target) {
                        s_block_flag = 2u;  // use p1
                    } else if (tot_c <= s_seek_target || s_seek_rem <= 0) {
                        s_block_flag = 1u;  // use cur
                    } else {
                        s_block_flag = 0u;
                    }
                }
                __syncthreads();
                if (s_block_flag != 0u) {
                    hash_periodic = true;
                    hash_use_p1 = (s_block_flag == 2u);
                    if (s_npeeled > 0u) {
                        const uint4 both_row = make_uint4(cur.x | p1.x, cur.y | p1.y, cur.z | p1.z, cur.w | p1.w);
                        if (!verify_all_peeled_rays(both_row, gen)) {
                            if (tid == 0u) s_peel_aborted = 1u;
                            __syncthreads();
                        }
                    }
                    break;
                }
            }

            // Fast 32-slot 8-gen-stride 128-bit grid-hash periodicity detection starting at gen >= 256
            // (covers all p with lcm(p,8)<=256: p=3,4,5,6,8,10,12,14,15,16,20,24,30,32,40,48,60,64,80,120,160,256)
            if (enable_hash_period && s_seek_rem <= 0 && (gen >= 256) && ((gen & 7) == 0) && (steps_since_peel >= 8)) {
                const uint64_t rlo = (static_cast<uint64_t>(cur.y) << 32) | cur.x;
                const uint64_t rhi = (static_cast<uint64_t>(cur.w) << 32) | cur.z;
                const uint64_t y_tag = static_cast<uint64_t>(y + 1) * 0x9e3779b97f4a7c15ULL;
                uint64_t lh0 = ((rlo | rhi) != 0ULL)
                    ? soup_hash_mix64(rlo ^ y_tag ^ (rhi * 0x517cc1b727220a95ULL)) : 0ULL;
                uint64_t lh1 = ((rlo | rhi) != 0ULL)
                    ? soup_hash_mix64(rhi ^ (y_tag * 3ULL) ^ (rlo * 0x94d049bb133111ebULL)) : 0ULL;
                uint32_t lpop = static_cast<uint32_t>(
                    __popc(cur.x) + __popc(cur.y) + __popc(cur.z) + __popc(cur.w));
                lh0 = warp_xor_u64(lh0);
                lh1 = warp_xor_u64(lh1);
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    lpop += __shfl_xor_sync(0xFFFFFFFFu, lpop, off);
                }
                if (lane == 0) {
                    s_w_h0[warp_id] = lh0;
                    s_w_h1[warp_id] = lh1;
                    s_w_pop[warp_id] = lpop;
                }
                __syncthreads();
                if (tid == 0u) {
                    const uint64_t h0 = s_w_h0[0] ^ s_w_h0[1] ^ s_w_h0[2] ^ s_w_h0[3];
                    const uint64_t h1 = s_w_h1[0] ^ s_w_h1[1] ^ s_w_h1[2] ^ s_w_h1[3];
                    const uint32_t pop = s_w_pop[0] + s_w_pop[1] + s_w_pop[2] + s_w_pop[3];
                    if (history.append(h0, h1, pop, hash_cnt, cand_period_slots)) {
                        uint32_t mpop = pop;
                        for (int d = 1; d <= cand_period_slots; ++d) {
                            const uint32_t sp = history.population[(hash_cnt - 1 - d) & 31];
                            if (sp < mpop) mpop = sp;
                        }
                        if (pop <= mpop) {
                            s_block_flag = 1u;
                        } else {
                            s_seek_target = mpop;
                            s_seek_rem = cand_period_slots * 8 + 8;
                            s_block_flag = 0u;
                        }
                    } else {
                        s_block_flag = 0u;
                    }
                }
                __syncthreads();
                if (s_block_flag != 0u) {
                    hash_periodic = true;
                    if (s_npeeled > 0u) {
                        const uint4 both_row = make_uint4(cur.x | p1.x, cur.y | p1.y, cur.z | p1.z, cur.w | p1.w);
                        if (!verify_all_peeled_rays(both_row, gen)) {
                            if (tid == 0u) s_peel_aborted = 1u;
                            __syncthreads();
                        }
                    }
                    break;
                }
            }
        }

        // Verify peeled ship rays if loop ended via limit_gen
        if (!border_128 && !p2_eq && !empty_128 && !hash_periodic &&
            s_peel_aborted == 0u && s_npeeled > 0u) {
            const uint4 both_row = make_uint4(cur.x | p1.x, cur.y | p1.y, cur.z | p1.z, cur.w | p1.w);
            if (!verify_all_peeled_rays(both_row, gen)) {
                if (tid == 0u) s_peel_aborted = 1u;
                __syncthreads();
            }
        }

        // Odd max_gen final single-gen step (only if no ships peeled)
        if (!border_128 && !p2_eq && !empty_128 && !hash_periodic && s_peel_aborted == 0u &&
            s_npeeled == 0u && limit_gen == max_gen && (limit_gen - gen) == 1) {
            const uint4 cur_new = step_row_128(cur, 0);
            p1 = cur;
            cur = cur_new;
            gen += 1;
            __syncthreads();

            const uint32_t both_x = cur.x | p1.x;
            const uint32_t both_y = cur.y | p1.y;
            const uint32_t both_z = cur.z | p1.z;
            const uint32_t both_w = cur.w | p1.w;
            const bool lane_border =
                ((both_x & kColBorderLo) != 0u) ||
                ((both_w & kColBorderHi) != 0u) ||
                ((tid <= 1u || tid >= 126u) && ((both_x | both_y | both_z | both_w) != 0u));
            const bool lane_nonempty = ((cur.x | cur.y | cur.z | cur.w) != 0u);
            border_128 = __syncthreads_or(lane_border) != 0;
            empty_128 = (!__syncthreads_or(lane_nonempty)) && !border_128;
        }

        const bool stabilized_clean = (p2_eq || empty_128 || hash_periodic) && !border_128 && (s_peel_aborted == 0u);
        const bool maxgen_clean = (gen >= max_gen) && !border_128 && (s_peel_aborted == 0u);

        // Promote border_128 overflow to Stage B2 (256x256) carrying any cleanly peeled ships!
        if (!stabilized_clean && !maxgen_clean && enable_stage_b2 && border_128 &&
            (s_peel_aborted == 0u) && gen < max_gen) {
            if (tid == 0u) {
                const uint32_t slot2 = atomicAdd(&d_counts->n_b2_in, 1u);
                s_item_slot = slot2;
                if (slot2 < b2_cap) {
                    d_b2_in_meta[slot2] = StageBMeta{soup_local_idx, gen};
                    B2PeeledCarry& carry = d_b2_in_peeled[slot2];
                    carry.orig_b_idx = bypass_stage_a ? 0xFFFFFFFFu : b_idx;
                    carry.n_peeled = s_npeeled;
                    for (uint32_t pi = 0u; pi < s_npeeled; ++pi) {
                        PeeledSoupShip ps = s_peeled[pi];
                        ps.x0 = static_cast<int16_t>(ps.x0 + 64);
                        ps.y0 = static_cast<int16_t>(ps.y0 + 64);
                        carry.ships[pi] = ps;
                    }
                }
            }
            __syncthreads();
            if (s_item_slot < b2_cap) {
                const size_t base2 = static_cast<size_t>(s_item_slot) * 128u;
                d_b2_in_cur[base2 + tid] = cur;
                d_b2_in_prev[base2 + tid] = p1;
                __syncthreads();
                continue;
            }
        }

        // Export clean peeled diagonal gliders directly into FastSparseGrid24 on CPU when B3/S23 exits cleanly
        if (tid == 0u) { s_peeled_off = 0u; s_peeled_cnt = 0u; s_block_flag = 0u; }
        if (!stabilized_clean && !maxgen_clean && s_peel_aborted == 0u && s_npeeled > 0u &&
            allow_odd_phase && d_peeled_out != nullptr) {
            if (tid == 0u) {
                bool all_gliders = true;
                for (uint32_t pi = 0u; pi < s_npeeled; ++pi) {
                    const PeeledSoupShip& ps = s_peeled[pi];
                    if (ps.period != 4u || ps.dx == 0 || ps.dy == 0) {
                        all_gliders = false;
                        break;
                    }
                }
                if (all_gliders) {
                    const uint32_t poff = atomicAdd(&d_counts->n_peeled_out, s_npeeled);
                    if (poff + s_npeeled <= peeled_cap) {
                        for (uint32_t pi = 0u; pi < s_npeeled; ++pi) {
                            const PeeledSoupShip& ps = s_peeled[pi];
                            d_peeled_out[poff + pi] = GpuExportedShip{
                                ps.x0, ps.y0, ps.dx, ps.dy, ps.period, ps.ship_class, ps.gen_peeled};
                        }
                        s_peeled_off = poff;
                        s_peeled_cnt = s_npeeled;
                        s_block_flag = 1u;
                    }
                }
            }
        }
        __syncthreads();
        const bool exported_peeled = (s_block_flag != 0u);

        // If peel aborted in 128x128, promote the exact unpeeled Stage-A exit state (n_peeled=0) to 256x256
        // where the rim is 2x further from the active center! Zero approximation!
        if (!stabilized_clean && !maxgen_clean && !exported_peeled &&
            s_peel_aborted != 0u && enable_stage_b2 && !bypass_stage_a) {
            const StageBMeta meta = d_b_in_meta[b_idx];
            if (tid == 0u) {
                const uint32_t slot2 = atomicAdd(&d_counts->n_b2_in, 1u);
                s_item_slot = slot2;
                if (slot2 < b2_cap) {
                    d_b2_in_meta[slot2] = meta;
                    B2PeeledCarry& carry = d_b2_in_peeled[slot2];
                    carry.orig_b_idx = b_idx;
                    carry.n_peeled = 0u;
                }
            }
            __syncthreads();
            if (s_item_slot < b2_cap) {
                uint4 oc = make_uint4(0u, 0u, 0u, 0u);
                uint4 op = make_uint4(0u, 0u, 0u, 0u);
                if (tid >= 32u && tid < 96u) {
                    const uint2 r = reinterpret_cast<const uint2*>(
                        d_b_in_cur + static_cast<size_t>(b_idx) * 64)[tid - 32u];
                    const uint2 pr = reinterpret_cast<const uint2*>(
                        d_b_in_prev + static_cast<size_t>(b_idx) * 64)[tid - 32u];
                    oc = make_uint4(0u, r.x, r.y, 0u);
                    op = make_uint4(0u, pr.x, pr.y, 0u);
                }
                const size_t base2 = static_cast<size_t>(s_item_slot) * 128u;
                d_b2_in_cur[base2 + tid] = oc;
                d_b2_in_prev[base2 + tid] = op;
                __syncthreads();
                continue;
            }
        }

        // If ships were peeled AND the soup did NOT cleanly finish (and wasn't promoted to B2 or exported cleanly),
        // fall back cleanly to CPU using the exact unpeeled Stage-A exit state! Zero approximation!
        if (!stabilized_clean && !maxgen_clean && !exported_peeled && (s_npeeled > 0u || s_peel_aborted != 0u)) {
            const StageBMeta meta = d_b_in_meta[b_idx];
            uint64_t orig_c = 0ULL;
            uint64_t orig_p = 0ULL;
            if (tid < 64u) {
                orig_c = d_b_in_cur[static_cast<size_t>(b_idx) * 64 + tid];
                orig_p = d_b_in_prev[static_cast<size_t>(b_idx) * 64 + tid];
            }
            if (tid == 0u) {
                s_item_slot = atomicAdd(&d_counts->n_a_items, 1u);
                s_payload_off = atomicAdd(&d_counts->n_a_u64, 128u);
                d_a_headers[s_item_slot] = GpuSoupCompactHeader{
                    soup_local_idx, GPU_SOUP_PROMOTE_CPU_64, meta.gen, 0, 63, s_payload_off, 0u, 0u};
            }
            __syncthreads();
            if (tid < 64u) {
                d_a_payload[s_payload_off + tid] = orig_c;
                d_a_payload[s_payload_off + 64u + tid] = orig_p;
            }
            __syncthreads();
            continue;
        }

        // Record cleanly peeled ships for stabilized or max_gen soups!
        if ((stabilized_clean || maxgen_clean) && s_npeeled > 0u) {
            if (tid == 0u) {
                for (uint32_t pi = 0u; pi < s_npeeled; ++pi) {
                    atomicAdd(&d_counts->ship_counts[s_peeled[pi].ship_class], 1u);
                }
            }
        }

        if (empty_128 && (stabilized_clean || maxgen_clean)) {
            if (!is_sample) {
                if (tid == 0u) atomicAdd(&d_counts->empty_stage_b, 1u);
                __syncthreads();
                continue;
            }
        }

        uint32_t out_flags = 0u;
        if (stabilized_clean) {
            out_flags = GPU_SOUP_STABLE_128
                      | ((odd_phase && !hash_periodic) ? GPU_SOUP_ODD_PHASE : 0u)
                      | (hash_periodic ? GPU_SOUP_PERIODIC_GT2 : 0u);
        } else if (maxgen_clean) {
            out_flags = GPU_SOUP_MAXGEN_128;
        } else {
            out_flags = GPU_SOUP_PROMOTE_CPU_128;
        }

        uint4 out_cur = (stabilized_clean && ((odd_phase && !hash_periodic) || hash_use_p1)) ? p1 : cur;

        // GPU-side exact 8-shape ash stripping on stabilized/maxgen non-sample 128x128 soups (skip on hash_periodic)!
        if ((stabilized_clean || maxgen_clean) && !hash_periodic && !is_sample && ash_enable_mask != 0u) {
            store_row(y + 1, out_cur);
            const uint4 d5 = detail::dilate5_u4(out_cur);
            if (lane == 30) s_halo[0][warp_id * 2 + 0] = d5;
            if (lane == 31) s_halo[0][warp_id * 2 + 1] = d5;
            if (tid < GpuAshStripPlan::kNumShapes) s_ash_tot[tid] = 0u;
            __syncthreads();

            uint4 dm1 = make_uint4(
                __shfl_up_sync(0xFFFFFFFFu, d5.x, 1), __shfl_up_sync(0xFFFFFFFFu, d5.y, 1),
                __shfl_up_sync(0xFFFFFFFFu, d5.z, 1), __shfl_up_sync(0xFFFFFFFFu, d5.w, 1));
            uint4 dm2 = make_uint4(
                __shfl_up_sync(0xFFFFFFFFu, d5.x, 2), __shfl_up_sync(0xFFFFFFFFu, d5.y, 2),
                __shfl_up_sync(0xFFFFFFFFu, d5.z, 2), __shfl_up_sync(0xFFFFFFFFu, d5.w, 2));
            if (lane == 0) {
                dm1 = (warp_id > 0) ? s_halo[0][(warp_id - 1) * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
                dm2 = (warp_id > 0) ? s_halo[0][(warp_id - 1) * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
            } else if (lane == 1) {
                dm2 = (warp_id > 0) ? s_halo[0][(warp_id - 1) * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
            }
            const uint32_t r4[4] = {out_cur.x, out_cur.y, out_cur.z, out_cur.w};
            const uint32_t d5_m1[4] = {dm1.x, dm1.y, dm1.z, dm1.w};
            const uint32_t d5_m2[4] = {dm2.x, dm2.y, dm2.z, dm2.w};
            uint32_t local_ash[GpuAshStripPlan::kNumShapes]{};

            if ((out_cur.x | out_cur.y | out_cur.z | out_cur.w) != 0u) {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t rv = r4[w];
                    if (rv == 0u) continue;
                    const uint32_t l1 = (w > 0) ? __funnelshift_l(r4[w - 1], rv, 1) : (rv << 1);
                    const uint32_t l2 = (w > 0) ? __funnelshift_l(r4[w - 1], rv, 2) : (rv << 2);
                    uint32_t cand = rv & ~d5_m1[w] & ~d5_m2[w] & ~l1 & ~l2;
                    while (cand != 0u) {
                        const int bit = __ffs(static_cast<int>(cand)) - 1;
                        cand &= (cand - 1u);
                        const int sx = (w << 5) + bit;
                        int ax0 = 0, ay0 = 0;
                        uint32_t arows[4]{};
                        const int sid = detail::try_match_isolated_ash4<128, 4>(
                            s_plane, c_soup_ash, sx, y, ash_enable_mask, ax0, ay0, arows);
                        if (sid >= 0) {
                            ++local_ash[sid];
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                if (arows[r] != 0u && (ay0 + r) < 128) {
                                    detail::clear_row_bits_atomic<4>(
                                        s_plane[ay0 + r + 1], ax0, arows[r]);
                                }
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int s = 0; s < GpuAshStripPlan::kNumShapes; ++s) {
                uint32_t c = local_ash[s];
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
                }
                if (lane == 0 && c != 0u) {
                    atomicAdd(&s_ash_tot[s], c);
                }
            }
            __syncthreads();
            if (tid < GpuAshStripPlan::kNumShapes && s_ash_tot[tid] != 0u) {
                atomicAdd(&d_counts->ash_counts[tid], s_ash_tot[tid]);
            }
            out_cur = load_row(y + 1);
            if (!__syncthreads_or((out_cur.x | out_cur.y | out_cur.z | out_cur.w) != 0u)) {
                if (tid == 0u) atomicAdd(&d_counts->empty_stage_b, 1u);
                __syncthreads();
                continue;
            }
        }

        const bool need_prev = (out_flags & GPU_SOUP_PROMOTE_CPU_128) != 0u;
        const bool row_nz = need_prev
            ? (((out_cur.x | out_cur.y | out_cur.z | out_cur.w | p1.x | p1.y | p1.z | p1.w) != 0u))
            : (((out_cur.x | out_cur.y | out_cur.z | out_cur.w) != 0u));

        const unsigned nz_mask = __ballot_sync(0xFFFFFFFFu, row_nz);
        if (lane == 0) s_warp_red[warp_id] = nz_mask;
        __syncthreads();

        if (tid == 0u) {
            int mn = 128;
            int mx = -1;
            for (int w = 0; w < 4; ++w) {
                const uint32_t m = s_warp_red[w];
                if (m != 0u) {
                    mn = min(mn, w * 32 + (__ffs(static_cast<int>(m)) - 1));
                    mx = max(mx, w * 32 + (31 - __clz(static_cast<int>(m))));
                }
            }
            if (mx < mn) {
                mn = 0;
                mx = -1;
            }
            s_min_y = mn;
            s_max_y = mx;
            const uint32_t nrows = (mx >= mn) ? static_cast<uint32_t>(mx - mn + 1) : 0u;
            const uint32_t mult = need_prev ? 2u : 1u;
            s_item_slot = atomicAdd(&d_counts->n_b_items, 1u);
            s_payload_off = (nrows > 0u) ? atomicAdd(&d_counts->n_b_u128, nrows * mult) : 0u;
            d_b_headers[s_item_slot] = GpuSoupCompactHeader{
                soup_local_idx, out_flags, gen, mn, mx, s_payload_off, s_peeled_off, s_peeled_cnt};
        }
        __syncthreads();

        const int mn = s_min_y;
        const int mx = s_max_y;
        if (mx >= mn && y >= mn && y <= mx) {
            const uint32_t nrows = static_cast<uint32_t>(mx - mn + 1);
            const uint32_t row_idx = static_cast<uint32_t>(y - mn);
            d_b_payload[s_payload_off + row_idx] = out_cur;
            if (need_prev) {
                d_b_payload[s_payload_off + nrows + row_idx] = p1;
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Stage B2-GPU: Warp-Shuffle Register-Resident 256x256 (256 threads/block, 1 row/thread)
//   - Entire 256x256 cur & p1 live in registers (uint4 lo, hi); hot loop uses
//     warp shuffles + 1 KiB ping-pong s_halo (zero s_plane traffic in hot loop!)
//   - Single 8.25 KiB s_plane touched ONLY during rare rim-peel / ash-strip
//   - Carries peeled ships seamlessly from Stage B (128x128), full rim peeling
//   - 32-slot 8-gen-stride 128-bit grid-hash periodicity with min-pop phase seek
//   - Exact 8-shape GPU ash stripping & clean promotion to Stage B3 (512x512)
// -----------------------------------------------------------------------------

template <GpuRuleTier Tier>
__global__ __launch_bounds__(256, 3) void stage_b2_256_kernel(const uint64_t* __restrict__ d_b_in_cur,
                                    const uint64_t* __restrict__ d_b_in_prev,
                                    const StageBMeta* __restrict__ d_b_in_meta,
                                    const uint4* __restrict__ d_b2_in_cur,
                                    const uint4* __restrict__ d_b2_in_prev,
                                    const StageBMeta* __restrict__ d_b2_in_meta,
                                    const B2PeeledCarry* __restrict__ d_b2_in_peeled,
                                    uint32_t b2_cap,
                                    uint64_t base_soup_idx,
                                    uint64_t sample_count,
                                    int max_gen,
                                    int limit_gen,
                                    uint32_t ash_enable_mask,
                                    bool allow_odd_phase,
                                    bool enable_stage_b3,
                                    uint32_t b3_cap,
                                    BatchCounters* __restrict__ d_counts,
                                    GpuSoupCompactHeader* __restrict__ d_a_headers,
                                    uint64_t* __restrict__ d_a_payload,
                                    GpuSoupCompactHeader* __restrict__ d_b2_headers,
                                    uint4* __restrict__ d_b2_payload,
                                    uint4* __restrict__ d_b3_in_cur,
                                    uint4* __restrict__ d_b3_in_prev,
                                    StageBMeta* __restrict__ d_b3_in_meta,
                                    GpuExportedShip* __restrict__ d_peeled_out,
                                    uint32_t peeled_cap) {
    extern __shared__ uint32_t s_dyn_regs[];
    __shared__ uint32_t s_plane[258][8];
    __shared__ uint4 s_halo[2][16][2];
    __shared__ uint32_t s_warp_red[8];
    __shared__ uint32_t s_loop_flags[2];
    __shared__ int ray_warp_min[8];
    __shared__ uint32_t s_changed_cols[2][8];
    __shared__ uint32_t s_work_idx;
    __shared__ uint32_t s_block_flag;
    __shared__ detail::PeriodHistory history;
    __shared__ uint64_t s_w_h0[8];
    __shared__ uint64_t s_w_h1[8];
    __shared__ uint32_t s_w_pop[8];
    __shared__ int s_min_y;
    __shared__ int s_max_y;
    __shared__ uint32_t s_item_slot;
    __shared__ uint32_t s_payload_off;
    __shared__ uint32_t s_peeled_off;
    __shared__ uint32_t s_peeled_cnt;
    __shared__ CandSoupShip s_cands[kMaxCandShips];
    __shared__ uint32_t s_ncands;
    __shared__ uint32_t s_cand_blocked[kMaxCandShips];
    __shared__ PeeledSoupShip s_peeled[kMaxPeeledShips];
    __shared__ uint32_t s_npeeled;
    __shared__ uint32_t s_orig_b_idx;
    __shared__ uint32_t s_peel_aborted;
    __shared__ uint32_t s_seek_target;
    __shared__ int s_seek_rem;
    __shared__ uint32_t s_ash_tot[GpuAshStripPlan::kNumShapes];

    const uint32_t tid = threadIdx.x;  // 0..255 -> 1 row per thread!
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int y = static_cast<int>(tid);

    const uint32_t raw_in = d_counts->n_b2_in;
    const uint32_t total_b2 = (raw_in < b2_cap) ? raw_in : b2_cap;
    if (total_b2 == 0u) return;

    const bool has_ships = (c_soup_ships.num_entries > 0u);
    constexpr uint32_t kColBorderLo = 0x00000003u;
    constexpr uint32_t kColBorderHi = 0xC0000000u;

    auto store_plane_row = [&](int row_slot, uint4 lo, uint4 hi) {
        s_plane[row_slot][0] = lo.x; s_plane[row_slot][1] = lo.y;
        s_plane[row_slot][2] = lo.z; s_plane[row_slot][3] = lo.w;
        s_plane[row_slot][4] = hi.x; s_plane[row_slot][5] = hi.y;
        s_plane[row_slot][6] = hi.z; s_plane[row_slot][7] = hi.w;
    };
    auto load_plane_row = [&](int row_slot, uint4& lo, uint4& hi) {
        lo = make_uint4(s_plane[row_slot][0], s_plane[row_slot][1], s_plane[row_slot][2], s_plane[row_slot][3]);
        hi = make_uint4(s_plane[row_slot][4], s_plane[row_slot][5], s_plane[row_slot][6], s_plane[row_slot][7]);
    };

    auto eval_row_256_from_halo = [&](uint4 in_lo, uint4 in_hi, int hslot, uint4& out_lo, uint4& out_hi, uint32_t columns) {
        uint4 rn_lo = make_uint4(
            __shfl_up_sync(0xFFFFFFFFu, in_lo.x, 1), __shfl_up_sync(0xFFFFFFFFu, in_lo.y, 1),
            __shfl_up_sync(0xFFFFFFFFu, in_lo.z, 1), __shfl_up_sync(0xFFFFFFFFu, in_lo.w, 1));
        uint4 rn_hi = make_uint4(
            __shfl_up_sync(0xFFFFFFFFu, in_hi.x, 1), __shfl_up_sync(0xFFFFFFFFu, in_hi.y, 1),
            __shfl_up_sync(0xFFFFFFFFu, in_hi.z, 1), __shfl_up_sync(0xFFFFFFFFu, in_hi.w, 1));
        if (lane == 0) {
            rn_lo = (warp_id > 0) ? s_halo[hslot][(warp_id - 1) * 2 + 1][0] : make_uint4(0u, 0u, 0u, 0u);
            rn_hi = (warp_id > 0) ? s_halo[hslot][(warp_id - 1) * 2 + 1][1] : make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 rs_lo = make_uint4(
            __shfl_down_sync(0xFFFFFFFFu, in_lo.x, 1), __shfl_down_sync(0xFFFFFFFFu, in_lo.y, 1),
            __shfl_down_sync(0xFFFFFFFFu, in_lo.z, 1), __shfl_down_sync(0xFFFFFFFFu, in_lo.w, 1));
        uint4 rs_hi = make_uint4(
            __shfl_down_sync(0xFFFFFFFFu, in_hi.x, 1), __shfl_down_sync(0xFFFFFFFFu, in_hi.y, 1),
            __shfl_down_sync(0xFFFFFFFFu, in_hi.z, 1), __shfl_down_sync(0xFFFFFFFFu, in_hi.w, 1));
        if (lane == 31) {
            rs_lo = (warp_id < 7) ? s_halo[hslot][(warp_id + 1) * 2 + 0][0] : make_uint4(0u, 0u, 0u, 0u);
            rs_hi = (warp_id < 7) ? s_halo[hslot][(warp_id + 1) * 2 + 0][1] : make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (Tier == GpuRuleTier::B3S23Fast)
            detail::vertical_life256(rn_lo, rn_hi, in_lo, in_hi, rs_lo, rs_hi, out_lo, out_hi, columns);
        else detail::eval_rule_row256_regs_tier<Tier>(
            c_soup_plan, s_dyn_regs, 256u, tid,
            rn_lo, rn_hi, in_lo, in_hi, rs_lo, rs_hi, out_lo, out_hi);
    };
    auto step_row_256 = [&](uint4 in_lo, uint4 in_hi, int hslot, uint4& out_lo, uint4& out_hi) {
        if (lane == 0) {
            s_halo[hslot][warp_id * 2 + 0][0] = in_lo;
            s_halo[hslot][warp_id * 2 + 0][1] = in_hi;
        }
        if (lane == 31) {
            s_halo[hslot][warp_id * 2 + 1][0] = in_lo;
            s_halo[hslot][warp_id * 2 + 1][1] = in_hi;
        }
        __syncthreads();
        out_lo = out_hi = make_uint4(0u, 0u, 0u, 0u);
        eval_row_256_from_halo(in_lo, in_hi, hslot, out_lo, out_hi, 255u);
    };

    if (tid < 128u) history.buckets[tid] = 0;
    if (tid < 32u) history.h0[tid] = 0;
    while (true) {
        if (tid == 0u) s_work_idx = atomicAdd(&d_counts->next_b2, 1u);
        __syncthreads();
        const uint32_t b2_idx = s_work_idx;
        if (b2_idx >= total_b2) break;

        if (tid == 0u) {
            for (int w = 0; w < 8; ++w) {
                s_plane[0][w] = 0u;
                s_plane[257][w] = 0u;
            }
            const B2PeeledCarry& carry = d_b2_in_peeled[b2_idx];
            s_orig_b_idx = carry.orig_b_idx;
            const uint32_t np = (carry.n_peeled <= kMaxPeeledShips) ? carry.n_peeled : kMaxPeeledShips;
            s_npeeled = np;
            for (uint32_t pi = 0u; pi < np; ++pi) {
                s_peeled[pi] = carry.ships[pi];
            }
            s_peel_aborted = 0u;
            s_seek_rem = 0;
            s_seek_target = 0u;
            s_loop_flags[0] = 0u;
            s_loop_flags[1] = 0u;
        }

        const StageBMeta meta = d_b2_in_meta[b2_idx];
        const uint32_t soup_local_idx = meta.local_idx;
        int gen = meta.gen;

        uint4 cur_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 cur_hi = make_uint4(0u, 0u, 0u, 0u);
        uint4 p1_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 p1_hi = make_uint4(0u, 0u, 0u, 0u);
        if (y >= 64 && y < 192) {
            const uint4 c = d_b2_in_cur[static_cast<size_t>(b2_idx) * 128u + static_cast<size_t>(y - 64)];
            const uint4 pr = d_b2_in_prev[static_cast<size_t>(b2_idx) * 128u + static_cast<size_t>(y - 64)];
            cur_lo = make_uint4(0u, 0u, c.x, c.y);
            cur_hi = make_uint4(c.z, c.w, 0u, 0u);
            p1_lo = make_uint4(0u, 0u, pr.x, pr.y);
            p1_hi = make_uint4(pr.z, pr.w, 0u, 0u);
        }
        if (lane == 0) {
            s_halo[0][warp_id * 2 + 0][0] = cur_lo;
            s_halo[0][warp_id * 2 + 0][1] = cur_hi;
        }
        if (lane == 31) {
            s_halo[0][warp_id * 2 + 1][0] = cur_lo;
            s_halo[0][warp_id * 2 + 1][1] = cur_hi;
        }
        __syncthreads();

        const bool is_sample = (base_soup_idx + static_cast<uint64_t>(soup_local_idx)) < sample_count;
        const bool can_peel = has_ships && !is_sample && (s_orig_b_idx != 0xFFFFFFFFu);
        const bool enable_hash_period = !is_sample && (max_gen >= 2048);

        bool p2_eq = false;
        bool border_256 = false;
        bool empty_256 = false;
        bool odd_phase = false;
        bool hash_periodic = false;
        bool hash_use_p1 = false;
        int steps_in_b2 = 0;
        int steps_since_peel = (s_npeeled > 0u) ? 0 : 1000000;
        int hash_cnt = 0;
        int cand_period_slots = 0;

        auto verify_all_peeled_rays_256 = [&](uint4 rlo, uint4 rhi, int cur_g) -> bool {
            const uint32_t r8[8] = {rlo.x, rlo.y, rlo.z, rlo.w, rhi.x, rhi.y, rhi.z, rhi.w};
            bool bad = false;
            const uint32_t np = s_npeeled;
            for (uint32_t pi = 0u; pi < np; ++pi) {
                if (soup_peeled_quadrant_violated<8>(y, r8, s_peeled[pi], cur_g)) {
                    bad = true;
                    break;
                }
            }
            return !__syncthreads_or(bad);
        };

        // Positive budgets prove future four-generation checks; changes in
        // the track set invalidate them. A terminal check of BOTH original
        // phase boards remains unconditional, whether or not we have a budget.
        int ray_checks_left=0;
        auto checked_ray_budget=[&]() -> int {
            const uint32_t row[8]={cur_lo.x,cur_lo.y,cur_lo.z,cur_lo.w,
                                   cur_hi.x,cur_hi.y,cur_hi.z,cur_hi.w};
            int lo=256,hi=-1;
            #pragma unroll
            for(int w=0;w<8;++w) if(row[w]) {
                lo=min(lo,32*w+(__ffs(static_cast<int>(row[w]))-1));
                hi=max(hi,32*w+31-__clz(row[w]));
            }
            int gap=33;
            if(hi>=0) for(uint32_t k=0;k<s_npeeled && gap>0;++k)
                gap=min(gap,detail::peeled_ray_row_gap(y,lo,hi,s_peeled[k],gen));
            #pragma unroll
            for(int off=16;off;off>>=1)gap=min(gap,__shfl_down_sync(0xffffffffu,gap,off));
            if(lane==0)ray_warp_min[warp_id]=gap;
            __syncthreads();
            int block_gap=33;
            #pragma unroll
            for(int w=0;w<8;++w)block_gap=min(block_gap,ray_warp_min[w]);
            return detail::safe_four_checks(block_gap);
        };

        uint32_t awake_cols = 255u;
        while (gen + 2 <= limit_gen) {
            const uint32_t evolve = steps_since_peel == 0 ? 255u : awake_cols;
            uint4 p1_new_lo = p1_lo, p1_new_hi = p1_hi;
            uint4 cur_new_lo = cur_lo, cur_new_hi = cur_hi;
            if (evolve) eval_row_256_from_halo(cur_lo, cur_hi, 0, p1_new_lo, p1_new_hi, evolve);
            if (lane == 0) {
                s_halo[1][warp_id * 2 + 0][0] = p1_new_lo;
                s_halo[1][warp_id * 2 + 0][1] = p1_new_hi;
            }
            if (lane == 31) {
                s_halo[1][warp_id * 2 + 1][0] = p1_new_lo;
                s_halo[1][warp_id * 2 + 1][1] = p1_new_hi;
            }
            __syncthreads();
            if (evolve) eval_row_256_from_halo(p1_new_lo, p1_new_hi, 1, cur_new_lo, cur_new_hi, evolve);

            const int fslot = (steps_in_b2 >> 1) & 1;
            gen += 2;
            steps_in_b2 += 2;
            steps_since_peel += 2;

            const uint32_t b_lo_x = cur_new_lo.x | p1_new_lo.x;
            const uint32_t b_hi_w = cur_new_hi.w | p1_new_hi.w;
            const uint32_t both_or =
                b_lo_x | cur_new_lo.y | p1_new_lo.y | cur_new_lo.z | p1_new_lo.z | cur_new_lo.w | p1_new_lo.w |
                cur_new_hi.x | p1_new_hi.x | cur_new_hi.y | p1_new_hi.y | cur_new_hi.z | p1_new_hi.z | b_hi_w;

            const bool lane_border =
                ((b_lo_x & kColBorderLo) != 0u) ||
                ((b_hi_w & kColBorderHi) != 0u) ||
                ((y <= 1 || y >= 254) && (both_or != 0u));
            const uint32_t d_lo_x = cur_new_lo.x ^ cur_lo.x;
            const uint32_t d_hi_w = cur_new_hi.w ^ cur_hi.w;
            const uint32_t diff2 =
                d_lo_x | (cur_new_lo.y ^ cur_lo.y) | (cur_new_lo.z ^ cur_lo.z) | (cur_new_lo.w ^ cur_lo.w) |
                (cur_new_hi.x ^ cur_hi.x) | (cur_new_hi.y ^ cur_hi.y) | (cur_new_hi.z ^ cur_hi.z) | d_hi_w;
            const uint32_t diff_odd =
                (p1_new_lo.x ^ p1_lo.x) | (p1_new_lo.y ^ p1_lo.y) | (p1_new_lo.z ^ p1_lo.z) | (p1_new_lo.w ^ p1_lo.w) |
                (p1_new_hi.x ^ p1_hi.x) | (p1_new_hi.y ^ p1_hi.y) | (p1_new_hi.z ^ p1_hi.z) | (p1_new_hi.w ^ p1_hi.w);

            uint32_t warp_bits = 0u;
            if (__any_sync(0xFFFFFFFFu, lane_border)) warp_bits |= 1u;
            if constexpr (Tier == GpuRuleTier::B3S23Fast) {
                const uint32_t dv[8] = {d_lo_x, cur_new_lo.y ^ cur_lo.y, cur_new_lo.z ^ cur_lo.z,
                    cur_new_lo.w ^ cur_lo.w, cur_new_hi.x ^ cur_hi.x, cur_new_hi.y ^ cur_hi.y,
                    cur_new_hi.z ^ cur_hi.z, d_hi_w};
                uint32_t columns = 0u;
                #pragma unroll
                for (unsigned w = 0; w < 8; ++w) columns |= detail::pair_column_wake(dv[w], 1u << w);
                uint32_t grouped = detail::pack_column_wake<8>(columns, static_cast<unsigned>(lane));
                #pragma unroll
                for (int delta = 16; delta >= 1; delta >>= 1)
                    grouped |= __shfl_down_sync(0xffffffffu, grouped, delta);
                if (lane == 0) s_changed_cols[fslot][warp_id] = grouped;
                if (grouped & 255u) warp_bits |= 2u;
            } else {
                warp_bits |= pair_change_flags(__ballot_sync(0xFFFFFFFFu, diff2 != 0u), warp_id);
            }
            if (__any_sync(0xFFFFFFFFu, both_or != 0u)) warp_bits |= 4u;
            if (__any_sync(0xFFFFFFFFu, diff_odd != 0u)) warp_bits |= 8u;
            if (lane == 0) {
                s_halo[0][warp_id * 2 + 0][0] = cur_new_lo;
                s_halo[0][warp_id * 2 + 0][1] = cur_new_hi;
            }
            if (lane == 31) {
                s_halo[0][warp_id * 2 + 1][0] = cur_new_lo;
                s_halo[0][warp_id * 2 + 1][1] = cur_new_hi;
            }
            if (tid == 0u) s_loop_flags[fslot ^ 1] = 0u;
            if (lane == 0 && warp_bits != 0u) atomicOr(&s_loop_flags[fslot], warp_bits);
            __syncthreads();

            const uint32_t bflags = s_loop_flags[fslot];
            if constexpr (Tier == GpuRuleTier::B3S23Fast) {
                awake_cols = detail::merge_column_wake<8>(s_changed_cols[fslot][warp_id],
                    warp_id > 0 ? s_changed_cols[fslot][warp_id - 1] : 0u,
                    warp_id < 7 ? s_changed_cols[fslot][warp_id + 1] : 0u);
            } else {
                awake_cols = (bflags & (1u << (5u + warp_id))) != 0u ? 255u : 0u;
            }
            border_256 = (bflags & 1u) != 0u;
            p2_eq = (steps_since_peel >= 4) && ((bflags & 2u) == 0u);
            empty_256 = ((bflags & 4u) == 0u) && !border_256;
            odd_phase = p2_eq && !border_256 &&
                        allow_odd_phase && (s_npeeled == 0u) &&
                        (gen >= 4) && ((bflags & 8u) == 0u);

            cur_lo = cur_new_lo; cur_hi = cur_new_hi;
            p1_lo = p1_new_lo;   p1_hi = p1_new_hi;

            if (border_256 || p2_eq || empty_256) {
                if (s_npeeled > 0u) {
                    const uint4 blo = make_uint4(cur_lo.x | p1_lo.x, cur_lo.y | p1_lo.y,
                                                 cur_lo.z | p1_lo.z, cur_lo.w | p1_lo.w);
                    const uint4 bhi = make_uint4(cur_hi.x | p1_hi.x, cur_hi.y | p1_hi.y,
                                                 cur_hi.z | p1_hi.z, cur_hi.w | p1_hi.w);
                    if (!verify_all_peeled_rays_256(blo, bhi, gen)) {
                        if (tid == 0u) s_peel_aborted = 1u;
                        __syncthreads();
                    }
                }
                break;
            }

            // Speed-of-light strict ray verification every 4 gens
            if (s_npeeled > 0u && ((steps_in_b2 & 3) == 0)) {
                bool clear;
                if constexpr(Tier==GpuRuleTier::B3S23Fast) {
                    if(ray_checks_left>0) { --ray_checks_left;clear=true; }
                    else { ray_checks_left=checked_ray_budget();clear=ray_checks_left>=0; }
                } else {
                    clear=verify_all_peeled_rays_256(cur_lo,cur_hi,gen);
                }
                if (!clear) {
                    if (tid == 0u) s_peel_aborted = 1u;
                    __syncthreads();
                    break;
                }
            }

            // Deterministic Multi-Ship Sound Rim Peeling every 8 gens when ACTIVE (diff2!=0) cells enter band [4..27]/[228..251]
            if (can_peel && ((gen & 7) == 0)) {
                const bool rim_row =
                    (((d_lo_x | d_hi_w) & 0x0FFFFFF0u) != 0u) ||
                    ((y >= 4 && y <= 27) && (diff2 != 0u)) ||
                    ((y >= 228 && y <= 251) && (diff2 != 0u));

                if (__syncthreads_or(rim_row)) {
                    store_plane_row(y + 1, cur_lo, cur_hi);
                    uint4 d5_lo, d5_hi;
                    detail::dilate5_u4_pair(cur_lo, cur_hi, d5_lo, d5_hi);
                    if (lane == 30) {
                        s_halo[1][warp_id * 2 + 0][0] = d5_lo;
                        s_halo[1][warp_id * 2 + 0][1] = d5_hi;
                    }
                    if (lane == 31) {
                        s_halo[1][warp_id * 2 + 1][0] = d5_lo;
                        s_halo[1][warp_id * 2 + 1][1] = d5_hi;
                    }
                    if (tid == 0u) s_ncands = 0u;
                    __syncthreads();

                    uint4 dm1_lo = make_uint4(
                        __shfl_up_sync(0xFFFFFFFFu, d5_lo.x, 1), __shfl_up_sync(0xFFFFFFFFu, d5_lo.y, 1),
                        __shfl_up_sync(0xFFFFFFFFu, d5_lo.z, 1), __shfl_up_sync(0xFFFFFFFFu, d5_lo.w, 1));
                    uint4 dm1_hi = make_uint4(
                        __shfl_up_sync(0xFFFFFFFFu, d5_hi.x, 1), __shfl_up_sync(0xFFFFFFFFu, d5_hi.y, 1),
                        __shfl_up_sync(0xFFFFFFFFu, d5_hi.z, 1), __shfl_up_sync(0xFFFFFFFFu, d5_hi.w, 1));
                    uint4 dm2_lo = make_uint4(
                        __shfl_up_sync(0xFFFFFFFFu, d5_lo.x, 2), __shfl_up_sync(0xFFFFFFFFu, d5_lo.y, 2),
                        __shfl_up_sync(0xFFFFFFFFu, d5_lo.z, 2), __shfl_up_sync(0xFFFFFFFFu, d5_lo.w, 2));
                    uint4 dm2_hi = make_uint4(
                        __shfl_up_sync(0xFFFFFFFFu, d5_hi.x, 2), __shfl_up_sync(0xFFFFFFFFu, d5_hi.y, 2),
                        __shfl_up_sync(0xFFFFFFFFu, d5_hi.z, 2), __shfl_up_sync(0xFFFFFFFFu, d5_hi.w, 2));
                    if (lane == 0) {
                        dm1_lo = (warp_id > 0) ? s_halo[1][(warp_id - 1) * 2 + 1][0] : make_uint4(0u, 0u, 0u, 0u);
                        dm1_hi = (warp_id > 0) ? s_halo[1][(warp_id - 1) * 2 + 1][1] : make_uint4(0u, 0u, 0u, 0u);
                        dm2_lo = (warp_id > 0) ? s_halo[1][(warp_id - 1) * 2 + 0][0] : make_uint4(0u, 0u, 0u, 0u);
                        dm2_hi = (warp_id > 0) ? s_halo[1][(warp_id - 1) * 2 + 0][1] : make_uint4(0u, 0u, 0u, 0u);
                    } else if (lane == 1) {
                        dm2_lo = (warp_id > 0) ? s_halo[1][(warp_id - 1) * 2 + 1][0] : make_uint4(0u, 0u, 0u, 0u);
                        dm2_hi = (warp_id > 0) ? s_halo[1][(warp_id - 1) * 2 + 1][1] : make_uint4(0u, 0u, 0u, 0u);
                    }
                    const uint32_t r8[8] = {cur_lo.x, cur_lo.y, cur_lo.z, cur_lo.w, cur_hi.x, cur_hi.y, cur_hi.z, cur_hi.w};
                    const uint32_t d5_m1[8] = {dm1_lo.x, dm1_lo.y, dm1_lo.z, dm1_lo.w, dm1_hi.x, dm1_hi.y, dm1_hi.z, dm1_hi.w};
                    const uint32_t d5_m2[8] = {dm2_lo.x, dm2_lo.y, dm2_lo.z, dm2_lo.w, dm2_hi.x, dm2_hi.y, dm2_hi.z, dm2_hi.w};

                    if (y >= 4 && y <= 251) {
                        const bool full_row_rim = (y <= 27 || y >= 228);
                        for (int w = 0; w < 8; ++w) {
                            if (!full_row_rim && w != 0 && w != 7) continue;
                            const uint32_t rv = r8[w];
                            if (rv == 0u) continue;
                            const uint32_t l1 = (w > 0) ? __funnelshift_l(r8[w - 1], rv, 1) : (rv << 1);
                            const uint32_t l2 = (w > 0) ? __funnelshift_l(r8[w - 1], rv, 2) : (rv << 2);
                            uint32_t cand = rv & ~d5_m1[w] & ~d5_m2[w] & ~l1 & ~l2;
                            if (!full_row_rim) {
                                cand &= 0x0FFFFFF0u;
                            } else if (w == 0) {
                                cand &= 0xFFFFFFF0u;
                            } else if (w == 7) {
                                cand &= 0x0FFFFFFFu;
                            }
                            while (cand != 0u) {
                                const int bit = __ffs(static_cast<int>(cand)) - 1;
                                cand &= (cand - 1u);
                                const int sx = (w << 5) + bit;
                                int sx0 = 0, sy0 = 0;
                                uint8_t sw = 0, sh = 0;
                                uint32_t srows[6]{};
                                const int eidx = detail::try_match_isolated_ship6<256, 8>(
                                    s_plane, c_soup_ships, sx, y, sx0, sy0, sw, sh, srows);
                                if (eidx >= 0) {
                                    const GpuShipEntry& se = c_soup_ships.entries[eidx];
                                    const bool near_outward =
                                        (se.dx > 0 && sx0 >= 224) ||
                                        (se.dx < 0 && sx0 + static_cast<int>(sw) <= 32) ||
                                        (se.dy > 0 && sy0 >= 224) ||
                                        (se.dy < 0 && sy0 + static_cast<int>(sh) <= 32);
                                    if (near_outward) {
                                        const uint32_t slot = atomicAdd(&s_ncands, 1u);
                                        if (slot < kMaxCandShips) {
                                            CandSoupShip cs{};
                                            cs.x0 = static_cast<int16_t>(sx0);
                                            cs.y0 = static_cast<int16_t>(sy0);
                                            cs.dx = se.dx;
                                            cs.dy = se.dy;
                                            cs.w = sw;
                                            cs.h = sh;
                                            cs.period = se.period;
                                            cs.ship_class = se.ship_class;
                                            for (int k = 0; k < 6; ++k) cs.rows6[k] = srows[k];
                                            s_cands[slot] = cs;
                                            s_cand_blocked[slot] = 0u;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();

                    const uint32_t nc = (s_ncands > kMaxCandShips) ? kMaxCandShips : s_ncands;
                    if (nc > 0u) {
                        for (uint32_t k = 0u; k < nc; ++k) {
                            if (soup_ship_sep_violated<8>(y, r8, s_cands[k])) {
                                atomicOr(&s_cand_blocked[k], 1u);
                            }
                        }
                        __syncthreads();

                        if (tid == 0u) {
                            uint32_t order[kMaxCandShips];
                            for (uint32_t i = 0u; i < nc; ++i) order[i] = i;
                            for (uint32_t i = 1u; i < nc; ++i) {
                                const uint32_t key = order[i];
                                const int ky = s_cands[key].y0;
                                const int kx = s_cands[key].x0;
                                uint32_t j = i;
                                while (j > 0u) {
                                    const uint32_t prev = order[j - 1u];
                                    if (s_cands[prev].y0 < ky || (s_cands[prev].y0 == ky && s_cands[prev].x0 <= kx)) break;
                                    order[j] = prev;
                                    --j;
                                }
                                order[j] = key;
                            }
                            uint32_t peeled_now = 0u;
                            for (uint32_t oi = 0u; oi < nc; ++oi) {
                                const uint32_t k = order[oi];
                                if (s_cand_blocked[k] != 0u) continue;
                                if (s_npeeled >= kMaxPeeledShips) break;
                                bool ok_prev = true;
                                for (uint32_t pi = 0u; pi < s_npeeled; ++pi) {
                                    if (!soup_ships_pairwise_clear(s_cands[k], s_peeled[pi], gen)) {
                                        ok_prev = false;
                                        break;
                                    }
                                }
                                if (ok_prev) {
                                    const CandSoupShip& cs = s_cands[k];
                                    s_peeled[s_npeeled++] = PeeledSoupShip{
                                        cs.x0, cs.y0, cs.dx, cs.dy, cs.w, cs.h, cs.period, cs.ship_class, gen};
                                    for (int r = 0; r < static_cast<int>(cs.h); ++r) {
                                        detail::clear_row_bits_atomic<8>(s_plane[cs.y0 + r + 1], cs.x0, cs.rows6[r]);
                                    }
                                    ++peeled_now;
                                }
                            }
                            s_block_flag = peeled_now;
                        }
                        __syncthreads();

                        if (s_block_flag > 0u) {
                            load_plane_row(y + 1, cur_lo, cur_hi);
                            const uint32_t rem_nz = cur_lo.x | cur_lo.y | cur_lo.z | cur_lo.w |
                                                    cur_hi.x | cur_hi.y | cur_hi.z | cur_hi.w;
                            steps_since_peel = 0;
                            ray_checks_left=0; // newly peeled track has no certificate yet
                            hash_cnt = 0;
                            cand_period_slots = 0;
                            if (!__syncthreads_or(rem_nz != 0u)) {
                                empty_256 = true;
                                break;
                            }
                            if (lane == 0) {
                                s_halo[0][warp_id * 2 + 0][0] = cur_lo;
                                s_halo[0][warp_id * 2 + 0][1] = cur_hi;
                            }
                            if (lane == 31) {
                                s_halo[0][warp_id * 2 + 1][0] = cur_lo;
                                s_halo[0][warp_id * 2 + 1][1] = cur_hi;
                            }
                            __syncthreads();
                        }
                    }
                }
            }

            // If periodic cycle detected, seek the minimum-population phase over one period
            if (enable_hash_period && s_seek_rem > 0) {
                uint32_t pc = static_cast<uint32_t>(
                    __popc(cur_lo.x) + __popc(cur_lo.y) + __popc(cur_lo.z) + __popc(cur_lo.w) +
                    __popc(cur_hi.x) + __popc(cur_hi.y) + __popc(cur_hi.z) + __popc(cur_hi.w));
                uint32_t pp = static_cast<uint32_t>(
                    __popc(p1_lo.x) + __popc(p1_lo.y) + __popc(p1_lo.z) + __popc(p1_lo.w) +
                    __popc(p1_hi.x) + __popc(p1_hi.y) + __popc(p1_hi.z) + __popc(p1_hi.w));
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    pc += __shfl_xor_sync(0xFFFFFFFFu, pc, off);
                    pp += __shfl_xor_sync(0xFFFFFFFFu, pp, off);
                }
                if (lane == 0) {
                    s_w_pop[warp_id] = pc;
                    s_warp_red[warp_id] = pp;
                }
                __syncthreads();
                if (tid == 0u) {
                    uint32_t tot_c = 0u, tot_p = 0u;
                    #pragma unroll
                    for (int wp = 0; wp < 8; ++wp) { tot_c += s_w_pop[wp]; tot_p += s_warp_red[wp]; }
                    s_seek_rem -= 2;
                    if (tot_p <= s_seek_target) {
                        s_block_flag = 2u;
                    } else if (tot_c <= s_seek_target || s_seek_rem <= 0) {
                        s_block_flag = 1u;
                    } else {
                        s_block_flag = 0u;
                    }
                }
                __syncthreads();
                if (s_block_flag != 0u) {
                    hash_periodic = true;
                    hash_use_p1 = (s_block_flag == 2u);
                    if (s_npeeled > 0u) {
                        const uint4 blo = make_uint4(cur_lo.x | p1_lo.x, cur_lo.y | p1_lo.y,
                                                     cur_lo.z | p1_lo.z, cur_lo.w | p1_lo.w);
                        const uint4 bhi = make_uint4(cur_hi.x | p1_hi.x, cur_hi.y | p1_hi.y,
                                                     cur_hi.z | p1_hi.z, cur_hi.w | p1_hi.w);
                        if (!verify_all_peeled_rays_256(blo, bhi, gen)) {
                            if (tid == 0u) s_peel_aborted = 1u;
                            __syncthreads();
                        }
                    }
                    break;
                }
            }

            // Fast 32-slot 8-gen-stride 128-bit grid-hash periodicity detection starting at gen >= 256
            if (enable_hash_period && s_seek_rem <= 0 && (gen >= 256) && ((gen & 7) == 0) && (steps_since_peel >= 8)) {
                const uint64_t q0 = (static_cast<uint64_t>(cur_lo.y) << 32) | cur_lo.x;
                const uint64_t q1 = (static_cast<uint64_t>(cur_lo.w) << 32) | cur_lo.z;
                const uint64_t q2 = (static_cast<uint64_t>(cur_hi.y) << 32) | cur_hi.x;
                const uint64_t q3 = (static_cast<uint64_t>(cur_hi.w) << 32) | cur_hi.z;
                uint64_t lh0 = 0ULL, lh1 = 0ULL;
                uint32_t lpop = 0u;
                if ((q0 | q1 | q2 | q3) != 0ULL) {
                    const uint64_t y_tag = static_cast<uint64_t>(y + 1) * 0x9e3779b97f4a7c15ULL;
                    lh0 = soup_hash_mix64(q0 ^ y_tag ^ (q1 * 0x517cc1b727220a95ULL) ^
                                          (q2 * 0xbf58476d1ce4e5b9ULL) ^ (q3 * 0x94d049bb133111ebULL));
                    lh1 = soup_hash_mix64(q3 ^ (y_tag * 3ULL) ^ (q2 * 0x517cc1b727220a95ULL) ^
                                          (q1 * 0x94d049bb133111ebULL) ^ (q0 * 0xbf58476d1ce4e5b9ULL));
                    lpop = static_cast<uint32_t>(
                        __popc(cur_lo.x) + __popc(cur_lo.y) + __popc(cur_lo.z) + __popc(cur_lo.w) +
                        __popc(cur_hi.x) + __popc(cur_hi.y) + __popc(cur_hi.z) + __popc(cur_hi.w));
                }
                lh0 = warp_xor_u64(lh0);
                lh1 = warp_xor_u64(lh1);
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) lpop += __shfl_xor_sync(0xFFFFFFFFu, lpop, off);
                if (lane == 0) {
                    s_w_h0[warp_id] = lh0;
                    s_w_h1[warp_id] = lh1;
                    s_w_pop[warp_id] = lpop;
                }
                __syncthreads();
                if (tid == 0u) {
                    uint64_t h0 = 0ULL, h1 = 0ULL;
                    uint32_t pop = 0u;
                    #pragma unroll
                    for (int wp = 0; wp < 8; ++wp) {
                        h0 ^= s_w_h0[wp];
                        h1 ^= s_w_h1[wp];
                        pop += s_w_pop[wp];
                    }
                    if (history.append(h0, h1, pop, hash_cnt, cand_period_slots)) {
                        uint32_t mpop = pop;
                        for (int d = 1; d <= cand_period_slots; ++d) {
                            const uint32_t sp = history.population[(hash_cnt - 1 - d) & 31];
                            if (sp < mpop) mpop = sp;
                        }
                        if (pop <= mpop) {
                            s_block_flag = 1u;
                        } else {
                            s_seek_target = mpop;
                            s_seek_rem = cand_period_slots * 8 + 8;
                            s_block_flag = 0u;
                        }
                    } else {
                        s_block_flag = 0u;
                    }
                }
                __syncthreads();
                if (s_block_flag != 0u) {
                    hash_periodic = true;
                    if (s_npeeled > 0u) {
                        const uint4 blo = make_uint4(cur_lo.x | p1_lo.x, cur_lo.y | p1_lo.y,
                                                     cur_lo.z | p1_lo.z, cur_lo.w | p1_lo.w);
                        const uint4 bhi = make_uint4(cur_hi.x | p1_hi.x, cur_hi.y | p1_hi.y,
                                                     cur_hi.z | p1_hi.z, cur_hi.w | p1_hi.w);
                        if (!verify_all_peeled_rays_256(blo, bhi, gen)) {
                            if (tid == 0u) s_peel_aborted = 1u;
                            __syncthreads();
                        }
                    }
                    break;
                }
            }
        }

        // Verify peeled ship rays if loop ended via limit_gen
        if (!border_256 && !p2_eq && !empty_256 && !hash_periodic &&
            s_peel_aborted == 0u && s_npeeled > 0u) {
            const uint4 blo = make_uint4(cur_lo.x | p1_lo.x, cur_lo.y | p1_lo.y,
                                         cur_lo.z | p1_lo.z, cur_lo.w | p1_lo.w);
            const uint4 bhi = make_uint4(cur_hi.x | p1_hi.x, cur_hi.y | p1_hi.y,
                                         cur_hi.z | p1_hi.z, cur_hi.w | p1_hi.w);
            if (!verify_all_peeled_rays_256(blo, bhi, gen)) {
                if (tid == 0u) s_peel_aborted = 1u;
                __syncthreads();
            }
        }

        // Odd max_gen final step (only if no ships peeled)
        if (!border_256 && !p2_eq && !empty_256 && !hash_periodic && s_peel_aborted == 0u &&
            s_npeeled == 0u && limit_gen == max_gen && (limit_gen - gen) == 1) {
            uint4 nxt_lo, nxt_hi;
            step_row_256(cur_lo, cur_hi, 0, nxt_lo, nxt_hi);
            p1_lo = cur_lo; p1_hi = cur_hi;
            cur_lo = nxt_lo; cur_hi = nxt_hi;
            gen += 1;
            __syncthreads();
            const uint32_t cur_or = cur_lo.x | cur_lo.y | cur_lo.z | cur_lo.w |
                                    cur_hi.x | cur_hi.y | cur_hi.z | cur_hi.w;
            const bool lane_border =
                ((cur_lo.x & kColBorderLo) != 0u) ||
                ((cur_hi.w & kColBorderHi) != 0u) ||
                ((y <= 1 || y >= 254) && (cur_or != 0u));
            border_256 = __syncthreads_or(lane_border) != 0;
            empty_256 = (!__syncthreads_or(cur_or != 0u)) && !border_256;
        }

        const bool stabilized_clean = (p2_eq || empty_256 || hash_periodic) && !border_256 && (s_peel_aborted == 0u);
        const bool maxgen_clean = (gen >= max_gen) && !border_256 && (s_peel_aborted == 0u);

        // Export clean peeled diagonal gliders directly into FastSparseGrid24 on CPU when B3/S23 exits cleanly
        if (tid == 0u) { s_peeled_off = 0u; s_peeled_cnt = 0u; s_block_flag = 0u; }
        if (!stabilized_clean && !maxgen_clean && s_peel_aborted == 0u && s_npeeled > 0u &&
            allow_odd_phase && d_peeled_out != nullptr) {
            if (tid == 0u) {
                bool all_gliders = true;
                for (uint32_t pi = 0u; pi < s_npeeled; ++pi) {
                    const PeeledSoupShip& ps = s_peeled[pi];
                    if (ps.period != 4u || ps.dx == 0 || ps.dy == 0) {
                        all_gliders = false;
                        break;
                    }
                }
                if (all_gliders) {
                    const uint32_t poff = atomicAdd(&d_counts->n_peeled_out, s_npeeled);
                    if (poff + s_npeeled <= peeled_cap) {
                        for (uint32_t pi = 0u; pi < s_npeeled; ++pi) {
                            const PeeledSoupShip& ps = s_peeled[pi];
                            d_peeled_out[poff + pi] = GpuExportedShip{
                                ps.x0, ps.y0, ps.dx, ps.dy, ps.period, ps.ship_class, ps.gen_peeled};
                        }
                        s_peeled_off = poff;
                        s_peeled_cnt = s_npeeled;
                        s_block_flag = 1u;
                    }
                }
            }
        }
        __syncthreads();
        const bool exported_peeled = (s_block_flag != 0u);

        // If ships were peeled AND the soup did NOT cleanly finish (and wasn't exported cleanly),
        // fall back cleanly to CPU using exact unpeeled Stage-A snapshot! Zero approximation!
        if (!stabilized_clean && !maxgen_clean && !exported_peeled && (s_npeeled > 0u || s_peel_aborted != 0u)) {
            const uint32_t ob = s_orig_b_idx;
            const StageBMeta orig_meta = d_b_in_meta[ob];
            uint64_t orig_c = 0ULL;
            uint64_t orig_p = 0ULL;
            if (tid < 64u) {
                orig_c = d_b_in_cur[static_cast<size_t>(ob) * 64 + tid];
                orig_p = d_b_in_prev[static_cast<size_t>(ob) * 64 + tid];
            }
            if (tid == 0u) {
                s_item_slot = atomicAdd(&d_counts->n_a_items, 1u);
                s_payload_off = atomicAdd(&d_counts->n_a_u64, 128u);
                d_a_headers[s_item_slot] = GpuSoupCompactHeader{
                    soup_local_idx, GPU_SOUP_PROMOTE_CPU_64, orig_meta.gen, 0, 63, s_payload_off, 0u, 0u};
            }
            __syncthreads();
            if (tid < 64u) {
                d_a_payload[s_payload_off + tid] = orig_c;
                d_a_payload[s_payload_off + 64u + tid] = orig_p;
            }
            __syncthreads();
            continue;
        }

        // Record cleanly peeled ships for stabilized or max_gen soups!
        if ((stabilized_clean || maxgen_clean) && s_npeeled > 0u) {
            if (tid == 0u) {
                for (uint32_t pi = 0u; pi < s_npeeled; ++pi) {
                    atomicAdd(&d_counts->ship_counts[s_peeled[pi].ship_class], 1u);
                }
            }
        }

        if (empty_256 && (stabilized_clean || maxgen_clean)) {
            if (!is_sample) {
                if (tid == 0u) atomicAdd(&d_counts->empty_stage_b, 1u);
                __syncthreads();
                continue;
            }
        }

        // Promote clean border_256 overflow to Stage B3 (512x512) if enabled and capacity permits!
        if (!stabilized_clean && !maxgen_clean && enable_stage_b3 && border_256 &&
            s_npeeled == 0u && s_peel_aborted == 0u && gen < max_gen) {
            if (tid == 0u) {
                const uint32_t slot3 = atomicAdd(&d_counts->n_b3_in, 1u);
                s_item_slot = slot3;
                if (slot3 < b3_cap) {
                    d_b3_in_meta[slot3] = StageBMeta{soup_local_idx, gen};
                }
            }
            __syncthreads();
            if (s_item_slot < b3_cap) {
                const size_t base3 = static_cast<size_t>(s_item_slot) * 512u;
                d_b3_in_cur[base3 + static_cast<size_t>(y) * 2u + 0u] = cur_lo;
                d_b3_in_cur[base3 + static_cast<size_t>(y) * 2u + 1u] = cur_hi;
                d_b3_in_prev[base3 + static_cast<size_t>(y) * 2u + 0u] = p1_lo;
                d_b3_in_prev[base3 + static_cast<size_t>(y) * 2u + 1u] = p1_hi;
                __syncthreads();
                continue;
            }
        }

        uint32_t out_flags = 0u;
        if (stabilized_clean) {
            out_flags = GPU_SOUP_STABLE_256
                      | ((odd_phase && !hash_periodic) ? GPU_SOUP_ODD_PHASE : 0u)
                      | (hash_periodic ? GPU_SOUP_PERIODIC_GT2 : 0u);
        } else if (maxgen_clean) {
            out_flags = GPU_SOUP_MAXGEN_256;
        } else {
            out_flags = GPU_SOUP_PROMOTE_CPU_256;
        }

        const bool pick_p1 = (stabilized_clean && ((odd_phase && !hash_periodic) || hash_use_p1));
        uint4 out_lo = pick_p1 ? p1_lo : cur_lo;
        uint4 out_hi = pick_p1 ? p1_hi : cur_hi;

        // GPU-side exact 8-shape ash stripping on 256x256 stabilized/maxgen non-sample soups (skip on hash_periodic)!
        if ((stabilized_clean || maxgen_clean) && !hash_periodic && !is_sample && ash_enable_mask != 0u) {
            store_plane_row(y + 1, out_lo, out_hi);
            uint4 d5_lo, d5_hi;
            detail::dilate5_u4_pair(out_lo, out_hi, d5_lo, d5_hi);
            if (lane == 30) {
                s_halo[0][warp_id * 2 + 0][0] = d5_lo;
                s_halo[0][warp_id * 2 + 0][1] = d5_hi;
            }
            if (lane == 31) {
                s_halo[0][warp_id * 2 + 1][0] = d5_lo;
                s_halo[0][warp_id * 2 + 1][1] = d5_hi;
            }
            if (tid < GpuAshStripPlan::kNumShapes) s_ash_tot[tid] = 0u;
            __syncthreads();

            uint4 dm1_lo = make_uint4(
                __shfl_up_sync(0xFFFFFFFFu, d5_lo.x, 1), __shfl_up_sync(0xFFFFFFFFu, d5_lo.y, 1),
                __shfl_up_sync(0xFFFFFFFFu, d5_lo.z, 1), __shfl_up_sync(0xFFFFFFFFu, d5_lo.w, 1));
            uint4 dm1_hi = make_uint4(
                __shfl_up_sync(0xFFFFFFFFu, d5_hi.x, 1), __shfl_up_sync(0xFFFFFFFFu, d5_hi.y, 1),
                __shfl_up_sync(0xFFFFFFFFu, d5_hi.z, 1), __shfl_up_sync(0xFFFFFFFFu, d5_hi.w, 1));
            uint4 dm2_lo = make_uint4(
                __shfl_up_sync(0xFFFFFFFFu, d5_lo.x, 2), __shfl_up_sync(0xFFFFFFFFu, d5_lo.y, 2),
                __shfl_up_sync(0xFFFFFFFFu, d5_lo.z, 2), __shfl_up_sync(0xFFFFFFFFu, d5_lo.w, 2));
            uint4 dm2_hi = make_uint4(
                __shfl_up_sync(0xFFFFFFFFu, d5_hi.x, 2), __shfl_up_sync(0xFFFFFFFFu, d5_hi.y, 2),
                __shfl_up_sync(0xFFFFFFFFu, d5_hi.z, 2), __shfl_up_sync(0xFFFFFFFFu, d5_hi.w, 2));
            if (lane == 0) {
                dm1_lo = (warp_id > 0) ? s_halo[0][(warp_id - 1) * 2 + 1][0] : make_uint4(0u, 0u, 0u, 0u);
                dm1_hi = (warp_id > 0) ? s_halo[0][(warp_id - 1) * 2 + 1][1] : make_uint4(0u, 0u, 0u, 0u);
                dm2_lo = (warp_id > 0) ? s_halo[0][(warp_id - 1) * 2 + 0][0] : make_uint4(0u, 0u, 0u, 0u);
                dm2_hi = (warp_id > 0) ? s_halo[0][(warp_id - 1) * 2 + 0][1] : make_uint4(0u, 0u, 0u, 0u);
            } else if (lane == 1) {
                dm2_lo = (warp_id > 0) ? s_halo[0][(warp_id - 1) * 2 + 1][0] : make_uint4(0u, 0u, 0u, 0u);
                dm2_hi = (warp_id > 0) ? s_halo[0][(warp_id - 1) * 2 + 1][1] : make_uint4(0u, 0u, 0u, 0u);
            }

            uint32_t local_ash[GpuAshStripPlan::kNumShapes]{};
            const uint32_t r8[8] = {out_lo.x, out_lo.y, out_lo.z, out_lo.w, out_hi.x, out_hi.y, out_hi.z, out_hi.w};
            if ((out_lo.x | out_lo.y | out_lo.z | out_lo.w | out_hi.x | out_hi.y | out_hi.z | out_hi.w) != 0u) {
                const uint32_t d5_m1[8] = {dm1_lo.x, dm1_lo.y, dm1_lo.z, dm1_lo.w, dm1_hi.x, dm1_hi.y, dm1_hi.z, dm1_hi.w};
                const uint32_t d5_m2[8] = {dm2_lo.x, dm2_lo.y, dm2_lo.z, dm2_lo.w, dm2_hi.x, dm2_hi.y, dm2_hi.z, dm2_hi.w};
                for (int w = 0; w < 8; ++w) {
                    const uint32_t rv = r8[w];
                    if (rv == 0u) continue;
                    const uint32_t l1 = (w > 0) ? __funnelshift_l(r8[w - 1], rv, 1) : (rv << 1);
                    const uint32_t l2 = (w > 0) ? __funnelshift_l(r8[w - 1], rv, 2) : (rv << 2);
                    uint32_t cand = rv & ~d5_m1[w] & ~d5_m2[w] & ~l1 & ~l2;
                    while (cand != 0u) {
                        const int bit = __ffs(static_cast<int>(cand)) - 1;
                        cand &= (cand - 1u);
                        const int sx = (w << 5) + bit;
                        int ax0 = 0, ay0 = 0;
                        uint32_t arows[4]{};
                        const int sid = detail::try_match_isolated_ash4<256, 8>(
                            s_plane, c_soup_ash, sx, y, ash_enable_mask, ax0, ay0, arows);
                        if (sid >= 0) {
                            ++local_ash[sid];
                            #pragma unroll
                            for (int rr = 0; rr < 4; ++rr) {
                                if (arows[rr] != 0u && (ay0 + rr) < 256) {
                                    detail::clear_row_bits_atomic<8>(
                                        s_plane[ay0 + rr + 1], ax0, arows[rr]);
                                }
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int s = 0; s < GpuAshStripPlan::kNumShapes; ++s) {
                uint32_t c = local_ash[s];
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
                }
                if (lane == 0 && c != 0u) atomicAdd(&s_ash_tot[s], c);
            }
            __syncthreads();
            if (tid < GpuAshStripPlan::kNumShapes && s_ash_tot[tid] != 0u) {
                atomicAdd(&d_counts->ash_counts[tid], s_ash_tot[tid]);
            }
            load_plane_row(y + 1, out_lo, out_hi);
            const uint32_t rem_nz = out_lo.x | out_lo.y | out_lo.z | out_lo.w |
                                    out_hi.x | out_hi.y | out_hi.z | out_hi.w;
            if (!__syncthreads_or(rem_nz != 0u)) {
                if (tid == 0u) atomicAdd(&d_counts->empty_stage_b, 1u);
                __syncthreads();
                continue;
            }
        }

        const bool need_prev = (out_flags & GPU_SOUP_PROMOTE_CPU_256) != 0u;
        uint32_t row_nz = out_lo.x | out_lo.y | out_lo.z | out_lo.w |
                          out_hi.x | out_hi.y | out_hi.z | out_hi.w;
        if (need_prev) {
            row_nz |= p1_lo.x | p1_lo.y | p1_lo.z | p1_lo.w |
                      p1_hi.x | p1_hi.y | p1_hi.z | p1_hi.w;
        }
        const unsigned m_row = __ballot_sync(0xFFFFFFFFu, row_nz != 0u);
        if (lane == 0) s_warp_red[warp_id] = m_row;
        __syncthreads();

        if (tid == 0u) {
            int mn = 256, mx = -1;
            #pragma unroll
            for (int wp = 0; wp < 8; ++wp) {
                const uint32_t m = s_warp_red[wp];
                if (m != 0u) {
                    mn = min(mn, wp * 32 + (__ffs(static_cast<int>(m)) - 1));
                    mx = max(mx, wp * 32 + (31 - __clz(static_cast<int>(m))));
                }
            }
            if (mx < mn) { mn = 0; mx = -1; }
            s_min_y = mn;
            s_max_y = mx;
            const uint32_t nrows = (mx >= mn) ? static_cast<uint32_t>(mx - mn + 1) : 0u;
            const uint32_t mult = need_prev ? 2u : 1u;
            s_item_slot = atomicAdd(&d_counts->n_b2_items, 1u);
            s_payload_off = (nrows > 0u) ? atomicAdd(&d_counts->n_b2_u256, nrows * mult) : 0u;
            d_b2_headers[s_item_slot] = GpuSoupCompactHeader{
                soup_local_idx, out_flags, gen, mn, mx, s_payload_off, s_peeled_off, s_peeled_cnt};
        }
        __syncthreads();

        const int mn = s_min_y;
        const int mx = s_max_y;
        if (mx >= mn && y >= mn && y <= mx) {
            const uint32_t nrows = static_cast<uint32_t>(mx - mn + 1);
            const uint32_t r_idx = static_cast<uint32_t>(y - mn);
            d_b2_payload[(s_payload_off + r_idx) * 2u + 0u] = out_lo;
            d_b2_payload[(s_payload_off + r_idx) * 2u + 1u] = out_hi;
            if (need_prev) {
                d_b2_payload[(s_payload_off + nrows + r_idx) * 2u + 0u] = p1_lo;
                d_b2_payload[(s_payload_off + nrows + r_idx) * 2u + 1u] = p1_hi;
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Stage B3-GPU: L2-Resident Persistent 512x512 Continuation (128 threads/block)
//   - <= 128 persistent blocks => 8.4 MiB ping-pong workspace fits 100% in L2!
//   - Zero-stack streaming 4 rows/thread (16 uint32_t/row), zero-word skip,
//     and exact 8-shape GPU ash stripping!
// -----------------------------------------------------------------------------

// Warp lanes process consecutive rows. Store a 32-column slice
// contiguously across rows, so each warp reads adjacent words even
// while advancing across a 512-bit row. The two halo rows and the
// external compact row format are unchanged.
struct StreamPlane512 {
    struct Row {
        uint32_t* base;
        __device__ __forceinline__ uint32_t& operator[](int word) const {
            return base[514 * word];
        }
    };

    uint32_t words[16 * 514];
    __device__ __forceinline__ Row operator[](int y) { return {words + y}; }
};
static_assert(sizeof(StreamPlane512) == 514 * 16 * sizeof(uint32_t));

template <GpuRuleTier Tier>
__global__ __launch_bounds__(128, 6) void stage_b3_512_kernel(const uint4* __restrict__ d_b3_in_cur,
                                    const uint4* __restrict__ d_b3_in_prev,
                                    const StageBMeta* __restrict__ d_b3_in_meta,
                                    uint32_t* __restrict__ d_b3_work,
                                    uint32_t b3_cap,
                                    uint64_t base_soup_idx,
                                    uint64_t sample_count,
                                    int max_gen,
                                    int limit_gen,
                                    uint32_t ash_enable_mask,
                                    bool allow_odd_phase,
                                    BatchCounters* __restrict__ d_counts,
                                    GpuSoupCompactHeader* __restrict__ d_b3_headers,
                                    uint4* __restrict__ d_b3_payload) {
    extern __shared__ uint32_t s_dyn_regs[];
    __shared__ uint32_t s_warp_red[4];
    __shared__ uint32_t s_tile_wake[16], s_tile_changed[16];
    __shared__ uint32_t s_tile_up[16], s_tile_down[16];
    __shared__ uint32_t s_work_idx;
    __shared__ uint32_t s_block_flag;
    __shared__ uint64_t s_hash0[64];
    __shared__ uint64_t s_hash1[64];
    __shared__ uint32_t s_hpop[64];
    __shared__ uint64_t s_w_h0[4];
    __shared__ uint64_t s_w_h1[4];
    __shared__ uint32_t s_w_pop[4];
    __shared__ int s_min_y;
    __shared__ int s_max_y;
    __shared__ uint32_t s_item_slot;
    __shared__ uint32_t s_payload_off;
    __shared__ uint32_t s_ash_tot[GpuAshStripPlan::kNumShapes];

    const uint32_t raw_in = d_counts->n_b3_in;
    const uint32_t total_b3 = (raw_in < b3_cap) ? raw_in : b3_cap;
    if (total_b3 == 0u || blockIdx.x >= kMaxB3WorkBlocks) return;

    const uint32_t tid = threadIdx.x;  // 0..127 -> 4 rows [4*tid .. 4*tid + 3]
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int y_base = static_cast<int>(tid) * 4;  // compact output uses groups of four
    const int y_lane = warp_id * 128 + lane;

    auto* planes = reinterpret_cast<StreamPlane512*>(
        d_b3_work + static_cast<size_t>(blockIdx.x) * (2u * 514u * 16u));

    while (true) {
        if (tid == 0u) s_work_idx = atomicAdd(&d_counts->next_b3, 1u);
        __syncthreads();
        const uint32_t b3_idx = s_work_idx;
        if (b3_idx >= total_b3) break;
        if (tid < 16u) {
            s_tile_wake[tid] = 0xffffu;
            planes[0][0][tid] = 0u;
            planes[0][513][tid] = 0u;
            planes[1][0][tid] = 0u;
            planes[1][513][tid] = 0u;
        }

        const StageBMeta meta = d_b3_in_meta[b3_idx];
        const uint32_t soup_local_idx = meta.local_idx;
        int gen = meta.gen;

        const uint4* src_c = d_b3_in_cur + static_cast<size_t>(b3_idx) * 512u;
        const uint4* src_p = d_b3_in_prev + static_cast<size_t>(b3_idx) * 512u;

        for (int dr = 0; dr < 4; ++dr) {
            const int gy = y_lane + 32 * dr;
            if (gy >= 128 && gy < 384) {
                const int sy = gy - 128;
                const uint4 cl = src_c[static_cast<size_t>(sy) * 2u + 0u];
                const uint4 ch = src_c[static_cast<size_t>(sy) * 2u + 1u];
                const uint4 pl = src_p[static_cast<size_t>(sy) * 2u + 0u];
                const uint4 ph = src_p[static_cast<size_t>(sy) * 2u + 1u];
                for (int w = 0; w < 4; ++w) {
                    planes[0][gy + 1][w] = 0u;
                    planes[0][gy + 1][12 + w] = 0u;
                    planes[1][gy + 1][w] = 0u;
                    planes[1][gy + 1][12 + w] = 0u;
                }
                planes[0][gy + 1][4] = cl.x; planes[0][gy + 1][5] = cl.y;
                planes[0][gy + 1][6] = cl.z; planes[0][gy + 1][7] = cl.w;
                planes[0][gy + 1][8] = ch.x; planes[0][gy + 1][9] = ch.y;
                planes[0][gy + 1][10] = ch.z; planes[0][gy + 1][11] = ch.w;
                planes[1][gy + 1][4] = pl.x; planes[1][gy + 1][5] = pl.y;
                planes[1][gy + 1][6] = pl.z; planes[1][gy + 1][7] = pl.w;
                planes[1][gy + 1][8] = ph.x; planes[1][gy + 1][9] = ph.y;
                planes[1][gy + 1][10] = ph.z; planes[1][gy + 1][11] = ph.w;
            } else {
                for (int w = 0; w < 16; ++w) {
                    planes[0][gy + 1][w] = 0u;
                    planes[1][gy + 1][w] = 0u;
                }
            }
        }
        __syncthreads();

        const bool is_sample = (base_soup_idx + static_cast<uint64_t>(soup_local_idx)) < sample_count;
        const bool enable_hash_period = !is_sample && (max_gen >= 2048) && (Tier != GpuRuleTier::B3S23Fast);

        int cur_plane = 0;
        bool p2_eq = false;
        bool border_512 = false;
        bool empty_512 = false;
        bool odd_phase = false;
        bool hash_periodic = false;
        int hash_cnt = 0;
        int cand_period_slots = 0;

        auto step_one_512 = [&](int in_b, int out_b, uint32_t& out_diff, uint32_t& out_both_or, bool& out_border) {
            uint32_t col_b = 0u, dummy_ed = 0u;
            for (int dr = 0; dr < 4; ++dr) {
                const int gy = y_lane + 32 * dr;
                uint32_t row_or = 0u;
                detail::eval_row_stream_tier<Tier, 16>(
                    c_soup_plan, s_dyn_regs, 128u, tid,
                    planes[in_b][gy], planes[in_b][gy + 1], planes[in_b][gy + 2],
                    planes[out_b][gy + 1], out_diff, row_or, col_b, dummy_ed);
                out_both_or |= row_or;
                if ((gy <= 1 || gy >= 510) && row_or != 0u) out_border = true;
            }
            if (col_b != 0u) out_border = true;
        };

        // Each tile is 32 columns by 32 rows. If the last two even
        // phases match throughout the two-cell halo of a tile, its next
        // odd and even phases are already present in the ping-pong planes.
        // Preserve both explicitly, including the live mask used for empty
        // detection. A changed word wakes its neighbours only when its
        // changed bits or lanes touch the corresponding two-cell strip.
        uint32_t live_tiles[4]{};
        auto step_awake_tiles = [&](auto even_tag, int input, int output,
                                    uint32_t& diff, uint32_t& both_or, bool& border) {
            constexpr bool even = decltype(even_tag)::value;
            #pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
                const int gy = y_lane + 32 * dr, ty = 4 * warp_id + dr;
                const auto rn = planes[input][gy], rc = planes[input][gy + 1];
                const auto rs = planes[input][gy + 2], dst = planes[output][gy + 1];
                uint32_t todo = s_tile_wake[ty];
                if constexpr (!even) live_tiles[dr] &= ~todo;
                uint32_t live = 0u, change = 0u, side = 0u;
                while (todo != 0u) {
                    const int w = __ffs(static_cast<int>(todo)) - 1;
                    const uint32_t bit = 1u << w;
                    todo &= todo - 1u;
                    const uint32_t n = rn[w], c = rc[w], s = rs[w];
                    const uint32_t nl = w ? rn[w - 1] : 0u, nr = w < 15 ? rn[w + 1] : 0u;
                    const uint32_t cl = w ? rc[w - 1] : 0u, cr = w < 15 ? rc[w + 1] : 0u;
                    const uint32_t sl = w ? rs[w - 1] : 0u, sr = w < 15 ? rs[w + 1] : 0u;
                    uint32_t nv = 0u;
                    if ((n | c | s | nl | nr | cl | cr | sl | sr) != 0u) {
                        nv = detail::eval_rule_word_tier<Tier>(c_soup_plan, s_dyn_regs, 128u, tid,
                            __funnelshift_r(s, sr, 1), s, __funnelshift_l(sl, s, 1),
                            __funnelshift_r(c, cr, 1), __funnelshift_l(cl, c, 1),
                            __funnelshift_r(n, nr, 1), n, __funnelshift_l(nl, n, 1), c);
                    }
                    const uint32_t dv = nv ^ dst[w];
                    dst[w] = nv;
                    diff |= dv;
                    if (nv != 0u) live |= bit;
                    if (w == 0) side |= nv & 3u;
                    if (w == 15) side |= nv & 0xc0000000u;
                    if constexpr (even) {
                        change |= detail::pair_column_wake(dv, bit);
                    }
                }
                live_tiles[dr] |= live;
                border |= side != 0u || ((gy < 2 || gy >= 510) && live != 0u);
                if constexpr (even) {
                    both_or |= live_tiles[dr];
                    const uint32_t adjacent = __shfl_xor_sync(0xffffffffu, change, 1);
                    uint32_t any_change = change;
                    #pragma unroll
                    for (int d = 16; d >= 1; d >>= 1)
                        any_change |= __shfl_down_sync(0xffffffffu, any_change, d);
                    if (lane == 0) {
                        s_tile_changed[ty] = any_change;
                        s_tile_up[ty] = change | adjacent;
                    }
                    if (lane == 31) s_tile_down[ty] = change | adjacent;
                }
            }
        };

        while (gen + 2 <= limit_gen) {
            uint32_t diff_odd = 0u, diff2 = 0u, both_or = 0u;
            bool lane_border = false;

            step_awake_tiles(std::false_type{}, cur_plane, cur_plane ^ 1, diff_odd, both_or, lane_border);
            __syncthreads();
            step_awake_tiles(std::true_type{}, cur_plane ^ 1, cur_plane, diff2, both_or, lane_border);

            gen += 2;

            uint32_t warp_bits = 0u;
            if (__any_sync(0xFFFFFFFFu, lane_border)) warp_bits |= 1u;
            if (__any_sync(0xFFFFFFFFu, diff2 != 0u)) warp_bits |= 2u;
            if (__any_sync(0xFFFFFFFFu, both_or != 0u)) warp_bits |= 4u;
            if (__any_sync(0xFFFFFFFFu, diff_odd != 0u)) warp_bits |= 8u;
            if (lane == 0) s_warp_red[warp_id] = warp_bits;
            __syncthreads();
            if (tid < 16u) {
                s_tile_wake[tid] = (s_tile_changed[tid] |
                    (tid == 0u ? 0u : s_tile_down[tid - 1]) |
                    (tid == 15u ? 0u : s_tile_up[tid + 1])) & 0xffffu;
            }
            if (tid == 0u) {
                s_block_flag = s_warp_red[0] | s_warp_red[1] | s_warp_red[2] | s_warp_red[3];
            }
            __syncthreads();

            const uint32_t bflags = s_block_flag;
            border_512 = (bflags & 1u) != 0u;
            p2_eq = (bflags & 2u) == 0u;
            empty_512 = ((bflags & 4u) == 0u) && !border_512;
            odd_phase = p2_eq && !border_512 && allow_odd_phase && (gen >= 4) && ((bflags & 8u) == 0u);

            if (border_512 || p2_eq || empty_512) break;

            if (enable_hash_period && ((gen & 3) == 0)) {
                uint64_t lh0 = 0ULL, lh1 = 0ULL;
                uint32_t lpop = 0u;
                for (int dr = 0; dr < 4; ++dr) {
                    const int gy = y_lane + 32 * dr;
                    const auto r = planes[cur_plane][gy + 1];
                    uint32_t r_any = 0u;
                    for (int w = 0; w < 16; ++w) r_any |= r[w];
                    if (r_any != 0u) {
                        uint64_t rh0 = static_cast<uint64_t>(gy + 1) * 0x9e3779b97f4a7c15ULL;
                        uint64_t rh1 = rh0 * 3ULL;
                        for (int w = 0; w < 16; w += 2) {
                            const uint64_t q = (static_cast<uint64_t>(r[w + 1]) << 32) | r[w];
                            rh0 = soup_hash_mix64(rh0 ^ q);
                            rh1 = soup_hash_mix64(rh1 ^ (q * 0x517cc1b727220a95ULL));
                            lpop += static_cast<uint32_t>(__popc(r[w]) + __popc(r[w + 1]));
                        }
                        lh0 ^= rh0;
                        lh1 ^= rh1;
                    }
                }
                lh0 = warp_xor_u64(lh0);
                lh1 = warp_xor_u64(lh1);
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) lpop += __shfl_xor_sync(0xFFFFFFFFu, lpop, off);
                if (lane == 0) {
                    s_w_h0[warp_id] = lh0;
                    s_w_h1[warp_id] = lh1;
                    s_w_pop[warp_id] = lpop;
                }
                __syncthreads();
                if (tid == 0u) {
                    const uint64_t h0 = s_w_h0[0] ^ s_w_h0[1] ^ s_w_h0[2] ^ s_w_h0[3];
                    const uint64_t h1 = s_w_h1[0] ^ s_w_h1[1] ^ s_w_h1[2] ^ s_w_h1[3];
                    const uint32_t pop = s_w_pop[0] + s_w_pop[1] + s_w_pop[2] + s_w_pop[3];
                    uint32_t found = 0u;
                    const int max_d = (hash_cnt < 64) ? hash_cnt : 64;
                    if (cand_period_slots > 0 && cand_period_slots <= max_d) {
                        const int ps = (hash_cnt - cand_period_slots) & 63;
                        if (s_hash0[ps] == h0 && s_hash1[ps] == h1 && s_hpop[ps] == pop) found = 1u;
                    }
                    if (found == 0u) {
                        int new_cand = 0;
                        for (int d = 1; d <= max_d; ++d) {
                            const int ps = (hash_cnt - d) & 63;
                            if (s_hash0[ps] == h0 && s_hash1[ps] == h1 && s_hpop[ps] == pop) {
                                new_cand = d;
                                break;
                            }
                        }
                        cand_period_slots = new_cand;
                    }
                    const int cur_slot = hash_cnt & 63;
                    s_hash0[cur_slot] = h0;
                    s_hash1[cur_slot] = h1;
                    s_hpop[cur_slot] = pop;
                    ++hash_cnt;
                    s_block_flag = found;
                }
                __syncthreads();
                if (s_block_flag != 0u) {
                    hash_periodic = true;
                    break;
                }
            }
        }

        // Odd max_gen final single-gen step
        if (!border_512 && !p2_eq && !empty_512 && !hash_periodic &&
            limit_gen == max_gen && (limit_gen - gen) == 1) {
            uint32_t dummy_diff = 0u, cur_or = 0u;
            bool lane_border = false;
            step_one_512(cur_plane, cur_plane ^ 1, dummy_diff, cur_or, lane_border);
            cur_plane ^= 1;
            gen += 1;
            __syncthreads();
            border_512 = __syncthreads_or(lane_border) != 0;
            empty_512 = (!__syncthreads_or(cur_or != 0u)) && !border_512;
        }

        const bool stabilized_clean = (p2_eq || empty_512 || hash_periodic) && !border_512;
        const bool maxgen_clean = (gen >= max_gen) && !border_512;

        if (empty_512 && (stabilized_clean || maxgen_clean)) {
            if (!is_sample) {
                if (tid == 0u) atomicAdd(&d_counts->empty_stage_b, 1u);
                __syncthreads();
                continue;
            }
        }

        uint32_t out_flags = 0u;
        if (stabilized_clean) {
            out_flags = GPU_SOUP_STABLE_512
                      | ((odd_phase && !hash_periodic) ? GPU_SOUP_ODD_PHASE : 0u)
                      | (hash_periodic ? GPU_SOUP_PERIODIC_GT2 : 0u);
        } else if (maxgen_clean) {
            out_flags = GPU_SOUP_MAXGEN_512;
        } else {
            out_flags = GPU_SOUP_PROMOTE_CPU_512;
        }

        const int out_buf = (stabilized_clean && odd_phase && !hash_periodic) ? (cur_plane ^ 1) : cur_plane;
        const int prev_buf = cur_plane ^ 1;

        // GPU-side exact 8-shape ash stripping on 512x512 stabilized/maxgen non-sample soups!
        if ((stabilized_clean || maxgen_clean) && !is_sample && ash_enable_mask != 0u) {
            const int d5_buf = out_buf ^ 1;
            for (int dr = 0; dr < 4; ++dr) {
                const int gy = y_base + dr;
                detail::dilate5_row<16>(planes[out_buf][gy + 1], planes[d5_buf][gy + 1]);
            }
            if (tid < GpuAshStripPlan::kNumShapes) s_ash_tot[tid] = 0u;
            __syncthreads();

            uint32_t local_ash[GpuAshStripPlan::kNumShapes]{};
            for (int dr = 0; dr < 4; ++dr) {
                const int ry = y_base + dr;
                const auto r = planes[out_buf][ry + 1];
                uint32_t any = 0u;
                for (int w = 0; w < 16; ++w) any |= r[w];
                if (any == 0u) continue;
                const auto d5_m1 = (ry >= 1) ? planes[d5_buf][ry] : planes[d5_buf][0];
                const auto d5_m2 = (ry >= 2) ? planes[d5_buf][ry - 1] : planes[d5_buf][0];
                for (int w = 0; w < 16; ++w) {
                    const uint32_t rv = r[w];
                    if (rv == 0u) continue;
                    const uint32_t l1 = (w > 0) ? __funnelshift_l(r[w - 1], rv, 1) : (rv << 1);
                    const uint32_t l2 = (w > 0) ? __funnelshift_l(r[w - 1], rv, 2) : (rv << 2);
                    uint32_t cand = rv & ~d5_m1[w] & ~d5_m2[w] & ~l1 & ~l2;
                    while (cand != 0u) {
                        const int bit = __ffs(static_cast<int>(cand)) - 1;
                        cand &= (cand - 1u);
                        const int sx = (w << 5) + bit;
                        int ax0 = 0, ay0 = 0;
                        uint32_t arows[4]{};
                        const int sid = detail::try_match_isolated_ash4<512, 16>(
                            planes[out_buf], c_soup_ash, sx, ry, ash_enable_mask, ax0, ay0, arows);
                        if (sid >= 0) {
                            ++local_ash[sid];
                            #pragma unroll
                            for (int rr = 0; rr < 4; ++rr) {
                                if (arows[rr] != 0u && (ay0 + rr) < 512) {
                                    detail::clear_row_bits_atomic<16>(
                                        planes[out_buf][ay0 + rr + 1], ax0, arows[rr]);
                                }
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int s = 0; s < GpuAshStripPlan::kNumShapes; ++s) {
                uint32_t c = local_ash[s];
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
                if (lane == 0 && c != 0u) atomicAdd(&s_ash_tot[s], c);
            }
            __syncthreads();
            if (tid < GpuAshStripPlan::kNumShapes && s_ash_tot[tid] != 0u) {
                atomicAdd(&d_counts->ash_counts[tid], s_ash_tot[tid]);
            }
            uint32_t rem_nz = 0u;
            for (int dr = 0; dr < 4; ++dr) {
                for (int w = 0; w < 16; ++w) rem_nz |= planes[out_buf][y_base + dr + 1][w];
            }
            if (!__syncthreads_or(rem_nz != 0u)) {
                if (tid == 0u) atomicAdd(&d_counts->empty_stage_b, 1u);
                __syncthreads();
                continue;
            }
        }

        const bool need_prev = (out_flags & GPU_SOUP_PROMOTE_CPU_512) != 0u;
        uint32_t q_nz = 0u;
        for (int dr = 0; dr < 4; ++dr) {
            const int gy = y_base + dr;
            for (int w = 0; w < 16; ++w) {
                q_nz |= planes[out_buf][gy + 1][w];
                if (need_prev) q_nz |= planes[prev_buf][gy + 1][w];
            }
        }
        const unsigned m_q = __ballot_sync(0xFFFFFFFFu, q_nz != 0u);
        if (lane == 0) s_warp_red[warp_id] = m_q;
        __syncthreads();

        if (tid == 0u) {
            int mn_q = 128, mx_q = -1;
            for (int wp = 0; wp < 4; ++wp) {
                const uint32_t m = s_warp_red[wp];
                if (m != 0u) {
                    mn_q = min(mn_q, wp * 32 + (__ffs(static_cast<int>(m)) - 1));
                    mx_q = max(mx_q, wp * 32 + (31 - __clz(static_cast<int>(m))));
                }
            }
            int mn = (mx_q >= mn_q) ? (mn_q * 4) : 0;
            int mx = (mx_q >= mn_q) ? (mx_q * 4 + 3) : -1;
            s_min_y = mn;
            s_max_y = mx;
            const uint32_t nrows = (mx >= mn) ? static_cast<uint32_t>(mx - mn + 1) : 0u;
            const uint32_t mult = need_prev ? 2u : 1u;
            s_item_slot = atomicAdd(&d_counts->n_b3_items, 1u);
            s_payload_off = (nrows > 0u) ? atomicAdd(&d_counts->n_b3_u512, nrows * mult) : 0u;
            d_b3_headers[s_item_slot] = GpuSoupCompactHeader{
                soup_local_idx, out_flags, gen, mn, mx, s_payload_off};
        }
        __syncthreads();

        const int mn = s_min_y;
        const int mx = s_max_y;
        if (mx >= mn && y_base >= mn && (y_base + 3) <= mx) {
            const uint32_t nrows = static_cast<uint32_t>(mx - mn + 1);
            for (int dr = 0; dr < 4; ++dr) {
                const int gy = y_base + dr;
                const uint32_t r_idx = static_cast<uint32_t>(gy - mn);
                const auto rc = planes[out_buf][gy + 1];
                for (int q = 0; q < 4; ++q) {
                    d_b3_payload[(s_payload_off + r_idx) * 4u + q] =
                        make_uint4(rc[q * 4 + 0], rc[q * 4 + 1], rc[q * 4 + 2], rc[q * 4 + 3]);
                }
                if (need_prev) {
                    const auto rp = planes[prev_buf][gy + 1];
                    for (int q = 0; q < 4; ++q) {
                        d_b3_payload[(s_payload_off + nrows + r_idx) * 4u + q] =
                            make_uint4(rp[q * 4 + 0], rp[q * 4 + 1], rp[q * 4 + 2], rp[q * 4 + 3]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Persistent Double-Buffered Pipeline Context
// -----------------------------------------------------------------------------

#include "soup_sparse48.cuh"

struct StreamSlot {
    GpuSparse48Snapshot* d_sparse48=nullptr, *h_sparse48=nullptr;
    unsigned* d_s48jobs=nullptr;
#ifdef GOLX_HAS_RESIDENT24
    // Borrowed from the current invocation. Never outlives or crosses its source view.
    void* prefix_lane=nullptr;bool prefix_launched=false;
#endif
    detail::CudaStreamParking parking;
    cudaStream_t stream = nullptr;
    uint64_t* d_init_64 = nullptr;
    BatchCounters* d_counts = nullptr;
    GpuSoupCompactHeader* d_a_headers = nullptr;
    uint64_t* d_a_payload = nullptr;
    uint64_t* d_b_in_cur = nullptr;
    uint64_t* d_b_in_prev = nullptr;
    StageBMeta* d_b_in_meta = nullptr;
    GpuSoupCompactHeader* d_b_headers = nullptr;
    uint4* d_b_payload = nullptr;

    uint4* d_b2_in_cur = nullptr;
    uint4* d_b2_in_prev = nullptr;
    StageBMeta* d_b2_in_meta = nullptr;
    B2PeeledCarry* d_b2_in_peeled = nullptr;
    GpuSoupCompactHeader* d_b2_headers = nullptr;
    uint4* d_b2_payload = nullptr;

    uint4* d_b3_in_cur = nullptr;
    uint4* d_b3_in_prev = nullptr;
    StageBMeta* d_b3_in_meta = nullptr;
    uint32_t* d_b3_work = nullptr;
    GpuSoupCompactHeader* d_b3_headers = nullptr;
    uint4* d_b3_payload = nullptr;
    GpuExportedShip* d_peeled_out = nullptr;

    uint64_t* h_init_64 = nullptr;
    BatchCounters* h_counts = nullptr;
    GpuSoupCompactHeader* h_a_headers = nullptr;
    uint64_t* h_a_payload = nullptr;
    GpuSoupCompactHeader* h_b_headers = nullptr;
    uint4* h_b_payload = nullptr;
    GpuSoupCompactHeader* h_b2_headers = nullptr;
    uint4* h_b2_payload = nullptr;
    GpuSoupCompactHeader* h_b3_headers = nullptr;
    uint4* h_b3_payload = nullptr;
    GpuExportedShip* h_peeled_out = nullptr;

    // These views are only consumed after the stream has completed. Reserve
    // pinned memory for the actual compacted output, not every possible
    // promotion and both phases of every soup at every size.
    uint8_t* host_buffer = nullptr;
    size_t host_capacity = 0;

    bool prepare_output(uint32_t peeled_cap) {
        const BatchCounters& c = *h_counts;
        size_t end = 0;
        auto reserve = [&](size_t bytes) {
            const size_t pos = end;
            end += (bytes + 15u) & ~size_t(15);
            return pos;
        };
        const size_t sn=reserve(sizeof(*h_sparse48)*std::min<unsigned>(sparse48::maxjobs,c.n_sparse48));
        const size_t a = reserve(sizeof(*h_a_headers) * c.n_a_items);
        const size_t b = reserve(sizeof(*h_b_headers) * c.n_b_items);
        const size_t b2 = reserve(sizeof(*h_b2_headers) * c.n_b2_items);
        const size_t b3 = reserve(sizeof(*h_b3_headers) * c.n_b3_items);
        const size_t pa = reserve(sizeof(*h_a_payload) * c.n_a_u64);
        const size_t pb = reserve(sizeof(*h_b_payload) * c.n_b_u128);
        const size_t pb2 = reserve(sizeof(*h_b2_payload) * 2u * c.n_b2_u256);
        const size_t pb3 = reserve(sizeof(*h_b3_payload) * 4u * c.n_b3_u512);
        const size_t ships = reserve(sizeof(*h_peeled_out) * std::min(c.n_peeled_out, peeled_cap));
        if (!host_buffer || end > host_capacity) {
            constexpr size_t page = 65536;
            const size_t capacity = (end + end / 8 + page) & ~(page - 1);
            uint8_t* replacement = nullptr;
            if (cudaHostAlloc(&replacement, capacity, cudaHostAllocDefault) != cudaSuccess) return false;
            if (host_buffer) cudaFreeHost(host_buffer);
            host_buffer = replacement;
            host_capacity = capacity;
        }
        h_sparse48 = reinterpret_cast<GpuSparse48Snapshot*>(host_buffer + sn);
        h_a_headers = reinterpret_cast<GpuSoupCompactHeader*>(host_buffer + a);
        h_b_headers = reinterpret_cast<GpuSoupCompactHeader*>(host_buffer + b);
        h_b2_headers = reinterpret_cast<GpuSoupCompactHeader*>(host_buffer + b2);
        h_b3_headers = reinterpret_cast<GpuSoupCompactHeader*>(host_buffer + b3);
        h_a_payload = reinterpret_cast<uint64_t*>(host_buffer + pa);
        h_b_payload = reinterpret_cast<uint4*>(host_buffer + pb);
        h_b2_payload = reinterpret_cast<uint4*>(host_buffer + pb2);
        h_b3_payload = reinterpret_cast<uint4*>(host_buffer + pb3);
        h_peeled_out = reinterpret_cast<GpuExportedShip*>(host_buffer + ships);
        return true;
    }
};

struct PipelineWorkspace {
    uint32_t cap_batch = 0;
    uint32_t cap_b2 = 0;
    uint32_t cap_b3 = 0;
    uint32_t cap_peeled = 0;
    size_t cap_prefix = 0;
    bool has_host_init = false;
    bool has_b3 = false;
    uint8_t* d_prefix = nullptr;
    detail::FleetTable* d_fleet = nullptr;
    StreamSlot slots[detail::kSoupProducerSlots]{};

    ~PipelineWorkspace() { destroy(); }

    void destroy() {
        for (int s = 0; s < detail::kSoupProducerSlots; ++s) {
            StreamSlot& sl = slots[s];
            sl.parking.reset();
            if (sl.stream) cudaStreamDestroy(sl.stream);
            if(sl.d_sparse48)cudaFree(sl.d_sparse48);
            if(sl.d_s48jobs)cudaFree(sl.d_s48jobs);
            if (sl.d_init_64) cudaFree(sl.d_init_64);
            if (sl.d_counts) cudaFree(sl.d_counts);
            if (sl.d_a_headers) cudaFree(sl.d_a_headers);
            if (sl.d_a_payload) cudaFree(sl.d_a_payload);
            if (sl.d_b_in_cur) cudaFree(sl.d_b_in_cur);
            if (sl.d_b_in_prev) cudaFree(sl.d_b_in_prev);
            if (sl.d_b_in_meta) cudaFree(sl.d_b_in_meta);
            if (sl.d_b_headers) cudaFree(sl.d_b_headers);
            if (sl.d_b_payload) cudaFree(sl.d_b_payload);
            if (sl.d_b2_in_cur) cudaFree(sl.d_b2_in_cur);
            if (sl.d_b2_in_prev) cudaFree(sl.d_b2_in_prev);
            if (sl.d_b2_in_meta) cudaFree(sl.d_b2_in_meta);
            if (sl.d_b2_in_peeled) cudaFree(sl.d_b2_in_peeled);
            if (sl.d_b2_headers) cudaFree(sl.d_b2_headers);
            if (sl.d_b2_payload) cudaFree(sl.d_b2_payload);
            if (sl.d_b3_in_cur) cudaFree(sl.d_b3_in_cur);
            if (sl.d_b3_in_prev) cudaFree(sl.d_b3_in_prev);
            if (sl.d_b3_in_meta) cudaFree(sl.d_b3_in_meta);
            if (sl.d_b3_work) cudaFree(sl.d_b3_work);
            if (sl.d_b3_headers) cudaFree(sl.d_b3_headers);
            if (sl.d_b3_payload) cudaFree(sl.d_b3_payload);
            if (sl.d_peeled_out) cudaFree(sl.d_peeled_out);

            if (sl.h_init_64) cudaFreeHost(sl.h_init_64);
            if (sl.h_counts) cudaFreeHost(sl.h_counts);
            if (sl.host_buffer) cudaFreeHost(sl.host_buffer);
            sl = StreamSlot{};
        }
        if (d_prefix) cudaFree(d_prefix);
        d_prefix = nullptr;
        if (d_fleet) cudaFree(d_fleet);
        d_fleet = nullptr;
        cap_batch = 0;
        cap_b2 = 0;
        cap_b3 = 0;
        cap_peeled = 0;
        cap_prefix = 0;
        has_host_init = false;
        has_b3 = false;
    }

    bool alloc_b3_for_slots(uint32_t alloc_b3) {
        const size_t n512_in = static_cast<size_t>(alloc_b3) * 512u;
        const size_t n512_work = static_cast<size_t>(kMaxB3WorkBlocks) * 2u * 514u * 16u;
        const size_t n512_u4 = static_cast<size_t>(alloc_b3) * 4096u;
        for (int s = 0; s < detail::kSoupProducerSlots; ++s) {
            StreamSlot& sl = slots[s];
            if (cudaMalloc(&sl.d_b3_in_cur, n512_in * sizeof(uint4)) != cudaSuccess) return false;
            if (cudaMalloc(&sl.d_b3_in_prev, n512_in * sizeof(uint4)) != cudaSuccess) return false;
            if (cudaMalloc(&sl.d_b3_in_meta, alloc_b3 * sizeof(StageBMeta)) != cudaSuccess) return false;
            if (cudaMalloc(&sl.d_b3_work, n512_work * sizeof(uint32_t)) != cudaSuccess) return false;
            if (cudaMalloc(&sl.d_b3_headers, alloc_b3 * sizeof(GpuSoupCompactHeader)) != cudaSuccess) return false;
            if (cudaMalloc(&sl.d_b3_payload, n512_u4 * sizeof(uint4)) != cudaSuccess) return false;
        }
        cap_b3 = alloc_b3;
        has_b3 = true;
        return true;
    }

    bool init(uint32_t batch_size, size_t prefix_len, bool need_host_init, bool need_b3) {
        const size_t pfx_alloc = std::max<size_t>(1, prefix_len);
        const uint32_t req_b3 = need_b3 ? std::min<uint32_t>(batch_size, 1024u) : 0u;
        if (cap_batch >= batch_size && cap_prefix >= pfx_alloc &&
            (!need_host_init || has_host_init) &&
            (!need_b3 || (has_b3 && cap_b3 >= req_b3))) {
            return true;
        }
        if (cap_batch > 0 &&
            cap_batch >= batch_size &&
            cap_prefix >= pfx_alloc &&
            (!need_b3 || !has_b3 || cap_b3 >= req_b3)) {
            if (need_host_init && !has_host_init) {
                const size_t n64 = static_cast<size_t>(cap_batch) * 64;
                for (int s = 0; s < detail::kSoupProducerSlots; ++s) {
                    if (cudaHostAlloc(&slots[s].h_init_64, n64 * sizeof(uint64_t),
                                      cudaHostAllocDefault) != cudaSuccess) {
                        destroy();
                        return false;
                    }
                }
                has_host_init = true;
            }
            if (need_b3 && !has_b3) {
                const uint32_t alloc_b3 = std::min<uint32_t>(cap_batch, 1024u);
                if (!alloc_b3_for_slots(alloc_b3)) {
                    destroy();
                    return false;
                }
            }
            return true;
        }

        const uint32_t alloc_batch = std::max(cap_batch, batch_size);
        const uint32_t alloc_b2 = std::min<uint32_t>(alloc_batch, 8192u);
        const uint32_t alloc_peeled = alloc_batch * 8u;
        const size_t alloc_pfx = std::max(cap_prefix, pfx_alloc);
        const bool alloc_hi = has_host_init || need_host_init;
        const bool alloc_b3_flag = has_b3 || need_b3;
        const uint32_t alloc_b3 = alloc_b3_flag ? std::min<uint32_t>(alloc_batch, 1024u) : 0u;
        destroy();

        cap_batch = alloc_batch;
        cap_b2 = alloc_b2;
        cap_peeled = alloc_peeled;
        cap_prefix = alloc_pfx;
        has_host_init = alloc_hi;

        if (cudaMalloc(&d_prefix, alloc_pfx) != cudaSuccess) { destroy(); return false; }

        const size_t n64 = static_cast<size_t>(alloc_batch) * 64;
        const size_t n64_pay = static_cast<size_t>(alloc_batch) * 128;  // supports PROMOTE_CPU_64 (cur+prev)
        const size_t n128_u4 = static_cast<size_t>(alloc_batch) * 256;
        const size_t n256_in = static_cast<size_t>(alloc_b2) * 128;
        const size_t n256_u4 = static_cast<size_t>(alloc_b2) * 1024;    // 512 rows * 2 uint4s (cur+prev)

        for (int s = 0; s < detail::kSoupProducerSlots; ++s) {
            StreamSlot& sl = slots[s];
            if (cudaStreamCreateWithFlags(&sl.stream, cudaStreamNonBlocking) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_init_64, n64 * sizeof(uint64_t)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_counts, sizeof(BatchCounters)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_a_headers, static_cast<size_t>(alloc_batch) * 2u * sizeof(GpuSoupCompactHeader)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_a_payload, n64_pay * sizeof(uint64_t)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_in_cur, n64 * sizeof(uint64_t)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_in_prev, n64 * sizeof(uint64_t)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_in_meta, alloc_batch * sizeof(StageBMeta)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_headers, alloc_batch * sizeof(GpuSoupCompactHeader)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_payload, n128_u4 * sizeof(uint4)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b2_in_cur, n256_in * sizeof(uint4)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b2_in_prev, n256_in * sizeof(uint4)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b2_in_meta, alloc_b2 * sizeof(StageBMeta)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b2_in_peeled, alloc_b2 * sizeof(B2PeeledCarry)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b2_headers, alloc_b2 * sizeof(GpuSoupCompactHeader)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b2_payload, n256_u4 * sizeof(uint4)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_peeled_out, static_cast<size_t>(alloc_peeled) * sizeof(GpuExportedShip)) != cudaSuccess) { destroy(); return false; }

            if (alloc_hi) {
                if (cudaHostAlloc(&sl.h_init_64, n64 * sizeof(uint64_t), cudaHostAllocDefault) != cudaSuccess) { destroy(); return false; }
            }
            if (cudaHostAlloc(&sl.h_counts, sizeof(BatchCounters), cudaHostAllocDefault) != cudaSuccess) { destroy(); return false; }
        }
        if (alloc_b3_flag) {
            if (!alloc_b3_for_slots(alloc_b3)) { destroy(); return false; }
        }
        return true;
    }
};

struct CachedPipelineContext {
    PipelineWorkspace ws;
    std::vector<GpuSoupResultItem> host_items;
    std::vector<SoupSeed> host_seeds;
};

struct PipelinePool {
    std::mutex mtx;
    CachedPipelineContext* cached = nullptr;
    bool in_use = false;

    CachedPipelineContext* acquire(bool& is_cached) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!in_use) {
            if (!cached) {
                cached = new CachedPipelineContext();
            }
            in_use = true;
            is_cached = true;
            return cached;
        }
        is_cached = false;
        return new CachedPipelineContext();
    }

    void release(CachedPipelineContext* ctx, bool is_cached) {
        if (is_cached) {
            std::lock_guard<std::mutex> lk(mtx);
            in_use = false;
        } else {
            delete ctx;
        }
    }
};

PipelinePool& pipeline_pool() {
    static PipelinePool pool;
    return pool;
}

struct WorkspaceLease {
    CachedPipelineContext* ctx = nullptr;
    bool is_cached = false;
    WorkspaceLease() { ctx = pipeline_pool().acquire(is_cached); }
    ~WorkspaceLease() {
        if (ctx) pipeline_pool().release(ctx, is_cached);
    }
    WorkspaceLease(const WorkspaceLease&) = delete;
    WorkspaceLease& operator=(const WorkspaceLease&) = delete;
};

template <GpuRuleTier Tier, bool Columns = false>
bool launch_soup_tier(StreamSlot& sl,
                      const GpuRulePlan& plan,
                      uint32_t cnt,
                      uint64_t base_idx,
                      uint64_t sample_count,
                      int eff_stage_a_max,
                      int max_gen,
                      int limit_gen,
                      bool bypass_stage_a,
                      uint32_t ash_enable_mask,
                      bool allow_odd_phase,
                      bool enable_stage_b2,
                      uint32_t b2_cap,
                      bool enable_stage_b3,
                      uint32_t b3_cap,
                      uint32_t peeled_cap, const detail::FleetTable* fleet = nullptr) {
    const bool need_regs = (Tier == GpuRuleTier::Robdd3Lut);
    const uint32_t extra_regs = (need_regs && plan.num_regs > detail::kFastRegCount)
        ? (static_cast<uint32_t>(plan.num_regs) - detail::kFastRegCount) : 0u;
    const size_t dyn_bytes = static_cast<size_t>(extra_regs) * 128u * sizeof(uint32_t);
    const size_t dyn_bytes_256 = static_cast<size_t>(extra_regs) * 256u * sizeof(uint32_t);

    static bool s_smem_configured = false;
    if (!s_smem_configured) {
        s_smem_configured = true;
        if constexpr (Tier == GpuRuleTier::Robdd3Lut) {
            (void)cudaFuncSetAttribute(stage_b2_256_kernel<Tier>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            (void)cudaFuncSetAttribute(stage_b2_256_kernel<Tier>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
            (void)cudaFuncSetAttribute(stage_b_128_kernel<Tier,Columns>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
        }
    }

    if (!bypass_stage_a) {
        const uint32_t a_blocks = (cnt + 3u) / 4u;
        stage_a_pipeline_kernel<Tier,Columns><<<a_blocks, 128, dyn_bytes, sl.stream>>>(
            sl.d_init_64, cnt, base_idx, sample_count, eff_stage_a_max, max_gen,
            ash_enable_mask, sl.d_counts, sl.d_a_headers, sl.d_a_payload,
            sl.d_b_in_cur, sl.d_b_in_prev, sl.d_b_in_meta);
        if (cudaGetLastError() != cudaSuccess) return false;
    }

    if constexpr (Columns) {
        if (fleet && !bypass_stage_a && max_gen > 0) {
            fleet64_kernel<<<(cnt+3u)/4u,128,0,sl.stream>>>(sl.d_b_in_cur,sl.d_b_in_meta,
                base_idx,sample_count,sl.d_counts,fleet);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }

    if (max_gen > 0) {
        const uint32_t b_blocks = std::min<uint32_t>(cnt, 512u);
        stage_b_128_kernel<Tier,Columns><<<b_blocks, 128, dyn_bytes, sl.stream>>>(
            sl.d_init_64, sl.d_b_in_cur, sl.d_b_in_prev, sl.d_b_in_meta,
            cnt, bypass_stage_a, base_idx, sample_count, max_gen, limit_gen,
            ash_enable_mask, allow_odd_phase, enable_stage_b2, b2_cap,
            sl.d_counts, sl.d_a_headers, sl.d_a_payload,
            sl.d_b_headers, sl.d_b_payload,
            sl.d_b2_in_cur, sl.d_b2_in_prev, sl.d_b2_in_meta, sl.d_b2_in_peeled,
            sl.d_peeled_out, peeled_cap);
        if (cudaGetLastError() != cudaSuccess) return false;

        if (enable_stage_b2 && b2_cap > 0u) {
            const uint32_t b2_blocks = std::min<uint32_t>(b2_cap, 256u);
            stage_b2_256_kernel<Tier><<<b2_blocks, 256, dyn_bytes_256, sl.stream>>>(
                sl.d_b_in_cur, sl.d_b_in_prev, sl.d_b_in_meta,
                sl.d_b2_in_cur, sl.d_b2_in_prev, sl.d_b2_in_meta, sl.d_b2_in_peeled, b2_cap,
                base_idx, sample_count, max_gen, limit_gen, ash_enable_mask, allow_odd_phase,
                enable_stage_b3, b3_cap,
                sl.d_counts, sl.d_a_headers, sl.d_a_payload,
                sl.d_b2_headers, sl.d_b2_payload,
                sl.d_b3_in_cur, sl.d_b3_in_prev, sl.d_b3_in_meta,
                sl.d_peeled_out, peeled_cap);
            if (cudaGetLastError() != cudaSuccess) return false;

#ifdef GOLX_HAS_RESIDENT24
            if constexpr (Tier==GpuRuleTier::B3S23Fast) {
                // Event is recorded after B256, BEFORE the independent 512 producer.
                // The sibling never writes either original plane or ordinary result counters.
                sl.prefix_launched=sl.prefix_lane && r24prefix::begin(sl.prefix_lane,sl.stream,
                    &sl.d_counts->n_b2_items,&sl.d_counts->n_b2_u256,sl.d_b2_headers,
                    reinterpret_cast<const uint64_t*>(sl.d_b2_payload),sl.d_peeled_out,peeled_cap,max_gen);
            }
#endif
            if (enable_stage_b3 && b3_cap > 0u) {
                const uint32_t b3_blocks = std::min<uint32_t>(b3_cap, kMaxB3WorkBlocks);
                stage_b3_512_kernel<Tier><<<b3_blocks, 128, dyn_bytes, sl.stream>>>(
                    sl.d_b3_in_cur, sl.d_b3_in_prev, sl.d_b3_in_meta,
                    sl.d_b3_work, b3_cap,
                    base_idx, sample_count, max_gen, limit_gen, ash_enable_mask, allow_odd_phase,
                    sl.d_counts, sl.d_b3_headers, sl.d_b3_payload);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
        }
    }
    return true;
}

GpuSoupChunkView make_chunk_view(const StreamSlot& sl, uint64_t base_idx, uint32_t peeled_cap) {
    const BatchCounters& c = *sl.h_counts;
    GpuSoupChunkView v{};
    v.sparse48=sl.h_sparse48;v.n_sparse48=std::min<unsigned>(sparse48::maxjobs,c.n_sparse48);
    v.base_soup_idx = base_idx;
#ifdef GOLX_HAS_RESIDENT24
    if(sl.prefix_launched){v.prefix_context=sl.prefix_lane;v.read_prefix=&r24prefix::result;}
#endif
    v.n_a_items = c.n_a_items;
    v.a_headers = sl.h_a_headers;
    v.a_payload = sl.h_a_payload;
    v.n_b_items = c.n_b_items;
    v.b_headers = sl.h_b_headers;
    v.b_payload = reinterpret_cast<const uint64_t*>(sl.h_b_payload);
    v.n_b2_items = c.n_b2_items;
    v.b2_headers = sl.h_b2_headers;
    v.b2_payload = reinterpret_cast<const uint64_t*>(sl.h_b2_payload);
    v.n_b3_items = c.n_b3_items;
    v.b3_headers = sl.h_b3_headers;
    v.b3_payload = reinterpret_cast<const uint64_t*>(sl.h_b3_payload);
    v.n_peeled_ships = std::min<uint32_t>(c.n_peeled_out, peeled_cap);
    v.peeled_ships = sl.h_peeled_out;
    v.empty_stage_a = c.empty_stage_a;
    v.empty_maxgen_a = c.empty_maxgen_a;
    v.empty_stage_b = c.empty_stage_b;
    for (int s = 0; s < GpuAshStripPlan::kNumShapes; ++s) {
        v.ash_counts[s] = c.ash_counts[s];
    }
    for (int k = 0; k < GpuShipPeelTable::kMaxClasses; ++k) {
        v.ship_counts[k] = c.ship_counts[k];
    }
    return v;
}

}  // namespace

// =============================================================================
// Public API Implementations
// =============================================================================

bool is_cuda_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return err == cudaSuccess && count > 0;
}

bool eval_lut_masks_cuda(const GpuRulePlan& plan, uint8_t out_512[512]) {
    if (!is_cuda_available()) return false;
    detail::DeviceRulePlan* d_plan = nullptr;
    uint32_t* d_out = nullptr;
    auto cleanup = [&]() {
        if (d_plan) cudaFree(d_plan);
        if (d_out) cudaFree(d_out);
    };
    if (cudaMalloc(&d_plan, sizeof(detail::DeviceRulePlan)) != cudaSuccess ||
        cudaMalloc(&d_out, 16 * sizeof(uint32_t)) != cudaSuccess) {
        cleanup();
        return false;
    }
    const auto device_plan = detail::make_device_plan(plan);
    if (cudaMemcpy(d_plan, &device_plan, sizeof(detail::DeviceRulePlan), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return false;
    }
    eval_lut_masks_kernel<<<1, 128>>>(d_plan, d_out);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cleanup();
        return false;
    }
    uint32_t h_words[16]{};
    if (cudaMemcpy(h_words, d_out, 16 * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup();
        return false;
    }
    for (int i = 0; i < 512; ++i) {
        out_512[i] = static_cast<uint8_t>((h_words[i >> 5] >> (i & 31)) & 1u);
    }
    cleanup();
    return true;
}

bool hashsoup_batch_cuda(const std::string& prefix,
                         const std::string& symmetry,
                         uint64_t start_idx,
                         uint32_t count,
                         std::vector<SoupSeed>& out_seeds) {
    if (!is_cuda_available()) return false;
    out_seeds.resize(count);
    if (count == 0) return true;

    std::string prehash = prefix;
    if (!prehash.empty() && prehash.front() == '@') {
        prehash.erase(0, 1);
    }

    const detail::GpuSoupSymSpec sym_spec = detail::parse_gpu_soup_sym(symmetry);
    if (sym_spec.kind == detail::GpuSoupSymKind::Fallback || prehash.size() > 1024) {
        for (uint32_t i = 0; i < count; ++i) {
            out_seeds[i] = golx::hashsoup(prehash + std::to_string(start_idx + i), symmetry);
        }
        return true;
    }

    uint8_t* d_prefix = nullptr;
    GpuSeedOut* d_out = nullptr;
    auto cleanup = [&]() {
        if (d_prefix) cudaFree(d_prefix);
        if (d_out) cudaFree(d_out);
    };

    const size_t pfx_alloc = std::max<size_t>(1, prehash.size());
    if (cudaMalloc(&d_prefix, pfx_alloc) != cudaSuccess ||
        cudaMalloc(&d_out, static_cast<size_t>(count) * sizeof(GpuSeedOut)) != cudaSuccess) {
        cleanup();
        return false;
    }
    if (!prehash.empty()) {
        if (cudaMemcpy(d_prefix, prehash.data(), prehash.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup();
            return false;
        }
    }

    constexpr uint32_t kThreads = 128;
    const uint32_t blocks = (count + kThreads - 1u) / kThreads;
    hashsoup_batch_kernel<<<blocks, kThreads>>>(
        d_prefix, static_cast<uint32_t>(prehash.size()), sym_spec, start_idx, count, d_out);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cleanup();
        return false;
    }

    std::vector<GpuSeedOut> h_out(count);
    if (cudaMemcpy(h_out.data(), d_out, static_cast<size_t>(count) * sizeof(GpuSeedOut),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup();
        return false;
    }

    for (uint32_t i = 0; i < count; ++i) {
        SoupSeed& s = out_seeds[i];
        s.width = h_out[i].width;
        s.height = h_out[i].height;
        for (int y = 0; y < 32; ++y) {
            s.rows[static_cast<size_t>(y)] = static_cast<uint64_t>(h_out[i].rows[y]);
        }
    }
    cleanup();
    return true;
}

bool eval_soups_stage_a_cuda(const std::array<uint8_t, 512>& lut,
                             const std::vector<SoupSeed>& seeds,
                             int max_gen,
                             std::vector<CudaSoupOutcome>& outcomes) {
    if (!is_cuda_available()) return false;
    const int n = static_cast<int>(seeds.size());
    outcomes.resize(seeds.size());
    if (n == 0) return true;

    GpuRulePlan plan{};
    plan.tier = GpuRuleTier::Lut512Fallback;
    for (int i = 0; i < 512; ++i) {
        if (lut[static_cast<size_t>(i)] != 0) {
            plan.lut_words[i >> 5] |= (1u << (i & 31));
        }
    }

    std::vector<uint64_t> h_init(static_cast<size_t>(n) * 64, 0ULL);
    for (int i = 0; i < n; ++i) {
        const SoupSeed& s = seeds[i];
        const int w = std::clamp(s.width, 0, 64);
        const int h = std::clamp(s.height, 0, 32);
        const int ox = (64 - w) / 2;
        const int oy = (64 - h) / 2;
        const uint64_t mask = (w == 64) ? ~0ULL : ((w == 0) ? 0ULL : ((1ULL << w) - 1ULL));
        for (int y = 0; y < h; ++y) {
            h_init[static_cast<size_t>(i) * 64 + static_cast<size_t>(oy + y)] =
                (s.rows[static_cast<size_t>(y)] & mask) << ox;
        }
    }

    GpuRulePlan* d_plan = nullptr;
    uint64_t* d_init = nullptr;
    uint64_t* d_out = nullptr;
    uint64_t* d_prev = nullptr;
    int* d_gen = nullptr;
    uint8_t* d_flags = nullptr;

    auto cleanup = [&]() {
        if (d_plan) cudaFree(d_plan);
        if (d_init) cudaFree(d_init);
        if (d_out) cudaFree(d_out);
        if (d_prev) cudaFree(d_prev);
        if (d_gen) cudaFree(d_gen);
        if (d_flags) cudaFree(d_flags);
    };

    if (cudaMalloc(&d_plan, sizeof(GpuRulePlan)) != cudaSuccess ||
        cudaMalloc(&d_init, static_cast<size_t>(n) * 64 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_out, static_cast<size_t>(n) * 64 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_prev, static_cast<size_t>(n) * 64 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_gen, static_cast<size_t>(n) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_flags, static_cast<size_t>(n) * sizeof(uint8_t)) != cudaSuccess) {
        cleanup();
        return false;
    }

    if (cudaMemcpy(d_plan, &plan, sizeof(GpuRulePlan), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_init, h_init.data(), static_cast<size_t>(n) * 64 * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return false;
    }

    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    const int blocks = (n + warps_per_block - 1) / warps_per_block;
    stage_a_compat_kernel<<<blocks, threads>>>(d_plan, d_init, d_out, d_prev, d_gen, d_flags, n, max_gen);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cleanup();
        return false;
    }

    std::vector<uint64_t> h_out(static_cast<size_t>(n) * 64);
    std::vector<uint64_t> h_prev(static_cast<size_t>(n) * 64);
    std::vector<int> h_gen(static_cast<size_t>(n));
    std::vector<uint8_t> h_flags(static_cast<size_t>(n));

    if (cudaMemcpy(h_out.data(), d_out, static_cast<size_t>(n) * 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_prev.data(), d_prev, static_cast<size_t>(n) * 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_gen.data(), d_gen, static_cast<size_t>(n) * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_flags.data(), d_flags, static_cast<size_t>(n) * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup();
        return false;
    }

    for (int i = 0; i < n; ++i) {
        CudaSoupOutcome& o = outcomes[i];
        std::copy_n(h_out.data() + static_cast<size_t>(i) * 64, 64, o.rows.data());
        std::copy_n(h_prev.data() + static_cast<size_t>(i) * 64, 64, o.prev_rows.data());
        o.gen = h_gen[i];
        o.p2_stable = (h_flags[i] & 1u) != 0;
        o.border_touched = (h_flags[i] & 2u) != 0;
    }

    cleanup();
    return true;
}

bool eval_soups_pipeline_view_cuda(const GpuRulePlan& plan,
                                   const GpuSoupBatchConfig& cfg,
                                   const GpuSoupViewCallback& on_chunk_view,
                                   const GpuSoupHostSeedFn& host_seed_fallback) {
    if (!is_cuda_available()) return false;
    if (cfg.total_soups == 0) return true;

    const uint32_t default_batch = (cfg.total_soups <= 4096ULL)
        ? std::max<uint32_t>(128u, static_cast<uint32_t>((cfg.total_soups + 1ULL) / 2ULL))
        : 16384u;
    const uint32_t req_batch = (cfg.batch_size == 0u) ? default_batch : std::min<uint32_t>(cfg.batch_size, 32768u);
    const uint32_t max_batch = static_cast<uint32_t>(std::min<uint64_t>(req_batch, cfg.total_soups));

    const detail::GpuSoupSymSpec sym_spec = detail::parse_gpu_soup_sym(cfg.symmetry);
    const bool use_host_seeds =
        cfg.use_hashsoup &&
        (sym_spec.kind == detail::GpuSoupSymKind::Fallback || cfg.seed_prefix.size() > 1024);

    if (use_host_seeds && !host_seed_fallback) {
        return false;
    }

    const bool want_b3 = cfg.enable_stage_b2_256 && cfg.enable_stage_b3_512;

    WorkspaceLease lease;
    PipelineWorkspace& ws = lease.ctx->ws;
    if (!ws.init(max_batch, cfg.seed_prefix.size(), use_host_seeds, want_b3)) {
        return false;
    }

    struct StreamSyncGuard {
        PipelineWorkspace& w;
        ~StreamSyncGuard() {
            for (int s = 0; s < detail::kSoupProducerSlots; ++s) {
                if (w.slots[s].stream) {
                    (void)cudaStreamSynchronize(w.slots[s].stream);
                }
            }
        }
    } sync_guard{ws};

#ifdef GOLX_HAS_RESIDENT24
    struct PrefixScope {PipelineWorkspace& ws; ~PrefixScope(){
        for(auto& q:ws.slots){r24prefix::destroy(q.prefix_lane);q.prefix_launched=false;q.prefix_lane=nullptr;}}} prefix_scope{ws};
    if(cfg.enable_producer_prefix && plan.tier==GpuRuleTier::B3S23Fast && cfg.enable_stage_b2_256 && cfg.max_gen>0) {
        r24prefix::Settings s{cfg.prefix_allow,cfg.prefix_peel,cfg.prefix_wake,1024};
        for(auto& q:ws.slots)q.prefix_lane=r24prefix::create(ws.cap_b2,s);
    }
#endif
    const auto device_plan = detail::make_device_plan(plan);
    if (cudaMemcpyToSymbol(c_soup_plan, &device_plan, sizeof(device_plan)) != cudaSuccess) {
        return false;
    }
    const char* s48env=std::getenv("GOLX_GPU_SOUP_SPARSE48");
    bool use_s48=cfg.native_sparse48_checkpoints && device_plan.use_center_columns() && s48env && s48env[0]=='1';
    if(use_s48)for(auto& sl:ws.slots){
        if(!sl.d_sparse48 && cudaMalloc(&sl.d_sparse48,sizeof(GpuSparse48Snapshot)*sparse48::maxjobs)!=cudaSuccess){(void)cudaGetLastError();use_s48=false;break;}
        if(!sl.d_s48jobs && cudaMalloc(&sl.d_s48jobs,sizeof(unsigned)*sparse48::maxjobs)!=cudaSuccess){(void)cudaGetLastError();use_s48=false;break;}
    }
    const char* fleet_env=std::getenv("GOLX_GPU_SOUP_FLEET");
    const bool fleet=device_plan.use_center_columns() && fleet_env && *fleet_env=='1';
    if (fleet) {
        const auto table=detail::make_fleet(plan,cfg.ship_table,cfg.ash_strip.enable_mask);
        if(!ws.d_fleet && cudaMalloc(&ws.d_fleet,sizeof(table))!=cudaSuccess) return false;
        if(cudaMemcpy(ws.d_fleet,&table,sizeof(table),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
    }
    const auto ships = detail::make_device_ships(cfg.ship_table);
    if (cudaMemcpyToSymbol(c_soup_ships, &ships, sizeof(ships)) != cudaSuccess) {
        return false;
    }
    if (!cfg.seed_prefix.empty()) {
        if (cudaMemcpy(ws.d_prefix, cfg.seed_prefix.data(), cfg.seed_prefix.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }

    const int eff_stage_a_max = (std::max(0, std::min(cfg.eff_stage_a_max, cfg.max_gen)) & ~1);
    const bool bypass_stage_a = (cfg.max_gen > 0 && eff_stage_a_max < 2);
    const int limit_gen = bypass_stage_a
        ? std::min(cfg.max_gen, cfg.stage_b_max_delta)
        : std::min(cfg.max_gen, eff_stage_a_max + cfg.stage_b_max_delta);

    const uint64_t num_batches = (cfg.total_soups + max_batch - 1ULL) / max_batch;
    std::vector<SoupSeed>& host_seeds = lease.ctx->host_seeds;

    auto dispatch_tier = [&](StreamSlot& sl, uint64_t base_idx, uint32_t cnt) -> bool {
        switch (device_plan.tier) {
            case GpuRuleTier::B3S23Fast:
                return launch_soup_tier<GpuRuleTier::B3S23Fast>(
                    sl, plan, cnt, base_idx, cfg.sample_count, eff_stage_a_max, cfg.max_gen,
                    limit_gen, bypass_stage_a, cfg.ash_strip.enable_mask, cfg.allow_stage_b_odd_phase,
                    cfg.enable_stage_b2_256, ws.cap_b2, want_b3, ws.cap_b3, ws.cap_peeled);
            case GpuRuleTier::TotalisticBS:
                return launch_soup_tier<GpuRuleTier::TotalisticBS>(
                    sl, plan, cnt, base_idx, cfg.sample_count, eff_stage_a_max, cfg.max_gen,
                    limit_gen, bypass_stage_a, cfg.ash_strip.enable_mask, cfg.allow_stage_b_odd_phase,
                    cfg.enable_stage_b2_256, ws.cap_b2, want_b3, ws.cap_b3, ws.cap_peeled);
            case GpuRuleTier::IntPatch:
                if (device_plan.use_center_columns()) {
                    return launch_soup_tier<GpuRuleTier::IntPatch, true>(
                        sl, plan, cnt, base_idx, cfg.sample_count, eff_stage_a_max, cfg.max_gen,
                        limit_gen, bypass_stage_a, cfg.ash_strip.enable_mask, cfg.allow_stage_b_odd_phase,
                        cfg.enable_stage_b2_256, ws.cap_b2, want_b3, ws.cap_b3, ws.cap_peeled, fleet ? ws.d_fleet : nullptr);
                }
                return launch_soup_tier<GpuRuleTier::IntPatch>(
                    sl, plan, cnt, base_idx, cfg.sample_count, eff_stage_a_max, cfg.max_gen,
                    limit_gen, bypass_stage_a, cfg.ash_strip.enable_mask, cfg.allow_stage_b_odd_phase,
                    cfg.enable_stage_b2_256, ws.cap_b2, want_b3, ws.cap_b3, ws.cap_peeled);
            case GpuRuleTier::Robdd3Lut:
                return launch_soup_tier<GpuRuleTier::Robdd3Lut>(
                    sl, plan, cnt, base_idx, cfg.sample_count, eff_stage_a_max, cfg.max_gen,
                    limit_gen, bypass_stage_a, cfg.ash_strip.enable_mask, cfg.allow_stage_b_odd_phase,
                    cfg.enable_stage_b2_256, ws.cap_b2, want_b3, ws.cap_b3, ws.cap_peeled);
            case GpuRuleTier::Lut512Fallback:
            default:
                return launch_soup_tier<GpuRuleTier::Lut512Fallback>(
                    sl, plan, cnt, base_idx, cfg.sample_count, eff_stage_a_max, cfg.max_gen,
                    limit_gen, bypass_stage_a, cfg.ash_strip.enable_mask, cfg.allow_stage_b_odd_phase,
                    cfg.enable_stage_b2_256, ws.cap_b2, want_b3, ws.cap_b3, ws.cap_peeled);
        }
    };

    auto launch_batch = [&](int s, uint64_t base_idx, uint32_t cnt) -> bool {
        StreamSlot& sl = ws.slots[s];
#ifdef GOLX_HAS_RESIDENT24
        // The previous consumer may have elected CPU recovery or never requested a
        // prefix. Do not reuse even such a source until its sibling has stopped reading.
        r24prefix::end(sl.prefix_lane);sl.prefix_launched=false;
#endif
        if (cudaMemsetAsync(sl.d_counts, 0, sizeof(BatchCounters), sl.stream) != cudaSuccess) {
            return false;
        }

        if (use_host_seeds) {
            host_seed_fallback(base_idx, cnt, host_seeds);
            for (uint32_t i = 0; i < cnt; ++i) {
                const SoupSeed& sd = host_seeds[i];
                const int w = std::clamp(sd.width, 0, 64);
                const int h = std::clamp(sd.height, 0, 32);
                const int ox = (64 - w) / 2;
                const int oy = (64 - h) / 2;
                const uint64_t mask = (w == 64) ? ~0ULL : ((w == 0) ? 0ULL : ((1ULL << w) - 1ULL));
                uint64_t* dst = sl.h_init_64 + static_cast<size_t>(i) * 64;
                std::memset(dst, 0, 64 * sizeof(uint64_t));
                for (int y = 0; y < h; ++y) {
                    dst[oy + y] = (sd.rows[static_cast<size_t>(y)] & mask) << ox;
                }
            }
            if (cudaMemcpyAsync(sl.d_init_64, sl.h_init_64,
                                static_cast<size_t>(cnt) * 64 * sizeof(uint64_t),
                                cudaMemcpyHostToDevice, sl.stream) != cudaSuccess) {
                return false;
            }
        } else {
            constexpr uint32_t kSeedThreads = 128;
            const uint32_t seed_blocks = (cnt + kSeedThreads - 1u) / kSeedThreads;
            generate_soup_seeds_kernel<<<seed_blocks, kSeedThreads, 0, sl.stream>>>(
                ws.d_prefix,
                static_cast<uint32_t>(cfg.seed_prefix.size()),
                sym_spec,
                cfg.use_hashsoup,
                cfg.prng_seed_hash,
                base_idx,
                cnt,
                sl.d_init_64);
        }

        if (!dispatch_tier(sl, base_idx, cnt)) return false;
        if(use_s48){
            sparse48::gather<<<std::min<unsigned>((cnt+127u)/128u,64u),128,0,sl.stream>>>(sl.d_counts,sl.d_a_headers,sl.d_b_headers,sl.d_b2_headers,sl.d_s48jobs,sparse48::maxjobs);
            sparse48::run<<<std::min<unsigned>(cnt,128u),sparse48::threads,0,sl.stream>>>(sl.d_a_headers,sl.d_b_headers,sl.d_b2_headers,sl.d_a_payload,reinterpret_cast<const uint64_t*>(sl.d_b_payload),reinterpret_cast<const uint64_t*>(sl.d_b2_payload),sl.d_s48jobs,&sl.d_counts->n_sparse48,sparse48::maxjobs,cfg.max_gen,sl.d_sparse48);
            if(cudaGetLastError()!=cudaSuccess)return false;
        }

        if (cudaMemcpyAsync(sl.h_counts, sl.d_counts, sizeof(BatchCounters),
                            cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    };

    auto issue_payload_d2h = [&](int s) -> bool {
        StreamSlot& sl = ws.slots[s];
        const BatchCounters& c = *sl.h_counts;
        if (!sl.prepare_output(ws.cap_peeled)) return false;
        if(c.n_sparse48 && cudaMemcpyAsync(sl.h_sparse48,sl.d_sparse48,sizeof(GpuSparse48Snapshot)*std::min<unsigned>(sparse48::maxjobs,c.n_sparse48),cudaMemcpyDeviceToHost,sl.stream)!=cudaSuccess)return false;
        if (c.n_a_items > 0u) {
            if (cudaMemcpyAsync(sl.h_a_headers, sl.d_a_headers,
                                static_cast<size_t>(c.n_a_items) * sizeof(GpuSoupCompactHeader),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_a_u64 > 0u) {
            if (cudaMemcpyAsync(sl.h_a_payload, sl.d_a_payload,
                                static_cast<size_t>(c.n_a_u64) * sizeof(uint64_t),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_b_items > 0u) {
            if (cudaMemcpyAsync(sl.h_b_headers, sl.d_b_headers,
                                static_cast<size_t>(c.n_b_items) * sizeof(GpuSoupCompactHeader),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_b_u128 > 0u) {
            if (cudaMemcpyAsync(sl.h_b_payload, sl.d_b_payload,
                                static_cast<size_t>(c.n_b_u128) * sizeof(uint4),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_b2_items > 0u) {
            if (cudaMemcpyAsync(sl.h_b2_headers, sl.d_b2_headers,
                                static_cast<size_t>(c.n_b2_items) * sizeof(GpuSoupCompactHeader),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_b2_u256 > 0u) {
            if (cudaMemcpyAsync(sl.h_b2_payload, sl.d_b2_payload,
                                static_cast<size_t>(c.n_b2_u256) * 2u * sizeof(uint4),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_b3_items > 0u) {
            if (cudaMemcpyAsync(sl.h_b3_headers, sl.d_b3_headers,
                                static_cast<size_t>(c.n_b3_items) * sizeof(GpuSoupCompactHeader),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_b3_u512 > 0u) {
            if (cudaMemcpyAsync(sl.h_b3_payload, sl.d_b3_payload,
                                static_cast<size_t>(c.n_b3_u512) * 4u * sizeof(uint4),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        const uint32_t n_peel_copy = std::min<uint32_t>(c.n_peeled_out, ws.cap_peeled);
        if (n_peel_copy > 0u) {
            if (cudaMemcpyAsync(sl.h_peeled_out, sl.d_peeled_out,
                                static_cast<size_t>(n_peel_copy) * sizeof(GpuExportedShip),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        return true;
    };

    // Launch batch 0 on stream 0
    {
        const uint32_t cnt0 = static_cast<uint32_t>(std::min<uint64_t>(max_batch, cfg.total_soups));
        if (!launch_batch(0, 0ULL, cnt0)) return false;
    }

    for (uint64_t b = 1; b < num_batches; ++b) {
        const int cur_s = static_cast<int>(b & 1ULL);
        const int prev_s = cur_s ^ 1;
        const uint64_t prev_base = (b - 1ULL) * max_batch;
        const uint64_t cur_base = b * max_batch;
        const uint32_t cur_cnt = static_cast<uint32_t>(std::min<uint64_t>(max_batch, cfg.total_soups - cur_base));

        if (ws.slots[prev_s].parking.wait(ws.slots[prev_s].stream) != cudaSuccess) return false;
        if (!issue_payload_d2h(prev_s)) return false;

        // Launch next batch on cur_s while prev_s D2H completes & CPU processes prev_s
        if (!launch_batch(cur_s, cur_base, cur_cnt)) return false;

        if (ws.slots[prev_s].parking.wait(ws.slots[prev_s].stream) != cudaSuccess) return false;
        if (on_chunk_view) {
            on_chunk_view(make_chunk_view(ws.slots[prev_s], prev_base, ws.cap_peeled));
        }
    }

    // Drain final batch
    {
        const int last_s = static_cast<int>((num_batches - 1ULL) & 1ULL);
        const uint64_t last_base = (num_batches - 1ULL) * max_batch;
        if (ws.slots[last_s].parking.wait(ws.slots[last_s].stream) != cudaSuccess) return false;
        if (!issue_payload_d2h(last_s)) return false;
        if (ws.slots[last_s].parking.wait(ws.slots[last_s].stream) != cudaSuccess) return false;
        if (on_chunk_view) {
            on_chunk_view(make_chunk_view(ws.slots[last_s], last_base, ws.cap_peeled));
        }
    }

    return true;
}

bool eval_soups_pipeline_cuda(const GpuRulePlan& plan,
                              const GpuSoupBatchConfig& cfg,
                              const GpuSoupChunkCallback& on_chunk_ready,
                              const GpuSoupHostSeedFn& host_seed_fallback) {
    GpuSoupBatchConfig compat_cfg = cfg;
    compat_cfg.ash_strip.enable_mask = 0u;
    compat_cfg.ship_table = nullptr;
    compat_cfg.enable_stage_b2_256 = false;
    compat_cfg.enable_stage_b3_512 = false;

    std::vector<GpuSoupResultItem> items;
    auto view_cb = [&](const GpuSoupChunkView& v) {
        const size_t total = static_cast<size_t>(v.n_a_items) + static_cast<size_t>(v.n_b_items);
        items.resize(total);
        for (uint32_t i = 0; i < v.n_a_items; ++i) {
            const GpuSoupCompactHeader& h = v.a_headers[i];
            GpuSoupResultItem& it = items[i];
            it.soup_idx = v.base_soup_idx + h.local_idx;
            it.flags = h.flags;
            it.gen = h.gen;
            it.min_y = h.min_y;
            it.max_y = h.max_y;
            it.is_128 = false;
            it.rows_64.fill(0ULL);
            const bool has_prev = (h.flags & GPU_SOUP_PROMOTE_CPU_64) != 0u;
            if (has_prev) it.prev_64.fill(0ULL);
            if (h.max_y >= h.min_y) {
                const int nrows = h.max_y - h.min_y + 1;
                const uint64_t* src = v.a_payload + h.payload_off;
                for (int r = 0; r < nrows; ++r) {
                    it.rows_64[static_cast<size_t>(h.min_y + r)] = src[r];
                    if (has_prev) it.prev_64[static_cast<size_t>(h.min_y + r)] = src[nrows + r];
                }
            }
        }
        for (uint32_t i = 0; i < v.n_b_items; ++i) {
            const GpuSoupCompactHeader& h = v.b_headers[i];
            GpuSoupResultItem& it = items[static_cast<size_t>(v.n_a_items) + i];
            it.soup_idx = v.base_soup_idx + h.local_idx;
            it.flags = h.flags;
            it.gen = h.gen;
            it.min_y = h.min_y;
            it.max_y = h.max_y;
            it.is_128 = true;
            it.rows_128.fill(0ULL);
            const bool has_prev = (h.flags & GPU_SOUP_PROMOTE_CPU_128) != 0u;
            if (has_prev) it.prev_128.fill(0ULL);
            if (h.max_y >= h.min_y) {
                const int nrows = h.max_y - h.min_y + 1;
                const uint64_t* src = v.b_payload + static_cast<size_t>(h.payload_off) * 2u;
                for (int r = 0; r < nrows; ++r) {
                    const int y = h.min_y + r;
                    it.rows_128[static_cast<size_t>(y) * 2u + 0u] = src[static_cast<size_t>(r) * 2u + 0u];
                    it.rows_128[static_cast<size_t>(y) * 2u + 1u] = src[static_cast<size_t>(r) * 2u + 1u];
                    if (has_prev) {
                        it.prev_128[static_cast<size_t>(y) * 2u + 0u] = src[static_cast<size_t>(nrows + r) * 2u + 0u];
                        it.prev_128[static_cast<size_t>(y) * 2u + 1u] = src[static_cast<size_t>(nrows + r) * 2u + 1u];
                    }
                }
            }
        }
        if (on_chunk_ready) {
            on_chunk_ready(items, v.empty_stage_a, v.empty_stage_b);
        }
    };

    return eval_soups_pipeline_view_cuda(plan, compat_cfg, view_cb, host_seed_fallback);
}

// =============================================================================
// Exact 4-Stage GPU Ash-Component Period / Pathological Screener (64->128->256->512)
//   - Stage 1 (64^2): persistent work-stealing warps, 0 smem, 100% in registers
//   - Stage 2 (128^2): 128t/block (1 row/thread), 256 B s_halo, 0 s_plane
//   - Stage 3 (256^2): 256t/block (1 row/thread), 1 KiB s_halo, 0 s_plane
//   - Stage 4 (512^2): 256t/block (2 rows/thread), fused single-pass eval+stats
// =============================================================================

namespace {

static constexpr uint32_t kMaxAshBatch = 24576u;
static constexpr uint32_t kMaxAshHostDirect = 1024u;
static constexpr uint32_t kMaxAshS2Cap = 12288u;
static constexpr uint32_t kMaxAshS3Cap = 6144u;
static constexpr uint32_t kMaxAshS4Cap = 2048u;

__constant__ detail::DeviceRulePlan c_ash_plan{};

struct alignas(16) AshCandMeta {
    uint32_t orig_idx;
    int32_t start_gen;
    uint16_t gen0_w;
    uint16_t gen0_h;
    uint32_t gen0_pop;
};

struct alignas(16) AshLinCoarse {
    uint32_t pop[4];
    uint32_t span[4];
    int32_t count;
    int32_t pad0;
    int32_t pad1;
    int32_t pad2;
};

struct alignas(16) AshScreenCounters {
    uint32_t next_s1;
    uint32_t n_s2_in;
    uint32_t n_s3_in;
    uint32_t n_s4_in;
    uint32_t next_s2;
    uint32_t next_s3;
    uint32_t next_s4;
    uint32_t pad0;
};

// Bit-exact match to src/core/apgcode.cpp:353-406 linear growth detector.
__device__ __forceinline__ bool ash_check_linear(int t,
                                                 uint32_t pop,
                                                 uint32_t span,
                                                 uint32_t gen0_pop,
                                                 uint2* __restrict__ hist,
                                                 AshLinCoarse& coarse) {
    hist[t & 511] = make_uint2(pop, span);
    if (t >= 512 && (t & 63) == 0) {
        for (int d = 1; d <= 127; ++d) {
            const uint32_t p1 = hist[(t - d) & 511].x;
            if (pop <= p1) continue;
            const uint32_t delta = pop - p1;
            const uint32_t p2 = hist[(t - 2 * d) & 511].x;
            const uint32_t p3 = hist[(t - 3 * d) & 511].x;
            const uint32_t p4 = hist[(t - 4 * d) & 511].x;
            if (p1 > p2 && (p1 - p2) == delta &&
                p2 > p3 && (p2 - p3) == delta &&
                p3 > p4 && (p3 - p4) == delta &&
                span > hist[(t - 4 * d) & 511].y) {
                return true;
            }
        }
    }
    if ((t & 255) == 0) {
        if (coarse.count < 4) {
            coarse.pop[coarse.count] = pop;
            coarse.span[coarse.count] = span;
            ++coarse.count;
        } else {
            coarse.pop[0] = coarse.pop[1]; coarse.span[0] = coarse.span[1];
            coarse.pop[1] = coarse.pop[2]; coarse.span[1] = coarse.span[2];
            coarse.pop[2] = coarse.pop[3]; coarse.span[2] = coarse.span[3];
            coarse.pop[3] = pop;           coarse.span[3] = span;
        }
        if (coarse.count == 4 &&
            coarse.pop[1] > coarse.pop[0] &&
            coarse.pop[2] > coarse.pop[1] &&
            coarse.pop[3] > coarse.pop[2] &&
            coarse.span[1] > coarse.span[0] &&
            coarse.span[2] > coarse.span[1] &&
            coarse.span[3] > coarse.span[2]) {
            const uint32_t d0 = coarse.pop[1] - coarse.pop[0];
            const uint32_t d1 = coarse.pop[2] - coarse.pop[1];
            const uint32_t d2 = coarse.pop[3] - coarse.pop[2];
            const uint32_t dmin = min(d0, min(d1, d2));
            const uint32_t dmax = max(d0, max(d1, d2));
            if (dmin > 0u && dmax * 10u <= dmin * 12u && pop > gen0_pop + 20u) {
                return true;
            }
        }
    }
    return false;
}

template <GpuRuleTier Tier>
__global__ void ash_screen_64_kernel(const uint64_t* __restrict__ d_s1_rows,
                                     const AshCandMeta* __restrict__ d_s1_meta,
                                     uint32_t n_s1,
                                     int max_period,
                                     uint32_t s2_cap,
                                     AshScreenCounters* __restrict__ d_cnt,
                                     uint4* __restrict__ d_s2_rows,
                                     AshCandMeta* __restrict__ d_s2_meta,
                                     uint2* __restrict__ d_lin_hist,
                                     AshLinCoarse* __restrict__ d_lin_coarse,
                                     uint8_t* __restrict__ d_out_patho) {
    extern __shared__ uint32_t s_dyn_regs[];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    constexpr unsigned mask = 0xFFFFFFFFu;
    const bool detect_linear = (max_period >= 1024);

    auto step_one_64 = [&](uint2 in_t, uint2 in_b, uint2& out_t, uint2& out_b) {
        const uint32_t up_tx = __shfl_up_sync(mask, in_t.x, 1);
        const uint32_t up_ty = __shfl_up_sync(mask, in_t.y, 1);
        const uint32_t dn_tx = __shfl_down_sync(mask, in_t.x, 1);
        const uint32_t dn_ty = __shfl_down_sync(mask, in_t.y, 1);
        const uint32_t up_bx = __shfl_up_sync(mask, in_b.x, 1);
        const uint32_t up_by = __shfl_up_sync(mask, in_b.y, 1);
        const uint32_t dn_bx = __shfl_down_sync(mask, in_b.x, 1);
        const uint32_t dn_by = __shfl_down_sync(mask, in_b.y, 1);

        const uint32_t b0x = __shfl_sync(mask, in_b.x, 0);
        const uint32_t b0y = __shfl_sync(mask, in_b.y, 0);
        const uint32_t t31x = __shfl_sync(mask, in_t.x, 31);
        const uint32_t t31y = __shfl_sync(mask, in_t.y, 31);

        const uint2 tn = (lane == 0u) ? make_uint2(0u, 0u) : make_uint2(up_tx, up_ty);
        const uint2 ts = (lane == 31u) ? make_uint2(b0x, b0y) : make_uint2(dn_tx, dn_ty);
        const uint2 bn = (lane == 0u) ? make_uint2(t31x, t31y) : make_uint2(up_bx, up_by);
        const uint2 bs = (lane == 31u) ? make_uint2(0u, 0u) : make_uint2(dn_bx, dn_by);

        out_t = detail::eval_rule_row64_tier<Tier>(c_ash_plan, s_dyn_regs, 128u, tid, tn, in_t, ts);
        out_b = detail::eval_rule_row64_tier<Tier>(c_ash_plan, s_dyn_regs, 128u, tid, bn, in_b, bs);
    };

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0u) idx = atomicAdd(&d_cnt->next_s1, 1u);
        idx = __shfl_sync(mask, idx, 0);
        if (idx >= n_s1) break;

        const AshCandMeta meta = d_s1_meta[idx];
        const uint2* src = reinterpret_cast<const uint2*>(d_s1_rows + static_cast<size_t>(idx) * 64u);
        uint2 cur_t = src[lane];
        uint2 cur_b = src[lane + 32u];
        int orig_x = -1, orig_y = -1;  // computed only if a plausible return occurs

        uint2* hist = d_lin_hist + static_cast<size_t>(meta.orig_idx) * 512u;
        AshLinCoarse& coarse = d_lin_coarse[meta.orig_idx];
        if (detect_linear && lane == 0u) {
            hist[0] = make_uint2(meta.gen0_pop, static_cast<uint32_t>(meta.gen0_w) + static_cast<uint32_t>(meta.gen0_h));
            coarse.count = 0;
        }

        for (int t = 1; t <= max_period; ++t) {
            uint2 nxt_t, nxt_b;
            step_one_64(cur_t, cur_b, nxt_t, nxt_b);
            if (t == 1) {
                const bool same1 = (nxt_t.x == cur_t.x) && (nxt_t.y == cur_t.y) &&
                                   (nxt_b.x == cur_b.x) && (nxt_b.y == cur_b.y);
                if (__all_sync(mask, same1)) {
                    if (lane == 0u) d_out_patho[meta.orig_idx] = 2u;  // Exact period-1 still life
                    break;
                }
            }
            cur_t = nxt_t;
            cur_b = nxt_b;

            uint32_t pop = static_cast<uint32_t>(
                __popc(cur_t.x) + __popc(cur_t.y) + __popc(cur_b.x) + __popc(cur_b.y));
            uint32_t ox = cur_t.x | cur_b.x;
            uint32_t oy = cur_t.y | cur_b.y;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                pop += __shfl_xor_sync(mask, pop, off);
                ox |= __shfl_xor_sync(mask, ox, off);
                oy |= __shfl_xor_sync(mask, oy, off);
            }
            if (pop == 0u) {
                if (lane == 0u) d_out_patho[meta.orig_idx] = 1u;
                break;
            }

            const unsigned m_t = __ballot_sync(mask, (cur_t.x | cur_t.y) != 0u);
            const unsigned m_b = __ballot_sync(mask, (cur_b.x | cur_b.y) != 0u);
            const int by0 = (m_t != 0u) ? (__ffs(static_cast<int>(m_t)) - 1) : (32 + __ffs(static_cast<int>(m_b)) - 1);
            const int by1 = (m_b != 0u) ? (32 + (31 - __clz(static_cast<int>(m_b)))) : (31 - __clz(static_cast<int>(m_t)));
            const int bx0 = (ox != 0u) ? (__ffs(static_cast<int>(ox)) - 1) : (32 + __ffs(static_cast<int>(oy)) - 1);
            const int bx1 = (oy != 0u) ? (32 + (31 - __clz(static_cast<int>(oy)))) : (31 - __clz(static_cast<int>(ox)));
            const uint32_t bw = static_cast<uint32_t>(bx1 - bx0 + 1);
            const uint32_t bh = static_cast<uint32_t>(by1 - by0 + 1);

            if (pop == meta.gen0_pop && bw == meta.gen0_w && bh == meta.gen0_h) {
                // A matching population and box alone are not a recurrence.
                // An actual return, including one translated by (dx,dy),
                // still takes the original CPU path for canonical labeling.
                if (orig_x < 0) {
                    const uint2 a = src[lane], b = src[lane + 32u];
                    const uint32_t low = a.x | b.x, high = a.y | b.y;
                    orig_x = low ? __ffs(static_cast<int>(low)) - 1 :
                        high ? 31 + __ffs(static_cast<int>(high)) : 64;
                    #pragma unroll
                    for (int k = 16; k; k >>= 1) orig_x = min(orig_x, __shfl_xor_sync(mask, orig_x, k));
                    const uint32_t at = __ballot_sync(mask, (a.x | a.y) != 0u);
                    const uint32_t ab = __ballot_sync(mask, (b.x | b.y) != 0u);
                    orig_y = at ? __ffs(static_cast<int>(at)) - 1 : 31 + __ffs(static_cast<int>(ab));
                }
                const int dx = bx0 - orig_x, dy = by0 - orig_y;
                const uint64_t* original = d_s1_rows + static_cast<size_t>(idx) * 64u;
                const uint64_t a = static_cast<uint64_t>(cur_t.x) | (static_cast<uint64_t>(cur_t.y) << 32);
                const uint64_t b = static_cast<uint64_t>(cur_b.x) | (static_cast<uint64_t>(cur_b.y) << 32);
                const bool same = a == detail::translated_row64(original, lane, dx, dy) &&
                    b == detail::translated_row64(original, lane + 32, dx, dy);
                if (__all_sync(mask, same)) break;
                // Otherwise continue with all of the usual linear-growth,
                // time limit and boundary-promotion checks below.
            }

            if (detect_linear) {
                uint32_t lin_hit = 0u;
                if (lane == 0u) {
                    lin_hit = ash_check_linear(t, pop, bw + bh, meta.gen0_pop, hist, coarse) ? 1u : 0u;
                }
                if (__shfl_sync(mask, lin_hit, 0) != 0u) break;
            }

            if (t == max_period) {
                if (lane == 0u) d_out_patho[meta.orig_idx] = 1u;
                break;
            }

            const bool lane_border =
                (((cur_t.x | cur_b.x) & 0x00000003u) != 0u) ||
                (((cur_t.y | cur_b.y) & 0xC0000000u) != 0u) ||
                (lane <= 1u && (cur_t.x | cur_t.y) != 0u) ||
                (lane >= 30u && (cur_b.x | cur_b.y) != 0u);
            if (__any_sync(mask, lane_border)) {
                uint32_t slot2 = 0u;
                if (lane == 0u) {
                    slot2 = atomicAdd(&d_cnt->n_s2_in, 1u);
                    if (slot2 < s2_cap) {
                        d_s2_meta[slot2] = AshCandMeta{meta.orig_idx, t, meta.gen0_w, meta.gen0_h, meta.gen0_pop};
                    }
                }
                slot2 = __shfl_sync(mask, slot2, 0);
                if (slot2 < s2_cap) {
                    uint4* dst = d_s2_rows + static_cast<size_t>(slot2) * 128u;
                    dst[lane] = make_uint4(0u, 0u, 0u, 0u);
                    dst[32u + lane] = make_uint4(0u, cur_t.x, cur_t.y, 0u);
                    dst[64u + lane] = make_uint4(0u, cur_b.x, cur_b.y, 0u);
                    dst[96u + lane] = make_uint4(0u, 0u, 0u, 0u);
                }
                break;
            }
        }
    }
}

template <GpuRuleTier Tier>
__global__ __launch_bounds__(128, 6) void ash_screen_128_kernel(
    const uint4* __restrict__ d_s2_rows,
    const AshCandMeta* __restrict__ d_s2_meta,
    uint32_t s2_cap,
    int max_period,
    uint32_t s3_cap,
    AshScreenCounters* __restrict__ d_cnt,
    uint4* __restrict__ d_s3_rows,
    AshCandMeta* __restrict__ d_s3_meta,
    uint2* __restrict__ d_lin_hist,
    AshLinCoarse* __restrict__ d_lin_coarse,
    uint8_t* __restrict__ d_out_patho) {
    extern __shared__ uint32_t s_dyn_regs[];
    __shared__ uint4 s_halo[2][8];
    __shared__ uint32_t s_w_pop[4];
    __shared__ uint32_t s_w_nzmask[4];
    __shared__ uint4 s_w_or[4];
    __shared__ uint32_t s_w_bor[4];
    __shared__ uint32_t s_status;  // 0=cont, 1=done_patho, 2=done_unknown, 3=promote_s3
    __shared__ uint32_t s_slot3;
    __shared__ uint32_t s_work_idx;

    const uint32_t raw_in = d_cnt->n_s2_in;
    const uint32_t total_s2 = (raw_in < s2_cap) ? raw_in : s2_cap;
    if (total_s2 == 0u) return;

    const uint32_t tid = threadIdx.x;
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int y = static_cast<int>(tid);
    const bool detect_linear = (max_period >= 1024);

    while (true) {
        if (tid == 0u) s_work_idx = atomicAdd(&d_cnt->next_s2, 1u);
        __syncthreads();
        const uint32_t s2_idx = s_work_idx;
        if (s2_idx >= total_s2) break;

        const AshCandMeta meta = d_s2_meta[s2_idx];
        uint4 cur = d_s2_rows[static_cast<size_t>(s2_idx) * 128u + tid];

        uint2* hist = d_lin_hist + static_cast<size_t>(meta.orig_idx) * 512u;
        AshLinCoarse& coarse = d_lin_coarse[meta.orig_idx];
        if (detect_linear && meta.start_gen == 0 && tid == 0u) {
            hist[0] = make_uint2(meta.gen0_pop, static_cast<uint32_t>(meta.gen0_w) + static_cast<uint32_t>(meta.gen0_h));
            coarse.count = 0;
        }
        const int init_hslot = meta.start_gen & 1;
        if (lane == 0)  s_halo[init_hslot][warp_id * 2 + 0] = cur;
        if (lane == 31) s_halo[init_hslot][warp_id * 2 + 1] = cur;
        __syncthreads();

        for (int t = meta.start_gen + 1; t <= max_period; ++t) {
            const int prev_hslot = (t - 1) & 1;
            const int next_hslot = t & 1;
            uint4 rn = make_uint4(
                __shfl_up_sync(0xFFFFFFFFu, cur.x, 1), __shfl_up_sync(0xFFFFFFFFu, cur.y, 1),
                __shfl_up_sync(0xFFFFFFFFu, cur.z, 1), __shfl_up_sync(0xFFFFFFFFu, cur.w, 1));
            if (lane == 0) rn = (warp_id > 0) ? s_halo[prev_hslot][(warp_id - 1) * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
            uint4 rs = make_uint4(
                __shfl_down_sync(0xFFFFFFFFu, cur.x, 1), __shfl_down_sync(0xFFFFFFFFu, cur.y, 1),
                __shfl_down_sync(0xFFFFFFFFu, cur.z, 1), __shfl_down_sync(0xFFFFFFFFu, cur.w, 1));
            if (lane == 31) rs = (warp_id < 3) ? s_halo[prev_hslot][(warp_id + 1) * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);

            cur = detail::eval_rule_row128_tier<Tier>(c_ash_plan, s_dyn_regs, 128u, tid, rn, cur, rs);

            if (lane == 0)  s_halo[next_hslot][warp_id * 2 + 0] = cur;
            if (lane == 31) s_halo[next_hslot][warp_id * 2 + 1] = cur;

            const uint32_t row_or = cur.x | cur.y | cur.z | cur.w;
            const unsigned nz_m = __ballot_sync(0xFFFFFFFFu, row_or != 0u);
            if (nz_m == 0u) {
                if (lane == 0) {
                    s_w_pop[warp_id] = 0u;
                    s_w_nzmask[warp_id] = 0u;
                    s_w_or[warp_id] = make_uint4(0u, 0u, 0u, 0u);
                    s_w_bor[warp_id] = 0u;
                }
            } else {
                uint32_t lpop = static_cast<uint32_t>(
                    __popc(cur.x) + __popc(cur.y) + __popc(cur.z) + __popc(cur.w));
                uint32_t ox = cur.x, oy = cur.y, oz = cur.z, ow = cur.w;
                const bool lbor = ((cur.x & 0x00000003u) != 0u) || ((cur.w & 0xC0000000u) != 0u) ||
                                  ((y <= 1 || y >= 126) && (row_or != 0u));
                const uint32_t wbor = __any_sync(0xFFFFFFFFu, lbor) ? 1u : 0u;
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    lpop += __shfl_xor_sync(0xFFFFFFFFu, lpop, off);
                    ox |= __shfl_xor_sync(0xFFFFFFFFu, ox, off);
                    oy |= __shfl_xor_sync(0xFFFFFFFFu, oy, off);
                    oz |= __shfl_xor_sync(0xFFFFFFFFu, oz, off);
                    ow |= __shfl_xor_sync(0xFFFFFFFFu, ow, off);
                }
                if (lane == 0) {
                    s_w_pop[warp_id] = lpop;
                    s_w_nzmask[warp_id] = nz_m;
                    s_w_or[warp_id] = make_uint4(ox, oy, oz, ow);
                    s_w_bor[warp_id] = wbor;
                }
            }
            __syncthreads();

            if (tid == 0u) {
                const uint32_t pop = s_w_pop[0] + s_w_pop[1] + s_w_pop[2] + s_w_pop[3];
                if (pop == 0u) {
                    d_out_patho[meta.orig_idx] = 1u;
                    s_status = 1u;
                } else {
                    int by0 = 128, by1 = -1;
                    #pragma unroll
                    for (int wp = 0; wp < 4; ++wp) {
                        const uint32_t m = s_w_nzmask[wp];
                        if (m != 0u) {
                            by0 = min(by0, wp * 32 + (__ffs(static_cast<int>(m)) - 1));
                            by1 = max(by1, wp * 32 + (31 - __clz(static_cast<int>(m))));
                        }
                    }
                    const uint32_t aw[4] = {
                        s_w_or[0].x | s_w_or[1].x | s_w_or[2].x | s_w_or[3].x,
                        s_w_or[0].y | s_w_or[1].y | s_w_or[2].y | s_w_or[3].y,
                        s_w_or[0].z | s_w_or[1].z | s_w_or[2].z | s_w_or[3].z,
                        s_w_or[0].w | s_w_or[1].w | s_w_or[2].w | s_w_or[3].w
                    };
                    int bx0 = 128, bx1 = -1;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        if (aw[w] != 0u) {
                            bx0 = min(bx0, w * 32 + (__ffs(static_cast<int>(aw[w])) - 1));
                            bx1 = max(bx1, w * 32 + (31 - __clz(static_cast<int>(aw[w]))));
                        }
                    }
                    const uint32_t bw = static_cast<uint32_t>(bx1 - bx0 + 1);
                    const uint32_t bh = static_cast<uint32_t>(by1 - by0 + 1);
                    const bool bor = (s_w_bor[0] | s_w_bor[1] | s_w_bor[2] | s_w_bor[3]) != 0u;
                    if (pop == meta.gen0_pop && bw == meta.gen0_w && bh == meta.gen0_h) {
                        s_status = 2u;
                    } else if (detect_linear && ash_check_linear(t, pop, bw + bh, meta.gen0_pop, hist, coarse)) {
                        s_status = 2u;
                    } else if (t == max_period) {
                        d_out_patho[meta.orig_idx] = 1u;
                        s_status = 1u;
                    } else if (bor) {
                        const uint32_t slot3 = atomicAdd(&d_cnt->n_s3_in, 1u);
                        s_slot3 = slot3;
                        if (slot3 < s3_cap) {
                            d_s3_meta[slot3] = AshCandMeta{meta.orig_idx, t, meta.gen0_w, meta.gen0_h, meta.gen0_pop};
                            s_status = 3u;
                        } else {
                            s_status = 2u;
                        }
                    } else {
                        s_status = 0u;
                    }
                }
            }
            __syncthreads();
            const uint32_t st = s_status;
            if (st == 3u) {
                d_s3_rows[static_cast<size_t>(s_slot3) * 128u + tid] = cur;
                __syncthreads();
                break;
            }
            if (st != 0u) break;
        }
        __syncthreads();
    }
}

template <GpuRuleTier Tier>
__global__ __launch_bounds__(256, 4) void ash_screen_256_kernel(
    const uint4* __restrict__ d_s3_rows,
    const AshCandMeta* __restrict__ d_s3_meta,
    uint32_t s3_cap,
    int max_period,
    uint32_t s4_cap,
    AshScreenCounters* __restrict__ d_cnt,
    uint4* __restrict__ d_s4_rows,
    AshCandMeta* __restrict__ d_s4_meta,
    uint2* __restrict__ d_lin_hist,
    AshLinCoarse* __restrict__ d_lin_coarse,
    uint8_t* __restrict__ d_out_patho) {
    extern __shared__ uint32_t s_dyn_regs[];
    __shared__ uint4 s_halo[2][16][2];
    __shared__ uint32_t s_w_pop[8];
    __shared__ uint32_t s_w_nzmask[8];
    __shared__ uint4 s_w_or_lo[8];
    __shared__ uint4 s_w_or_hi[8];
    __shared__ uint32_t s_w_bor[8];
    __shared__ uint32_t s_status;  // 0=cont, 1=done_patho, 2=done_unknown, 3=promote_s4
    __shared__ uint32_t s_slot4;
    __shared__ uint32_t s_work_idx;

    const uint32_t raw_in = d_cnt->n_s3_in;
    const uint32_t total_s3 = (raw_in < s3_cap) ? raw_in : s3_cap;
    if (total_s3 == 0u) return;

    const uint32_t tid = threadIdx.x;  // 0..255 -> 1 row/thread
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int y = static_cast<int>(tid);
    const bool detect_linear = (max_period >= 1024);

    while (true) {
        if (tid == 0u) s_work_idx = atomicAdd(&d_cnt->next_s3, 1u);
        __syncthreads();
        const uint32_t s3_idx = s_work_idx;
        if (s3_idx >= total_s3) break;

        const AshCandMeta meta = d_s3_meta[s3_idx];
        uint4 cur_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 cur_hi = make_uint4(0u, 0u, 0u, 0u);
        if (y >= 64 && y < 192) {
            const uint4 c = d_s3_rows[static_cast<size_t>(s3_idx) * 128u + static_cast<size_t>(y - 64)];
            cur_lo = make_uint4(0u, 0u, c.x, c.y);
            cur_hi = make_uint4(c.z, c.w, 0u, 0u);
        }

        uint2* hist = d_lin_hist + static_cast<size_t>(meta.orig_idx) * 512u;
        AshLinCoarse& coarse = d_lin_coarse[meta.orig_idx];
        if (detect_linear && meta.start_gen == 0 && tid == 0u) {
            hist[0] = make_uint2(meta.gen0_pop, static_cast<uint32_t>(meta.gen0_w) + static_cast<uint32_t>(meta.gen0_h));
            coarse.count = 0;
        }
        const int init_hslot = meta.start_gen & 1;
        if (lane == 0) {
            s_halo[init_hslot][warp_id * 2 + 0][0] = cur_lo;
            s_halo[init_hslot][warp_id * 2 + 0][1] = cur_hi;
        }
        if (lane == 31) {
            s_halo[init_hslot][warp_id * 2 + 1][0] = cur_lo;
            s_halo[init_hslot][warp_id * 2 + 1][1] = cur_hi;
        }
        __syncthreads();

        for (int t = meta.start_gen + 1; t <= max_period; ++t) {
            const int prev_hslot = (t - 1) & 1;
            const int next_hslot = t & 1;
            uint4 rn_lo = make_uint4(
                __shfl_up_sync(0xFFFFFFFFu, cur_lo.x, 1), __shfl_up_sync(0xFFFFFFFFu, cur_lo.y, 1),
                __shfl_up_sync(0xFFFFFFFFu, cur_lo.z, 1), __shfl_up_sync(0xFFFFFFFFu, cur_lo.w, 1));
            uint4 rn_hi = make_uint4(
                __shfl_up_sync(0xFFFFFFFFu, cur_hi.x, 1), __shfl_up_sync(0xFFFFFFFFu, cur_hi.y, 1),
                __shfl_up_sync(0xFFFFFFFFu, cur_hi.z, 1), __shfl_up_sync(0xFFFFFFFFu, cur_hi.w, 1));
            if (lane == 0) {
                rn_lo = (warp_id > 0) ? s_halo[prev_hslot][(warp_id - 1) * 2 + 1][0] : make_uint4(0u, 0u, 0u, 0u);
                rn_hi = (warp_id > 0) ? s_halo[prev_hslot][(warp_id - 1) * 2 + 1][1] : make_uint4(0u, 0u, 0u, 0u);
            }
            uint4 rs_lo = make_uint4(
                __shfl_down_sync(0xFFFFFFFFu, cur_lo.x, 1), __shfl_down_sync(0xFFFFFFFFu, cur_lo.y, 1),
                __shfl_down_sync(0xFFFFFFFFu, cur_lo.z, 1), __shfl_down_sync(0xFFFFFFFFu, cur_lo.w, 1));
            uint4 rs_hi = make_uint4(
                __shfl_down_sync(0xFFFFFFFFu, cur_hi.x, 1), __shfl_down_sync(0xFFFFFFFFu, cur_hi.y, 1),
                __shfl_down_sync(0xFFFFFFFFu, cur_hi.z, 1), __shfl_down_sync(0xFFFFFFFFu, cur_hi.w, 1));
            if (lane == 31) {
                rs_lo = (warp_id < 7) ? s_halo[prev_hslot][(warp_id + 1) * 2 + 0][0] : make_uint4(0u, 0u, 0u, 0u);
                rs_hi = (warp_id < 7) ? s_halo[prev_hslot][(warp_id + 1) * 2 + 0][1] : make_uint4(0u, 0u, 0u, 0u);
            }

            uint4 nxt_lo, nxt_hi;
            detail::eval_rule_row256_regs_tier<Tier>(
                c_ash_plan, s_dyn_regs, 256u, tid,
                rn_lo, rn_hi, cur_lo, cur_hi, rs_lo, rs_hi, nxt_lo, nxt_hi);
            cur_lo = nxt_lo;
            cur_hi = nxt_hi;

            if (lane == 0) {
                s_halo[next_hslot][warp_id * 2 + 0][0] = cur_lo;
                s_halo[next_hslot][warp_id * 2 + 0][1] = cur_hi;
            }
            if (lane == 31) {
                s_halo[next_hslot][warp_id * 2 + 1][0] = cur_lo;
                s_halo[next_hslot][warp_id * 2 + 1][1] = cur_hi;
            }

            const uint32_t row_or =
                cur_lo.x | cur_lo.y | cur_lo.z | cur_lo.w |
                cur_hi.x | cur_hi.y | cur_hi.z | cur_hi.w;
            const unsigned nz_m = __ballot_sync(0xFFFFFFFFu, row_or != 0u);
            if (nz_m == 0u) {
                if (lane == 0) {
                    s_w_pop[warp_id] = 0u;
                    s_w_nzmask[warp_id] = 0u;
                    s_w_or_lo[warp_id] = make_uint4(0u, 0u, 0u, 0u);
                    s_w_or_hi[warp_id] = make_uint4(0u, 0u, 0u, 0u);
                    s_w_bor[warp_id] = 0u;
                }
            } else {
                uint32_t lpop = static_cast<uint32_t>(
                    __popc(cur_lo.x) + __popc(cur_lo.y) + __popc(cur_lo.z) + __popc(cur_lo.w) +
                    __popc(cur_hi.x) + __popc(cur_hi.y) + __popc(cur_hi.z) + __popc(cur_hi.w));
                uint32_t o0 = cur_lo.x, o1 = cur_lo.y, o2 = cur_lo.z, o3 = cur_lo.w;
                uint32_t o4 = cur_hi.x, o5 = cur_hi.y, o6 = cur_hi.z, o7 = cur_hi.w;
                const bool lbor = ((cur_lo.x & 0x00000003u) != 0u) || ((cur_hi.w & 0xC0000000u) != 0u) ||
                                  ((y <= 1 || y >= 254) && (row_or != 0u));
                const uint32_t wbor = __any_sync(0xFFFFFFFFu, lbor) ? 1u : 0u;
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    lpop += __shfl_xor_sync(0xFFFFFFFFu, lpop, off);
                    o0 |= __shfl_xor_sync(0xFFFFFFFFu, o0, off);
                    o1 |= __shfl_xor_sync(0xFFFFFFFFu, o1, off);
                    o2 |= __shfl_xor_sync(0xFFFFFFFFu, o2, off);
                    o3 |= __shfl_xor_sync(0xFFFFFFFFu, o3, off);
                    o4 |= __shfl_xor_sync(0xFFFFFFFFu, o4, off);
                    o5 |= __shfl_xor_sync(0xFFFFFFFFu, o5, off);
                    o6 |= __shfl_xor_sync(0xFFFFFFFFu, o6, off);
                    o7 |= __shfl_xor_sync(0xFFFFFFFFu, o7, off);
                }
                if (lane == 0) {
                    s_w_pop[warp_id] = lpop;
                    s_w_nzmask[warp_id] = nz_m;
                    s_w_or_lo[warp_id] = make_uint4(o0, o1, o2, o3);
                    s_w_or_hi[warp_id] = make_uint4(o4, o5, o6, o7);
                    s_w_bor[warp_id] = wbor;
                }
            }
            __syncthreads();

            if (tid == 0u) {
                uint32_t pop = 0u, bor_any = 0u;
                int by0 = 256, by1 = -1;
                uint32_t aw[8]{};
                #pragma unroll
                for (int wp = 0; wp < 8; ++wp) {
                    pop += s_w_pop[wp];
                    bor_any |= s_w_bor[wp];
                    const uint32_t m = s_w_nzmask[wp];
                    if (m != 0u) {
                        by0 = min(by0, wp * 32 + (__ffs(static_cast<int>(m)) - 1));
                        by1 = max(by1, wp * 32 + (31 - __clz(static_cast<int>(m))));
                    }
                    aw[0] |= s_w_or_lo[wp].x; aw[1] |= s_w_or_lo[wp].y;
                    aw[2] |= s_w_or_lo[wp].z; aw[3] |= s_w_or_lo[wp].w;
                    aw[4] |= s_w_or_hi[wp].x; aw[5] |= s_w_or_hi[wp].y;
                    aw[6] |= s_w_or_hi[wp].z; aw[7] |= s_w_or_hi[wp].w;
                }
                if (pop == 0u) {
                    d_out_patho[meta.orig_idx] = 1u;
                    s_status = 1u;
                } else {
                    int bx0 = 256, bx1 = -1;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (aw[w] != 0u) {
                            bx0 = min(bx0, w * 32 + (__ffs(static_cast<int>(aw[w])) - 1));
                            bx1 = max(bx1, w * 32 + (31 - __clz(static_cast<int>(aw[w]))));
                        }
                    }
                    const uint32_t bw = static_cast<uint32_t>(bx1 - bx0 + 1);
                    const uint32_t bh = static_cast<uint32_t>(by1 - by0 + 1);
                    if (pop == meta.gen0_pop && bw == meta.gen0_w && bh == meta.gen0_h) {
                        s_status = 2u;
                    } else if (detect_linear && ash_check_linear(t, pop, bw + bh, meta.gen0_pop, hist, coarse)) {
                        s_status = 2u;
                    } else if (t == max_period) {
                        d_out_patho[meta.orig_idx] = 1u;
                        s_status = 1u;
                    } else if (bor_any != 0u) {
                        const uint32_t slot4 = atomicAdd(&d_cnt->n_s4_in, 1u);
                        s_slot4 = slot4;
                        if (slot4 < s4_cap) {
                            d_s4_meta[slot4] = AshCandMeta{meta.orig_idx, t, meta.gen0_w, meta.gen0_h, meta.gen0_pop};
                            s_status = 3u;
                        } else {
                            s_status = 2u;
                        }
                    } else {
                        s_status = 0u;
                    }
                }
            }
            __syncthreads();
            const uint32_t st = s_status;
            if (st == 3u) {
                const size_t base4 = static_cast<size_t>(s_slot4) * 512u;
                d_s4_rows[base4 + static_cast<size_t>(y) * 2u + 0u] = cur_lo;
                d_s4_rows[base4 + static_cast<size_t>(y) * 2u + 1u] = cur_hi;
                __syncthreads();
                break;
            }
            if (st != 0u) break;
        }
        __syncthreads();
    }
}

template <GpuRuleTier Tier>
__global__ __launch_bounds__(256, 3) void ash_screen_512_kernel(
    const uint4* __restrict__ d_s4_rows,
    const AshCandMeta* __restrict__ d_s4_meta,
    uint32_t* __restrict__ d_s4_work,
    uint32_t s4_cap,
    int max_period,
    AshScreenCounters* __restrict__ d_cnt,
    uint2* __restrict__ d_lin_hist,
    AshLinCoarse* __restrict__ d_lin_coarse,
    uint8_t* __restrict__ d_out_patho) {
    extern __shared__ uint32_t s_dyn_regs[];
    __shared__ uint32_t s_w_pop[8];
    __shared__ int s_w_miny[8];
    __shared__ int s_w_maxy[8];
    __shared__ uint32_t s_w_or[8][16];
    __shared__ uint32_t s_w_bor[8];
    __shared__ uint32_t s_status;
    __shared__ uint32_t s_work_idx;
    __shared__ int s_env_y0;
    __shared__ int s_env_y1;
    __shared__ int s_env_w0;
    __shared__ int s_env_w1;

    const uint32_t raw_in = d_cnt->n_s4_in;
    const uint32_t total_s4 = (raw_in < s4_cap) ? raw_in : s4_cap;
    if (total_s4 == 0u || blockIdx.x >= kMaxB3WorkBlocks) return;

    const uint32_t tid = threadIdx.x;  // 0..255 -> 2 rows/thread!
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int y0 = warp_id * 64 + lane;
    const int y1 = y0 + 32;
    const int wy0 = warp_id * 64;
    const int wy1 = wy0 + 63;
    const bool detect_linear = (max_period >= 1024);

    auto* planes = reinterpret_cast<StreamPlane512*>(
        d_s4_work + static_cast<size_t>(blockIdx.x) * (2u * 514u * 16u));

    while (true) {
        if (tid == 0u) s_work_idx = atomicAdd(&d_cnt->next_s4, 1u);
        __syncthreads();
        const uint32_t s4_idx = s_work_idx;
        if (s4_idx >= total_s4) break;

        if (tid < 16u) {
            planes[0][0][tid] = 0u;
            planes[0][513][tid] = 0u;
            planes[1][0][tid] = 0u;
            planes[1][513][tid] = 0u;
        }
        if (tid == 0u) {
            s_env_y0 = 127;
            s_env_y1 = 384;
            s_env_w0 = 3;
            s_env_w1 = 12;
        }
        const AshCandMeta meta = d_s4_meta[s4_idx];
        const uint4* src = d_s4_rows + static_cast<size_t>(s4_idx) * 512u;
        for (int dr = 0; dr < 2; ++dr) {
            const int gy = y0 + 32 * dr;
            if (gy >= 128 && gy < 384) {
                const int sy = gy - 128;
                const uint4 cl = src[static_cast<size_t>(sy) * 2u + 0u];
                const uint4 ch = src[static_cast<size_t>(sy) * 2u + 1u];
                for (int w = 0; w < 4; ++w) {
                    planes[0][gy + 1][w] = 0u;
                    planes[0][gy + 1][12 + w] = 0u;
                }
                planes[0][gy + 1][4] = cl.x; planes[0][gy + 1][5] = cl.y;
                planes[0][gy + 1][6] = cl.z; planes[0][gy + 1][7] = cl.w;
                planes[0][gy + 1][8] = ch.x; planes[0][gy + 1][9] = ch.y;
                planes[0][gy + 1][10] = ch.z; planes[0][gy + 1][11] = ch.w;
            } else {
                for (int w = 0; w < 16; ++w) planes[0][gy + 1][w] = 0u;
            }
            for (int w = 0; w < 16; ++w) planes[1][gy + 1][w] = 0u;
        }
        __syncthreads();

        uint2* hist = d_lin_hist + static_cast<size_t>(meta.orig_idx) * 512u;
        AshLinCoarse& coarse = d_lin_coarse[meta.orig_idx];
        int buf = 0;

        for (int t = meta.start_gen + 1; t <= max_period; ++t) {
            const int nxt_b = buf ^ 1;
            const int ey0 = s_env_y0;
            const int ey1 = s_env_y1;
            const int ew0 = s_env_w0;
            const int ew1 = s_env_w1;

            if (lane < 16) s_w_or[warp_id][lane] = 0u;
            __syncwarp();

            if (wy1 < ey0 || wy0 > ey1) {
                if (lane == 0) {
                    s_w_pop[warp_id] = 0u;
                    s_w_miny[warp_id] = 512;
                    s_w_maxy[warp_id] = -1;
                    s_w_bor[warp_id] = 0u;
                }
            } else {
                uint32_t lpop = 0u, or0 = 0u, or1 = 0u, col_b = 0u;
                detail::eval_row_stream_stats_tier<Tier, 16>(
                    c_ash_plan, s_dyn_regs, 256u, tid, lane, ew0, ew1,
                    planes[buf][y0], planes[buf][y0 + 1], planes[buf][y0 + 2],
                    planes[nxt_b][y0 + 1], lpop, or0, col_b, s_w_or[warp_id]);
                detail::eval_row_stream_stats_tier<Tier, 16>(
                    c_ash_plan, s_dyn_regs, 256u, tid, lane, ew0, ew1,
                    planes[buf][y1], planes[buf][y1 + 1], planes[buf][y1 + 2],
                    planes[nxt_b][y1 + 1], lpop, or1, col_b, s_w_or[warp_id]);

                int lmin = (or0 != 0u) ? y0 : ((or1 != 0u) ? y1 : 512);
                int lmax = (or1 != 0u) ? y1 : ((or0 != 0u) ? y0 : -1);
                const bool lbor = (col_b != 0u) ||
                                  (y0 <= 1 && or0 != 0u) || (y1 <= 1 && or1 != 0u) ||
                                  (y0 >= 510 && or0 != 0u) || (y1 >= 510 && or1 != 0u);
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    lpop += __shfl_xor_sync(0xFFFFFFFFu, lpop, off);
                    lmin = min(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
                    lmax = max(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
                }
                const uint32_t wbor = __any_sync(0xFFFFFFFFu, lbor) ? 1u : 0u;
                if (lane == 0) {
                    s_w_pop[warp_id] = lpop;
                    s_w_miny[warp_id] = lmin;
                    s_w_maxy[warp_id] = lmax;
                    s_w_bor[warp_id] = wbor;
                }
            }
            buf = nxt_b;
            __syncthreads();

            if (tid == 0u) {
                uint32_t pop = 0u, bor_any = 0u;
                int by0 = 512, by1 = -1;
                #pragma unroll
                for (int wp = 0; wp < 8; ++wp) {
                    pop += s_w_pop[wp];
                    bor_any |= s_w_bor[wp];
                    by0 = min(by0, s_w_miny[wp]);
                    by1 = max(by1, s_w_maxy[wp]);
                }
                if (pop == 0u) {
                    d_out_patho[meta.orig_idx] = 1u;
                    s_status = 1u;
                } else {
                    int bx0 = 512, bx1 = -1;
                    for (int w = ew0; w <= ew1; ++w) {
                        const uint32_t aw =
                            s_w_or[0][w] | s_w_or[1][w] | s_w_or[2][w] | s_w_or[3][w] |
                            s_w_or[4][w] | s_w_or[5][w] | s_w_or[6][w] | s_w_or[7][w];
                        if (aw != 0u) {
                            bx0 = min(bx0, w * 32 + (__ffs(static_cast<int>(aw)) - 1));
                            bx1 = max(bx1, w * 32 + (31 - __clz(static_cast<int>(aw))));
                        }
                    }
                    s_env_y0 = min(ey0, max(0, by0 - 1));
                    s_env_y1 = max(ey1, min(511, by1 + 1));
                    s_env_w0 = min(ew0, max(0, (bx0 - 1) >> 5));
                    s_env_w1 = max(ew1, min(15, (bx1 + 1) >> 5));

                    const uint32_t bw = static_cast<uint32_t>(bx1 - bx0 + 1);
                    const uint32_t bh = static_cast<uint32_t>(by1 - by0 + 1);
                    if (pop == meta.gen0_pop && bw == meta.gen0_w && bh == meta.gen0_h) {
                        s_status = 2u;
                    } else if (detect_linear && ash_check_linear(t, pop, bw + bh, meta.gen0_pop, hist, coarse)) {
                        s_status = 2u;
                    } else if (t == max_period) {
                        d_out_patho[meta.orig_idx] = 1u;
                        s_status = 1u;
                    } else if (bor_any != 0u) {
                        s_status = 2u;  // >512x512 -> CPU fallback
                    } else {
                        s_status = 0u;
                    }
                }
            }
            __syncthreads();
            if (s_status != 0u) break;
        }
        __syncthreads();
    }
}

struct AshScreenWorkspace {
    detail::CudaStreamParking parking;
    std::mutex mtx;
    bool initialized = false;
    cudaStream_t stream = nullptr;
    AshScreenCounters* d_cnt = nullptr;
    uint64_t* d_s1_rows = nullptr;
    AshCandMeta* d_s1_meta = nullptr;
    uint4* d_s2_rows = nullptr;
    AshCandMeta* d_s2_meta = nullptr;
    uint4* d_s3_rows = nullptr;
    AshCandMeta* d_s3_meta = nullptr;
    uint4* d_s4_rows = nullptr;
    AshCandMeta* d_s4_meta = nullptr;
    uint32_t* d_s4_work = nullptr;
    uint2* d_lin_hist = nullptr;
    AshLinCoarse* d_lin_coarse = nullptr;
    uint8_t* d_out_patho = nullptr;

    uint64_t* h_s1_rows = nullptr;
    AshCandMeta* h_s1_meta = nullptr;
    uint4* h_s2_rows = nullptr;
    AshCandMeta* h_s2_meta = nullptr;
    uint4* h_s3_rows = nullptr;
    AshCandMeta* h_s3_meta = nullptr;
    uint8_t* h_out_patho = nullptr;

    ~AshScreenWorkspace() { destroy(); }

    void destroy() {
        parking.reset();
        if (stream) cudaStreamDestroy(stream);
        if (d_cnt) cudaFree(d_cnt);
        if (d_s1_rows) cudaFree(d_s1_rows);
        if (d_s1_meta) cudaFree(d_s1_meta);
        if (d_s2_rows) cudaFree(d_s2_rows);
        if (d_s2_meta) cudaFree(d_s2_meta);
        if (d_s3_rows) cudaFree(d_s3_rows);
        if (d_s3_meta) cudaFree(d_s3_meta);
        if (d_s4_rows) cudaFree(d_s4_rows);
        if (d_s4_meta) cudaFree(d_s4_meta);
        if (d_s4_work) cudaFree(d_s4_work);
        if (d_lin_hist) cudaFree(d_lin_hist);
        if (d_lin_coarse) cudaFree(d_lin_coarse);
        if (d_out_patho) cudaFree(d_out_patho);
        if (h_s1_rows) cudaFreeHost(h_s1_rows);
        if (h_s1_meta) cudaFreeHost(h_s1_meta);
        if (h_s2_rows) cudaFreeHost(h_s2_rows);
        if (h_s2_meta) cudaFreeHost(h_s2_meta);
        if (h_s3_rows) cudaFreeHost(h_s3_rows);
        if (h_s3_meta) cudaFreeHost(h_s3_meta);
        if (h_out_patho) cudaFreeHost(h_out_patho);
        stream = nullptr;
        d_cnt = nullptr; d_s1_rows = nullptr; d_s1_meta = nullptr;
        d_s2_rows = nullptr; d_s2_meta = nullptr;
        d_s3_rows = nullptr; d_s3_meta = nullptr;
        d_s4_rows = nullptr; d_s4_meta = nullptr; d_s4_work = nullptr;
        d_lin_hist = nullptr; d_lin_coarse = nullptr; d_out_patho = nullptr;
        h_s1_rows = nullptr; h_s1_meta = nullptr;
        h_s2_rows = nullptr; h_s2_meta = nullptr;
        h_s3_rows = nullptr; h_s3_meta = nullptr;
        h_out_patho = nullptr;
        initialized = false;
    }

    bool ensure_init() {
        if (initialized) return true;
        const size_t n_s1 = static_cast<size_t>(kMaxAshBatch) * 64u;
        const size_t n_s2 = static_cast<size_t>(kMaxAshS2Cap) * 128u;
        const size_t n_s3 = static_cast<size_t>(kMaxAshS3Cap) * 128u;
        const size_t n_s4 = static_cast<size_t>(kMaxAshS4Cap) * 512u;
        const size_t n_w4 = static_cast<size_t>(kMaxB3WorkBlocks) * 2u * 514u * 16u;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc(&d_cnt, sizeof(AshScreenCounters)) != cudaSuccess ||
            cudaMalloc(&d_s1_rows, n_s1 * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_s1_meta, kMaxAshBatch * sizeof(AshCandMeta)) != cudaSuccess ||
            cudaMalloc(&d_s2_rows, n_s2 * sizeof(uint4)) != cudaSuccess ||
            cudaMalloc(&d_s2_meta, kMaxAshS2Cap * sizeof(AshCandMeta)) != cudaSuccess ||
            cudaMalloc(&d_s3_rows, n_s3 * sizeof(uint4)) != cudaSuccess ||
            cudaMalloc(&d_s3_meta, kMaxAshS3Cap * sizeof(AshCandMeta)) != cudaSuccess ||
            cudaMalloc(&d_s4_rows, n_s4 * sizeof(uint4)) != cudaSuccess ||
            cudaMalloc(&d_s4_meta, kMaxAshS4Cap * sizeof(AshCandMeta)) != cudaSuccess ||
            cudaMalloc(&d_s4_work, n_w4 * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_lin_hist, static_cast<size_t>(kMaxAshBatch) * 512u * sizeof(uint2)) != cudaSuccess ||
            cudaMalloc(&d_lin_coarse, kMaxAshBatch * sizeof(AshLinCoarse)) != cudaSuccess ||
            cudaMalloc(&d_out_patho, kMaxAshBatch * sizeof(uint8_t)) != cudaSuccess ||
            cudaHostAlloc(&h_s1_rows, n_s1 * sizeof(uint64_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_s1_meta, kMaxAshBatch * sizeof(AshCandMeta), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_s2_rows, static_cast<size_t>(kMaxAshHostDirect) * 128u * sizeof(uint4), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_s2_meta, kMaxAshHostDirect * sizeof(AshCandMeta), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_s3_rows, static_cast<size_t>(kMaxAshHostDirect) * 128u * sizeof(uint4), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_s3_meta, kMaxAshHostDirect * sizeof(AshCandMeta), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_out_patho, kMaxAshBatch * sizeof(uint8_t), cudaHostAllocDefault) != cudaSuccess) {
            destroy();
            return false;
        }
        initialized = true;
        return true;
    }
};

AshScreenWorkspace& ash_screen_ws() {
    static AshScreenWorkspace ws;
    return ws;
}

template <GpuRuleTier Tier>
bool launch_ash_screen_tier(AshScreenWorkspace& ws,
                            const GpuRulePlan& plan,
                            uint32_t n_s1,
                            uint32_t n_s2_direct,
                            uint32_t n_s3_direct,
                            int max_period) {
    const bool need_regs = (Tier == GpuRuleTier::Robdd3Lut);
    const uint32_t extra_regs = (need_regs && plan.num_regs > detail::kFastRegCount)
        ? (static_cast<uint32_t>(plan.num_regs) - detail::kFastRegCount) : 0u;
    const size_t dyn_128 = static_cast<size_t>(extra_regs) * 128u * sizeof(uint32_t);
    const size_t dyn_256 = static_cast<size_t>(extra_regs) * 256u * sizeof(uint32_t);

    static bool s_ash_smem_configured = false;
    if (!s_ash_smem_configured) {
        s_ash_smem_configured = true;
        if constexpr (Tier == GpuRuleTier::Robdd3Lut) {
            (void)cudaFuncSetAttribute(ash_screen_64_kernel<Tier>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
            (void)cudaFuncSetAttribute(ash_screen_128_kernel<Tier>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
            (void)cudaFuncSetAttribute(ash_screen_256_kernel<Tier>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            (void)cudaFuncSetAttribute(ash_screen_256_kernel<Tier>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
            (void)cudaFuncSetAttribute(ash_screen_512_kernel<Tier>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            (void)cudaFuncSetAttribute(ash_screen_512_kernel<Tier>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
        }
    }

    if (n_s1 > 0u) {
        const uint32_t b1 = std::min<uint32_t>((n_s1 + 3u) / 4u, 512u);
        ash_screen_64_kernel<Tier><<<b1, 128, dyn_128, ws.stream>>>(
            ws.d_s1_rows, ws.d_s1_meta, n_s1, max_period, kMaxAshS2Cap,
            ws.d_cnt, ws.d_s2_rows, ws.d_s2_meta,
            ws.d_lin_hist, ws.d_lin_coarse, ws.d_out_patho);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (n_s1 > 0u || n_s2_direct > 0u) {
        const uint32_t b2 = std::min<uint32_t>(n_s1 + n_s2_direct, 512u);
        ash_screen_128_kernel<Tier><<<b2, 128, dyn_128, ws.stream>>>(
            ws.d_s2_rows, ws.d_s2_meta, kMaxAshS2Cap, max_period, kMaxAshS3Cap,
            ws.d_cnt, ws.d_s3_rows, ws.d_s3_meta,
            ws.d_lin_hist, ws.d_lin_coarse, ws.d_out_patho);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (n_s1 > 0u || n_s2_direct > 0u || n_s3_direct > 0u) {
        const uint32_t b3 = std::min<uint32_t>(n_s1 + n_s2_direct + n_s3_direct, 256u);
        ash_screen_256_kernel<Tier><<<b3, 256, dyn_256, ws.stream>>>(
            ws.d_s3_rows, ws.d_s3_meta, kMaxAshS3Cap, max_period, kMaxAshS4Cap,
            ws.d_cnt, ws.d_s4_rows, ws.d_s4_meta,
            ws.d_lin_hist, ws.d_lin_coarse, ws.d_out_patho);
        if (cudaGetLastError() != cudaSuccess) return false;

        ash_screen_512_kernel<Tier><<<kMaxB3WorkBlocks, 256, dyn_256, ws.stream>>>(
            ws.d_s4_rows, ws.d_s4_meta, ws.d_s4_work, kMaxAshS4Cap, max_period,
            ws.d_cnt, ws.d_lin_hist, ws.d_lin_coarse, ws.d_out_patho);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

}  // namespace

bool screen_ash_periods_cuda(const GpuRulePlan& plan,
                             int max_period,
                             const std::vector<const Pattern2D*>& cands,
                             std::vector<uint8_t>& out_pathological) {
    out_pathological.assign(cands.size(), 0u);
    if (cands.empty() || !is_cuda_available()) return false;
    if ((plan.lut_words[0] & 1u) != 0u) return false;

    AshScreenWorkspace& ws = ash_screen_ws();
    std::lock_guard<std::mutex> lk(ws.mtx);
    if (!ws.ensure_init()) return false;

    const auto device_plan = detail::make_device_plan(plan);
    if (cudaMemcpyToSymbolAsync(c_ash_plan, &device_plan, sizeof(device_plan),
                                0, cudaMemcpyHostToDevice, ws.stream) != cudaSuccess) {
        return false;
    }

    const int limit = std::max(1, max_period);
    for (size_t base = 0; base < cands.size(); base += kMaxAshBatch) {
        const uint32_t chunk_n = static_cast<uint32_t>(std::min<size_t>(kMaxAshBatch, cands.size() - base));
        uint32_t n_s1 = 0u;
        uint32_t n_s2 = 0u;
        uint32_t n_s3 = 0u;

        for (uint32_t i = 0u; i < chunk_n; ++i) {
            const Pattern2D* pat = cands[base + i];
            if (!pat || pat->cells.empty() || pat->width <= 0 || pat->height <= 0 ||
                pat->width > 128 || pat->height > 128) {
                continue;
            }
            const int w = pat->width;
            const int h = pat->height;
            const uint32_t pop = static_cast<uint32_t>(pat->cells.size());
            if (w <= 48 && h <= 48) {
                uint64_t* dst = ws.h_s1_rows + static_cast<size_t>(n_s1) * 64u;
                std::memset(dst, 0, 64u * sizeof(uint64_t));
                const int ox = (64 - w) / 2;
                const int oy = (64 - h) / 2;
                for (const auto& cell : pat->cells) {
                    const int x = ox + cell.first;
                    const int y = oy + cell.second;
                    if (x >= 0 && x < 64 && y >= 0 && y < 64) {
                        dst[y] |= (1ULL << x);
                    }
                }
                ws.h_s1_meta[n_s1] = AshCandMeta{i, 0, static_cast<uint16_t>(w), static_cast<uint16_t>(h), pop};
                ++n_s1;
            } else if (w <= 112 && h <= 112 && n_s2 < kMaxAshHostDirect) {
                uint4* dst = ws.h_s2_rows + static_cast<size_t>(n_s2) * 128u;
                std::memset(dst, 0, 128u * sizeof(uint4));
                const int ox = (128 - w) / 2;
                const int oy = (128 - h) / 2;
                for (const auto& cell : pat->cells) {
                    const int x = ox + cell.first;
                    const int y = oy + cell.second;
                    if (x >= 0 && x < 128 && y >= 0 && y < 128) {
                        uint32_t* rw = reinterpret_cast<uint32_t*>(&dst[y]);
                        rw[x >> 5] |= (1u << (x & 31));
                    }
                }
                ws.h_s2_meta[n_s2] = AshCandMeta{i, 0, static_cast<uint16_t>(w), static_cast<uint16_t>(h), pop};
                ++n_s2;
            } else if (n_s3 < kMaxAshHostDirect) {
                uint4* dst = ws.h_s3_rows + static_cast<size_t>(n_s3) * 128u;
                std::memset(dst, 0, 128u * sizeof(uint4));
                const int ox = (128 - w) / 2;
                const int oy = (128 - h) / 2;
                for (const auto& cell : pat->cells) {
                    const int x = ox + cell.first;
                    const int y = oy + cell.second;
                    if (x >= 0 && x < 128 && y >= 0 && y < 128) {
                        uint32_t* rw = reinterpret_cast<uint32_t*>(&dst[y]);
                        rw[x >> 5] |= (1u << (x & 31));
                    }
                }
                ws.h_s3_meta[n_s3] = AshCandMeta{i, 0, static_cast<uint16_t>(w), static_cast<uint16_t>(h), pop};
                ++n_s3;
            }
        }

        if (n_s1 == 0u && n_s2 == 0u && n_s3 == 0u) continue;

        AshScreenCounters init_cnt{0u, n_s2, n_s3, 0u, 0u, 0u, 0u, 0u};
        if (cudaMemcpyAsync(ws.d_cnt, &init_cnt, sizeof(AshScreenCounters), cudaMemcpyHostToDevice, ws.stream) != cudaSuccess ||
            cudaMemsetAsync(ws.d_out_patho, 0, chunk_n * sizeof(uint8_t), ws.stream) != cudaSuccess) {
            return false;
        }
        if (n_s1 > 0u) {
            if (cudaMemcpyAsync(ws.d_s1_rows, ws.h_s1_rows, static_cast<size_t>(n_s1) * 64u * sizeof(uint64_t),
                                cudaMemcpyHostToDevice, ws.stream) != cudaSuccess ||
                cudaMemcpyAsync(ws.d_s1_meta, ws.h_s1_meta, static_cast<size_t>(n_s1) * sizeof(AshCandMeta),
                                cudaMemcpyHostToDevice, ws.stream) != cudaSuccess) {
                return false;
            }
        }
        if (n_s2 > 0u) {
            if (cudaMemcpyAsync(ws.d_s2_rows, ws.h_s2_rows, static_cast<size_t>(n_s2) * 128u * sizeof(uint4),
                                cudaMemcpyHostToDevice, ws.stream) != cudaSuccess ||
                cudaMemcpyAsync(ws.d_s2_meta, ws.h_s2_meta, static_cast<size_t>(n_s2) * sizeof(AshCandMeta),
                                cudaMemcpyHostToDevice, ws.stream) != cudaSuccess) {
                return false;
            }
        }
        if (n_s3 > 0u) {
            if (cudaMemcpyAsync(ws.d_s3_rows, ws.h_s3_rows, static_cast<size_t>(n_s3) * 128u * sizeof(uint4),
                                cudaMemcpyHostToDevice, ws.stream) != cudaSuccess ||
                cudaMemcpyAsync(ws.d_s3_meta, ws.h_s3_meta, static_cast<size_t>(n_s3) * sizeof(AshCandMeta),
                                cudaMemcpyHostToDevice, ws.stream) != cudaSuccess) {
                return false;
            }
        }

        bool ok = false;
        switch (device_plan.tier) {
            case GpuRuleTier::B3S23Fast:
                ok = launch_ash_screen_tier<GpuRuleTier::B3S23Fast>(ws, plan, n_s1, n_s2, n_s3, limit); break;
            case GpuRuleTier::TotalisticBS:
                ok = launch_ash_screen_tier<GpuRuleTier::TotalisticBS>(ws, plan, n_s1, n_s2, n_s3, limit); break;
            case GpuRuleTier::IntPatch:
                ok = launch_ash_screen_tier<GpuRuleTier::IntPatch>(ws, plan, n_s1, n_s2, n_s3, limit); break;
            case GpuRuleTier::Robdd3Lut:
                ok = launch_ash_screen_tier<GpuRuleTier::Robdd3Lut>(ws, plan, n_s1, n_s2, n_s3, limit); break;
            case GpuRuleTier::Lut512Fallback:
            default:
                ok = launch_ash_screen_tier<GpuRuleTier::Lut512Fallback>(ws, plan, n_s1, n_s2, n_s3, limit); break;
        }
        if (!ok) return false;

        if (cudaMemcpyAsync(ws.h_out_patho, ws.d_out_patho, chunk_n * sizeof(uint8_t),
                            cudaMemcpyDeviceToHost, ws.stream) != cudaSuccess ||
            ws.parking.wait(ws.stream) != cudaSuccess) {
            return false;
        }
        std::memcpy(out_pathological.data() + base, ws.h_out_patho, chunk_n);
    }
    return true;
}

}  // namespace golx::cuda
