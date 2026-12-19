#include "golx/cuda/soup_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "golx/common/hashsoup.hpp"
#include "gpu_kernels_common.cuh"

namespace golx::cuda {
namespace {

// =============================================================================
// Device Helpers & Kernels
// =============================================================================

struct alignas(8) StageBMeta {
    uint32_t local_idx;
    int32_t gen;
};

struct alignas(8) StageAHostHeader {
    uint32_t local_idx;
    uint32_t flags;
    int32_t gen;
    int32_t min_y;
    int32_t max_y;
    uint32_t u2_off;
};

struct alignas(8) StageBHostHeader {
    uint32_t local_idx;
    uint32_t flags;
    int32_t gen;
    int32_t min_y;
    int32_t max_y;
    uint32_t u4_off;
};

struct alignas(16) BatchCounters {
    uint32_t empty_stage_a;
    uint32_t empty_stage_b;
    uint32_t n_a_items;
    uint32_t n_a_u2;
    uint32_t n_b_in;
    uint32_t n_b_items;
    uint32_t n_b_u4;
    uint32_t pad;
};

struct GpuSeedOut {
    int32_t width;
    int32_t height;
    uint32_t rows[32];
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

__device__ __forceinline__ uint4 eval_fast_row128(const GpuRulePlan& plan,
                                                  uint4 rn, uint4 rc, uint4 rs) {
    uint4 out;
    out.x = eval_fast_word(
        plan,
        __funnelshift_r(rs.x, rs.y, 1), rs.x, rs.x << 1,
        __funnelshift_r(rc.x, rc.y, 1), rc.x << 1,
        __funnelshift_r(rn.x, rn.y, 1), rn.x, rn.x << 1,
        rc.x);
    out.y = eval_fast_word(
        plan,
        __funnelshift_r(rs.y, rs.z, 1), rs.y, __funnelshift_l(rs.x, rs.y, 1),
        __funnelshift_r(rc.y, rc.z, 1), __funnelshift_l(rc.x, rc.y, 1),
        __funnelshift_r(rn.y, rn.z, 1), rn.y, __funnelshift_l(rn.x, rn.y, 1),
        rc.y);
    out.z = eval_fast_word(
        plan,
        __funnelshift_r(rs.z, rs.w, 1), rs.z, __funnelshift_l(rs.y, rs.z, 1),
        __funnelshift_r(rc.z, rc.w, 1), __funnelshift_l(rc.y, rc.z, 1),
        __funnelshift_r(rn.z, rn.w, 1), rn.z, __funnelshift_l(rn.y, rn.z, 1),
        rc.z);
    out.w = eval_fast_word(
        plan,
        rs.w >> 1, rs.w, __funnelshift_l(rs.z, rs.w, 1),
        rc.w >> 1, __funnelshift_l(rc.z, rc.w, 1),
        rn.w >> 1, rn.w, __funnelshift_l(rn.z, rn.w, 1),
        rc.w);
    return out;
}

__device__ __forceinline__ bool is_pop_periodic_dev(const int64_t pop_hist[32], int pop_count) {
    if (pop_count >= 4) {
        const int64_t p_last = pop_hist[(pop_count - 1) & 31];
        bool same = true;
        for (int k = 2; k <= 4; ++k) {
            if (pop_hist[(pop_count - k) & 31] != p_last) {
                same = false;
                break;
            }
        }
        if (same) return true;
    }
    if (pop_count >= 14) {
        for (int pb = 2; pb <= 8; ++pb) {
            bool ok = true;
            for (int k = 1; k <= 6; ++k) {
                if (pop_hist[(pop_count - k) & 31] != pop_hist[(pop_count - k - pb) & 31]) {
                    ok = false;
                    break;
                }
            }
            if (ok) return true;
        }
    }
    if (pop_count >= 21) {
        bool ok15 = true;
        for (int k = 1; k <= 6; ++k) {
            if (pop_hist[(pop_count - k) & 31] != pop_hist[(pop_count - k - 15) & 31]) {
                ok15 = false;
                break;
            }
        }
        if (ok15) return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Test Seam Kernels
// -----------------------------------------------------------------------------

__global__ void eval_lut_masks_kernel(const GpuRulePlan* __restrict__ d_plan,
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
// Stage A: High-Throughput Warp-Per-Soup 64x64 Kernel (4 warps/block)
// -----------------------------------------------------------------------------

template <bool UseShmemRegs>
__global__ void stage_a_pipeline_kernel(const GpuRulePlan* __restrict__ d_plan,
                                        const uint64_t* __restrict__ d_init_64,
                                        uint32_t cnt,
                                        uint64_t base_soup_idx,
                                        uint64_t sample_count,
                                        int eff_stage_a_max,
                                        int max_gen,
                                        BatchCounters* __restrict__ d_counts,
                                        StageAHostHeader* __restrict__ d_a_headers,
                                        uint2* __restrict__ d_a_payload,
                                        uint64_t* __restrict__ d_b_in_cur,
                                        uint64_t* __restrict__ d_b_in_prev,
                                        StageBMeta* __restrict__ d_b_in_meta) {
    [[maybe_unused]] __shared__ uint32_t s_regs[UseShmemRegs ? GpuRulePlan::kMaxGpuRegs : 1][128];

    const uint32_t soup_local_idx = static_cast<uint32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (soup_local_idx >= cnt) return;

    const uint2* src = reinterpret_cast<const uint2*>(
        d_init_64 + static_cast<size_t>(soup_local_idx) * 64);
    uint2 cur_t = src[lane];
    uint2 cur_b = src[lane + 32];
    uint2 p1_t = make_uint2(0u, 0u);
    uint2 p1_b = make_uint2(0u, 0u);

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

        if constexpr (UseShmemRegs) {
            out_t = detail::eval_rule_row64(*d_plan, s_regs, threadIdx.x, tn, in_t, ts);
            out_b = detail::eval_rule_row64(*d_plan, s_regs, threadIdx.x, bn, in_b, bs);
        } else {
            out_t = eval_fast_row64(*d_plan, tn, in_t, ts);
            out_b = eval_fast_row64(*d_plan, bn, in_b, bs);
        }
    };

    int gen = 0;
    bool p2_eq = false;
    bool border = false;
    bool odd_phase = false;
    constexpr uint32_t kColBorderLo = 0x00000003u;
    constexpr uint32_t kColBorderHi = 0xC0000000u;

    while (gen + 2 <= eff_stage_a_max) {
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
            p1_t = p1_new_t;
            p1_b = p1_new_b;
            break;
        }

        const bool lane_diff =
            (cur_new_t.x != cur_t.x) || (cur_new_t.y != cur_t.y) ||
            (cur_new_b.x != cur_b.x) || (cur_new_b.y != cur_b.y);

        if (!__any_sync(0xFFFFFFFFu, lane_diff)) {
            p2_eq = true;
            if (gen >= 4) {
                const bool lane_diff_odd =
                    (p1_new_t.x != p1_t.x) || (p1_new_t.y != p1_t.y) ||
                    (p1_new_b.x != p1_b.x) || (p1_new_b.y != p1_b.y);
                if (!__any_sync(0xFFFFFFFFu, lane_diff_odd)) {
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
        !__any_sync(0xFFFFFFFFu,
                    (cur_t.x | cur_t.y | cur_b.x | cur_b.y |
                     p1_t.x | p1_t.y | p1_b.x | p1_b.y) != 0u);

    const bool is_sample = (base_soup_idx + static_cast<uint64_t>(soup_local_idx)) < sample_count;

    if (empty_ok) {
        if (lane == 0) {
            if (!is_sample) {
                atomicAdd(&d_counts->empty_stage_a, 1u);
            } else {
                const uint32_t slot = atomicAdd(&d_counts->n_a_items, 1u);
                d_a_headers[slot] = StageAHostHeader{
                    soup_local_idx, GPU_SOUP_EMPTY_64, gen, 0, -1, 0u};
            }
        }
        return;
    }

    if ((p2_eq && !border) || (gen >= max_gen)) {
        const uint2 out_t = (p2_eq && !border && odd_phase) ? p1_t : cur_t;
        const uint2 out_b = (p2_eq && !border && odd_phase) ? p1_b : cur_b;
        const unsigned mask_t = __ballot_sync(0xFFFFFFFFu, (out_t.x | out_t.y) != 0u);
        const unsigned mask_b = __ballot_sync(0xFFFFFFFFu, (out_b.x | out_b.y) != 0u);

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
        uint32_t u2_off = 0u;
        if (lane == 0) {
            const uint32_t slot = atomicAdd(&d_counts->n_a_items, 1u);
            u2_off = (nrows > 0u) ? atomicAdd(&d_counts->n_a_u2, nrows) : 0u;
            uint32_t flags = (p2_eq && !border)
                ? (GPU_SOUP_STABLE_64 | (odd_phase ? GPU_SOUP_ODD_PHASE : 0u))
                : GPU_SOUP_MAXGEN_64;
            d_a_headers[slot] = StageAHostHeader{
                soup_local_idx, flags, gen, min_y, max_y, u2_off};
        }
        u2_off = __shfl_sync(0xFFFFFFFFu, u2_off, 0);
        if (max_y >= min_y) {
            if (lane >= min_y && lane <= max_y) {
                d_a_payload[u2_off + static_cast<uint32_t>(lane - min_y)] = out_t;
            }
            if ((lane + 32) >= min_y && (lane + 32) <= max_y) {
                d_a_payload[u2_off + static_cast<uint32_t>(lane + 32 - min_y)] = out_b;
            }
        }
        return;
    }

    // Promote to Stage B-GPU
    uint32_t b_slot = 0u;
    if (lane == 0) {
        b_slot = atomicAdd(&d_counts->n_b_in, 1u);
        d_b_in_meta[b_slot] = StageBMeta{soup_local_idx, gen};
    }
    b_slot = __shfl_sync(0xFFFFFFFFu, b_slot, 0);
    uint2* dst_cur = reinterpret_cast<uint2*>(d_b_in_cur + static_cast<size_t>(b_slot) * 64);
    uint2* dst_prv = reinterpret_cast<uint2*>(d_b_in_prev + static_cast<size_t>(b_slot) * 64);
    dst_cur[lane] = cur_t;
    dst_cur[lane + 32] = cur_b;
    dst_prv[lane] = p1_t;
    dst_prv[lane + 32] = p1_b;
}

// -----------------------------------------------------------------------------
// Stage B-GPU: Block-Per-Soup 128x128 Continuation Kernel (128 threads/block)
// -----------------------------------------------------------------------------

template <bool UseShmemRegs>
__global__ void stage_b_128_kernel(const GpuRulePlan* __restrict__ d_plan,
                                   const uint64_t* __restrict__ d_init_64,
                                   const uint64_t* __restrict__ d_b_in_cur,
                                   const uint64_t* __restrict__ d_b_in_prev,
                                   const StageBMeta* __restrict__ d_b_in_meta,
                                   uint32_t cnt,
                                   bool bypass_stage_a,
                                   uint64_t base_soup_idx,
                                   uint64_t sample_count,
                                   int max_gen,
                                   int limit_gen,
                                   BatchCounters* __restrict__ d_counts,
                                   StageBHostHeader* __restrict__ d_b_headers,
                                   uint4* __restrict__ d_b_payload) {
    const uint32_t b_idx = blockIdx.x;
    if (bypass_stage_a) {
        if (b_idx >= cnt) return;
    } else {
        if (b_idx >= d_counts->n_b_in) return;
    }

    [[maybe_unused]] __shared__ uint32_t s_regs[UseShmemRegs ? GpuRulePlan::kMaxGpuRegs : 1][128];
    __shared__ uint4 s_plane[130];
    __shared__ uint32_t s_warp_red[4];
    __shared__ uint32_t s_block_flag;
    __shared__ int64_t s_pop_hist[32];
    __shared__ int s_min_y;
    __shared__ int s_max_y;
    __shared__ uint32_t s_item_slot;
    __shared__ uint32_t s_u4_off;

    const uint32_t tid = threadIdx.x;  // 0..127
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);

    if (tid == 0u) {
        s_plane[0] = make_uint4(0u, 0u, 0u, 0u);
        s_plane[129] = make_uint4(0u, 0u, 0u, 0u);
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

    __syncthreads();

    auto step_128 = [&](uint4 in_row) -> uint4 {
        s_plane[tid + 1] = in_row;
        __syncthreads();
        const uint4 rn = s_plane[tid];
        const uint4 rs = s_plane[tid + 2];
        uint4 out;
        if constexpr (UseShmemRegs) {
            out = detail::eval_rule_row128(*d_plan, s_regs, tid, rn, in_row, rs);
        } else {
            out = eval_fast_row128(*d_plan, rn, in_row, rs);
        }
        __syncthreads();
        return out;
    };

    bool p2_eq = false;
    bool border_128 = false;
    bool empty_128 = false;
    bool odd_phase = false;
    bool pop_periodic = false;
    int steps_in_b = 0;
    int pop_count = 0;

    constexpr uint32_t kColBorderLo = 0x00000003u;
    constexpr uint32_t kColBorderHi = 0xC0000000u;

    while (gen + 2 <= limit_gen) {
        const uint4 p1_new = step_128(cur);
        const uint4 cur_new = step_128(p1_new);
        gen += 2;
        steps_in_b += 2;

        const uint32_t both_x = cur_new.x | p1_new.x;
        const uint32_t both_y = cur_new.y | p1_new.y;
        const uint32_t both_z = cur_new.z | p1_new.z;
        const uint32_t both_w = cur_new.w | p1_new.w;

        const bool lane_border =
            ((both_x & kColBorderLo) != 0u) ||
            ((both_w & kColBorderHi) != 0u) ||
            ((tid <= 1u || tid >= 126u) && ((both_x | both_y | both_z | both_w) != 0u));

        const bool lane_p2_diff =
            (cur_new.x != cur.x) || (cur_new.y != cur.y) ||
            (cur_new.z != cur.z) || (cur_new.w != cur.w);

        const bool lane_nonempty =
            ((both_x | both_y | both_z | both_w) != 0u);

        const bool lane_diff_odd =
            (p1_new.x != p1.x) || (p1_new.y != p1.y) ||
            (p1_new.z != p1.z) || (p1_new.w != p1.w);

        uint32_t warp_bits = 0u;
        if (__any_sync(0xFFFFFFFFu, lane_border)) warp_bits |= 1u;
        if (__any_sync(0xFFFFFFFFu, lane_p2_diff)) warp_bits |= 2u;
        if (__any_sync(0xFFFFFFFFu, lane_nonempty)) warp_bits |= 4u;
        if (__any_sync(0xFFFFFFFFu, lane_diff_odd)) warp_bits |= 8u;
        if (lane == 0) s_warp_red[warp_id] = warp_bits;
        __syncthreads();
        if (tid == 0u) {
            s_block_flag = s_warp_red[0] | s_warp_red[1] | s_warp_red[2] | s_warp_red[3];
        }
        __syncthreads();

        const uint32_t bflags = s_block_flag;
        border_128 = (bflags & 1u) != 0u;
        p2_eq = (bflags & 2u) == 0u;
        empty_128 = p2_eq && !border_128 && ((bflags & 4u) == 0u);
        odd_phase = p2_eq && !border_128 &&
                    (d_plan->tier == GpuRuleTier::B3S23Fast) &&
                    (gen >= 4) && ((bflags & 8u) == 0u);

        cur = cur_new;
        p1 = p1_new;

        if (border_128 || p2_eq) {
            break;
        }

        if ((steps_in_b & 7) == 0) {
            uint32_t row_pop = static_cast<uint32_t>(
                __popc(cur.x) + __popc(cur.y) + __popc(cur.z) + __popc(cur.w));
            for (int off = 16; off > 0; off >>= 1) {
                row_pop += __shfl_down_sync(0xFFFFFFFFu, row_pop, off);
            }
            if (lane == 0) s_warp_red[warp_id] = row_pop;
            __syncthreads();
            if (tid == 0u) {
                const int64_t total_pop = static_cast<int64_t>(
                    s_warp_red[0] + s_warp_red[1] + s_warp_red[2] + s_warp_red[3]);
                s_pop_hist[pop_count & 31] = total_pop;
                ++pop_count;
                uint32_t pp = 0u;
                if (gen < max_gen && steps_in_b >= 256 && (steps_in_b & 63) == 0) {
                    pp = is_pop_periodic_dev(s_pop_hist, pop_count) ? 1u : 0u;
                }
                s_block_flag = pp;
            } else {
                ++pop_count;
            }
            __syncthreads();
            if (s_block_flag != 0u) {
                pop_periodic = true;
                break;
            }
        }
    }

    // Odd max_gen final single-gen step
    if (!border_128 && !p2_eq && !pop_periodic && limit_gen == max_gen && (limit_gen - gen) == 1) {
        const uint4 cur_new = step_128(cur);
        p1 = cur;
        cur = cur_new;
        gen += 1;

        const uint32_t both_x = cur.x | p1.x;
        const uint32_t both_y = cur.y | p1.y;
        const uint32_t both_z = cur.z | p1.z;
        const uint32_t both_w = cur.w | p1.w;

        const bool lane_border =
            ((both_x & kColBorderLo) != 0u) ||
            ((both_w & kColBorderHi) != 0u) ||
            ((tid <= 1u || tid >= 126u) && ((both_x | both_y | both_z | both_w) != 0u));
        const bool lane_nonempty = ((cur.x | cur.y | cur.z | cur.w) != 0u);

        uint32_t warp_bits = 0u;
        if (__any_sync(0xFFFFFFFFu, lane_border)) warp_bits |= 1u;
        if (__any_sync(0xFFFFFFFFu, lane_nonempty)) warp_bits |= 4u;
        if (lane == 0) s_warp_red[warp_id] = warp_bits;
        __syncthreads();
        if (tid == 0u) {
            s_block_flag = s_warp_red[0] | s_warp_red[1] | s_warp_red[2] | s_warp_red[3];
        }
        __syncthreads();
        border_128 = (s_block_flag & 1u) != 0u;
        empty_128 = ((s_block_flag & 4u) == 0u) && !border_128;
    }

    const bool is_sample = (base_soup_idx + static_cast<uint64_t>(soup_local_idx)) < sample_count;

    if (empty_128 && (p2_eq || gen >= max_gen)) {
        if (!is_sample) {
            if (tid == 0u) atomicAdd(&d_counts->empty_stage_b, 1u);
            return;
        }
    }

    uint32_t out_flags = 0u;
    if (p2_eq && !border_128) {
        out_flags = GPU_SOUP_STABLE_128 | (odd_phase ? GPU_SOUP_ODD_PHASE : 0u);
    } else if (gen >= max_gen) {
        out_flags = GPU_SOUP_MAXGEN_128;
    } else {
        out_flags = GPU_SOUP_PROMOTE_CPU_128;
    }

    const uint4 out_cur = (p2_eq && !border_128 && odd_phase) ? p1 : cur;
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
                mn = min(mn, w * 32 + (__ffs(m) - 1));
                mx = max(mx, w * 32 + (31 - __clz(m)));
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
        s_u4_off = (nrows > 0u) ? atomicAdd(&d_counts->n_b_u4, nrows * mult) : 0u;
        d_b_headers[s_item_slot] = StageBHostHeader{
            soup_local_idx, out_flags, gen, mn, mx, s_u4_off};
    }
    __syncthreads();

    const int mn = s_min_y;
    const int mx = s_max_y;
    if (mx >= mn && static_cast<int>(tid) >= mn && static_cast<int>(tid) <= mx) {
        const uint32_t nrows = static_cast<uint32_t>(mx - mn + 1);
        const uint32_t row_idx = static_cast<uint32_t>(static_cast<int>(tid) - mn);
        d_b_payload[s_u4_off + row_idx] = out_cur;
        if (need_prev) {
            d_b_payload[s_u4_off + nrows + row_idx] = p1;
        }
    }
}

// -----------------------------------------------------------------------------
// Persistent Double-Buffered Pipeline Context
// -----------------------------------------------------------------------------

struct StreamSlot {
    cudaStream_t stream = nullptr;
    uint64_t* d_init_64 = nullptr;
    BatchCounters* d_counts = nullptr;
    StageAHostHeader* d_a_headers = nullptr;
    uint2* d_a_payload = nullptr;
    uint64_t* d_b_in_cur = nullptr;
    uint64_t* d_b_in_prev = nullptr;
    StageBMeta* d_b_in_meta = nullptr;
    StageBHostHeader* d_b_headers = nullptr;
    uint4* d_b_payload = nullptr;

    uint64_t* h_init_64 = nullptr;
    BatchCounters* h_counts = nullptr;
    StageAHostHeader* h_a_headers = nullptr;
    uint2* h_a_payload = nullptr;
    StageBHostHeader* h_b_headers = nullptr;
    uint4* h_b_payload = nullptr;
};

struct PipelineWorkspace {
    uint32_t cap_batch = 0;
    size_t cap_prefix = 0;
    bool has_host_init = false;
    GpuRulePlan* d_plan = nullptr;
    uint8_t* d_prefix = nullptr;
    StreamSlot slots[2]{};

    ~PipelineWorkspace() { destroy(); }

    void destroy() {
        for (int s = 0; s < 2; ++s) {
            StreamSlot& sl = slots[s];
            if (sl.stream) cudaStreamDestroy(sl.stream);
            if (sl.d_init_64) cudaFree(sl.d_init_64);
            if (sl.d_counts) cudaFree(sl.d_counts);
            if (sl.d_a_headers) cudaFree(sl.d_a_headers);
            if (sl.d_a_payload) cudaFree(sl.d_a_payload);
            if (sl.d_b_in_cur) cudaFree(sl.d_b_in_cur);
            if (sl.d_b_in_prev) cudaFree(sl.d_b_in_prev);
            if (sl.d_b_in_meta) cudaFree(sl.d_b_in_meta);
            if (sl.d_b_headers) cudaFree(sl.d_b_headers);
            if (sl.d_b_payload) cudaFree(sl.d_b_payload);

            if (sl.h_init_64) cudaFreeHost(sl.h_init_64);
            if (sl.h_counts) cudaFreeHost(sl.h_counts);
            if (sl.h_a_headers) cudaFreeHost(sl.h_a_headers);
            if (sl.h_a_payload) cudaFreeHost(sl.h_a_payload);
            if (sl.h_b_headers) cudaFreeHost(sl.h_b_headers);
            if (sl.h_b_payload) cudaFreeHost(sl.h_b_payload);
            sl = StreamSlot{};
        }
        if (d_plan) cudaFree(d_plan);
        if (d_prefix) cudaFree(d_prefix);
        d_plan = nullptr;
        d_prefix = nullptr;
        cap_batch = 0;
        cap_prefix = 0;
        has_host_init = false;
    }

    bool init(uint32_t batch_size, size_t prefix_len, bool need_host_init) {
        const size_t pfx_alloc = std::max<size_t>(1, prefix_len);
        if (cap_batch >= batch_size && cap_prefix >= pfx_alloc &&
            (!need_host_init || has_host_init)) {
            return true;
        }
        if (cap_batch > 0 &&
            cap_batch >= batch_size &&
            cap_prefix >= pfx_alloc &&
            need_host_init && !has_host_init) {
            const size_t n64 = static_cast<size_t>(cap_batch) * 64;
            for (int s = 0; s < 2; ++s) {
                if (cudaHostAlloc(&slots[s].h_init_64, n64 * sizeof(uint64_t),
                                  cudaHostAllocDefault) != cudaSuccess) {
                    destroy();
                    return false;
                }
            }
            has_host_init = true;
            return true;
        }

        const uint32_t alloc_batch = std::max(cap_batch, batch_size);
        const size_t alloc_pfx = std::max(cap_prefix, pfx_alloc);
        const bool alloc_hi = has_host_init || need_host_init;
        destroy();

        cap_batch = alloc_batch;
        cap_prefix = alloc_pfx;
        has_host_init = alloc_hi;

        if (cudaMalloc(&d_plan, sizeof(GpuRulePlan)) != cudaSuccess) { destroy(); return false; }
        if (cudaMalloc(&d_prefix, alloc_pfx) != cudaSuccess) { destroy(); return false; }

        const size_t n64 = static_cast<size_t>(alloc_batch) * 64;
        const size_t n128_u4 = static_cast<size_t>(alloc_batch) * 256;

        for (int s = 0; s < 2; ++s) {
            StreamSlot& sl = slots[s];
            if (cudaStreamCreateWithFlags(&sl.stream, cudaStreamNonBlocking) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_init_64, n64 * sizeof(uint64_t)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_counts, sizeof(BatchCounters)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_a_headers, alloc_batch * sizeof(StageAHostHeader)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_a_payload, n64 * sizeof(uint2)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_in_cur, n64 * sizeof(uint64_t)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_in_prev, n64 * sizeof(uint64_t)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_in_meta, alloc_batch * sizeof(StageBMeta)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_headers, alloc_batch * sizeof(StageBHostHeader)) != cudaSuccess) { destroy(); return false; }
            if (cudaMalloc(&sl.d_b_payload, n128_u4 * sizeof(uint4)) != cudaSuccess) { destroy(); return false; }

            if (alloc_hi) {
                if (cudaHostAlloc(&sl.h_init_64, n64 * sizeof(uint64_t), cudaHostAllocDefault) != cudaSuccess) { destroy(); return false; }
            }
            if (cudaHostAlloc(&sl.h_counts, sizeof(BatchCounters), cudaHostAllocDefault) != cudaSuccess) { destroy(); return false; }
            if (cudaHostAlloc(&sl.h_a_headers, alloc_batch * sizeof(StageAHostHeader), cudaHostAllocDefault) != cudaSuccess) { destroy(); return false; }
            if (cudaHostAlloc(&sl.h_a_payload, n64 * sizeof(uint2), cudaHostAllocDefault) != cudaSuccess) { destroy(); return false; }
            if (cudaHostAlloc(&sl.h_b_headers, alloc_batch * sizeof(StageBHostHeader), cudaHostAllocDefault) != cudaSuccess) { destroy(); return false; }
            if (cudaHostAlloc(&sl.h_b_payload, n128_u4 * sizeof(uint4), cudaHostAllocDefault) != cudaSuccess) { destroy(); return false; }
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
                // Intentionally leaked at process exit so CUDA driver teardown never races a static dtor on Windows.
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

void unpack_slot_items(const StreamSlot& sl,
                       uint64_t base_soup_idx,
                       std::vector<GpuSoupResultItem>& items) {
    const BatchCounters& c = *sl.h_counts;
    const uint32_t na = c.n_a_items;
    const uint32_t nb = c.n_b_items;
    const size_t total = static_cast<size_t>(na) + static_cast<size_t>(nb);
    if (items.size() < total) {
        items.resize(total);
    } else if (items.size() > total) {
        items.resize(total);
    }

    for (uint32_t i = 0; i < na; ++i) {
        const StageAHostHeader& h = sl.h_a_headers[i];
        GpuSoupResultItem& it = items[i];
        it.soup_idx = base_soup_idx + h.local_idx;
        it.flags = h.flags;
        it.gen = h.gen;
        it.min_y = h.min_y;
        it.max_y = h.max_y;
        it.is_128 = false;
        if (h.max_y >= h.min_y) {
            if (h.min_y > 0) {
                std::memset(it.rows_64.data(), 0, static_cast<size_t>(h.min_y) * sizeof(uint64_t));
            }
            if (h.max_y < 63) {
                std::memset(it.rows_64.data() + static_cast<size_t>(h.max_y + 1),
                            0, static_cast<size_t>(63 - h.max_y) * sizeof(uint64_t));
            }
            const uint2* src = sl.h_a_payload + h.u2_off;
            for (int y = h.min_y; y <= h.max_y; ++y) {
                const uint2 v = src[y - h.min_y];
                it.rows_64[static_cast<size_t>(y)] =
                    (static_cast<uint64_t>(v.y) << 32) | static_cast<uint64_t>(v.x);
            }
        } else {
            it.rows_64.fill(0ULL);
        }
    }

    for (uint32_t i = 0; i < nb; ++i) {
        const StageBHostHeader& h = sl.h_b_headers[i];
        GpuSoupResultItem& it = items[static_cast<size_t>(na) + i];
        it.soup_idx = base_soup_idx + h.local_idx;
        it.flags = h.flags;
        it.gen = h.gen;
        it.min_y = h.min_y;
        it.max_y = h.max_y;
        it.is_128 = true;
        const bool has_prev = (h.flags & GPU_SOUP_PROMOTE_CPU_128) != 0u;
        if (h.max_y >= h.min_y) {
            if (h.min_y > 0) {
                std::memset(it.rows_128.data(), 0, static_cast<size_t>(h.min_y) * 16);
                if (has_prev) std::memset(it.prev_128.data(), 0, static_cast<size_t>(h.min_y) * 16);
            }
            if (h.max_y < 127) {
                std::memset(it.rows_128.data() + static_cast<size_t>(h.max_y + 1) * 2,
                            0, static_cast<size_t>(127 - h.max_y) * 16);
                if (has_prev) {
                    std::memset(it.prev_128.data() + static_cast<size_t>(h.max_y + 1) * 2,
                                0, static_cast<size_t>(127 - h.max_y) * 16);
                }
            }
            const int nrows = h.max_y - h.min_y + 1;
            const uint4* src = sl.h_b_payload + h.u4_off;
            for (int r = 0; r < nrows; ++r) {
                const int y = h.min_y + r;
                const uint4 v = src[r];
                it.rows_128[static_cast<size_t>(y) * 2 + 0] =
                    (static_cast<uint64_t>(v.y) << 32) | static_cast<uint64_t>(v.x);
                it.rows_128[static_cast<size_t>(y) * 2 + 1] =
                    (static_cast<uint64_t>(v.w) << 32) | static_cast<uint64_t>(v.z);
                if (has_prev) {
                    const uint4 pv = src[nrows + r];
                    it.prev_128[static_cast<size_t>(y) * 2 + 0] =
                        (static_cast<uint64_t>(pv.y) << 32) | static_cast<uint64_t>(pv.x);
                    it.prev_128[static_cast<size_t>(y) * 2 + 1] =
                        (static_cast<uint64_t>(pv.w) << 32) | static_cast<uint64_t>(pv.z);
                }
            }
        } else {
            it.rows_128.fill(0ULL);
            if (has_prev) it.prev_128.fill(0ULL);
        }
    }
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
    GpuRulePlan* d_plan = nullptr;
    uint32_t* d_out = nullptr;
    auto cleanup = [&]() {
        if (d_plan) cudaFree(d_plan);
        if (d_out) cudaFree(d_out);
    };
    if (cudaMalloc(&d_plan, sizeof(GpuRulePlan)) != cudaSuccess ||
        cudaMalloc(&d_out, 16 * sizeof(uint32_t)) != cudaSuccess) {
        cleanup();
        return false;
    }
    if (cudaMemcpy(d_plan, &plan, sizeof(GpuRulePlan), cudaMemcpyHostToDevice) != cudaSuccess) {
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

bool eval_soups_pipeline_cuda(const GpuRulePlan& plan,
                              const GpuSoupBatchConfig& cfg,
                              const GpuSoupChunkCallback& on_chunk_ready,
                              const GpuSoupHostSeedFn& host_seed_fallback) {
    if (!is_cuda_available()) return false;
    if (cfg.total_soups == 0) return true;

    const uint32_t default_batch = (cfg.total_soups <= 4096ULL)
        ? std::max<uint32_t>(128u, static_cast<uint32_t>((cfg.total_soups + 3ULL) / 4ULL))
        : ((cfg.total_soups <= 32768ULL) ? 4096u : 8192u);
    const uint32_t req_batch = (cfg.batch_size == 0u) ? default_batch : std::min<uint32_t>(cfg.batch_size, 65536u);
    const uint32_t max_batch = static_cast<uint32_t>(std::min<uint64_t>(req_batch, cfg.total_soups));

    const detail::GpuSoupSymSpec sym_spec = detail::parse_gpu_soup_sym(cfg.symmetry);
    const bool use_host_seeds =
        cfg.use_hashsoup &&
        (sym_spec.kind == detail::GpuSoupSymKind::Fallback || cfg.seed_prefix.size() > 1024);

    if (use_host_seeds && !host_seed_fallback) {
        return false;
    }

    WorkspaceLease lease;
    PipelineWorkspace& ws = lease.ctx->ws;
    if (!ws.init(max_batch, cfg.seed_prefix.size(), use_host_seeds)) {
        return false;
    }

    struct StreamSyncGuard {
        PipelineWorkspace& w;
        ~StreamSyncGuard() {
            for (int s = 0; s < 2; ++s) {
                if (w.slots[s].stream) {
                    (void)cudaStreamSynchronize(w.slots[s].stream);
                }
            }
        }
    } sync_guard{ws};

    if (cudaMemcpy(ws.d_plan, &plan, sizeof(GpuRulePlan), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    if (!cfg.seed_prefix.empty()) {
        if (cudaMemcpy(ws.d_prefix, cfg.seed_prefix.data(), cfg.seed_prefix.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }

    const bool use_shmem_regs =
        (plan.tier == GpuRuleTier::IntPatch || plan.tier == GpuRuleTier::Robdd3Lut);
    const int eff_stage_a_max = (std::max(0, std::min(cfg.eff_stage_a_max, cfg.max_gen)) & ~1);
    const bool bypass_stage_a = (cfg.max_gen > 0 && eff_stage_a_max < 2);
    const int limit_gen = bypass_stage_a
        ? std::min(cfg.max_gen, cfg.stage_b_max_delta)
        : std::min(cfg.max_gen, eff_stage_a_max + cfg.stage_b_max_delta);

    const uint64_t num_batches = (cfg.total_soups + max_batch - 1ULL) / max_batch;
    std::vector<SoupSeed>& host_seeds = lease.ctx->host_seeds;
    std::vector<GpuSoupResultItem>& host_items = lease.ctx->host_items;

    auto launch_batch = [&](int s, uint64_t base_idx, uint32_t cnt) -> bool {
        StreamSlot& sl = ws.slots[s];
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

        if (!bypass_stage_a) {
            constexpr uint32_t kWarpsPerBlock = 4;
            const uint32_t a_blocks = (cnt + kWarpsPerBlock - 1u) / kWarpsPerBlock;
            if (use_shmem_regs) {
                stage_a_pipeline_kernel<true><<<a_blocks, kWarpsPerBlock * 32u, 0, sl.stream>>>(
                    ws.d_plan, sl.d_init_64, cnt, base_idx, cfg.sample_count,
                    eff_stage_a_max, cfg.max_gen,
                    sl.d_counts, sl.d_a_headers, sl.d_a_payload,
                    sl.d_b_in_cur, sl.d_b_in_prev, sl.d_b_in_meta);
            } else {
                stage_a_pipeline_kernel<false><<<a_blocks, kWarpsPerBlock * 32u, 0, sl.stream>>>(
                    ws.d_plan, sl.d_init_64, cnt, base_idx, cfg.sample_count,
                    eff_stage_a_max, cfg.max_gen,
                    sl.d_counts, sl.d_a_headers, sl.d_a_payload,
                    sl.d_b_in_cur, sl.d_b_in_prev, sl.d_b_in_meta);
            }
        }

        if (cfg.max_gen > 0) {
            if (use_shmem_regs) {
                stage_b_128_kernel<true><<<cnt, 128, 0, sl.stream>>>(
                    ws.d_plan, sl.d_init_64, sl.d_b_in_cur, sl.d_b_in_prev, sl.d_b_in_meta,
                    cnt, bypass_stage_a, base_idx, cfg.sample_count, cfg.max_gen, limit_gen,
                    sl.d_counts, sl.d_b_headers, sl.d_b_payload);
            } else {
                stage_b_128_kernel<false><<<cnt, 128, 0, sl.stream>>>(
                    ws.d_plan, sl.d_init_64, sl.d_b_in_cur, sl.d_b_in_prev, sl.d_b_in_meta,
                    cnt, bypass_stage_a, base_idx, cfg.sample_count, cfg.max_gen, limit_gen,
                    sl.d_counts, sl.d_b_headers, sl.d_b_payload);
            }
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
        if (c.n_a_items > 0u) {
            if (cudaMemcpyAsync(sl.h_a_headers, sl.d_a_headers,
                                static_cast<size_t>(c.n_a_items) * sizeof(StageAHostHeader),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_a_u2 > 0u) {
            if (cudaMemcpyAsync(sl.h_a_payload, sl.d_a_payload,
                                static_cast<size_t>(c.n_a_u2) * sizeof(uint2),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_b_items > 0u) {
            if (cudaMemcpyAsync(sl.h_b_headers, sl.d_b_headers,
                                static_cast<size_t>(c.n_b_items) * sizeof(StageBHostHeader),
                                cudaMemcpyDeviceToHost, sl.stream) != cudaSuccess) {
                return false;
            }
        }
        if (c.n_b_u4 > 0u) {
            if (cudaMemcpyAsync(sl.h_b_payload, sl.d_b_payload,
                                static_cast<size_t>(c.n_b_u4) * sizeof(uint4),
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

        if (cudaStreamSynchronize(ws.slots[prev_s].stream) != cudaSuccess) return false;
        if (!issue_payload_d2h(prev_s)) return false;

        // Launch next batch on cur_s while prev_s D2H completes & CPU processes prev_s
        if (!launch_batch(cur_s, cur_base, cur_cnt)) return false;

        if (cudaStreamSynchronize(ws.slots[prev_s].stream) != cudaSuccess) return false;
        unpack_slot_items(ws.slots[prev_s], prev_base, host_items);
        if (on_chunk_ready) {
            on_chunk_ready(host_items,
                           ws.slots[prev_s].h_counts->empty_stage_a,
                           ws.slots[prev_s].h_counts->empty_stage_b);
        }
    }

    // Drain final batch
    {
        const int last_s = static_cast<int>((num_batches - 1ULL) & 1ULL);
        const uint64_t last_base = (num_batches - 1ULL) * max_batch;
        if (cudaStreamSynchronize(ws.slots[last_s].stream) != cudaSuccess) return false;
        if (!issue_payload_d2h(last_s)) return false;
        if (cudaStreamSynchronize(ws.slots[last_s].stream) != cudaSuccess) return false;
        unpack_slot_items(ws.slots[last_s], last_base, host_items);
        if (on_chunk_ready) {
            on_chunk_ready(host_items,
                           ws.slots[last_s].h_counts->empty_stage_a,
                           ws.slots[last_s].h_counts->empty_stage_b);
        }
    }

    return true;
}

}  // namespace golx::cuda
