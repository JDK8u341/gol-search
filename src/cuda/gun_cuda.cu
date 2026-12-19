#include "golx/cuda/gun_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "golx/cuda/soup_cuda.hpp"
#include "gpu_kernels_common.cuh"

namespace golx::cuda {
namespace {

static_assert(sizeof(GpuRulePlan) % 4 == 0, "GpuRulePlan must be 4-byte aligned");

// =============================================================================
// Device Helpers: PRNG Soup (splitmix64) & 64x64 / 128x128 Gun Screening
// =============================================================================

__device__ __forceinline__ uint64_t gun_prng_row_device(uint64_t soup_idx,
                                                        uint64_t seed_hash,
                                                        int width,
                                                        int height,
                                                        int density_pct,
                                                        int grid_y) {
    const int ox = (64 - width) / 2;
    const int oy = (64 - height) / 2;
    if (grid_y < oy || grid_y >= oy + height) return 0ULL;
    const int ry = grid_y - oy;

    if (width == 16 && height == 16 && density_pct == 50) {
        const uint64_t s = detail::splitmix64_device(soup_idx ^ seed_hash);
        const uint64_t r = detail::splitmix64_device(s + static_cast<uint64_t>(ry & ~3));
        const int shift = (ry & 3) * 16;
        return ((r >> shift) & 0xFFFFULL) << ox;
    }

    const uint64_t row_seed =
        detail::splitmix64_device(soup_idx ^ seed_hash) + static_cast<uint64_t>(ry) * 16ULL;
    const uint32_t thresh = static_cast<uint32_t>(density_pct) * 65536u;
    uint64_t row_bits = 0ULL;
    for (int x = 0; x < width; x += 4) {
        const uint64_t rnd = detail::splitmix64_device(row_seed + static_cast<uint64_t>(x >> 2));
        const int lim = (x + 4 <= width) ? 4 : (width - x);
        for (int k = 0; k < lim; ++k) {
            const uint32_t v = static_cast<uint32_t>((rnd >> (16 * k)) & 0xFFFFULL);
            if (v * 100u < thresh) {
                row_bits |= (1ULL << (ox + x + k));
            }
        }
    }
    return row_bits;
}

__device__ __forceinline__ uint2 u64_to_u2(uint64_t v) {
    return make_uint2(static_cast<uint32_t>(v & 0xFFFFFFFFULL),
                      static_cast<uint32_t>(v >> 32));
}

__device__ __forceinline__ uint64_t u2_to_u64(uint2 v) {
    return (static_cast<uint64_t>(v.y) << 32) | static_cast<uint64_t>(v.x);
}

__device__ __forceinline__ bool is_border_64_row(int row_idx, uint2 cur_r, uint2 prv_r) {
    const uint32_t bx = cur_r.x | prv_r.x;
    const uint32_t by = cur_r.y | prv_r.y;
    if ((bx & 0x00000003u) != 0u || (by & 0xC0000000u) != 0u) return true;
    if (row_idx <= 1 || row_idx >= 62) {
        return (bx | by) != 0u;
    }
    return false;
}

// =============================================================================
// Stage A Kernel: Warp-per-candidate 64x64 screening (4 warps = 128 threads/blk)
// =============================================================================
// Mode flags:
//   source_mode == 0: GPU hashsoup
//   source_mode == 1: GPU splitmix64 PRNG
//   source_mode == 2: Preloaded 64x64 rows in d_init_rows

__global__ void gun_stage_a_kernel(const GpuRulePlan* __restrict__ d_plan,
                                   int source_mode,
                                   uint64_t base_soup_idx,
                                   const uint8_t* __restrict__ d_prefix,
                                   uint32_t prefix_len,
                                   detail::GpuSoupSymSpec sym_spec,
                                   uint64_t prng_seed_hash,
                                   int width,
                                   int height,
                                   int density_pct,
                                   const uint64_t* __restrict__ d_init_rows,
                                   uint32_t count,
                                   int screen_gen,
                                   uint8_t* __restrict__ d_hit_flags,
                                   uint32_t* __restrict__ d_promoted_indices,
                                   uint64_t* __restrict__ d_promoted_rows,
                                   int* __restrict__ d_promoted_gen,
                                   uint32_t* __restrict__ d_promoted_count) {
    __shared__ uint32_t s_regs[GpuRulePlan::kMaxGpuRegs][128];
    __shared__ GpuRulePlan s_plan;
    __shared__ uint32_t s_seed_rows[4][32];
    __shared__ int s_seed_w[4];
    __shared__ int s_seed_h[4];

    const uint32_t tid = threadIdx.x;
    {
        const uint32_t* src_words = reinterpret_cast<const uint32_t*>(d_plan);
        uint32_t* dst_words = reinterpret_cast<uint32_t*>(&s_plan);
        constexpr uint32_t kPlanWords = static_cast<uint32_t>(sizeof(GpuRulePlan) / sizeof(uint32_t));
        for (uint32_t w = tid; w < kPlanWords; w += blockDim.x) {
            dst_words[w] = src_words[w];
        }
    }
    __syncthreads();

    const uint32_t warp_in_blk = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t idx = blockIdx.x * 4u + warp_in_blk;
    if (idx >= count) return;

    uint2 cur_t = make_uint2(0u, 0u);
    uint2 cur_b = make_uint2(0u, 0u);

    if (source_mode == 2) {
        const uint64_t* src = d_init_rows + static_cast<size_t>(idx) * 64u;
        cur_t = u64_to_u2(src[lane]);
        cur_b = u64_to_u2(src[lane + 32u]);
    } else if (source_mode == 1) {
        const uint64_t sidx = base_soup_idx + static_cast<uint64_t>(idx);
        cur_t = u64_to_u2(gun_prng_row_device(sidx, prng_seed_hash, width, height, density_pct, static_cast<int>(lane)));
        cur_b = u64_to_u2(gun_prng_row_device(sidx, prng_seed_hash, width, height, density_pct, static_cast<int>(lane + 32u)));
    } else {
        if (lane == 0u) {
            uint32_t local_rows[32];
            int sw = 16;
            int sh = 16;
            detail::hashsoup_to_seed_device(d_prefix, prefix_len,
                                            base_soup_idx + static_cast<uint64_t>(idx),
                                            sym_spec, local_rows, sw, sh);
            for (int y = 0; y < 32; ++y) {
                s_seed_rows[warp_in_blk][y] = local_rows[y];
            }
            s_seed_w[warp_in_blk] = sw;
            s_seed_h[warp_in_blk] = sh;
        }
        __syncwarp();
        const int w = (s_seed_w[warp_in_blk] < 0) ? 0 : ((s_seed_w[warp_in_blk] > 32) ? 32 : s_seed_w[warp_in_blk]);
        const int h = (s_seed_h[warp_in_blk] < 0) ? 0 : ((s_seed_h[warp_in_blk] > 32) ? 32 : s_seed_h[warp_in_blk]);
        const int ox = (64 - w) / 2;
        const int oy = (64 - h) / 2;
        const uint64_t mask = (w == 32) ? 0xFFFFFFFFULL : ((w == 0) ? 0ULL : ((1ULL << w) - 1ULL));

        const int yt = static_cast<int>(lane);
        if (yt >= oy && yt < oy + h) {
            const uint64_t r = (static_cast<uint64_t>(s_seed_rows[warp_in_blk][yt - oy]) & mask) << ox;
            cur_t = u64_to_u2(r);
        }
        const int yb = static_cast<int>(lane + 32u);
        if (yb >= oy && yb < oy + h) {
            const uint64_t r = (static_cast<uint64_t>(s_seed_rows[warp_in_blk][yb - oy]) & mask) << ox;
            cur_b = u64_to_u2(r);
        }
    }

    const unsigned mask = 0xFFFFFFFFu;
    const bool init_nonzero = __any_sync(mask, (cur_t.x | cur_t.y | cur_b.x | cur_b.y) != 0u);
    if (!init_nonzero) {
        if (lane == 0u) d_hit_flags[idx] = 0u;
        return;
    }

    if (screen_gen <= 0) {
        if (lane == 0u) d_hit_flags[idx] = 1u;
        return;
    }

    // If gen=0 already touches 2-cell border of 64x64 (e.g. reaction seed), promote immediately to 128x128.
    const bool init_border = __any_sync(
        mask,
        is_border_64_row(static_cast<int>(lane), cur_t, make_uint2(0u, 0u)) ||
        is_border_64_row(static_cast<int>(lane + 32u), cur_b, make_uint2(0u, 0u)));
    if (init_border) {
        uint32_t slot = 0u;
        if (lane == 0u) {
            slot = atomicAdd(d_promoted_count, 1u);
            d_promoted_indices[slot] = idx;
            d_promoted_gen[slot] = 0;
        }
        slot = __shfl_sync(mask, slot, 0);
        uint64_t* dst = d_promoted_rows + static_cast<size_t>(slot) * 64u;
        dst[lane] = u2_to_u64(cur_t);
        dst[lane + 32u] = u2_to_u64(cur_b);
        return;
    }

    auto step_pair = [&](uint2 in_t, uint2 in_b, uint2& out_t, uint2& out_b) {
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

        out_t = detail::eval_rule_row64(s_plan, s_regs, tid, tn, in_t, ts);
        out_b = detail::eval_rule_row64(s_plan, s_regs, tid, bn, in_b, bs);
    };

    const int stage_a_cap = (screen_gen < 256) ? (screen_gen & ~1) : 256;
    int gen = 0;
    uint2 prv_t = make_uint2(0u, 0u);
    uint2 prv_b = make_uint2(0u, 0u);
    uint2 p2_t = make_uint2(0u, 0u);
    uint2 p2_b = make_uint2(0u, 0u);

    bool border = false;
    bool settled_or_dead = false;

    while (gen < stage_a_cap) {
        p2_t = cur_t;
        p2_b = cur_b;
        step_pair(p2_t, p2_b, prv_t, prv_b);
        step_pair(prv_t, prv_b, cur_t, cur_b);
        gen += 2;

        const bool any_alive = __any_sync(mask, (cur_t.x | cur_t.y | cur_b.x | cur_b.y) != 0u);
        if (!any_alive) {
            settled_or_dead = true;
            break;
        }

        const bool lane_border =
            is_border_64_row(static_cast<int>(lane), cur_t, prv_t) ||
            is_border_64_row(static_cast<int>(lane + 32u), cur_b, prv_b);
        if (__any_sync(mask, lane_border)) {
            border = true;
            break;
        }

        const bool lane_diff = (cur_t.x != p2_t.x) || (cur_t.y != p2_t.y) ||
                               (cur_b.x != p2_b.x) || (cur_b.y != p2_b.y);
        if (!__any_sync(mask, lane_diff)) {
            settled_or_dead = true;
            break;
        }
    }

    if (settled_or_dead) {
        if (lane == 0u) d_hit_flags[idx] = 0u;
        return;
    }

    // If screen_gen <= 256 and we didn't hit border, handle optional final odd step inside 64x64
    if (!border && gen == stage_a_cap && screen_gen <= 256) {
        if (gen < screen_gen) {
            // Single final step (screen_gen is odd)
            p2_t = prv_t;
            p2_b = prv_b;
            prv_t = cur_t;
            prv_b = cur_b;
            step_pair(prv_t, prv_b, cur_t, cur_b);
            gen += 1;
            const bool any_alive = __any_sync(mask, (cur_t.x | cur_t.y | cur_b.x | cur_b.y) != 0u);
            if (!any_alive) {
                if (lane == 0u) d_hit_flags[idx] = 0u;
                return;
            }
            const bool lane_border =
                is_border_64_row(static_cast<int>(lane), cur_t, prv_t) ||
                is_border_64_row(static_cast<int>(lane + 32u), cur_b, prv_b);
            if (__any_sync(mask, lane_border)) {
                if (lane == 0u) d_hit_flags[idx] = 1u;
                return;
            }
            const bool diff_p1 = (cur_t.x != prv_t.x) || (cur_t.y != prv_t.y) ||
                                 (cur_b.x != prv_b.x) || (cur_b.y != prv_b.y);
            const bool diff_p2 = (gen >= 2) ? ((cur_t.x != p2_t.x) || (cur_t.y != p2_t.y) ||
                                               (cur_b.x != p2_b.x) || (cur_b.y != p2_b.y))
                                            : true;
            if (!__any_sync(mask, diff_p1) || !__any_sync(mask, diff_p2)) {
                if (lane == 0u) d_hit_flags[idx] = 0u;
                return;
            }
        }
        if (lane == 0u) d_hit_flags[idx] = 1u;
        return;
    }

    // Otherwise promote to Stage B (128x128)
    uint32_t slot = 0u;
    if (lane == 0u) {
        slot = atomicAdd(d_promoted_count, 1u);
        d_promoted_indices[slot] = idx;
        d_promoted_gen[slot] = gen;
    }
    slot = __shfl_sync(mask, slot, 0);
    uint64_t* dst = d_promoted_rows + static_cast<size_t>(slot) * 64u;
    dst[lane] = u2_to_u64(cur_t);
    dst[lane + 32u] = u2_to_u64(cur_b);
}

// =============================================================================
// Stage B Kernel: Block-per-candidate 128x128 continuation (128 threads/block)
// =============================================================================

__global__ void gun_stage_b_kernel(const GpuRulePlan* __restrict__ d_plan,
                                   const uint32_t* __restrict__ d_promoted_indices,
                                   const uint64_t* __restrict__ d_promoted_rows,
                                   const int* __restrict__ d_promoted_gen,
                                   uint32_t num_promoted,
                                   int screen_gen,
                                   int min_period,
                                   int max_period,
                                   uint8_t* __restrict__ d_hit_flags) {
    __shared__ uint32_t s_regs[GpuRulePlan::kMaxGpuRegs][128];
    __shared__ uint32_t s_plane[130][4];
    __shared__ GpuRulePlan s_plan;

    const uint32_t tid = threadIdx.x;
    {
        const uint32_t* src_words = reinterpret_cast<const uint32_t*>(d_plan);
        uint32_t* dst_words = reinterpret_cast<uint32_t*>(&s_plan);
        constexpr uint32_t kPlanWords = static_cast<uint32_t>(sizeof(GpuRulePlan) / sizeof(uint32_t));
        for (uint32_t w = tid; w < kPlanWords; w += blockDim.x) {
            dst_words[w] = src_words[w];
        }
        if (tid == 0u) {
            s_plane[0][0] = s_plane[0][1] = s_plane[0][2] = s_plane[0][3] = 0u;
        }
        if (tid == 1u) {
            s_plane[129][0] = s_plane[129][1] = s_plane[129][2] = s_plane[129][3] = 0u;
        }
    }
    __syncthreads();

    const uint32_t p_idx = blockIdx.x;
    if (p_idx >= num_promoted) return;

    const uint32_t orig_idx = d_promoted_indices[p_idx];
    int gen = d_promoted_gen[p_idx];

    // Load 64x64 centered at (32, 32) inside 128x128
    uint4 cur = make_uint4(0u, 0u, 0u, 0u);
    if (tid >= 32u && tid < 96u) {
        const uint64_t r = d_promoted_rows[static_cast<size_t>(p_idx) * 64u + (tid - 32u)];
        cur.y = static_cast<uint32_t>(r & 0xFFFFFFFFULL);
        cur.z = static_cast<uint32_t>(r >> 32);
    }

    auto step_128 = [&](const uint4& in_row) -> uint4 {
        __syncthreads();
        s_plane[tid + 1u][0] = in_row.x;
        s_plane[tid + 1u][1] = in_row.y;
        s_plane[tid + 1u][2] = in_row.z;
        s_plane[tid + 1u][3] = in_row.w;
        __syncthreads();

        const uint4 rn = make_uint4(s_plane[tid][0], s_plane[tid][1], s_plane[tid][2], s_plane[tid][3]);
        const uint4 rs = make_uint4(s_plane[tid + 2u][0], s_plane[tid + 2u][1], s_plane[tid + 2u][2], s_plane[tid + 2u][3]);
        return detail::eval_rule_row128(s_plan, s_regs, tid, rn, in_row, rs);
    };

    uint4 p1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 p2 = make_uint4(0u, 0u, 0u, 0u);

    uint8_t hit_flags = 0u;
    bool done = false;

    while (gen + 2 <= screen_gen) {
        p2 = cur;
        p1 = step_128(p2);
        cur = step_128(p1);
        gen += 2;

        const bool row_nonzero = ((cur.x | cur.y | cur.z | cur.w) != 0u);
        if (!__syncthreads_or(row_nonzero)) {
            hit_flags = 0u;
            done = true;
            break;
        }

        const uint4 both = make_uint4(cur.x | p1.x, cur.y | p1.y, cur.z | p1.z, cur.w | p1.w);
        const bool row_border =
            ((tid <= 1u || tid >= 126u) && ((both.x | both.y | both.z | both.w) != 0u)) ||
            ((both.x & 0x00000003u) != 0u) ||
            ((both.w & 0xC0000000u) != 0u);
        if (__syncthreads_or(row_border)) {
            hit_flags = 2u;  // border_128
            done = true;
            break;
        }

        const bool row_diff = (cur.x != p2.x) || (cur.y != p2.y) || (cur.z != p2.z) || (cur.w != p2.w);
        if (!__syncthreads_or(row_diff)) {
            hit_flags = 0u;
            done = true;
            break;
        }
    }

    if (!done && gen < screen_gen) {
        // Odd screen_gen final single step
        p2 = p1;
        p1 = cur;
        cur = step_128(p1);
        gen += 1;

        const bool row_nonzero = ((cur.x | cur.y | cur.z | cur.w) != 0u);
        if (!__syncthreads_or(row_nonzero)) {
            hit_flags = 0u;
            done = true;
        } else {
            const uint4 both = make_uint4(cur.x | p1.x, cur.y | p1.y, cur.z | p1.z, cur.w | p1.w);
            const bool row_border =
                ((tid <= 1u || tid >= 126u) && ((both.x | both.y | both.z | both.w) != 0u)) ||
                ((both.x & 0x00000003u) != 0u) ||
                ((both.w & 0xC0000000u) != 0u);
            if (__syncthreads_or(row_border)) {
                hit_flags = 2u;
                done = true;
            } else {
                const bool diff1 = (cur.x != p1.x) || (cur.y != p1.y) || (cur.z != p1.z) || (cur.w != p1.w);
                const bool diff2 = (gen >= 2)
                                       ? ((cur.x != p2.x) || (cur.y != p2.y) || (cur.z != p2.z) || (cur.w != p2.w))
                                       : true;
                if (!__syncthreads_or(diff1) || !__syncthreads_or(diff2)) {
                    hit_flags = 0u;
                    done = true;
                }
            }
        }
    }

    if (!done) {
        hit_flags = 1u;  // active at screen_gen
    }

    (void)min_period;
    (void)max_period;

    if (tid == 0u) {
        d_hit_flags[orig_idx] = hit_flags;
    }
}

struct GunCudaWorkspace {
    GpuRulePlan* d_plan = nullptr;
    uint8_t* d_prefix = nullptr;
    size_t prefix_cap = 0;

    uint64_t* d_init_rows = nullptr;
    size_t init_rows_cap = 0;

    uint8_t* d_hit_flags = nullptr;
    uint32_t* d_promoted_indices = nullptr;
    uint64_t* d_promoted_rows = nullptr;
    int* d_promoted_gen = nullptr;
    uint32_t* d_promoted_count = nullptr;
    size_t chunk_cap = 0;

    ~GunCudaWorkspace() { release(); }

    void release() {
        if (d_plan) cudaFree(d_plan);
        if (d_prefix) cudaFree(d_prefix);
        if (d_init_rows) cudaFree(d_init_rows);
        if (d_hit_flags) cudaFree(d_hit_flags);
        if (d_promoted_indices) cudaFree(d_promoted_indices);
        if (d_promoted_rows) cudaFree(d_promoted_rows);
        if (d_promoted_gen) cudaFree(d_promoted_gen);
        if (d_promoted_count) cudaFree(d_promoted_count);
        d_plan = nullptr;
        d_prefix = nullptr;
        d_init_rows = nullptr;
        d_hit_flags = nullptr;
        d_promoted_indices = nullptr;
        d_promoted_rows = nullptr;
        d_promoted_gen = nullptr;
        d_promoted_count = nullptr;
        prefix_cap = 0;
        init_rows_cap = 0;
        chunk_cap = 0;
    }

    bool ensure(size_t chunk_n, size_t prefix_n, size_t init_n) {
        if (!d_plan) {
            if (cudaMalloc(&d_plan, sizeof(GpuRulePlan)) != cudaSuccess) return false;
        }
        if (prefix_n > prefix_cap) {
            if (d_prefix) cudaFree(d_prefix);
            d_prefix = nullptr;
            prefix_cap = std::max<size_t>(prefix_n, 256);
            if (cudaMalloc(&d_prefix, prefix_cap) != cudaSuccess) return false;
        }
        if (init_n > init_rows_cap) {
            if (d_init_rows) cudaFree(d_init_rows);
            d_init_rows = nullptr;
            init_rows_cap = init_n;
            if (cudaMalloc(&d_init_rows, init_rows_cap * 64u * sizeof(uint64_t)) != cudaSuccess) return false;
        }
        if (chunk_n > chunk_cap) {
            if (d_hit_flags) cudaFree(d_hit_flags);
            if (d_promoted_indices) cudaFree(d_promoted_indices);
            if (d_promoted_rows) cudaFree(d_promoted_rows);
            if (d_promoted_gen) cudaFree(d_promoted_gen);
            if (d_promoted_count) cudaFree(d_promoted_count);
            d_hit_flags = nullptr;
            d_promoted_indices = nullptr;
            d_promoted_rows = nullptr;
            d_promoted_gen = nullptr;
            d_promoted_count = nullptr;
            chunk_cap = chunk_n;
            if (cudaMalloc(&d_hit_flags, chunk_cap * sizeof(uint8_t)) != cudaSuccess ||
                cudaMalloc(&d_promoted_indices, chunk_cap * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_promoted_rows, chunk_cap * 64u * sizeof(uint64_t)) != cudaSuccess ||
                cudaMalloc(&d_promoted_gen, chunk_cap * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&d_promoted_count, sizeof(uint32_t)) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }
};

}  // namespace

bool screen_guns_soup_cuda(const GpuRulePlan& plan,
                           const CudaGunSoupRequest& req,
                           std::vector<CudaGunCandidateHit>& hits) {
    hits.clear();
    if (!is_cuda_available()) return false;
    if (req.count == 0u) return true;

    if (req.host_seeds_fallback != nullptr &&
        req.host_seeds_fallback->size() < static_cast<size_t>(req.count)) {
        return false;
    }

    std::string prehash_prefix = req.seed_prefix;
    if (!prehash_prefix.empty() && prehash_prefix.front() == '@') {
        prehash_prefix.erase(0, 1);
    }
    const detail::GpuSoupSymSpec sym_spec = detail::parse_gpu_soup_sym(req.symmetry);

    const bool use_fallback_upload =
        (req.host_seeds_fallback != nullptr) ||
        (req.use_hashsoup &&
         (sym_spec.kind == detail::GpuSoupSymKind::Fallback || prehash_prefix.size() > 1024u));

    if (use_fallback_upload && req.host_seeds_fallback == nullptr) {
        return false;
    }

    constexpr uint32_t kMaxChunk = 65536u;
    const uint32_t first_chunk = std::min(req.count, kMaxChunk);

    GunCudaWorkspace ws;
    if (!ws.ensure(first_chunk,
                   std::max<size_t>(1, prehash_prefix.size()),
                   use_fallback_upload ? first_chunk : 0)) {
        return false;
    }

    if (cudaMemcpy(ws.d_plan, &plan, sizeof(GpuRulePlan), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    if (!use_fallback_upload && req.use_hashsoup && !prehash_prefix.empty()) {
        if (cudaMemcpy(ws.d_prefix, prehash_prefix.data(), prehash_prefix.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }

    std::vector<uint8_t> h_hit_flags(first_chunk);
    std::vector<uint64_t> h_fallback_rows;
    if (use_fallback_upload) {
        h_fallback_rows.resize(static_cast<size_t>(first_chunk) * 64u);
    }

    const int source_mode = use_fallback_upload ? 2 : (req.use_hashsoup ? 0 : 1);
    const int eff_screen_gen = std::max(0, req.screen_gen);

    uint32_t offset = 0u;
    while (offset < req.count) {
        const uint32_t chunk_n = std::min(kMaxChunk, req.count - offset);
        if (use_fallback_upload) {
            std::fill_n(h_fallback_rows.data(), static_cast<size_t>(chunk_n) * 64u, 0ULL);
            for (uint32_t i = 0; i < chunk_n; ++i) {
                const SoupSeed& s = (*req.host_seeds_fallback)[static_cast<size_t>(offset + i)];
                const int w = std::clamp(s.width, 0, 64);
                const int h = std::clamp(s.height, 0, 32);
                const int ox = (64 - w) / 2;
                const int oy = (64 - h) / 2;
                const uint64_t mask = (w == 64) ? ~0ULL : ((w == 0) ? 0ULL : ((1ULL << w) - 1ULL));
                uint64_t* dst = h_fallback_rows.data() + static_cast<size_t>(i) * 64u;
                for (int y = 0; y < h; ++y) {
                    dst[oy + y] = (s.rows[static_cast<size_t>(y)] & mask) << ox;
                }
            }
            if (cudaMemcpy(ws.d_init_rows, h_fallback_rows.data(),
                           static_cast<size_t>(chunk_n) * 64u * sizeof(uint64_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
        }

        if (cudaMemset(ws.d_hit_flags, 0, chunk_n * sizeof(uint8_t)) != cudaSuccess ||
            cudaMemset(ws.d_promoted_count, 0, sizeof(uint32_t)) != cudaSuccess) {
            return false;
        }

        const uint32_t blocks_a = (chunk_n + 3u) / 4u;
        gun_stage_a_kernel<<<blocks_a, 128>>>(
            ws.d_plan,
            source_mode,
            req.start_idx + static_cast<uint64_t>(offset),
            ws.d_prefix,
            static_cast<uint32_t>(prehash_prefix.size()),
            sym_spec,
            req.prng_seed_hash,
            req.width,
            req.height,
            req.density_pct,
            ws.d_init_rows,
            chunk_n,
            eff_screen_gen,
            ws.d_hit_flags,
            ws.d_promoted_indices,
            ws.d_promoted_rows,
            ws.d_promoted_gen,
            ws.d_promoted_count);

        if (cudaGetLastError() != cudaSuccess) return false;

        uint32_t h_promoted_count = 0u;
        if (cudaMemcpy(&h_promoted_count, ws.d_promoted_count, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }

        if (h_promoted_count > 0u) {
            gun_stage_b_kernel<<<h_promoted_count, 128>>>(
                ws.d_plan,
                ws.d_promoted_indices,
                ws.d_promoted_rows,
                ws.d_promoted_gen,
                h_promoted_count,
                eff_screen_gen,
                req.min_period,
                req.max_period,
                ws.d_hit_flags);
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        if (cudaMemcpy(h_hit_flags.data(), ws.d_hit_flags, chunk_n * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }

        for (uint32_t i = 0; i < chunk_n; ++i) {
            if (h_hit_flags[i] != 0u) {
                hits.push_back(CudaGunCandidateHit{
                    req.start_idx + static_cast<uint64_t>(offset + i),
                    h_hit_flags[i],
                });
            }
        }

        offset += chunk_n;
    }

    return true;
}

bool screen_guns_reaction_cuda(const GpuRulePlan& plan,
                               const std::vector<std::array<uint64_t, 64>>& seeds,
                               int screen_gen,
                               int min_period,
                               int max_period,
                               std::vector<uint8_t>& out_hit_flags) {
    out_hit_flags.assign(seeds.size(), 0u);
    if (!is_cuda_available()) return false;
    if (seeds.empty()) return true;

    constexpr uint32_t kMaxChunk = 65536u;
    const uint32_t total = static_cast<uint32_t>(seeds.size());
    const uint32_t first_chunk = std::min(total, kMaxChunk);

    GunCudaWorkspace ws;
    if (!ws.ensure(first_chunk, 1, first_chunk)) {
        return false;
    }
    if (cudaMemcpy(ws.d_plan, &plan, sizeof(GpuRulePlan), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }

    const int eff_screen_gen = std::max(0, screen_gen);
    const detail::GpuSoupSymSpec dummy_sym{};

    uint32_t offset = 0u;
    while (offset < total) {
        const uint32_t chunk_n = std::min(kMaxChunk, total - offset);
        if (cudaMemcpy(ws.d_init_rows,
                       seeds[offset].data(),
                       static_cast<size_t>(chunk_n) * 64u * sizeof(uint64_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        if (cudaMemset(ws.d_hit_flags, 0, chunk_n * sizeof(uint8_t)) != cudaSuccess ||
            cudaMemset(ws.d_promoted_count, 0, sizeof(uint32_t)) != cudaSuccess) {
            return false;
        }

        const uint32_t blocks_a = (chunk_n + 3u) / 4u;
        gun_stage_a_kernel<<<blocks_a, 128>>>(
            ws.d_plan,
            2,
            0ULL,
            ws.d_prefix,
            0u,
            dummy_sym,
            0ULL,
            0,
            0,
            0,
            ws.d_init_rows,
            chunk_n,
            eff_screen_gen,
            ws.d_hit_flags,
            ws.d_promoted_indices,
            ws.d_promoted_rows,
            ws.d_promoted_gen,
            ws.d_promoted_count);

        if (cudaGetLastError() != cudaSuccess) return false;

        uint32_t h_promoted_count = 0u;
        if (cudaMemcpy(&h_promoted_count, ws.d_promoted_count, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }

        if (h_promoted_count > 0u) {
            gun_stage_b_kernel<<<h_promoted_count, 128>>>(
                ws.d_plan,
                ws.d_promoted_indices,
                ws.d_promoted_rows,
                ws.d_promoted_gen,
                h_promoted_count,
                eff_screen_gen,
                min_period,
                max_period,
                ws.d_hit_flags);
            if (cudaGetLastError() != cudaSuccess) return false;
        }

        if (cudaMemcpy(out_hit_flags.data() + offset,
                       ws.d_hit_flags,
                       chunk_n * sizeof(uint8_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }

        offset += chunk_n;
    }

    return true;
}

}  // namespace golx::cuda
