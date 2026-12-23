#include "golx/cuda/gun_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <map>
#include <type_traits>
#include <vector>

#include "golx/cuda/soup_cuda.hpp"
#include "gpu_kernels_common.cuh"
#include "gun_witness_cone.hpp"
#include "gun_wide_absence.hpp"
#include <cstdlib>

namespace golx::cuda {
namespace {

static_assert(sizeof(GpuRulePlan) % 4 == 0, "GpuRulePlan must be 4-byte aligned");

__constant__ detail::DeviceRulePlan c_gun_plan{};
__constant__ detail::DeviceShipTable c_gun_ships{};

// =============================================================================
// Device Helpers: PRNG Soup (splitmix64), Bit Conversions, Hashing & Rim Ships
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

__device__ __forceinline__ bool is_border_128_row(int row_idx, uint4 cur_r, uint4 prv_r) {
    const uint32_t bx = cur_r.x | prv_r.x;
    const uint32_t by = cur_r.y | prv_r.y;
    const uint32_t bz = cur_r.z | prv_r.z;
    const uint32_t bw = cur_r.w | prv_r.w;
    if ((bx & 0x00000003u) != 0u || (bw & 0xC0000000u) != 0u) return true;
    if (row_idx <= 1 || row_idx >= 126) {
        return (bx | by | bz | bw) != 0u;
    }
    return false;
}

__device__ __forceinline__ uint64_t hash_row_u4(int row_idx, uint4 r, uint64_t salt) {
    const uint64_t lo = (static_cast<uint64_t>(r.y) << 32) | r.x;
    const uint64_t hi = (static_cast<uint64_t>(r.w) << 32) | r.z;
    if ((lo | hi) == 0ULL) return 0ULL;
    const uint64_t yk = static_cast<uint64_t>(row_idx + 1) * 0x9e3779b97f4a7c15ULL ^ salt;
    return detail::splitmix64_device(lo ^ yk) ^ detail::splitmix64_device(hi ^ (yk * 0xbf58476d1ce4e5b9ULL));
}

__device__ __forceinline__ uint64_t hash_row_256(int row_idx, const uint32_t r[8], uint64_t salt) {
    const uint32_t any = r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7];
    if (any == 0u) return 0ULL;
    const uint64_t w0 = (static_cast<uint64_t>(r[1]) << 32) | r[0];
    const uint64_t w1 = (static_cast<uint64_t>(r[3]) << 32) | r[2];
    const uint64_t w2 = (static_cast<uint64_t>(r[5]) << 32) | r[4];
    const uint64_t w3 = (static_cast<uint64_t>(r[7]) << 32) | r[6];
    const uint64_t yk = static_cast<uint64_t>(row_idx + 1) * 0x9e3779b97f4a7c15ULL ^ salt;
    uint64_t h = detail::splitmix64_device(w0 ^ yk);
    h ^= detail::splitmix64_device(w1 ^ (yk + 0x517cc1b727220a95ULL));
    h ^= detail::splitmix64_device(w2 ^ (yk + 0x94d049bb133111ebULL));
    h ^= detail::splitmix64_device(w3 ^ (yk + 0xbf58476d1ce4e5b9ULL));
    return h;
}

struct MatchedRimShip {
    int16_t x0;
    int16_t y0;
    int8_t dx;
    int8_t dy;
    uint8_t w;
    uint8_t h;
    uint32_t rows6[6];
};

template <int W_WORDS>
__device__ __forceinline__ bool row_has_bits_in_xrange(const uint32_t row[W_WORDS], int x_lo, int x_hi) {
    constexpr int W_BITS = W_WORDS * 32;
    if (x_lo > x_hi || x_hi < 0 || x_lo >= W_BITS) return false;
    if (x_lo < 0) x_lo = 0;
    if (x_hi >= W_BITS) x_hi = W_BITS - 1;
    const int w0 = x_lo >> 5;
    const int w1 = x_hi >> 5;
    const uint32_t m0 = 0xFFFFFFFFu << (x_lo & 31);
    const uint32_t m1 = 0xFFFFFFFFu >> (31 - (x_hi & 31));
    if (w0 == w1) {
        return (row[w0] & (m0 & m1)) != 0u;
    }
    if ((row[w0] & m0) != 0u) return true;
    for (int w = w0 + 1; w < w1; ++w) {
        if (row[w] != 0u) return true;
    }
    return (row[w1] & m1) != 0u;
}

template <int W_WORDS>
__device__ __forceinline__ bool row_ship_blocked(int y, const uint32_t row[W_WORDS], const MatchedRimShip& sh) {
    constexpr int W_BITS = W_WORDS * 32;
    const int x0 = sh.x0;
    const int y0 = sh.y0;
    const int x1 = x0 + static_cast<int>(sh.w) - 1;
    const int y1 = y0 + static_cast<int>(sh.h) - 1;

    if (sh.dx != 0 && sh.dy != 0) {
        const bool y_in = (sh.dy > 0) ? (y >= y0 - 2) : (y <= y1 + 2);
        if (!y_in) return false;
        const int fx_lo = (sh.dx > 0) ? (x0 - 2) : 0;
        const int fx_hi = (sh.dx > 0) ? (W_BITS - 1) : (x1 + 2);
        if (y >= y0 && y <= y1) {
            if (sh.dx > 0) {
                return row_has_bits_in_xrange<W_WORDS>(row, x1 + 3, W_BITS - 1);
            } else {
                return row_has_bits_in_xrange<W_WORDS>(row, 0, x0 - 3);
            }
        }
        return row_has_bits_in_xrange<W_WORDS>(row, fx_lo, fx_hi);
    } else if (sh.dx != 0) {
        return (sh.dx > 0) ? row_has_bits_in_xrange<W_WORDS>(row, x1 + 1, W_BITS - 1)
                           : row_has_bits_in_xrange<W_WORDS>(row, 0, x0 - 1);
    } else {
        const bool y_in = (sh.dy > 0) ? (y > y1) : (y < y0);
        if (!y_in) return false;
        uint32_t any = 0u;
        #pragma unroll
        for (int w = 0; w < W_WORDS; ++w) any |= row[w];
        return any != 0u;
    }
}

// =============================================================================
// Stage A Kernel: Warp-per-candidate 64x64 screening (4 warps = 128 threads/blk)
// Zero dynamic shmem for B3S23Fast/TotalisticBS; horizontal-first B3/S23!
// =============================================================================

// Exactly four warps participate. Fold all conditions behind one block
// barrier; this also publishes the second generation's shared-plane stores.
// Every subsequent iteration crosses another barrier before s_flags is reused.
__device__ __forceinline__ unsigned gun_block_flags(bool alive, bool border, bool diff,
                                                     bool rim, unsigned* s_flags) {
    constexpr unsigned full = 0xffffffffu;
    unsigned flags = static_cast<unsigned>(__any_sync(full, alive));
    flags |= static_cast<unsigned>(__any_sync(full, border)) << 1;
    flags |= static_cast<unsigned>(__any_sync(full, diff)) << 2;
    flags |= static_cast<unsigned>(__any_sync(full, rim)) << 3;
    if ((threadIdx.x & 31u) == 0u) s_flags[threadIdx.x >> 5] = flags;
    __syncthreads();
    return s_flags[0] | s_flags[1] | s_flags[2] | s_flags[3];
}

// Hash generation and warp-level evolution have very different register and
// lane requirements. Use the unchanged shared seed routine once per thread.
__global__ void gun_generate_rows(const uint8_t* prefix, uint32_t prefix_len,
                                  uint64_t first, detail::GpuSoupSymSpec symmetry,
                                  uint32_t count, uint64_t* rows) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        detail::hashsoup_to_64x64_device(prefix, prefix_len, first + i, symmetry,
                                         rows + static_cast<size_t>(i) * 64u);
}

template <GpuRuleTier Tier, bool Columns = false>
__global__ void gun_stage_a_kernel(int source_mode,
                                   uint64_t base_soup_idx,
                                   uint64_t prng_seed_hash,
                                   int width,
                                   int height,
                                   int density_pct,
                                   const uint64_t* __restrict__ d_init_rows,
                                   uint32_t count,
                                   int screen_gen,
                                   int max_gen,
                                   uint8_t* __restrict__ d_hit_flags,
                                   uint32_t* __restrict__ d_promoted_indices,
                                   uint64_t* __restrict__ d_promoted_rows,
                                   int* __restrict__ d_promoted_gen,
                                   uint32_t* __restrict__ d_promoted_count) {
    extern __shared__ uint32_t s_dyn_regs[];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_in_blk = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t idx = blockIdx.x * 4u + warp_in_blk;
    if (idx >= count) return;

    // Each lane holds adjacent rows, not the same row of two half-planes.
    // The internal edge is free: only two adjacent lanes need to communicate.
    const int row_t = static_cast<int>(2u * lane);
    const int row_b = row_t + 1;
    uint2 cur_t = make_uint2(0u, 0u);
    uint2 cur_b = make_uint2(0u, 0u);

    if (source_mode != 1) {
        const uint64_t* src = d_init_rows + static_cast<size_t>(idx) * 64u;
        cur_t = u64_to_u2(src[row_t]);
        cur_b = u64_to_u2(src[row_b]);
    } else {
        const uint64_t sidx = base_soup_idx + static_cast<uint64_t>(idx);
        cur_t = u64_to_u2(gun_prng_row_device(sidx, prng_seed_hash, width, height, density_pct, row_t));
        cur_b = u64_to_u2(gun_prng_row_device(sidx, prng_seed_hash, width, height, density_pct, row_b));
    }

    const unsigned mask = 0xFFFFFFFFu;
    const bool init_nonzero = __any_sync(mask, (cur_t.x | cur_t.y | cur_b.x | cur_b.y) != 0u);
    if (!init_nonzero) {
        if (lane == 0u) d_hit_flags[idx] = 0u;
        return;
    }

    if (screen_gen <= 0 || max_gen <= 0) {
        if (lane == 0u) d_hit_flags[idx] = 1u;
        return;
    }

    const bool init_border = __any_sync(
        mask,
        is_border_64_row(row_t, cur_t, make_uint2(0u, 0u)) ||
        is_border_64_row(row_b, cur_b, make_uint2(0u, 0u)));
    if (init_border) {
        uint32_t slot = 0u;
        if (lane == 0u) {
            slot = atomicAdd(d_promoted_count, 1u);
            d_promoted_indices[slot] = idx;
            d_promoted_gen[slot] = 0;
        }
        slot = __shfl_sync(mask, slot, 0);
        uint64_t* dst = d_promoted_rows + static_cast<size_t>(slot) * 64u;
        dst[row_t] = u2_to_u64(cur_t);
        dst[row_b] = u2_to_u64(cur_b);
        return;
    }

    auto step_pair = [&](uint2 in_t, uint2 in_b, uint2& out_t, uint2& out_b) {
        if constexpr (Tier == GpuRuleTier::B3S23Fast) {
            uint2 hst, hct, hsb, hcb;
            detail::row64_hshc(in_t, hst, hct);
            detail::row64_hshc(in_b, hsb, hcb);

            uint2 ns = make_uint2(__shfl_up_sync(mask, hsb.x, 1), __shfl_up_sync(mask, hsb.y, 1));
            uint2 nc = make_uint2(__shfl_up_sync(mask, hcb.x, 1), __shfl_up_sync(mask, hcb.y, 1));
            uint2 ss = make_uint2(__shfl_down_sync(mask, hst.x, 1), __shfl_down_sync(mask, hst.y, 1));
            uint2 sc = make_uint2(__shfl_down_sync(mask, hct.x, 1), __shfl_down_sync(mask, hct.y, 1));
            if (lane == 0u) ns = nc = make_uint2(0u, 0u);
            if (lane == 31u) ss = sc = make_uint2(0u, 0u);
            out_t = detail::eval_b3s23_row64_from_hshc(in_t, ns, hst, hsb, nc, hct, hcb);
            out_b = detail::eval_b3s23_row64_from_hshc(in_b, hst, hsb, ss, hct, hcb, sc);
        } else {
            uint2 n = make_uint2(__shfl_up_sync(mask, in_b.x, 1), __shfl_up_sync(mask, in_b.y, 1));
            uint2 s = make_uint2(__shfl_down_sync(mask, in_t.x, 1), __shfl_down_sync(mask, in_t.y, 1));
            if (lane == 0u) n = make_uint2(0u, 0u);
            if (lane == 31u) s = make_uint2(0u, 0u);
            out_t = detail::eval_rule_row64_tier<Tier, Columns>(c_gun_plan, s_dyn_regs, 128u, tid, n, in_t, in_b);
            out_b = detail::eval_rule_row64_tier<Tier, Columns>(c_gun_plan, s_dyn_regs, 128u, tid, in_t, in_b, s);
        }
    };

    const int horizon = (max_gen > screen_gen) ? max_gen : screen_gen;
    const int stage_a_cap = (horizon < 256) ? (horizon & ~1) : 256;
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
            is_border_64_row(row_t, cur_t, prv_t) ||
            is_border_64_row(row_b, cur_b, prv_b);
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

    if (!border && gen >= horizon) {
        if (lane == 0u) d_hit_flags[idx] = 1u;
        return;
    }

    // Promote to Stage B (128x128)
    uint32_t slot = 0u;
    if (lane == 0u) {
        slot = atomicAdd(d_promoted_count, 1u);
        d_promoted_indices[slot] = idx;
        d_promoted_gen[slot] = gen;
    }
    slot = __shfl_sync(mask, slot, 0);
    uint64_t* dst = d_promoted_rows + static_cast<size_t>(slot) * 64u;
    dst[row_t] = u2_to_u64(cur_t);
    dst[row_b] = u2_to_u64(cur_b);
}

// =============================================================================
// Stage B Kernel: 128x128 Full-Horizon + Sound Rim Ship Peeling (128 threads/blk)
// Handles 90%+ of all promoted candidates without ever expanding to 256x256!
//   - Double-buffered s_plane[2][130][5] (one padding word for conflict-free row loads)
//   - Sound Rim Ship Peeling in outer 32-cell rim every 4 gens
//   - Exact 128-bit grid-hash periodicity check for p <= 64 (64-slot ring)
//   - Promotes ONLY genuine >128x128 expanders to Stage C (256x256)
// =============================================================================

template <GpuRuleTier Tier, bool Columns = false>
__global__ void gun_stage_b_128_kernel(const uint32_t* __restrict__ d_b_indices,
                                       const uint64_t* __restrict__ d_b_rows,
                                       const int* __restrict__ d_b_gen,
                                       uint32_t num_b,
                                       int gpu_horizon,
                                       uint8_t* __restrict__ d_hit_flags,
                                       uint32_t* __restrict__ d_c_indices,
                                       uint4* __restrict__ d_c_rows,
                                       int* __restrict__ d_c_gen,
                                       uint32_t* __restrict__ d_c_count) {
    extern __shared__ uint32_t s_dyn_regs[];
    __shared__ uint32_t s_plane[2][130][5];
    __shared__ uint64_t s_w0[4];
    __shared__ uint64_t s_w1[4];
    // Both warps must still be able to read s_w0 when one finishes voting.
    __shared__ uint32_t s_matches[2];
    __shared__ unsigned s_status[4];
    __shared__ uint64_t s_h0[64];
    __shared__ uint64_t s_h1[64];
    __shared__ MatchedRimShip s_ships[8];
    __shared__ uint32_t s_nships;
    __shared__ uint32_t s_ship_blocked[8];
    __shared__ int s_flag;
    __shared__ uint32_t s_c_slot;

    const uint32_t p_idx = blockIdx.x;
    if (p_idx >= num_b) return;

    const uint32_t tid = threadIdx.x;  // 0..127 -> 1 row per thread
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int y = static_cast<int>(tid);

    if (tid == 0u) {
        for (int w = 0; w < 4; ++w) {
            s_plane[0][0][w] = 0u;
            s_plane[0][129][w] = 0u;
            s_plane[1][0][w] = 0u;
            s_plane[1][129][w] = 0u;
        }
    }

    const uint32_t orig_idx = d_b_indices[p_idx];
    int gen = d_b_gen[p_idx];

    uint4 cur = make_uint4(0u, 0u, 0u, 0u);
    if (tid >= 32u && tid < 96u) {
        const uint64_t r = d_b_rows[static_cast<size_t>(p_idx) * 64u + (tid - 32u)];
        cur.y = static_cast<uint32_t>(r & 0xFFFFFFFFULL);
        cur.z = static_cast<uint32_t>(r >> 32);
    }
    s_plane[0][tid + 1u][0] = cur.x;
    s_plane[0][tid + 1u][1] = cur.y;
    s_plane[0][tid + 1u][2] = cur.z;
    s_plane[0][tid + 1u][3] = cur.w;
    __syncthreads();

    int buf = 0;
    uint4 p1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 p2 = make_uint4(0u, 0u, 0u, 0u);
    int last_peel_gen = -1000000;
    int hash_count = 0;
    int match_streak = 0;
    int last_match_dp = -1;
    bool skip_p2_once = false;
    bool border = false;
    bool rejected = false;
    const bool has_ships = (c_gun_ships.num_entries > 0u);

    auto load_row = [&](int b, int row_slot) -> uint4 {
        return make_uint4(s_plane[b][row_slot][0], s_plane[b][row_slot][1],
                          s_plane[b][row_slot][2], s_plane[b][row_slot][3]);
    };
    auto store_row = [&](int b, int row_slot, uint4 v) {
        s_plane[b][row_slot][0] = v.x;
        s_plane[b][row_slot][1] = v.y;
        s_plane[b][row_slot][2] = v.z;
        s_plane[b][row_slot][3] = v.w;
    };

    while (gen + 2 <= gpu_horizon) {
        p2 = cur;
        {
            const uint4 rn = load_row(buf, y);
            const uint4 rs = load_row(buf, y + 2);
            p1 = detail::eval_rule_row128_tier<Tier, Columns>(c_gun_plan, s_dyn_regs, 128u, tid, rn, p2, rs);
            buf ^= 1;
            store_row(buf, y + 1, p1);
        }
        __syncthreads();
        {
            const uint4 rn = load_row(buf, y);
            const uint4 rs = load_row(buf, y + 2);
            cur = detail::eval_rule_row128_tier<Tier, Columns>(c_gun_plan, s_dyn_regs, 128u, tid, rn, p1, rs);
            buf ^= 1;
            store_row(buf, y + 1, cur);
        }
        gen += 2;
        const bool row_nz = (cur.x | cur.y | cur.z | cur.w) != 0u;
        const bool row_diff = (cur.x != p2.x) || (cur.y != p2.y) ||
                              (cur.z != p2.z) || (cur.w != p2.w);
        const bool check_rim = has_ships && ((gen & 3) == 0);
        const bool rim_row = ((cur.x & 0x0FFFFFF0u) != 0u) ||
                             ((cur.w & 0x0FFFFFF0u) != 0u) ||
                             (((y >= 4 && y <= 27) || (y >= 100 && y <= 123)) && row_nz);
        const auto flags = gun_block_flags(row_nz, is_border_128_row(y, cur, p1), row_diff,
                                           check_rim && rim_row, s_status);
        if (!(flags & 1u)) { rejected = true; break; }
        if (flags & 2u) { border = true; break; }
        if (!skip_p2_once && !(flags & 4u)) { rejected = true; break; }
        skip_p2_once = false;

        if (check_rim) {
            if (flags & 8u) {
                const int d5_buf = buf ^ 1;
                const uint32_t r4[4] = {cur.x, cur.y, cur.z, cur.w};
                detail::dilate5_row<4>(r4, s_plane[d5_buf][y + 1]);
                if (tid == 0u) s_nships = 0u;
                __syncthreads();

                if (y >= 4 && y <= 123) {
                    const bool full_row_rim = (y <= 27 || y >= 100);
                    const uint32_t* d5_m1 = s_plane[d5_buf][y];
                    const uint32_t* d5_m2 = (y >= 2) ? s_plane[d5_buf][y - 1] : s_plane[d5_buf][0];

                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        if (!full_row_rim && w != 0 && w != 3) continue;
                        const uint32_t rv = r4[w];
                        if (rv == 0u) continue;
                        const uint32_t l1 = (w > 0) ? __funnelshift_l(r4[w - 1], rv, 1) : (rv << 1);
                        const uint32_t l2 = (w > 0) ? __funnelshift_l(r4[w - 1], rv, 2) : (rv << 2);
                        uint32_t cand = rv & ~d5_m1[w] & ~d5_m2[w] & ~l1 & ~l2;
                        if (!full_row_rim) {
                            cand &= 0x0FFFFFF0u;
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
                            const int eidx = detail::try_match_isolated_ship6<128, 4, 5>(
                                s_plane[buf], c_gun_ships, sx, y, sx0, sy0, sw, sh, srows);
                            if (eidx >= 0) {
                                const GpuShipEntry& se = c_gun_ships.entries[eidx];
                                const bool near_outward =
                                    (se.dx > 0 && sx0 >= 96) ||
                                    (se.dx < 0 && sx0 + static_cast<int>(sw) <= 32) ||
                                    (se.dy > 0 && sy0 >= 96) ||
                                    (se.dy < 0 && sy0 + static_cast<int>(sh) <= 32);
                                if (near_outward) {
                                    const uint32_t slot = atomicAdd(&s_nships, 1u);
                                    if (slot < 8u) {
                                        MatchedRimShip ms{};
                                        ms.x0 = static_cast<int16_t>(sx0);
                                        ms.y0 = static_cast<int16_t>(sy0);
                                        ms.dx = se.dx;
                                        ms.dy = se.dy;
                                        ms.w = sw;
                                        ms.h = sh;
                                        for (int k = 0; k < 6; ++k) ms.rows6[k] = srows[k];
                                        s_ships[slot] = ms;
                                        s_ship_blocked[slot] = 0u;
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                const uint32_t nships = (s_nships > 8u) ? 8u : s_nships;
                if (nships > 0u) {
                    const uint32_t r4_chk[4] = {cur.x, cur.y, cur.z, cur.w};
                    for (uint32_t k = 0; k < nships; ++k) {
                        if (row_ship_blocked<4>(y, r4_chk, s_ships[k])) {
                            atomicOr(&s_ship_blocked[k], 1u);
                        }
                    }
                    __syncthreads();

                    if (tid < nships && s_ship_blocked[tid] == 0u) {
                        const MatchedRimShip& sh = s_ships[tid];
                        for (int r = 0; r < static_cast<int>(sh.h); ++r) {
                            detail::clear_row_bits_atomic<4>(s_plane[buf][sh.y0 + r + 1], sh.x0, sh.rows6[r]);
                        }
                    }
                    __syncthreads();

                    bool any_peeled = false;
                    for (uint32_t k = 0; k < nships; ++k) {
                        if (s_ship_blocked[k] == 0u) any_peeled = true;
                    }
                    if (any_peeled) {
                        cur = load_row(buf, y + 1);
                        last_peel_gen = gen;
                        skip_p2_once = true;
                        if (tid == 0u) {
                            match_streak = 0;
                            last_match_dp = -1;
                        }
                        if (!__syncthreads_or((cur.x | cur.y | cur.z | cur.w) != 0u)) {
                            rejected = true;
                            break;
                        }
                    }
                }
            }
        }

        // Exact 128-bit grid hash periodicity check every 4 gens (64-slot ring => covers
        // ALL periods p <= 64 and all div-4 periods up to 256, e.g., xp160_3v!).
        // Parallel 64-thread scan eliminates thread-0 serial loop overhead!
        if ((gen & 3) == 0 && gen >= 64) {
            uint64_t h0 = hash_row_u4(y, cur, 0x243f6a8885a308d3ULL);
            uint64_t h1 = hash_row_u4(y, cur, 0x13198a2e03707344ULL);
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                h0 ^= __shfl_xor_sync(0xFFFFFFFFu, h0, off);
                h1 ^= __shfl_xor_sync(0xFFFFFFFFu, h1, off);
            }
            if (lane == 0u) {
                s_w0[warp_id] = h0;
                s_w1[warp_id] = h1;
            }
            __syncthreads();
            const uint64_t tot0 = s_w0[0] ^ s_w0[1] ^ s_w0[2] ^ s_w0[3];
            const uint64_t tot1 = s_w1[0] ^ s_w1[1] ^ s_w1[2] ^ s_w1[3];

            bool slot_match = false;
            int my_d = static_cast<int>(tid) + 1;
            if (tid < 63u && my_d <= hash_count) {
                const int dp_gens = my_d * 4;
                if (gen - last_peel_gen > dp_gens + 4) {
                    const int ps = (hash_count - my_d) & 63;
                    slot_match = (s_h0[ps] == tot0 && s_h1[ps] == tot1);
                }
            }
            const uint32_t matches = __ballot_sync(0xFFFFFFFFu, slot_match);
            if (lane == 0u && warp_id < 2u) s_matches[warp_id] = matches;
            __syncthreads();
            if (tid == 0u) {
                const uint32_t ml = s_matches[0];
                const uint32_t mh = s_matches[1];
                int found_dp = -1;
                if (ml != 0u) found_dp = __ffs(static_cast<int>(ml));
                else if (mh != 0u) found_dp = 32 + __ffs(static_cast<int>(mh));

                s_h0[hash_count & 63] = tot0;
                s_h1[hash_count & 63] = tot1;
                int phit = 0;
                if (found_dp > 0 && found_dp == last_match_dp) {
                    ++match_streak;
                    if (match_streak >= 2) phit = 1;
                } else {
                    last_match_dp = found_dp;
                    match_streak = (found_dp > 0) ? 1 : 0;
                }
                s_flag = phit;
            }
            ++hash_count;
            __syncthreads();
            if (s_flag != 0) {
                rejected = true;
                break;
            }
        }
    }

    if (rejected) {
        if (tid == 0u) d_hit_flags[orig_idx] = 0u;
        return;
    }

    if (border) {
        if (tid == 0u) {
            s_c_slot = atomicAdd(d_c_count, 1u);
            d_c_indices[s_c_slot] = orig_idx;
            d_c_gen[s_c_slot] = gen;
        }
        __syncthreads();
        d_c_rows[static_cast<size_t>(s_c_slot) * 128u + tid] = cur;
        return;
    }

    if (tid == 0u) d_hit_flags[orig_idx] = 1u;
}

// =============================================================================
// Stage C Kernel: 256x256 Full-Horizon Gun Filter (128 threads/block = 2 rows/thread)
//   - Double-buffered s_plane[2][258][9] (last word pads the shared stride)
//   - Dynamic s_regs sized to plan.num_regs * 128 * 4 (<= 16 KiB, total ALWAYS <= 36 KiB!)
//   - Wide 64-cell Sound Rim Ship Peeling every 4 gens
//   - Exact p1/p2 + empty + 64-slot 128-bit grid-hash p<=64 periodicity rejection
//   - Zero false negatives: conservatively passes border_256 or active-at-horizon!
// =============================================================================

template <GpuRuleTier Tier, bool Columns = false>
__global__ void gun_stage_c_256_kernel(const uint32_t* __restrict__ d_c_indices,
                                       const uint4* __restrict__ d_c_rows,
                                       const int* __restrict__ d_c_gen,
                                       uint32_t num_c,
                                       int gpu_horizon,
                                       int max_period,
                                       uint8_t* __restrict__ d_hit_flags) {
    extern __shared__ uint32_t s_dyn_regs[];
    // Consecutive lanes own two rows each. The 18-word spacing spreads
    // scalar accesses over 16 banks instead of the same two banks.
    __shared__ uint32_t s_plane[2][258][9];
    __shared__ uint64_t s_w0[4];
    __shared__ uint64_t s_w1[4];
    // Both warps must still be able to read s_w0 when one finishes voting.
    __shared__ uint32_t s_matches[2];
    __shared__ unsigned s_status[4];
    __shared__ uint64_t s_h0[64];
    __shared__ uint64_t s_h1[64];
    __shared__ MatchedRimShip s_ships[8];
    __shared__ uint32_t s_nships;
    __shared__ uint32_t s_ship_blocked[8];
    __shared__ int s_flag;

    const uint32_t c_idx = blockIdx.x;
    if (c_idx >= num_c) return;

    const uint32_t tid = threadIdx.x;  // 0..127 -> rows y0 = 2*tid, y1 = 2*tid + 1
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int y0 = static_cast<int>(tid) * 2;
    const int y1 = y0 + 1;

    if (tid == 0u) {
        for (int w = 0; w < 8; ++w) {
            s_plane[0][0][w] = 0u;
            s_plane[0][257][w] = 0u;
            s_plane[1][0][w] = 0u;
            s_plane[1][257][w] = 0u;
        }
    }

    const uint32_t orig_idx = d_c_indices[c_idx];
    int gen = d_c_gen[c_idx];

    uint32_t cur0[8]{}, cur1[8]{};
    const uint4* src128 = d_c_rows + static_cast<size_t>(c_idx) * 128u;
    if (y0 >= 64 && y0 < 192) {
        const uint4 r0 = src128[y0 - 64];
        const uint4 r1 = src128[y1 - 64];
        cur0[2] = r0.x; cur0[3] = r0.y; cur0[4] = r0.z; cur0[5] = r0.w;
        cur1[2] = r1.x; cur1[3] = r1.y; cur1[4] = r1.z; cur1[5] = r1.w;
    }
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        s_plane[0][y0 + 1][w] = cur0[w];
        s_plane[0][y1 + 1][w] = cur1[w];
    }
    __syncthreads();

    int buf = 0;
    uint32_t p1_0[8]{}, p1_1[8]{};
    uint32_t p2_0[8]{}, p2_1[8]{};

    int last_peel_gen = -1000000;
    int hash_count = 0;
    int match_streak = 0;
    int last_match_dp = -1;
    bool skip_p2_once = false;
    bool border = false;
    bool rejected = false;
    const bool has_ships = (c_gun_ships.num_entries > 0u);
    (void)max_period;

    auto step_pair_256 = [&](int in_buf,
                             const uint32_t r0[8], const uint32_t r1[8],
                             uint32_t o0[8], uint32_t o1[8]) {
        const uint32_t* rn0 = s_plane[in_buf][y0];
        const uint32_t* rs1 = s_plane[in_buf][y1 + 2];
        detail::eval_rule_row256_tier<Tier, Columns>(c_gun_plan, s_dyn_regs, 128u, tid, rn0, r0, r1, o0);
        detail::eval_rule_row256_tier<Tier, Columns>(c_gun_plan, s_dyn_regs, 128u, tid, r0, r1, rs1, o1);
        const int out_buf = in_buf ^ 1;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            s_plane[out_buf][y0 + 1][w] = o0[w];
            s_plane[out_buf][y1 + 1][w] = o1[w];
        }
    };

    while (gen + 2 <= gpu_horizon) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            p2_0[w] = cur0[w];
            p2_1[w] = cur1[w];
        }

        step_pair_256(buf, p2_0, p2_1, p1_0, p1_1);
        buf ^= 1;
        __syncthreads();

        step_pair_256(buf, p1_0, p1_1, cur0, cur1);
        buf ^= 1;
        gen += 2;

        uint32_t nz = 0u;
        uint32_t b0_or = 0u, b1_or = 0u;
        uint32_t diff = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            nz |= cur0[w] | cur1[w];
            b0_or |= (cur0[w] | p1_0[w]);
            b1_or |= (cur1[w] | p1_1[w]);
            diff |= (cur0[w] ^ p2_0[w]) | (cur1[w] ^ p2_1[w]);
        }

        const bool lb =
            (((cur0[0] | p1_0[0] | cur1[0] | p1_1[0]) & 0x00000003u) != 0u) ||
            (((cur0[7] | p1_0[7] | cur1[7] | p1_1[7]) & 0xC0000000u) != 0u) ||
            (y0 <= 1 && b0_or != 0u) || (y1 <= 1 && b1_or != 0u) ||
            (y0 >= 254 && b0_or != 0u) || (y1 >= 254 && b1_or != 0u);
        const bool check_rim = has_ships && ((gen & 3) == 0);
        const bool rim_row =
            (((cur0[0] | cur1[0]) & 0xFFFFFFF0u) != 0u) ||
            ((cur0[1] | cur1[1]) != 0u) || ((cur0[6] | cur1[6]) != 0u) ||
            (((cur0[7] | cur1[7]) & 0x0FFFFFFFu) != 0u) ||
            ((y0 >= 4 && y0 <= 63) && nz != 0u) || ((y1 >= 192 && y1 <= 251) && nz != 0u);
        const auto flags = gun_block_flags(nz != 0u, lb, diff != 0u, check_rim && rim_row, s_status);
        if (!(flags & 1u)) { rejected = true; break; }
        if (flags & 2u) { border = true; break; }
        if (!skip_p2_once && !(flags & 4u)) { rejected = true; break; }
        skip_p2_once = false;

        if (check_rim) {
            if (flags & 8u) {
                const int d5_buf = buf ^ 1;
                detail::dilate5_row<8>(cur0, s_plane[d5_buf][y0 + 1]);
                detail::dilate5_row<8>(cur1, s_plane[d5_buf][y1 + 1]);
                if (tid == 0u) s_nships = 0u;
                __syncthreads();

                auto scan_rim_row = [&](int ry, const uint32_t r[8]) {
                    if (ry < 4 || ry > 251) return;
                    const bool full_row_rim = (ry <= 63 || ry >= 192);
                    const uint32_t* d5_m1 = (ry >= 1) ? s_plane[d5_buf][ry] : s_plane[d5_buf][0];
                    const uint32_t* d5_m2 = (ry >= 2) ? s_plane[d5_buf][ry - 1] : s_plane[d5_buf][0];

                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (!full_row_rim && (w >= 2 && w <= 5)) continue;
                        const uint32_t rv = r[w];
                        if (rv == 0u) continue;
                        const uint32_t l1 = (w > 0) ? __funnelshift_l(r[w - 1], rv, 1) : (rv << 1);
                        const uint32_t l2 = (w > 0) ? __funnelshift_l(r[w - 1], rv, 2) : (rv << 2);
                        uint32_t cand = rv & ~d5_m1[w] & ~d5_m2[w] & ~l1 & ~l2;
                        if (w == 0) cand &= 0xFFFFFFF0u;
                        else if (w == 7) cand &= 0x0FFFFFFFu;
                        while (cand != 0u) {
                            const int bit = __ffs(static_cast<int>(cand)) - 1;
                            cand &= (cand - 1u);
                            const int sx = (w << 5) + bit;
                            int sx0 = 0, sy0 = 0;
                            uint8_t sw = 0, sh = 0;
                            uint32_t srows[6]{};
                            const int eidx = detail::try_match_isolated_ship6<256, 8, 9>(
                                s_plane[buf], c_gun_ships, sx, ry, sx0, sy0, sw, sh, srows);
                            if (eidx >= 0) {
                                const GpuShipEntry& se = c_gun_ships.entries[eidx];
                                const bool near_outward =
                                    (se.dx > 0 && sx0 >= 192) ||
                                    (se.dx < 0 && sx0 + static_cast<int>(sw) <= 64) ||
                                    (se.dy > 0 && sy0 >= 192) ||
                                    (se.dy < 0 && sy0 + static_cast<int>(sh) <= 64);
                                if (near_outward) {
                                    const uint32_t slot = atomicAdd(&s_nships, 1u);
                                    if (slot < 8u) {
                                        MatchedRimShip ms{};
                                        ms.x0 = static_cast<int16_t>(sx0);
                                        ms.y0 = static_cast<int16_t>(sy0);
                                        ms.dx = se.dx;
                                        ms.dy = se.dy;
                                        ms.w = sw;
                                        ms.h = sh;
                                        for (int k = 0; k < 6; ++k) ms.rows6[k] = srows[k];
                                        s_ships[slot] = ms;
                                        s_ship_blocked[slot] = 0u;
                                    }
                                }
                            }
                        }
                    }
                };

                scan_rim_row(y0, cur0);
                scan_rim_row(y1, cur1);
                __syncthreads();

                const uint32_t nships = (s_nships > 8u) ? 8u : s_nships;
                if (nships > 0u) {
                    for (uint32_t k = 0; k < nships; ++k) {
                        if (row_ship_blocked<8>(y0, cur0, s_ships[k]) ||
                            row_ship_blocked<8>(y1, cur1, s_ships[k])) {
                            atomicOr(&s_ship_blocked[k], 1u);
                        }
                    }
                    __syncthreads();

                    if (tid < nships && s_ship_blocked[tid] == 0u) {
                        const MatchedRimShip& sh = s_ships[tid];
                        for (int r = 0; r < static_cast<int>(sh.h); ++r) {
                            detail::clear_row_bits_atomic<8>(s_plane[buf][sh.y0 + r + 1], sh.x0, sh.rows6[r]);
                        }
                    }
                    __syncthreads();

                    bool any_peeled = false;
                    for (uint32_t k = 0; k < nships; ++k) {
                        if (s_ship_blocked[k] == 0u) any_peeled = true;
                    }
                    if (any_peeled) {
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            cur0[w] = s_plane[buf][y0 + 1][w];
                            cur1[w] = s_plane[buf][y1 + 1][w];
                        }
                        last_peel_gen = gen;
                        skip_p2_once = true;
                        if (tid == 0u) {
                            match_streak = 0;
                            last_match_dp = -1;
                        }
                        uint32_t rem_nz = 0u;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) rem_nz |= cur0[w] | cur1[w];
                        if (!__syncthreads_or(rem_nz != 0u)) {
                            rejected = true;
                            break;
                        }
                    }
                }
            }
        }

        // Exact 128-bit grid hash periodicity check every 4 gens (64-slot parallel ring =>
        // covers ALL periods p <= 64 and all div-4 periods up to 256, e.g., xp160_3v!)
        if ((gen & 3) == 0 && gen >= 64) {
            uint64_t h0 = hash_row_256(y0, cur0, 0x243f6a8885a308d3ULL) ^
                          hash_row_256(y1, cur1, 0x243f6a8885a308d3ULL);
            uint64_t h1 = hash_row_256(y0, cur0, 0x13198a2e03707344ULL) ^
                          hash_row_256(y1, cur1, 0x13198a2e03707344ULL);
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                h0 ^= __shfl_xor_sync(0xFFFFFFFFu, h0, off);
                h1 ^= __shfl_xor_sync(0xFFFFFFFFu, h1, off);
            }
            if (lane == 0u) {
                s_w0[warp_id] = h0;
                s_w1[warp_id] = h1;
            }
            __syncthreads();
            const uint64_t tot0 = s_w0[0] ^ s_w0[1] ^ s_w0[2] ^ s_w0[3];
            const uint64_t tot1 = s_w1[0] ^ s_w1[1] ^ s_w1[2] ^ s_w1[3];

            bool slot_match = false;
            int my_d = static_cast<int>(tid) + 1;
            if (tid < 63u && my_d <= hash_count) {
                const int dp_gens = my_d * 4;
                if (gen - last_peel_gen > dp_gens + 4) {
                    const int ps = (hash_count - my_d) & 63;
                    slot_match = (s_h0[ps] == tot0 && s_h1[ps] == tot1);
                }
            }
            const uint32_t matches = __ballot_sync(0xFFFFFFFFu, slot_match);
            if (lane == 0u && warp_id < 2u) s_matches[warp_id] = matches;
            __syncthreads();
            if (tid == 0u) {
                const uint32_t ml = s_matches[0];
                const uint32_t mh = s_matches[1];
                int found_dp = -1;
                if (ml != 0u) found_dp = __ffs(static_cast<int>(ml));
                else if (mh != 0u) found_dp = 32 + __ffs(static_cast<int>(mh));

                s_h0[hash_count & 63] = tot0;
                s_h1[hash_count & 63] = tot1;
                int phit = 0;
                if (found_dp > 0 && found_dp == last_match_dp) {
                    ++match_streak;
                    if (match_streak >= 2) phit = 1;
                } else {
                    last_match_dp = found_dp;
                    match_streak = (found_dp > 0) ? 1 : 0;
                }
                s_flag = phit;
            }
            ++hash_count;
            __syncthreads();
            if (s_flag != 0) {
                rejected = true;
                break;
            }
        }
    }

    if (tid == 0u) {
        if (rejected) {
            d_hit_flags[orig_idx] = 0u;
        } else if (border) {
            d_hit_flags[orig_idx] = 2u;
        } else {
            d_hit_flags[orig_idx] = 1u;
        }
    }
}

// =============================================================================
// Persistent Workspace Pool (Zero cudaMalloc/cudaFree per chunk!)
// =============================================================================

// For the expensive CPU verification path, batch exact first checkpoints.
// No candidate decision is made here. If the state ever approaches the
// finite window edges, the verifier repeats its original unbounded evolution.
template <GpuRuleTier Tier>
__global__ void exact_checkpoint_kernel(const detail::DeviceRulePlan* plan,
                                        const uint64_t* seeds, int steps,
                                        CudaGunCheckpoint* output) {
    __shared__ uint32_t plane[2][258][9];
    __shared__ uint32_t counts[2][4];
    const int tid=threadIdx.x, y0=2*tid, y1=y0+1, lane=tid&31, warp=tid>>5;
    const size_t id=blockIdx.x;
    auto& out=output[id];
    uint32_t a[8]{}, b[8]{};
    if (y0>=96 && y0<160) {
        const uint64_t x=seeds[id*64+y0-96], y=seeds[id*64+y1-96];
        a[3]=static_cast<uint32_t>(x); a[4]=static_cast<uint32_t>(x>>32);
        b[3]=static_cast<uint32_t>(y); b[4]=static_cast<uint32_t>(y>>32);
    }
    if (tid<8)
        plane[0][0][tid]=plane[0][257][tid]=plane[1][0][tid]=plane[1][257][tid]=0u;
    uint32_t initial_pop=0;
    #pragma unroll
    for (int w=0;w<8;++w) {
        plane[0][y0+1][w]=a[w]; plane[0][y1+1][w]=b[w];
        initial_pop+=__popc(a[w])+__popc(b[w]);
    }
    #pragma unroll
    for (int off=16;off;off>>=1) initial_pop+=__shfl_down_sync(0xffffffffu,initial_pop,off);
    if (!lane) counts[0][warp]=initial_pop;
    for (int g=steps+1+tid;g<=256;g+=128) out.population[g]=0;
    __syncthreads();
    if (!tid) out.population[0]=counts[0][0]+counts[0][1]+counts[0][2]+counts[0][3];
    bool touched=false;
    for (int g=1;g<=steps;++g) {
        const int dst=g&1, src=dst^1;
        uint32_t c[8],d[8];
        detail::eval_rule_row256_tier<Tier>(*plan, nullptr, 128u, tid,
                                            plane[src][y0], a, b, c);
        detail::eval_rule_row256_tier<Tier>(*plan, nullptr, 128u, tid,
                                            a, b, plane[src][y1+2], d);
        uint32_t pop=0;
        #pragma unroll
        for (int w=0;w<8;++w) {
            a[w]=c[w]; b[w]=d[w];
            plane[dst][y0+1][w]=a[w]; plane[dst][y1+1][w]=b[w];
            pop+=__popc(a[w])+__popc(b[w]);
        }
        // Keep a one-cell extra margin; conservative fallback is always exact.
        touched |= ((tid==0 || tid==127) && pop!=0) ||
                   (((a[0]|b[0])&3u)!=0) || (((a[7]|b[7])&0xc0000000u)!=0);
        #pragma unroll
        for (int off=16;off;off>>=1) pop+=__shfl_down_sync(0xffffffffu,pop,off);
        if (!lane) counts[dst][warp]=pop;
        __syncthreads();
        if (!tid) out.population[g]=counts[dst][0]+counts[dst][1]+counts[dst][2]+counts[dst][3];
    }
    #pragma unroll
    for (int w=0;w<8;++w) {out.rows[y0][w]=a[w];out.rows[y1][w]=b[w];}
    const int any=__syncthreads_or(touched);
    if (!tid) out.valid=!any;
}

// Reject only if *every* unbounded phase is known to fail the CPU's
// fixed-core predicate. Exact equality on the radius-two dilation means all
// original cells survive and no cell in the exclusion halo is live. The
// "outside" bit supplies the required strictly larger population.
template <GpuRuleTier Tier>
__global__ void fixed_probe_kernel(const detail::DeviceRulePlan* plan,
                                   const CudaFixedGunCore* seeds,int min_p,int max_p,uint8_t* status) {
    __shared__ uint4 plane[2][132];
    __shared__ uint32_t flags[2][4];
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,id=blockIdx.x;
    const uint4 zero=make_uint4(0,0,0,0);
    if (tid<2) for (int ph=0;ph<2;++ph) { plane[ph][tid]=zero;plane[ph][130+tid]=zero; }
    const uint4 core=reinterpret_cast<const uint4*>(seeds+id)[tid];
    uint4 cur=core;
    plane[0][2+tid]=cur; __syncthreads();
    uint32_t col[4]{};
    for (int y=tid;y<tid+5;++y) {
        const auto r=plane[0][y]; col[0]|=r.x;col[1]|=r.y;col[2]|=r.z;col[3]|=r.w;
    }
    uint32_t mask[4];
    #pragma unroll
    for(int w=0;w<4;++w) {
        const auto c=col[w],l=w?col[w-1]:0u,r=w+1<4?col[w+1]:0u;
        mask[w]=c|(c<<1)|(c<<2)|(c>>1)|(c>>2)|(l>>31)|(l>>30)|(r<<31)|(r<<30);
    }
    const bool seed_edge=(tid<2||tid>=126)&&(cur.x|cur.y|cur.z|cur.w) ||
                         (cur.x&3u)||(cur.w&0xc0000000u);
    if (__syncthreads_or(seed_edge)) { if(!tid)status[id]=2; return; }
    for (int t=1;t<=max_p;++t) {
        const int p=t&1;
        auto z=detail::eval_rule_row128_tier<Tier>(*plan,nullptr,128u,tid,
                     plane[p^1][tid+1],cur,plane[p^1][tid+3]);
        const uint32_t diff=((z.x^core.x)&mask[0])|((z.y^core.y)&mask[1])|
                            ((z.z^core.z)&mask[2])|((z.w^core.w)&mask[3]);
        const uint32_t extra=(z.x&~mask[0])|(z.y&~mask[1])|(z.z&~mask[2])|(z.w&~mask[3]);
        const bool edge=((tid<2||tid>=126)&&(z.x|z.y|z.z|z.w))||(z.x&3u)||(z.w&0xc0000000u);
        const auto d=__any_sync(0xffffffffu,diff!=0), ex=__any_sync(0xffffffffu,extra!=0),
                   ed=__any_sync(0xffffffffu,edge),live=__any_sync(0xffffffffu,(z.x|z.y|z.z|z.w)!=0);
        if (!lane) flags[p][warp]=(d?1u:0u)|(ex?2u:0u)|(ed?4u:0u)|(live?8u:0u);
        cur=z;plane[p][tid+2]=cur;__syncthreads();
        const auto f=flags[p][0]|flags[p][1]|flags[p][2]|flags[p][3];
        if ((f&4u) || (t>=min_p && (f&3u)==2u)) {
            if(!tid) status[id]=(f&4u)?2u:1u; return;
        }
        if (!(f&8u)) break;
    }
    if (!tid) status[id]=0;
}

// Only promoted cores that were too wide or touched the 128-square border
// use this second tier. The 2-cell guard makes every returned negative
// independent of the dead padding outside this square.
template<GpuRuleTier Tier,bool Witness=false>
__global__ void wide_fixed_probe_kernel(const detail::DeviceRulePlan* plan,
                                        const CudaWideFixedGunCore* seeds,int lo,int hi,uint8_t* status) {
    __shared__ uint32_t plane[2][260][9]; // odd stride avoids row bank aliasing
    __shared__ uint32_t flags[2][8];
    const int y=threadIdx.x, lane=y&31, warp=y>>5, id=blockIdx.x;
    if(y<8) for (int p=0;p<2;++p)
        plane[p][0][y]=plane[p][1][y]=plane[p][258][y]=plane[p][259][y]=0u;
    __shared__ detail::GunErrorRow error_rows[2][258];
    bool uncertain=false;
    if constexpr(Witness){
        for(int ph=0;ph<2;ph++){
            error_rows[ph][y+1]=detail::GunErrorRow::empty();
            if(y==0)error_rows[ph][0]=error_rows[ph][257]=detail::GunErrorRow::empty();
        }
    }
    uint32_t core[8],cur[8],mask[8],cols[8],seedpop=0;
    #pragma unroll
    for(int w=0;w<8;++w) {cur[w]=core[w]=seeds[id].rows[y][w];plane[0][y+2][w]=core[w];seedpop|=core[w];}
    __syncthreads();
    #pragma unroll
    for(int w=0;w<8;++w) cols[w]=plane[0][y][w]|plane[0][y+1][w]|cur[w]|plane[0][y+3][w]|plane[0][y+4][w];
    #pragma unroll
    for(int w=0;w<8;++w) {
        const auto c=cols[w],l=w?cols[w-1]:0u,r=w<7?cols[w+1]:0u;
        mask[w]=c|(c<<1)|(c<<2)|(c>>1)|(c>>2)|(l>>31)|(l>>30)|(r<<31)|(r<<30);
    }
    if(__syncthreads_or(((y<2||y>253)&&seedpop)||(cur[0]&3u)||(cur[7]&0xc0000000u))) {
        if(!y)status[id]=2;return;
    }
    for(int t=1;t<=hi;++t) {
        const int p=t&1;
        uint32_t z[8];detail::eval_rule_row256_tier<Tier>(*plan,nullptr,256u,y,
                                   plane[p^1][y+1],cur,plane[p^1][y+3],z);
        uint32_t diff=0,extra=0,alive=0;
        #pragma unroll
        for(int w=0;w<8;++w) {diff|=(z[w]^core[w])&mask[w];extra|=z[w]&~mask[w];
            alive|=z[w];cur[w]=z[w];plane[p][y+2][w]=z[w];}
        const bool edge=((y<2||y>253)&&alive)||(z[0]&3u)||(z[7]&0xc0000000u);
        const int a=__any_sync(0xffffffffu,diff!=0),b=__any_sync(0xffffffffu,extra!=0),
                  c=__any_sync(0xffffffffu,edge),d=__any_sync(0xffffffffu,alive!=0);
        if(!lane)flags[p][warp]=(a?1u:0u)|(b?2u:0u)|(c?4u:0u)|(d?8u:0u);
        __syncthreads();
        uint32_t f=0;
        #pragma unroll
        for(int k=0;k<8;++k)f|=flags[p][k];
        if constexpr(Witness){
            if(uncertain || (f&4u)) {
                uncertain=true;
                auto row=detail::GunErrorRow::grow(error_rows[p^1][y],error_rows[p^1][y+1],error_rows[p^1][y+2],256);
                // The nominal two-cell rim is conservative; the inner guard
                // also covers original edge-contact conventions exactly.
                if(y<2 || y>=254){
                    #pragma unroll
                    for(int w=0;w<8;w++)if(z[w])
                        row.include(32*w+__ffs(z[w])-1,32*w+31-__clz(z[w]));
                }else{
                    if(z[0]&3u)row.include(0,1);
                    if(z[7]&0xc0000000u)row.include(254,255);
                }
                error_rows[p][y+1]=row;
                bool mismatch=false;
                #pragma unroll
                for(int w=0;w<8;w++){
                    const uint32_t bits=(z[w]^core[w])&mask[w];
                    if(bits && row.has_exact_difference(32*w+__ffs(bits)-1,32*w+31-__clz(bits)))mismatch=true;
                }
                // A certified interior mismatch rules out *only this phase*.
                // If any allowed phase could match, including an unknown
                // outside population, keep the original native fallback.
                const int safe=__syncthreads_or(mismatch);
                if(t>=lo && !safe){if(!y)status[id]=2;return;}
                continue;
            }
        }
        if((f&4u)||(t>=lo&&(f&3u)==2u)){if(!y)status[id]=(f&4u)?2u:1u;return;}
        if(!(f&8u))break;
    }
    if(!y)status[id]=0;
}

struct GunCudaWorkspace {
    cudaStream_t stream = nullptr;
    uint8_t* d_prefix = nullptr;
    size_t prefix_cap = 0;

    uint64_t* d_init_rows = nullptr;
    uint64_t* h_init_rows = nullptr;
    size_t init_rows_cap = 0;

    uint8_t* d_hit_flags = nullptr;
    uint8_t* h_hit_flags = nullptr;
    uint32_t* d_b_indices = nullptr;
    uint64_t* d_b_rows = nullptr;
    int* d_b_gen = nullptr;
    uint32_t* d_b_count = nullptr;

    uint32_t* d_c_indices = nullptr;
    uint4* d_c_rows = nullptr;
    int* d_c_gen = nullptr;
    uint32_t* d_c_count = nullptr;
    uint32_t* h_counts = nullptr;
    size_t chunk_cap = 0;

    ~GunCudaWorkspace() { release(); }

    void release() {
        if (stream) cudaStreamDestroy(stream);
        if (d_prefix) cudaFree(d_prefix);
        if (d_init_rows) cudaFree(d_init_rows);
        if (h_init_rows) cudaFreeHost(h_init_rows);
        if (d_hit_flags) cudaFree(d_hit_flags);
        if (h_hit_flags) cudaFreeHost(h_hit_flags);
        if (d_b_indices) cudaFree(d_b_indices);
        if (d_b_rows) cudaFree(d_b_rows);
        if (d_b_gen) cudaFree(d_b_gen);
        if (d_b_count) cudaFree(d_b_count);
        if (d_c_indices) cudaFree(d_c_indices);
        if (d_c_rows) cudaFree(d_c_rows);
        if (d_c_gen) cudaFree(d_c_gen);
        if (d_c_count) cudaFree(d_c_count);
        if (h_counts) cudaFreeHost(h_counts);
        stream = nullptr;
        d_prefix = nullptr;
        prefix_cap = 0;
        d_init_rows = nullptr;
        h_init_rows = nullptr;
        init_rows_cap = 0;
        d_hit_flags = nullptr;
        h_hit_flags = nullptr;
        d_b_indices = nullptr;
        d_b_rows = nullptr;
        d_b_gen = nullptr;
        d_b_count = nullptr;
        d_c_indices = nullptr;
        d_c_rows = nullptr;
        d_c_gen = nullptr;
        d_c_count = nullptr;
        h_counts = nullptr;
        chunk_cap = 0;
    }

    bool ensure(size_t chunk_n, size_t prefix_n, size_t init_n) {
        if (!stream) {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return false;
        }
        if (prefix_n > prefix_cap) {
            if (d_prefix) cudaFree(d_prefix);
            d_prefix = nullptr;
            prefix_cap = std::max<size_t>(prefix_n, 256);
            if (cudaMalloc(&d_prefix, prefix_cap) != cudaSuccess) return false;
        }
        if (init_n > init_rows_cap) {
            if (d_init_rows) cudaFree(d_init_rows);
            if (h_init_rows) cudaFreeHost(h_init_rows);
            d_init_rows = nullptr;
            h_init_rows = nullptr;
            init_rows_cap = init_n;
            if (cudaMalloc(&d_init_rows, init_rows_cap * 64u * sizeof(uint64_t)) != cudaSuccess ||
                cudaHostAlloc(&h_init_rows, init_rows_cap * 64u * sizeof(uint64_t), cudaHostAllocDefault) != cudaSuccess) {
                return false;
            }
        }
        if (chunk_n > chunk_cap) {
            if (d_hit_flags) cudaFree(d_hit_flags);
            if (h_hit_flags) cudaFreeHost(h_hit_flags);
            if (d_b_indices) cudaFree(d_b_indices);
            if (d_b_rows) cudaFree(d_b_rows);
            if (d_b_gen) cudaFree(d_b_gen);
            if (d_b_count) cudaFree(d_b_count);
            if (d_c_indices) cudaFree(d_c_indices);
            if (d_c_rows) cudaFree(d_c_rows);
            if (d_c_gen) cudaFree(d_c_gen);
            if (d_c_count) cudaFree(d_c_count);
            if (h_counts) cudaFreeHost(h_counts);
            d_hit_flags = nullptr;
            h_hit_flags = nullptr;
            d_b_indices = nullptr;
            d_b_rows = nullptr;
            d_b_gen = nullptr;
            d_b_count = nullptr;
            d_c_indices = nullptr;
            d_c_rows = nullptr;
            d_c_gen = nullptr;
            d_c_count = nullptr;
            h_counts = nullptr;
            chunk_cap = chunk_n;
            if (cudaMalloc(&d_hit_flags, chunk_cap * sizeof(uint8_t)) != cudaSuccess ||
                cudaHostAlloc(&h_hit_flags, chunk_cap * sizeof(uint8_t), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_b_indices, chunk_cap * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_b_rows, chunk_cap * 64u * sizeof(uint64_t)) != cudaSuccess ||
                cudaMalloc(&d_b_gen, chunk_cap * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&d_b_count, sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_c_indices, chunk_cap * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_c_rows, chunk_cap * 128u * sizeof(uint4)) != cudaSuccess ||
                cudaMalloc(&d_c_gen, chunk_cap * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&d_c_count, sizeof(uint32_t)) != cudaSuccess ||
                cudaHostAlloc(&h_counts, 2u * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }
};

struct GunPool {
    std::mutex mtx;
    GunCudaWorkspace* cached = nullptr;
    bool in_use = false;

    GunCudaWorkspace* acquire(bool& is_cached) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!in_use) {
            if (!cached) cached = new GunCudaWorkspace();
            in_use = true;
            is_cached = true;
            return cached;
        }
        is_cached = false;
        return new GunCudaWorkspace();
    }

    void release(GunCudaWorkspace* ws, bool is_cached) {
        if (is_cached) {
            std::lock_guard<std::mutex> lk(mtx);
            in_use = false;
        } else {
            delete ws;
        }
    }
};

GunPool& gun_pool() {
    static GunPool pool;
    return pool;
}

struct GunWorkspaceLease {
    GunCudaWorkspace* ws = nullptr;
    bool is_cached = false;
    GunPool* owner;
    explicit GunWorkspaceLease(GunPool& pool=gun_pool()) : owner(&pool) { ws=pool.acquire(is_cached); }
    ~GunWorkspaceLease() {
        if (ws) owner->release(ws, is_cached);
    }
    GunWorkspaceLease(const GunWorkspaceLease&) = delete;
    GunWorkspaceLease& operator=(const GunWorkspaceLease&) = delete;
};

template <GpuRuleTier Tier, bool Columns = false>
bool dispatch_gun_stages(GunCudaWorkspace& ws,
                         const GpuRulePlan& plan,
                         int source_mode,
                         uint64_t base_soup_idx,
                         uint32_t prefix_len,
                         detail::GpuSoupSymSpec sym_spec,
                         uint64_t prng_seed_hash,
                         int width,
                         int height,
                         int density_pct,
                         uint32_t chunk_n,
                         int screen_gen,
                         int max_gen,
                         int max_period) {
    const bool need_regs = (Tier == GpuRuleTier::Robdd3Lut);
    const size_t dyn_bytes = need_regs ? (static_cast<size_t>(plan.num_regs) * 128u * sizeof(uint32_t)) : 0u;
    const int base_horizon = std::max(screen_gen, max_gen);
    // Sound lookahead: a true gun emits ships forever and can never stabilize/die at t > max_gen.
    // Running GPU stabilization out to ~6144 gens eliminates even long-lived methuselahs on GPU!
    const int gpu_horizon = (base_horizon >= 256)
                                ? std::max(base_horizon + 4096, 6144)
                                : base_horizon;

    if (cudaMemsetAsync(ws.d_hit_flags, 0, chunk_n * sizeof(uint8_t), ws.stream) != cudaSuccess ||
        cudaMemsetAsync(ws.d_b_count, 0, sizeof(uint32_t), ws.stream) != cudaSuccess ||
        cudaMemsetAsync(ws.d_c_count, 0, sizeof(uint32_t), ws.stream) != cudaSuccess) {
        return false;
    }

    // Stage C input storage is not used until B writes it, after A has
    // finished on this stream. It has 2048 bytes per candidate; the input
    // rows require only 512. Reuse the allocation rather than pinning host
    // memory or growing the footprint for directly generated soups.
    const uint64_t* init = ws.d_init_rows;
    if (source_mode == 0) {
        auto* rows = reinterpret_cast<uint64_t*>(ws.d_c_rows);
        gun_generate_rows<<<(chunk_n + 127u) / 128u, 128u, 0, ws.stream>>>(
            ws.d_prefix, prefix_len, base_soup_idx, sym_spec, chunk_n, rows);
        if (cudaGetLastError() != cudaSuccess) return false;
        init = rows;
    }
    const uint32_t blocks_a = (chunk_n + 3u) / 4u;
    gun_stage_a_kernel<Tier, Columns><<<blocks_a, 128, dyn_bytes, ws.stream>>>(
        source_mode, base_soup_idx, prng_seed_hash, width, height, density_pct, init,
        chunk_n, screen_gen, max_gen,
        ws.d_hit_flags, ws.d_b_indices, ws.d_b_rows, ws.d_b_gen, ws.d_b_count);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (cudaMemcpyAsync(&ws.h_counts[0], ws.d_b_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, ws.stream) != cudaSuccess ||
        cudaStreamSynchronize(ws.stream) != cudaSuccess) {
        return false;
    }

    const uint32_t nb = ws.h_counts[0];
    if (nb > 0u) {
        gun_stage_b_128_kernel<Tier, Columns><<<nb, 128, dyn_bytes, ws.stream>>>(
            ws.d_b_indices, ws.d_b_rows, ws.d_b_gen, nb, gpu_horizon,
            ws.d_hit_flags, ws.d_c_indices, ws.d_c_rows, ws.d_c_gen, ws.d_c_count);
        if (cudaGetLastError() != cudaSuccess) return false;

        if (cudaMemcpyAsync(&ws.h_counts[1], ws.d_c_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, ws.stream) != cudaSuccess ||
            cudaStreamSynchronize(ws.stream) != cudaSuccess) {
            return false;
        }

        const uint32_t nc = ws.h_counts[1];
        if (nc > 0u) {
            gun_stage_c_256_kernel<Tier, Columns><<<nc, 128, dyn_bytes, ws.stream>>>(
                ws.d_c_indices, ws.d_c_rows, ws.d_c_gen, nc, gpu_horizon, max_period, ws.d_hit_flags);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }

    if (cudaMemcpyAsync(ws.h_hit_flags, ws.d_hit_flags, chunk_n * sizeof(uint8_t), cudaMemcpyDeviceToHost, ws.stream) != cudaSuccess ||
        cudaStreamSynchronize(ws.stream) != cudaSuccess) {
        return false;
    }
    return true;
}

bool run_gun_chunk(GunCudaWorkspace& ws,
                   const detail::DeviceRulePlan& plan,
                   int source_mode,
                   uint64_t base_soup_idx,
                   uint32_t prefix_len,
                   detail::GpuSoupSymSpec sym_spec,
                   uint64_t prng_seed_hash,
                   int width,
                   int height,
                   int density_pct,
                   uint32_t chunk_n,
                   int screen_gen,
                   int max_gen,
                   int max_period) {
    switch (plan.tier) {
        case GpuRuleTier::B3S23Fast:
            return dispatch_gun_stages<GpuRuleTier::B3S23Fast>(
                ws, plan, source_mode, base_soup_idx, prefix_len, sym_spec,
                prng_seed_hash, width, height, density_pct, chunk_n, screen_gen, max_gen, max_period);
        case GpuRuleTier::TotalisticBS:
            return dispatch_gun_stages<GpuRuleTier::TotalisticBS>(
                ws, plan, source_mode, base_soup_idx, prefix_len, sym_spec,
                prng_seed_hash, width, height, density_pct, chunk_n, screen_gen, max_gen, max_period);
        case GpuRuleTier::IntPatch:
            if (plan.use_center_columns()) {
                return dispatch_gun_stages<GpuRuleTier::IntPatch, true>(
                    ws, plan, source_mode, base_soup_idx, prefix_len, sym_spec,
                    prng_seed_hash, width, height, density_pct, chunk_n, screen_gen, max_gen, max_period);
            }
            return dispatch_gun_stages<GpuRuleTier::IntPatch>(
                ws, plan, source_mode, base_soup_idx, prefix_len, sym_spec,
                prng_seed_hash, width, height, density_pct, chunk_n, screen_gen, max_gen, max_period);
        case GpuRuleTier::Robdd3Lut:
            return dispatch_gun_stages<GpuRuleTier::Robdd3Lut>(
                ws, plan, source_mode, base_soup_idx, prefix_len, sym_spec,
                prng_seed_hash, width, height, density_pct, chunk_n, screen_gen, max_gen, max_period);
        case GpuRuleTier::Lut512Fallback:
        default:
            return dispatch_gun_stages<GpuRuleTier::Lut512Fallback>(
                ws, plan, source_mode, base_soup_idx, prefix_len, sym_spec,
                prng_seed_hash, width, height, density_pct, chunk_n, screen_gen, max_gen, max_period);
    }
}

bool upload_gun_constants(cudaStream_t stream,
                          const detail::DeviceRulePlan& plan,
                          const detail::DeviceShipTable& ships) {
    if (cudaMemcpyToSymbolAsync(c_gun_plan, &plan, sizeof(plan), 0,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    if (cudaMemcpyToSymbolAsync(c_gun_ships, &ships, sizeof(ships), 0,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    return true;
}

}  // namespace

bool exact_gun_checkpoint_cuda(const GpuRulePlan& plan,
                               const std::vector<std::array<uint64_t,64>>& seeds,
                               int steps, std::vector<CudaGunCheckpoint>& out) {
    out.clear();
    if (seeds.empty() || steps<=0 || steps>256 ||
        seeds.size()>(128u<<20)/sizeof(CudaGunCheckpoint) || (plan.lut_words[0]&1u)) return false;
    const auto dp=detail::make_device_plan(plan);
    if (dp.tier!=GpuRuleTier::B3S23Fast && dp.tier!=GpuRuleTier::IntPatch) return false;
    GunWorkspaceLease lease;
    auto& ws=*lease.ws;
    // Borrow dead staging memory after completion of all three screening kernels.
    // Keep the rule plan private to this kernel/lease instead of altering a
    // constant symbol while another CPU worker could be using the GPU.
    constexpr size_t header=(sizeof(detail::DeviceRulePlan)+511)/512;
    if (!ws.ensure(std::max<size_t>(header+1, std::min<size_t>(512,seeds.size())*5),1,0)) return false;
    const size_t batch=std::min(ws.chunk_cap-header,ws.chunk_cap*128*sizeof(uint4)/sizeof(CudaGunCheckpoint));
    if (!batch) return false;
    auto* dplan=reinterpret_cast<detail::DeviceRulePlan*>(ws.d_b_rows);
    uint64_t* din=ws.d_b_rows+header*64;
    auto* dout=reinterpret_cast<CudaGunCheckpoint*>(ws.d_c_rows);
    if (cudaMemcpyAsync(dplan,&dp,sizeof(dp),cudaMemcpyHostToDevice,ws.stream)!=cudaSuccess) return false;
    out.resize(seeds.size());
    for (size_t off=0;off<seeds.size();off+=batch) {
        const size_t n=std::min(batch,seeds.size()-off);
        if (cudaMemcpyAsync(din,seeds[off].data(),n*64*sizeof(uint64_t),cudaMemcpyHostToDevice,ws.stream)!=cudaSuccess) return false;
        if (dp.tier==GpuRuleTier::B3S23Fast)
            exact_checkpoint_kernel<GpuRuleTier::B3S23Fast><<<n,128,0,ws.stream>>>(dplan,din,steps,dout);
        else
            exact_checkpoint_kernel<GpuRuleTier::IntPatch><<<n,128,0,ws.stream>>>(dplan,din,steps,dout);
        if (cudaGetLastError()!=cudaSuccess ||
            cudaMemcpyAsync(out.data()+off,dout,n*sizeof(*dout),cudaMemcpyDeviceToHost,ws.stream)!=cudaSuccess ||
            cudaStreamSynchronize(ws.stream)!=cudaSuccess) return false;
    }
    return true;
}

int gun_probe_device() {
    int dev=-1;
    return cudaGetDevice(&dev)==cudaSuccess ? dev : -1;
}

template<typename Core>
static bool dispatch_fixed_core(const GpuRulePlan& plan,const std::vector<Core>& cores,
                            int min_p,int max_p,std::vector<uint8_t>& result, bool prove_beyond_border=false) {
    result.clear();
    if (min_p<1 || max_p<min_p || max_p>1024 || (plan.lut_words[0]&1u)) return false;
    const auto dp=detail::make_device_plan(plan);
    if (dp.tier!=GpuRuleTier::B3S23Fast && dp.tier!=GpuRuleTier::IntPatch) return false;
    if (cores.empty()) return true;
    // Screening and verification can overlap. Never evict the main screen
    // workspace just to check a compact core, and keep devices separate.
    const int dev=gun_probe_device();
    if (dev<0) return false;
    static std::map<int,GunPool> pools;
    static std::mutex pools_mu;
    GunPool* pool;
    { std::lock_guard<std::mutex> lock(pools_mu); pool=&pools.try_emplace(dev).first->second; }
    GunWorkspaceLease lease(*pool);
    auto& ws=*lease.ws;
    constexpr size_t batch_limit = (sizeof(Core) == sizeof(CudaFixedGunCore)) ? 1024 : 256;
    const size_t block_n = std::min(cores.size(),batch_limit);
    constexpr auto plan_n=(sizeof(detail::DeviceRulePlan)+511)/512;
    if(!ws.ensure(std::max(plan_n,block_n*(sizeof(Core)/(128*sizeof(uint4)))),1,0))return false;
    auto* dplan=reinterpret_cast<detail::DeviceRulePlan*>(ws.d_b_rows);
    auto* din=reinterpret_cast<Core*>(ws.d_c_rows);
    static_assert(sizeof(CudaFixedGunCore)==128*sizeof(uint4) && sizeof(CudaWideFixedGunCore)==4*sizeof(CudaFixedGunCore));
    if(cudaMemcpyAsync(dplan,&dp,sizeof(dp),cudaMemcpyHostToDevice,ws.stream)!=cudaSuccess)return false;
    result.resize(cores.size());
    for(size_t off=0;off<cores.size();off+=block_n) {
        const size_t n=std::min(block_n,cores.size()-off);
        if(cudaMemcpyAsync(din,cores.data()+off,n*sizeof(*din),cudaMemcpyHostToDevice,ws.stream)!=cudaSuccess)return false;
        if constexpr(std::is_same_v<Core,CudaFixedGunCore>) {
            if(dp.tier==GpuRuleTier::B3S23Fast)fixed_probe_kernel<GpuRuleTier::B3S23Fast><<<n,128,0,ws.stream>>>(dplan,din,min_p,max_p,ws.d_hit_flags);
            else fixed_probe_kernel<GpuRuleTier::IntPatch><<<n,128,0,ws.stream>>>(dplan,din,min_p,max_p,ws.d_hit_flags);
        } else {
            if(dp.tier==GpuRuleTier::B3S23Fast) {
                if(prove_beyond_border)
                    wide_fixed_probe_kernel<GpuRuleTier::B3S23Fast,true><<<n,256,0,ws.stream>>>(dplan,din,min_p,max_p,ws.d_hit_flags);
                else wide_fixed_probe_kernel<GpuRuleTier::B3S23Fast><<<n,256,0,ws.stream>>>(dplan,din,min_p,max_p,ws.d_hit_flags);
            }
            else wide_fixed_probe_kernel<GpuRuleTier::IntPatch><<<n,256,0,ws.stream>>>(dplan,din,min_p,max_p,ws.d_hit_flags);
        }
        if(cudaGetLastError()!=cudaSuccess || cudaMemcpyAsync(result.data()+off,ws.d_hit_flags,n,cudaMemcpyDeviceToHost,ws.stream)!=cudaSuccess ||
           cudaStreamSynchronize(ws.stream)!=cudaSuccess)return false;
    }
    return true;
}

bool possible_gun_core_cuda(const GpuRulePlan& p,const std::vector<CudaFixedGunCore>& c,int lo,int hi,std::vector<uint8_t>& o) {
    return dispatch_fixed_core(p,c,lo,hi,o);
}
bool possible_wide_gun_core_cuda(const GpuRulePlan& p,const std::vector<CudaWideFixedGunCore>& c,int lo,int hi,std::vector<uint8_t>& o) {
    return dispatch_fixed_core(p,c,lo,hi,o);
}

bool detail::certified_wide_gun_absence_cuda(const GpuRulePlan& p,const std::vector<CudaWideFixedGunCore>& c,
                                            int lo,int hi,std::vector<uint8_t>& absent) {
    absent.clear();
    if(p.tier!=GpuRuleTier::B3S23Fast || !dispatch_fixed_core(p,c,lo,hi,absent,true)) {
        absent.clear();return false;
    }
    // Never expose a strengthened proof as a changed raw first-edge status.
    for (auto& v:absent) v=static_cast<uint8_t>(v==0);
    return true;
}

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

    constexpr uint32_t kMaxChunk = 49152u;
    const uint32_t first_chunk = std::min(req.count, kMaxChunk);

    GunWorkspaceLease lease;
    GunCudaWorkspace& ws = *lease.ws;
    if (!ws.ensure(first_chunk,
                   std::max<size_t>(1, prehash_prefix.size()),
                   use_fallback_upload ? first_chunk : 0)) {
        return false;
    }

    const auto device_plan = detail::make_device_plan(plan);
    const auto ships = detail::make_device_ships(req.ship_table);
    if (!upload_gun_constants(ws.stream, device_plan, ships)) return false;
    if (!use_fallback_upload && req.use_hashsoup && !prehash_prefix.empty()) {
        if (cudaMemcpyAsync(ws.d_prefix, prehash_prefix.data(), prehash_prefix.size(),
                            cudaMemcpyHostToDevice, ws.stream) != cudaSuccess) {
            return false;
        }
    }

    const int source_mode = use_fallback_upload ? 2 : (req.use_hashsoup ? 0 : 1);
    const int eff_screen_gen = std::max(0, req.screen_gen);
    const int eff_max_gen = (req.max_gen > 0) ? req.max_gen : eff_screen_gen;

    uint32_t offset = 0u;
    while (offset < req.count) {
        const uint32_t chunk_n = std::min(kMaxChunk, req.count - offset);
        if (use_fallback_upload) {
            std::memset(ws.h_init_rows, 0, static_cast<size_t>(chunk_n) * 64u * sizeof(uint64_t));
            for (uint32_t i = 0; i < chunk_n; ++i) {
                const SoupSeed& s = (*req.host_seeds_fallback)[static_cast<size_t>(offset + i)];
                const int w = std::clamp(s.width, 0, 64);
                const int h = std::clamp(s.height, 0, 32);
                const int ox = (64 - w) / 2;
                const int oy = (64 - h) / 2;
                const uint64_t mask = (w == 64) ? ~0ULL : ((w == 0) ? 0ULL : ((1ULL << w) - 1ULL));
                uint64_t* dst = ws.h_init_rows + static_cast<size_t>(i) * 64u;
                for (int y = 0; y < h; ++y) {
                    dst[oy + y] = (s.rows[static_cast<size_t>(y)] & mask) << ox;
                }
            }
            if (cudaMemcpyAsync(ws.d_init_rows, ws.h_init_rows,
                                static_cast<size_t>(chunk_n) * 64u * sizeof(uint64_t),
                                cudaMemcpyHostToDevice, ws.stream) != cudaSuccess) {
                return false;
            }
        }

        if (!run_gun_chunk(ws, device_plan, source_mode,
                           req.start_idx + static_cast<uint64_t>(offset),
                           static_cast<uint32_t>(prehash_prefix.size()),
                           sym_spec, req.prng_seed_hash,
                           req.width, req.height, req.density_pct,
                           chunk_n, eff_screen_gen, eff_max_gen, req.max_period)) {
            return false;
        }

        for (uint32_t i = 0; i < chunk_n; ++i) {
            if (ws.h_hit_flags[i] != 0u) {
                hits.push_back(CudaGunCandidateHit{
                    req.start_idx + static_cast<uint64_t>(offset + i),
                    ws.h_hit_flags[i],
                });
            }
        }

        offset += chunk_n;
    }

    return true;
}

void prepare_gun_reaction_stream() {
    // Use the calling thread's selected CUDA device. ensure(0,0,0) creates
    // just the same stream the actual screen would otherwise create later.
    GunWorkspaceLease lease;
    (void)lease.ws->ensure(0,0,0);
}

bool screen_guns_reaction_cuda_ptr(const GpuRulePlan& plan,
                                   const std::array<uint64_t, 64>* seeds,
                                   size_t count,
                                   int screen_gen,
                                   int max_gen,
                                   int min_period,
                                   int max_period,
                                   const GpuShipPeelTable* ship_table,
                                   std::vector<uint8_t>& out_hit_flags) {
    (void)min_period;
    out_hit_flags.assign(count, 0u);
    if (!is_cuda_available()) return false;
    if (count == 0u || seeds == nullptr) return true;

    constexpr uint32_t kMaxChunk = 49152u;
    const uint32_t first_chunk = static_cast<uint32_t>(std::min<size_t>(count, kMaxChunk));

    GunWorkspaceLease lease;
    GunCudaWorkspace& ws = *lease.ws;
    if (!ws.ensure(first_chunk, 1, first_chunk)) {
        return false;
    }
    const auto device_plan = detail::make_device_plan(plan);
    const auto ships = detail::make_device_ships(ship_table);
    if (!upload_gun_constants(ws.stream, device_plan, ships)) return false;

    const int eff_screen_gen = std::max(0, screen_gen);
    const int eff_max_gen = (max_gen > 0) ? max_gen : eff_screen_gen;
    const detail::GpuSoupSymSpec dummy_sym{};

    size_t offset = 0u;
    while (offset < count) {
        const uint32_t chunk_n = static_cast<uint32_t>(std::min<size_t>(kMaxChunk, count - offset));
        std::memcpy(ws.h_init_rows,
                    seeds[offset].data(),
                    static_cast<size_t>(chunk_n) * 64u * sizeof(uint64_t));
        if (cudaMemcpyAsync(ws.d_init_rows, ws.h_init_rows,
                            static_cast<size_t>(chunk_n) * 64u * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, ws.stream) != cudaSuccess) {
            return false;
        }

        if (!run_gun_chunk(ws, device_plan, 2, 0ULL, 0u, dummy_sym, 0ULL, 0, 0, 0,
                           chunk_n, eff_screen_gen, eff_max_gen, max_period)) {
            return false;
        }

        std::memcpy(out_hit_flags.data() + offset, ws.h_hit_flags, chunk_n * sizeof(uint8_t));
        offset += chunk_n;
    }

    return true;
}

bool screen_guns_reaction_cuda(const GpuRulePlan& plan,
                               const std::vector<std::array<uint64_t, 64>>& seeds,
                               int screen_gen,
                               int min_period,
                               int max_period,
                               std::vector<uint8_t>& out_hit_flags,
                               int max_gen,
                               const GpuShipPeelTable* ship_table) {
    return screen_guns_reaction_cuda_ptr(
        plan, seeds.data(), seeds.size(), screen_gen, max_gen, min_period, max_period, ship_table, out_hit_flags);
}

}  // namespace golx::cuda
