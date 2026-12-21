#include "golx/cuda/catalyst_cuda.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "golx/cuda/soup_cuda.hpp"
#include "gpu_kernels_common.cuh"

namespace golx::cuda {
namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;  // 128

struct DeviceCatalystCand {
    uint64_t init_rows[64];
    uint64_t cat_rows[64];
    uint64_t cat_halo[64];
    int t_hit;
    int cat_min_y;
    int cat_max_y;
};

__global__ void catalyst_warp_kernel(const detail::DeviceRulePlan* __restrict__ d_plan,
                                     const DeviceCatalystCand* __restrict__ d_cands,
                                     CudaCatalystOutcome* __restrict__ d_outcomes,
                                     int num_cands,
                                     int max_gen,
                                     int max_restore_gen,
                                     int max_width,
                                     int max_height) {
    __shared__ uint32_t s_regs[GpuRulePlan::kMaxGpuRegs][128];
    __shared__ detail::DeviceRulePlan s_plan;

    static_assert(sizeof(detail::DeviceRulePlan) % sizeof(uint32_t) == 0,
                  "GpuRulePlan size must be a multiple of 4 bytes");
    const uint32_t* plan_u32 = reinterpret_cast<const uint32_t*>(d_plan);
    uint32_t* s_plan_u32 = reinterpret_cast<uint32_t*>(&s_plan);
    constexpr uint32_t kPlanWords = static_cast<uint32_t>(sizeof(detail::DeviceRulePlan) / sizeof(uint32_t));
    for (uint32_t idx = threadIdx.x; idx < kPlanWords; idx += kThreadsPerBlock) {
        s_plan_u32[idx] = plan_u32[idx];
    }
    __syncthreads();

    const uint32_t tid = threadIdx.x;
    const int warp_in_block = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int cand_id = blockIdx.x * kWarpsPerBlock + warp_in_block;
    if (cand_id >= num_cands) return;

    const DeviceCatalystCand& cand = d_cands[cand_id];
    const uint64_t init_t64 = cand.init_rows[lane];
    const uint64_t init_b64 = cand.init_rows[lane + 32];
    const uint64_t cat_t64 = cand.cat_rows[lane];
    const uint64_t cat_b64 = cand.cat_rows[lane + 32];
    const uint64_t halo_t64 = cand.cat_halo[lane];
    const uint64_t halo_b64 = cand.cat_halo[lane + 32];

    uint2 cur_t = make_uint2(static_cast<uint32_t>(init_t64), static_cast<uint32_t>(init_t64 >> 32));
    uint2 cur_b = make_uint2(static_cast<uint32_t>(init_b64), static_cast<uint32_t>(init_b64 >> 32));
    const uint2 cat_t = make_uint2(static_cast<uint32_t>(cat_t64), static_cast<uint32_t>(cat_t64 >> 32));
    const uint2 cat_b = make_uint2(static_cast<uint32_t>(cat_b64), static_cast<uint32_t>(cat_b64 >> 32));
    const uint2 halo_t = make_uint2(static_cast<uint32_t>(halo_t64), static_cast<uint32_t>(halo_t64 >> 32));
    const uint2 halo_b = make_uint2(static_cast<uint32_t>(halo_b64), static_cast<uint32_t>(halo_b64 >> 32));

    const int t_hit = cand.t_hit;
    const int cat_min_y = (cand.cat_min_y < 0) ? 0 : ((cand.cat_min_y > 63) ? 63 : cand.cat_min_y);
    const int cat_max_y = (cand.cat_max_y < 0) ? 0 : ((cand.cat_max_y > 63) ? 63 : cand.cat_max_y);

    uint2 prev_t = make_uint2(0u, 0u);
    uint2 prev_b = make_uint2(0u, 0u);
    uint2 prev2_t = make_uint2(0u, 0u);
    uint2 prev2_b = make_uint2(0u, 0u);

    bool touched_cat = false;
    int restored_g = -1;
    bool settled = false;
    bool pruned = false;

    const bool check_bbox = (max_width > 0 && max_height > 0);
    const int bbox_lim_w = (max_width > 32) ? max_width : 32;
    const int bbox_lim_h = (max_height > 32) ? max_height : 32;

    constexpr unsigned kWarpMask = 0xFFFFFFFFu;
    constexpr uint32_t kColBorderLo = 0x00000003u;
    constexpr uint32_t kColBorderHi = 0xC0000000u;

    for (int g = t_hit + 1; g <= max_gen; ++g) {
        prev2_t = prev_t;
        prev2_b = prev_b;
        prev_t = cur_t;
        prev_b = cur_b;

        const uint32_t up_tx = __shfl_up_sync(kWarpMask, prev_t.x, 1);
        const uint32_t up_ty = __shfl_up_sync(kWarpMask, prev_t.y, 1);
        const uint32_t dn_tx = __shfl_down_sync(kWarpMask, prev_t.x, 1);
        const uint32_t dn_ty = __shfl_down_sync(kWarpMask, prev_t.y, 1);

        const uint32_t up_bx = __shfl_up_sync(kWarpMask, prev_b.x, 1);
        const uint32_t up_by = __shfl_up_sync(kWarpMask, prev_b.y, 1);
        const uint32_t dn_bx = __shfl_down_sync(kWarpMask, prev_b.x, 1);
        const uint32_t dn_by = __shfl_down_sync(kWarpMask, prev_b.y, 1);

        const uint32_t b0_x = __shfl_sync(kWarpMask, prev_b.x, 0);
        const uint32_t b0_y = __shfl_sync(kWarpMask, prev_b.y, 0);
        const uint32_t t31_x = __shfl_sync(kWarpMask, prev_t.x, 31);
        const uint32_t t31_y = __shfl_sync(kWarpMask, prev_t.y, 31);

        const uint2 tn = (lane == 0) ? make_uint2(0u, 0u) : make_uint2(up_tx, up_ty);
        const uint2 ts = (lane == 31) ? make_uint2(b0_x, b0_y) : make_uint2(dn_tx, dn_ty);
        const uint2 bn = (lane == 0) ? make_uint2(t31_x, t31_y) : make_uint2(up_bx, up_by);
        const uint2 bs = (lane == 31) ? make_uint2(0u, 0u) : make_uint2(dn_bx, dn_by);

        cur_t = detail::eval_rule_row64(s_plan, s_regs, tid, tn, prev_t, ts);
        cur_b = detail::eval_rule_row64(s_plan, s_regs, tid, bn, prev_b, bs);

        const bool row_nz_t = (cur_t.x | cur_t.y) != 0u;
        const bool row_nz_b = (cur_b.x | cur_b.y) != 0u;
        const bool lane_border =
            ((cur_t.x | cur_b.x) & kColBorderLo) != 0u ||
            ((cur_t.y | cur_b.y) & kColBorderHi) != 0u ||
            (lane <= 1 && row_nz_t) ||
            (lane >= 30 && row_nz_b);
        if (__any_sync(kWarpMask, lane_border)) {
            pruned = true;
            break;
        }

        if (check_bbox) {
            const uint32_t nz_t_mask = __ballot_sync(kWarpMask, row_nz_t);
            const uint32_t nz_b_mask = __ballot_sync(kWarpMask, row_nz_b);
            if ((nz_t_mask | nz_b_mask) != 0u) {
                const int miny = (nz_t_mask != 0u)
                                     ? (__ffs(static_cast<int>(nz_t_mask)) - 1)
                                     : (32 + __ffs(static_cast<int>(nz_b_mask)) - 1);
                const int maxy = (nz_b_mask != 0u)
                                     ? (63 - __clz(static_cast<int>(nz_b_mask)))
                                     : (31 - __clz(static_cast<int>(nz_t_mask)));
                const int bh = maxy - miny + 1;

                uint32_t all_x = cur_t.x | cur_b.x;
                uint32_t all_y = cur_t.y | cur_b.y;
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    all_x |= __shfl_xor_sync(kWarpMask, all_x, off);
                    all_y |= __shfl_xor_sync(kWarpMask, all_y, off);
                }
                const int minx = (all_x != 0u)
                                     ? (__ffs(static_cast<int>(all_x)) - 1)
                                     : (32 + __ffs(static_cast<int>(all_y)) - 1);
                const int maxx = (all_y != 0u)
                                     ? (63 - __clz(static_cast<int>(all_y)))
                                     : (31 - __clz(static_cast<int>(all_x)));
                const int bw = maxx - minx + 1;
                if (bw > bbox_lim_w || bh > bbox_lim_h) {
                    pruned = true;
                    break;
                }
            }
        }

        bool lane_not_exact = false;
        bool lane_disturbed = false;
        if (lane >= cat_min_y && lane <= cat_max_y) {
            const uint32_t dx = cur_t.x ^ cat_t.x;
            const uint32_t dy = cur_t.y ^ cat_t.y;
            if (((dx & halo_t.x) | (dy & halo_t.y)) != 0u) {
                lane_not_exact = true;
                if (((dx & cat_t.x) | (dy & cat_t.y)) != 0u) {
                    lane_disturbed = true;
                }
            }
        }
        const int row_b = lane + 32;
        if (row_b >= cat_min_y && row_b <= cat_max_y) {
            const uint32_t dx = cur_b.x ^ cat_b.x;
            const uint32_t dy = cur_b.y ^ cat_b.y;
            if (((dx & halo_b.x) | (dy & halo_b.y)) != 0u) {
                lane_not_exact = true;
                if (((dx & cat_b.x) | (dy & cat_b.y)) != 0u) {
                    lane_disturbed = true;
                }
            }
        }

        const bool cat_exact_isolated = !__any_sync(kWarpMask, lane_not_exact);
        if (__any_sync(kWarpMask, lane_disturbed)) {
            touched_cat = true;
        }

        if (g <= max_restore_gen && cat_exact_isolated && (touched_cat || g > t_hit + 1)) {
            restored_g = g;
        }

        const bool diff_prev =
            (cur_t.x != prev_t.x) || (cur_t.y != prev_t.y) ||
            (cur_b.x != prev_b.x) || (cur_b.y != prev_b.y);
        const bool diff_prev2 =
            (cur_t.x != prev2_t.x) || (cur_t.y != prev2_t.y) ||
            (cur_b.x != prev2_b.x) || (cur_b.y != prev2_b.y);
        if (restored_g > 0 &&
            (!__any_sync(kWarpMask, diff_prev) || !__any_sync(kWarpMask, diff_prev2))) {
            settled = true;
            break;
        }
    }

    if (lane == 0) {
        CudaCatalystOutcome out{};
        if (!pruned && restored_g > 0 && (settled || restored_g <= max_restore_gen)) {
            out.passed = 1;
            out.restored_gen = restored_g;
        }
        d_outcomes[cand_id] = out;
    }
}

}  // namespace

bool eval_catalyst_batch_cuda(const GpuRulePlan& plan,
                              const std::vector<CudaCatalystCandidate>& cands,
                              int max_gen,
                              int max_restore_gen,
                              int max_width,
                              int max_height,
                              std::vector<CudaCatalystOutcome>& outcomes) {
    if (!is_cuda_available()) return false;
    outcomes.assign(cands.size(), CudaCatalystOutcome{});
    if (cands.empty()) return true;

    constexpr size_t kMaxChunk = 32768;
    const size_t alloc_cands = std::min(cands.size(), kMaxChunk);

    std::vector<DeviceCatalystCand> h_cands(alloc_cands);

    detail::DeviceRulePlan* d_plan = nullptr;
    DeviceCatalystCand* d_cands = nullptr;
    CudaCatalystOutcome* d_outcomes = nullptr;

    auto cleanup = [&]() {
        if (d_plan) cudaFree(d_plan);
        if (d_cands) cudaFree(d_cands);
        if (d_outcomes) cudaFree(d_outcomes);
    };

    if (cudaMalloc(&d_plan, sizeof(detail::DeviceRulePlan)) != cudaSuccess ||
        cudaMalloc(&d_cands, alloc_cands * sizeof(DeviceCatalystCand)) != cudaSuccess ||
        cudaMalloc(&d_outcomes, alloc_cands * sizeof(CudaCatalystOutcome)) != cudaSuccess) {
        cleanup();
        return false;
    }

    const auto device_plan = detail::make_device_plan(plan);
    if (cudaMemcpy(d_plan, &device_plan, sizeof(detail::DeviceRulePlan), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return false;
    }

    for (size_t base = 0; base < cands.size(); base += kMaxChunk) {
        const size_t count = std::min(kMaxChunk, cands.size() - base);
        for (size_t k = 0; k < count; ++k) {
            const CudaCatalystCandidate& src = cands[base + k];
            DeviceCatalystCand& dst = h_cands[k];
            std::memcpy(dst.init_rows, src.init_rows.data(), sizeof(dst.init_rows));
            std::memcpy(dst.cat_rows, src.cat_rows.data(), sizeof(dst.cat_rows));
            std::memcpy(dst.cat_halo, src.cat_halo.data(), sizeof(dst.cat_halo));
            dst.t_hit = src.t_hit;
            dst.cat_min_y = src.cat_min_y;
            dst.cat_max_y = src.cat_max_y;
        }
        if (cudaMemcpy(d_cands, h_cands.data(),
                       count * sizeof(DeviceCatalystCand),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup();
            return false;
        }

        const int n = static_cast<int>(count);
        const int blocks = (n + kWarpsPerBlock - 1) / kWarpsPerBlock;
        catalyst_warp_kernel<<<blocks, kThreadsPerBlock>>>(
            d_plan, d_cands, d_outcomes, n, max_gen, max_restore_gen, max_width, max_height);
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            cleanup();
            return false;
        }

        if (cudaMemcpy(outcomes.data() + base, d_outcomes,
                       count * sizeof(CudaCatalystOutcome),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cleanup();
            return false;
        }
    }

    cleanup();
    return true;
}

}  // namespace golx::cuda
