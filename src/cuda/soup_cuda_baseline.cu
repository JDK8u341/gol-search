#include "golx/cuda/soup_cuda.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace golx::cuda {
namespace {

__device__ __forceinline__ uint64_t eval_lut_64_bits_baseline(const uint32_t lut_words[16],
                                                              uint64_t se, uint64_t s, uint64_t sw,
                                                              uint64_t e, uint64_t c, uint64_t w,
                                                              uint64_t ne, uint64_t n, uint64_t nw) {
    uint64_t out = 0;
    #pragma unroll 4
    for (int bit = 0; bit < 64; ++bit) {
        uint32_t idx =
            (((uint32_t)(se >> bit) & 1u) << 0) |
            (((uint32_t)(s  >> bit) & 1u) << 1) |
            (((uint32_t)(sw >> bit) & 1u) << 2) |
            (((uint32_t)(e  >> bit) & 1u) << 3) |
            (((uint32_t)(w  >> bit) & 1u) << 4) |
            (((uint32_t)(ne >> bit) & 1u) << 5) |
            (((uint32_t)(n  >> bit) & 1u) << 6) |
            (((uint32_t)(nw >> bit) & 1u) << 7) |
            (((uint32_t)(c  >> bit) & 1u) << 8);
        uint32_t res = (lut_words[idx >> 5] >> (idx & 31u)) & 1u;
        out |= (static_cast<uint64_t>(res) << bit);
    }
    return out;
}

__global__ void stage_a_warp_kernel_baseline(const uint32_t* __restrict__ d_lut_words,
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

    uint32_t lut[16];
    for (int i = 0; i < 16; ++i) lut[i] = d_lut_words[i];

    // Each lane holds 2 rows: top = lane (0..31), bot = lane + 32 (32..63)
    const uint64_t* src = d_init_rows + static_cast<size_t>(warp_id) * 64;
    uint64_t cur_t = src[lane];
    uint64_t cur_b = src[lane + 32];
    uint64_t prv_t = 0;
    uint64_t prv_b = 0;
    uint64_t p2_t = 0;
    uint64_t p2_b = 0;

    auto step_pair = [&](uint64_t in_t, uint64_t in_b, uint64_t& out_t, uint64_t& out_b) {
        const unsigned mask = 0xFFFFFFFFu;
        uint64_t up_t = __shfl_up_sync(mask, in_t, 1);
        uint64_t dn_t = __shfl_down_sync(mask, in_t, 1);
        uint64_t up_b = __shfl_up_sync(mask, in_b, 1);
        uint64_t dn_b = __shfl_down_sync(mask, in_b, 1);

        uint64_t b0 = __shfl_sync(mask, in_b, 0);
        uint64_t t31 = __shfl_sync(mask, in_t, 31);

        uint64_t tn = (lane == 0) ? 0ULL : up_t;
        uint64_t ts = (lane == 31) ? b0 : dn_t;
        uint64_t bn = (lane == 0) ? t31 : up_b;
        uint64_t bs = (lane == 31) ? 0ULL : dn_b;

        out_t = eval_lut_64_bits_baseline(lut,
                                          ts >> 1, ts, ts << 1,
                                          in_t >> 1, in_t, in_t << 1,
                                          tn >> 1, tn, tn << 1);
        out_b = eval_lut_64_bits_baseline(lut,
                                          bs >> 1, bs, bs << 1,
                                          in_b >> 1, in_b, in_b << 1,
                                          bn >> 1, bn, bn << 1);
    };

    int gen = 0;
    bool p2 = false;
    bool border = false;
    constexpr uint64_t kColBorder = 0xC000000000000003ULL;

    while (gen + 2 <= max_gen) {
        p2_t = cur_t;
        p2_b = cur_b;
        step_pair(p2_t, p2_b, prv_t, prv_b);
        step_pair(prv_t, prv_b, cur_t, cur_b);
        gen += 2;

        uint64_t both_t = cur_t | prv_t;
        uint64_t both_b = cur_b | prv_b;
        bool lane_border = ((both_t | both_b) & kColBorder) != 0 ||
                           (lane <= 1 && both_t != 0) ||
                           (lane >= 30 && both_b != 0);
        if (__any_sync(0xFFFFFFFFu, lane_border)) {
            border = true;
            break;
        }
        bool lane_diff = (cur_t != p2_t) || (cur_b != p2_b);
        if (!__any_sync(0xFFFFFFFFu, lane_diff)) {
            p2 = true;
            break;
        }
    }

    uint64_t* dst = d_out_rows + static_cast<size_t>(warp_id) * 64;
    uint64_t* dst_p = d_out_prev + static_cast<size_t>(warp_id) * 64;
    dst[lane] = cur_t;
    dst[lane + 32] = cur_b;
    dst_p[lane] = prv_t;
    dst_p[lane + 32] = prv_b;

    if (lane == 0) {
        d_out_gen[warp_id] = gen;
        d_out_flags[warp_id] = static_cast<uint8_t>((p2 ? 1 : 0) | (border ? 2 : 0));
    }
}

}  // namespace

bool eval_soups_stage_a_cuda_baseline(const std::array<uint8_t, 512>& lut,
                                      const std::vector<SoupSeed>& seeds,
                                      int max_gen,
                                      std::vector<CudaSoupOutcome>& outcomes) {
    if (!is_cuda_available()) return false;
    const int n = static_cast<int>(seeds.size());
    outcomes.resize(seeds.size());
    if (n == 0) return true;

    uint32_t h_lut_words[16]{};
    for (int i = 0; i < 512; ++i) {
        if (lut[i]) h_lut_words[i >> 5] |= (1u << (i & 31));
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
                (s.rows[y] & mask) << ox;
        }
    }

    uint32_t* d_lut = nullptr;
    uint64_t* d_init = nullptr;
    uint64_t* d_out = nullptr;
    uint64_t* d_prev = nullptr;
    int* d_gen = nullptr;
    uint8_t* d_flags = nullptr;

    auto cleanup = [&]() {
        if (d_lut) cudaFree(d_lut);
        if (d_init) cudaFree(d_init);
        if (d_out) cudaFree(d_out);
        if (d_prev) cudaFree(d_prev);
        if (d_gen) cudaFree(d_gen);
        if (d_flags) cudaFree(d_flags);
    };

    if (cudaMalloc(&d_lut, 16 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_init, static_cast<size_t>(n) * 64 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_out, static_cast<size_t>(n) * 64 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_prev, static_cast<size_t>(n) * 64 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_gen, static_cast<size_t>(n) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_flags, static_cast<size_t>(n) * sizeof(uint8_t)) != cudaSuccess) {
        cleanup();
        return false;
    }

    cudaMemcpy(d_lut, h_lut_words, 16 * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_init, h_init.data(), static_cast<size_t>(n) * 64 * sizeof(uint64_t), cudaMemcpyHostToDevice);

    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    const int blocks = (n + warps_per_block - 1) / warps_per_block;
    stage_a_warp_kernel_baseline<<<blocks, threads>>>(d_lut, d_init, d_out, d_prev, d_gen, d_flags, n, max_gen);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cleanup();
        return false;
    }

    std::vector<uint64_t> h_out(static_cast<size_t>(n) * 64);
    std::vector<uint64_t> h_prev(static_cast<size_t>(n) * 64);
    std::vector<int> h_gen(static_cast<size_t>(n));
    std::vector<uint8_t> h_flags(static_cast<size_t>(n));

    cudaMemcpy(h_out.data(), d_out, static_cast<size_t>(n) * 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_prev.data(), d_prev, static_cast<size_t>(n) * 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gen.data(), d_gen, static_cast<size_t>(n) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_flags.data(), d_flags, static_cast<size_t>(n) * sizeof(uint8_t), cudaMemcpyDeviceToHost);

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

}  // namespace golx::cuda
