#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "golx/common/types.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"

namespace golx::cuda {

struct CudaSoupOutcome {
    std::array<uint64_t, 64> rows{};
    std::array<uint64_t, 64> prev_rows{};
    int gen = 0;
    bool p2_stable = false;
    bool border_touched = false;
};

enum GpuSoupResultFlag : uint32_t {
    GPU_SOUP_EMPTY_64        = 1u << 0,
    GPU_SOUP_STABLE_64       = 1u << 1,
    GPU_SOUP_MAXGEN_64       = 1u << 2,
    GPU_SOUP_PROMOTE_CPU_64  = 1u << 3,
    GPU_SOUP_STABLE_128      = 1u << 4,
    GPU_SOUP_MAXGEN_128      = 1u << 5,
    GPU_SOUP_PROMOTE_CPU_128 = 1u << 6,
    GPU_SOUP_ODD_PHASE       = 1u << 7,
};

struct GpuSoupResultItem {
    uint64_t soup_idx = 0;
    uint32_t flags = 0;
    int32_t gen = 0;
    int32_t min_y = 0;
    int32_t max_y = 0;
    bool is_128 = false;
    std::array<uint64_t, 64> rows_64{};
    std::array<uint64_t, 64> prev_64{};
    // 128x128 row layout: 2 uint64_t per row (even index = cols 0..63, odd index = cols 64..127)
    std::array<uint64_t, 256> rows_128{};
    std::array<uint64_t, 256> prev_128{};
};

struct GpuSoupBatchConfig {
    uint64_t total_soups = 0;
    std::string seed_prefix;
    std::string symmetry = "C1";
    bool use_hashsoup = true;
    uint64_t prng_seed_hash = 0;
    int eff_stage_a_max = 256;
    int max_gen = 25000;
    int stage_b_max_delta = 768;
    uint64_t sample_count = 0;
    uint32_t batch_size = 16384;
};

using GpuSoupChunkCallback = std::function<void(
    const std::vector<GpuSoupResultItem>& items,
    uint64_t empty_stage_a_count,
    uint64_t empty_stage_b_count)>;

using GpuSoupHostSeedFn = std::function<void(
    uint64_t start_idx,
    uint32_t count,
    std::vector<SoupSeed>& out_seeds)>;

bool is_cuda_available();

// Evolves a batch of SoupSeeds on GPU up to `max_gen` generations on 64x64
// zero-padded grids. Returns false if CUDA is unavailable or fails.
bool eval_soups_stage_a_cuda(const std::array<uint8_t, 512>& lut,
                             const std::vector<SoupSeed>& seeds,
                             int max_gen,
                             std::vector<CudaSoupOutcome>& outcomes);

// Preserved baseline CUDA prototype (unoptimized 64-bit LUT loop) for benchmarks.
bool eval_soups_stage_a_cuda_baseline(const std::array<uint8_t, 512>& lut,
                                      const std::vector<SoupSeed>& seeds,
                                      int max_gen,
                                      std::vector<CudaSoupOutcome>& outcomes);

// High-throughput double-buffered GPU Seed Gen + Stage A (64x64) + Stage B (128x128)
// pipeline overlapped with host CPU Stage B/C callback execution.
bool eval_soups_pipeline_cuda(const GpuRulePlan& plan,
                              const GpuSoupBatchConfig& cfg,
                              const GpuSoupChunkCallback& on_chunk_ready,
                              const GpuSoupHostSeedFn& host_seed_fallback = {});

// Test seam: evaluates all 512 3x3 neighborhood masks on GPU for `plan`.
bool eval_lut_masks_cuda(const GpuRulePlan& plan, uint8_t out_512[512]);

// Test seam: computes a batch of `hashsoup` seeds on GPU.
bool hashsoup_batch_cuda(const std::string& prefix,
                         const std::string& symmetry,
                         uint64_t start_idx,
                         uint32_t count,
                         std::vector<SoupSeed>& out_seeds);

#ifndef GOLX_HAS_CUDA
inline bool is_cuda_available() {
    return false;
}

inline bool eval_soups_stage_a_cuda(const std::array<uint8_t, 512>&,
                                    const std::vector<SoupSeed>&,
                                    int,
                                    std::vector<CudaSoupOutcome>&) {
    return false;
}

inline bool eval_soups_stage_a_cuda_baseline(const std::array<uint8_t, 512>&,
                                             const std::vector<SoupSeed>&,
                                             int,
                                             std::vector<CudaSoupOutcome>&) {
    return false;
}

inline bool eval_soups_pipeline_cuda(const GpuRulePlan&,
                                     const GpuSoupBatchConfig&,
                                     const GpuSoupChunkCallback&,
                                     const GpuSoupHostSeedFn&) {
    return false;
}

inline bool eval_lut_masks_cuda(const GpuRulePlan&, uint8_t[512]) {
    return false;
}

inline bool hashsoup_batch_cuda(const std::string&,
                                const std::string&,
                                uint64_t,
                                uint32_t,
                                std::vector<SoupSeed>&) {
    return false;
}
#endif

}  // namespace golx::cuda
