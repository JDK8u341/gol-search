#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "golx/common/types.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"

namespace golx::cuda {

struct CudaGunCandidateHit {
    uint64_t source_index = 0;
    uint8_t reason_flags = 0;  // bit 0: active at screen_gen, bit 1: border_128, bit 2: core_growth
};

struct CudaGunSoupRequest {
    uint64_t start_idx = 0;
    uint32_t count = 0;
    std::string seed_prefix;
    std::string symmetry = "C1";
    bool use_hashsoup = true;
    uint64_t prng_seed_hash = 0;
    int width = 16;
    int height = 16;
    int density_pct = 50;
    int screen_gen = 512;
    int min_period = 4;
    int max_period = 256;
    const std::vector<SoupSeed>* host_seeds_fallback = nullptr;
};

bool screen_guns_soup_cuda(const GpuRulePlan& plan,
                           const CudaGunSoupRequest& req,
                           std::vector<CudaGunCandidateHit>& hits);

bool screen_guns_reaction_cuda(const GpuRulePlan& plan,
                               const std::vector<std::array<uint64_t, 64>>& seeds,
                               int screen_gen,
                               int min_period,
                               int max_period,
                               std::vector<uint8_t>& out_hit_flags);

#ifndef GOLX_HAS_CUDA
inline bool screen_guns_soup_cuda(const GpuRulePlan&,
                                  const CudaGunSoupRequest&,
                                  std::vector<CudaGunCandidateHit>&) {
    return false;
}

inline bool screen_guns_reaction_cuda(const GpuRulePlan&,
                                      const std::vector<std::array<uint64_t, 64>>&,
                                      int,
                                      int,
                                      int,
                                      std::vector<uint8_t>&) {
    return false;
}
#endif

}  // namespace golx::cuda
