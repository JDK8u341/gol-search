#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "golx/cuda/gpu_rule_plan.hpp"

namespace golx::cuda {

struct CudaCatalystCandidate {
    std::array<uint64_t, 64> init_rows{};
    std::array<uint64_t, 64> cat_rows{};
    std::array<uint64_t, 64> cat_halo{};
    int t_hit = 0;
    int cat_min_y = 0;
    int cat_max_y = 63;
};

struct CudaCatalystOutcome {
    uint8_t passed = 0;
    int restored_gen = -1;
};

bool eval_catalyst_batch_cuda(const GpuRulePlan& plan,
                              const std::vector<CudaCatalystCandidate>& cands,
                              int max_gen,
                              int max_restore_gen,
                              int max_width,
                              int max_height,
                              std::vector<CudaCatalystOutcome>& outcomes);

#ifndef GOLX_HAS_CUDA
inline bool eval_catalyst_batch_cuda(const GpuRulePlan&,
                                     const std::vector<CudaCatalystCandidate>&,
                                     int,
                                     int,
                                     int,
                                     int,
                                     std::vector<CudaCatalystOutcome>&) {
    return false;
}
#endif

}  // namespace golx::cuda
