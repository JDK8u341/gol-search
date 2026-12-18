#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "golx/common/types.hpp"

namespace golx::cuda {

struct CudaSoupOutcome {
    std::array<uint64_t, 64> rows{};
    std::array<uint64_t, 64> prev_rows{};
    int gen = 0;
    bool p2_stable = false;
    bool border_touched = false;
};

bool is_cuda_available();

// Evolves a batch of SoupSeeds on GPU up to `max_gen` generations on 64x64
// zero-padded grids. Returns false if CUDA is unavailable or fails.
bool eval_soups_stage_a_cuda(const std::array<uint8_t, 512>& lut,
                             const std::vector<SoupSeed>& seeds,
                             int max_gen,
                             std::vector<CudaSoupOutcome>& outcomes);

}  // namespace golx::cuda
