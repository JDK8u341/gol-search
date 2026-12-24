#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "golx/common/types.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"

namespace golx::cuda {

struct CudaGunCandidateHit {
    uint64_t source_index = 0;
    uint8_t reason_flags = 0;  // bit 0: active at horizon, bit 1: border_256, bit 2: core_growth
};

// Exact 256-square state and population at every generation, without any
// filtering or spaceship peeling. A touched edge invalidates the snapshot.
struct CudaGunCheckpoint {
    uint32_t rows[256][8];
    uint32_t population[257];
    uint32_t valid;
};

bool exact_gun_checkpoint_cuda(const GpuRulePlan& plan,
                               const std::vector<std::array<uint64_t, 64>>& seeds,
                               int steps, std::vector<CudaGunCheckpoint>& out);

// Prepare the reusable stream without allocating a speculative workspace.
void prepare_gun_reaction_stream();

// A translated floating core fits only if its radius-two halo is initially
// interior. A negative result certifies absence of the exact fixed-core
// predicate over the requested generations, never absence of all guns.
struct alignas(16) CudaFixedGunCore { uint32_t rows[128][4]{}; };
struct alignas(16) CudaWideFixedGunCore { uint32_t rows[256][8]{}; };
// Raw fixed-box classification: 0 = absent, 1 = possible recurrence,
// 2 = two-cell border reached before any such recurrence. Search settings
// never change this observable first-edge status.
bool possible_wide_gun_core_cuda(const GpuRulePlan&, const std::vector<CudaWideFixedGunCore>&,
                                 int min_period,int max_period,std::vector<uint8_t>& status);
int gun_probe_device();
bool possible_gun_core_cuda(const GpuRulePlan&, const std::vector<CudaFixedGunCore>&,
                            int min_period,int max_period,std::vector<uint8_t>& status);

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
    int max_gen = 0;  // 0 => fallback to screen_gen
    int min_period = 4;
    int max_period = 256;
    const std::vector<SoupSeed>* host_seeds_fallback = nullptr;
    const GpuShipPeelTable* ship_table = nullptr;
};

bool screen_guns_soup_cuda(const GpuRulePlan& plan,
                           const CudaGunSoupRequest& req,
                           std::vector<CudaGunCandidateHit>& hits);

bool screen_guns_reaction_cuda_ptr(const GpuRulePlan& plan,
                                   const std::array<uint64_t, 64>* seeds,
                                   size_t count,
                                   int screen_gen,
                                   int max_gen,
                                   int min_period,
                                   int max_period,
                                   const GpuShipPeelTable* ship_table,
                                   std::vector<uint8_t>& out_hit_flags);

bool screen_guns_reaction_cuda(const GpuRulePlan& plan,
                               const std::vector<std::array<uint64_t, 64>>& seeds,
                               int screen_gen,
                               int min_period,
                               int max_period,
                               std::vector<uint8_t>& out_hit_flags,
                               int max_gen = 0,
                               const GpuShipPeelTable* ship_table = nullptr);

#ifndef GOLX_HAS_CUDA
inline bool possible_wide_gun_core_cuda(const GpuRulePlan&, const std::vector<CudaWideFixedGunCore>&, int,int,std::vector<uint8_t>&) { return false; }
inline int gun_probe_device() { return -1; }
inline bool possible_gun_core_cuda(const GpuRulePlan&, const std::vector<CudaFixedGunCore>&, int,int,std::vector<uint8_t>&) { return false; }
inline void prepare_gun_reaction_stream() {}
inline bool exact_gun_checkpoint_cuda(const GpuRulePlan&,
                                      const std::vector<std::array<uint64_t, 64>>&,
                                      int, std::vector<CudaGunCheckpoint>&) { return false; }

inline bool screen_guns_soup_cuda(const GpuRulePlan&,
                                  const CudaGunSoupRequest&,
                                  std::vector<CudaGunCandidateHit>&) {
    return false;
}

inline bool screen_guns_reaction_cuda_ptr(const GpuRulePlan&,
                                          const std::array<uint64_t, 64>*,
                                          size_t,
                                          int,
                                          int,
                                          int,
                                          int,
                                          const GpuShipPeelTable*,
                                          std::vector<uint8_t>&) {
    return false;
}

inline bool screen_guns_reaction_cuda(const GpuRulePlan&,
                                      const std::vector<std::array<uint64_t, 64>>&,
                                      int,
                                      int,
                                      int,
                                      std::vector<uint8_t>&,
                                      int,
                                      const GpuShipPeelTable*) {
    return false;
}
#endif

}  // namespace golx::cuda
