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
    GPU_SOUP_STABLE_256      = 1u << 8,
    GPU_SOUP_MAXGEN_256      = 1u << 9,
    GPU_SOUP_PROMOTE_CPU_256 = 1u << 10,
    GPU_SOUP_PERIODIC_GT2    = 1u << 11,
    GPU_SOUP_STABLE_512      = 1u << 12,
    GPU_SOUP_MAXGEN_512      = 1u << 13,
    GPU_SOUP_PROMOTE_CPU_512 = 1u << 14,
    GPU_SOUP_SPARSE48_SNAPSHOT = 1u << 15,
};

struct alignas(4) GpuExportedShip {
    int16_t x0 = 0;
    int16_t y0 = 0;
    int8_t dx = 0;
    int8_t dy = 0;
    uint8_t period = 4;
    uint8_t ship_class = 0;
    int32_t gen_peeled = 0;
};

struct alignas(8) GpuSoupCompactHeader {
    uint32_t local_idx = 0;
    uint32_t flags = 0;
    int32_t gen = 0;
    int32_t min_y = 0;
    int32_t max_y = -1;
    uint32_t payload_off = 0;  // unit: uint64_t for 64x64, uint64_t*2 for 128x128, uint64_t*4 for 256x256, uint64_t*8 for 512x512
    uint32_t peeled_off = 0;
    uint32_t peeled_cnt = 0;
};

// Opaque, immutable optional native continuation. A failed/unavailable reply leaves
// the ordinary compact header and source planes authoritative for that individual soup.
struct GpuProducedPrefix { unsigned view_count=0; const void*header=nullptr; const uint32_t*words=nullptr; };
using GpuPrefixRead=bool(*)(void*,unsigned,const GpuSoupCompactHeader&,GpuProducedPrefix&);

// Zero-copy view into pinned host memory for parallel multi-threaded CPU consumption.
// Optional exact native Tile48 checkpoint. kind 1/2 = fixed phase/limit;
// 3/4 = population-triggered/forced verification (not a terminal assertion).
struct GpuSparse48Snapshot {
    enum : uint32_t { capacity=256 };
    uint32_t kind, n;
    int32_t at;
    uint32_t cell[capacity]; // signed biased 15-bit x/y; bit 30: original Tile48 active
};
struct GpuSoupChunkView {
    uint64_t base_soup_idx = 0;

    uint32_t n_a_items = 0;
    const GpuSoupCompactHeader* a_headers = nullptr;
    const uint64_t* a_payload = nullptr;  // 1 uint64_t per row; if PROMOTE_CPU_64, followed by prev rows

    uint32_t n_b_items = 0;
    const GpuSoupCompactHeader* b_headers = nullptr;
    const uint64_t* b_payload = nullptr;  // 2 uint64_t per row; if PROMOTE_CPU_128, followed by prev rows

    uint32_t n_b2_items = 0;
    const GpuSoupCompactHeader* b2_headers = nullptr;
    const uint64_t* b2_payload = nullptr;  // 4 uint64_t per row; if PROMOTE_CPU_256, followed by prev rows

    uint32_t n_b3_items = 0;
    const GpuSoupCompactHeader* b3_headers = nullptr;
    const uint64_t* b3_payload = nullptr;  // 8 uint64_t per row; if PROMOTE_CPU_512, followed by prev rows

    uint32_t n_peeled_ships = 0;
    const GpuExportedShip* peeled_ships = nullptr;

    uint64_t empty_stage_a = 0;
    uint64_t empty_maxgen_a = 0;
    uint64_t empty_stage_b = 0;

    uint64_t ash_counts[GpuAshStripPlan::kNumShapes]{};
    uint64_t ship_counts[GpuShipPeelTable::kMaxClasses]{};
    uint32_t n_sparse48=0;
    const GpuSparse48Snapshot* sparse48=nullptr;

    // Appended to retain the existing positional field order.
    void* prefix_context=nullptr; GpuPrefixRead read_prefix=nullptr;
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
    bool native_sparse48_checkpoints=false;
    uint64_t total_soups = 0;
    std::string seed_prefix;
    std::string symmetry = "C1";
    bool use_hashsoup = true;
    uint64_t prng_seed_hash = 0;
    int eff_stage_a_max = 256;
    int max_gen = 25000;
    int stage_b_max_delta = 2560;
    uint64_t sample_count = 0;
    uint32_t batch_size = 16384;
    GpuAshStripPlan ash_strip{};
    const GpuShipPeelTable* ship_table = nullptr;
    bool enable_stage_b2_256 = true;
    bool enable_stage_b3_512 = false;
    bool allow_stage_b_odd_phase = false;
    bool enable_producer_prefix=false, prefix_allow=false, prefix_peel=false, prefix_wake=false;
};

using GpuSoupChunkCallback = std::function<void(
    const std::vector<GpuSoupResultItem>& items,
    uint64_t empty_stage_a_count,
    uint64_t empty_stage_b_count)>;

using GpuSoupViewCallback = std::function<void(const GpuSoupChunkView& view)>;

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

// High-throughput zero-copy double-buffered GPU Seed Gen + Stage A (64x64 + ash strip)
// + Stage B (128x128 + ship peel + ash strip) + Stage B2 (256x256 + ash strip) pipeline.
bool eval_soups_pipeline_view_cuda(const GpuRulePlan& plan,
                                   const GpuSoupBatchConfig& cfg,
                                   const GpuSoupViewCallback& on_chunk_view,
                                   const GpuSoupHostSeedFn& host_seed_fallback = {});

// Backward-compatible wrapper unpacking into std::vector<GpuSoupResultItem>.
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

// Exact GPU ash-component period/pathological batch screener (64^2 -> 256^2 -> 512^2).
// Sets out_pathological[i] = 1 iff candidate i is mathematically proven PATHOLOGICAL
// (died out or ran full max_period without border touch, gen0 translation match, or zz_LINEAR).
bool screen_ash_periods_cuda(const GpuRulePlan& plan,
                             int max_period,
                             const std::vector<const Pattern2D*>& cands,
                             std::vector<uint8_t>& out_pathological);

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

inline bool eval_soups_pipeline_view_cuda(const GpuRulePlan&,
                                          const GpuSoupBatchConfig&,
                                          const GpuSoupViewCallback&,
                                          const GpuSoupHostSeedFn&) {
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

inline bool screen_ash_periods_cuda(const GpuRulePlan&,
                                    int,
                                    const std::vector<const Pattern2D*>&,
                                    std::vector<uint8_t>&) {
    return false;
}
#endif

}  // namespace golx::cuda
