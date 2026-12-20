#pragma once

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace golx {
class CompiledRule;
struct RuleSpec;
}

namespace golx::cuda {

enum class GpuRuleTier : uint8_t {
    B3S23Fast = 0,
    TotalisticBS = 1,
    IntPatch = 2,
    Robdd3Lut = 3,
    Lut512Fallback = 4,  // used when exec_ops.size() > kMaxGpuOps or exec_num_regs > kMaxGpuRegs
};

struct alignas(4) GpuLut3Op {
    uint8_t dst = 0;
    uint8_t a = 0;
    uint8_t b = 0;
    uint8_t c = 0;
    uint8_t imm8 = 0;
    uint8_t pad[3]{};
};

struct GpuRulePlan {
    static constexpr int kMaxGpuOps = 256;
    static constexpr int kMaxGpuRegs = 32;  // regs 0..8 = inputs se..nw,c; 9..31 = temps (<= 16 KiB shmem)

    GpuRuleTier tier = GpuRuleTier::Robdd3Lut;
    uint32_t birth_mask = 0;
    uint32_t surv_mask = 0;
    uint16_t num_ops = 0;
    uint8_t out_reg = 9;
    uint8_t num_regs = 10;
    uint32_t lut_words[16]{};
    GpuLut3Op ops[kMaxGpuOps]{};
};

// Rule-verified small spaceships (<= 6x6 across all phases) for sound GPU rim peeling.
struct alignas(8) GpuShipEntry {
    uint64_t bb = 0;   // row-major 8x8 bitboard: bit (y * 8 + x) for 0 <= x < w, 0 <= y < h
    uint8_t w = 0;
    uint8_t h = 0;
    int8_t dx = 0;
    int8_t dy = 0;
    uint8_t period = 0;
    uint8_t ship_class = 0;
    uint8_t pad[2]{};
};

struct GpuShipPeelTable {
    static constexpr int kMaxEntries = 144;
    static constexpr int kMaxClasses = 8;

    uint32_t num_entries = 0;
    uint32_t num_classes = 0;
    GpuShipEntry entries[kMaxEntries]{};
};

// Bitmask of rule-verified common ash patterns that can be stripped & counted directly on GPU.
// Bit 0: 2x2 block           (xs4_33)
// Bit 1: 3x1 / 1x3 blinker   (xp2_7)
// Bit 2: 4x3 / 3x4 beehive   (xs6_696)
// Bit 3: 4x4 loaf            (xs7_2596)
// Bit 4: 3x3 boat            (xs5_253)
// Bit 5: 3x3 tub             (xs6_356)
// Bit 6: 3x3 ship            (xs4_252)
// Bit 7: 4x4 pond            (xs8_6996)
struct GpuAshStripPlan {
    static constexpr int kNumShapes = 8;
    uint32_t enable_mask = 0;
};

static_assert(std::is_trivially_copyable_v<GpuLut3Op>, "GpuLut3Op must be trivially copyable");
static_assert(std::is_trivially_copyable_v<GpuRulePlan>, "GpuRulePlan must be trivially copyable");
static_assert(std::is_trivially_copyable_v<GpuShipEntry>, "GpuShipEntry must be trivially copyable");
static_assert(std::is_trivially_copyable_v<GpuShipPeelTable>, "GpuShipPeelTable must be trivially copyable");
static_assert(std::is_trivially_copyable_v<GpuAshStripPlan>, "GpuAshStripPlan must be trivially copyable");

GpuRulePlan build_gpu_rule_plan(const CompiledRule& compiled);

GpuShipPeelTable build_gpu_ship_peel_table(const CompiledRule& compiled,
                                           std::vector<std::string>* out_class_apgcodes = nullptr);

GpuAshStripPlan build_gpu_ash_strip_plan(const RuleSpec& rule,
                                         const CompiledRule& compiled,
                                         std::string out_shape_apgcodes[GpuAshStripPlan::kNumShapes]);

}  // namespace golx::cuda
