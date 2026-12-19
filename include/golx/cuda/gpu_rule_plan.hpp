#pragma once

#include <cstdint>
#include <type_traits>

namespace golx {
class CompiledRule;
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

static_assert(std::is_trivially_copyable_v<GpuLut3Op>, "GpuLut3Op must be trivially copyable");
static_assert(std::is_trivially_copyable_v<GpuRulePlan>, "GpuRulePlan must be trivially copyable");

GpuRulePlan build_gpu_rule_plan(const CompiledRule& compiled);

}  // namespace golx::cuda
