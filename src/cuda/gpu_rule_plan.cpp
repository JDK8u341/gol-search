#include "golx/cuda/gpu_rule_plan.hpp"

#include <cstddef>

#include "golx/rules/rule_compiler.hpp"

namespace golx::cuda {

GpuRulePlan build_gpu_rule_plan(const CompiledRule& compiled) {
    GpuRulePlan plan{};

    const auto& lut = compiled.spec().lut;
    for (int i = 0; i < 512; ++i) {
        if (lut[static_cast<size_t>(i)] != 0) {
            plan.lut_words[i >> 5] |= (1u << (i & 31));
        }
    }

    plan.birth_mask = compiled.base_birth_mask();
    plan.surv_mask = compiled.base_surv_mask();

    auto copy_exec_ops = [&](GpuRuleTier target_tier) {
        const auto& ops = compiled.exec_ops();
        const uint8_t num_regs = compiled.exec_num_regs();
        const uint8_t out_reg = compiled.exec_out_reg();
        if (ops.size() > static_cast<size_t>(GpuRulePlan::kMaxGpuOps) ||
            num_regs > static_cast<uint8_t>(GpuRulePlan::kMaxGpuRegs) ||
            out_reg >= num_regs) {
            plan.tier = GpuRuleTier::Lut512Fallback;
            plan.num_ops = 0;
            plan.out_reg = 9;
            plan.num_regs = 10;
            return;
        }
        for (size_t i = 0; i < ops.size(); ++i) {
            const TernaryLutOp& src = ops[i];
            if (src.dst >= GpuRulePlan::kMaxGpuRegs ||
                src.a >= GpuRulePlan::kMaxGpuRegs ||
                src.b >= GpuRulePlan::kMaxGpuRegs ||
                src.c >= GpuRulePlan::kMaxGpuRegs) {
                plan.tier = GpuRuleTier::Lut512Fallback;
                plan.num_ops = 0;
                plan.out_reg = 9;
                plan.num_regs = 10;
                return;
            }
            plan.ops[i] = GpuLut3Op{src.dst, src.a, src.b, src.c, src.imm8, {0, 0, 0}};
        }
        plan.tier = target_tier;
        plan.num_ops = static_cast<uint16_t>(ops.size());
        plan.out_reg = out_reg;
        plan.num_regs = num_regs;
    };

    switch (compiled.tier()) {
        case KernelTier::B3S23Fast:
            plan.tier = GpuRuleTier::B3S23Fast;
            break;
        case KernelTier::TotalisticBS:
            plan.tier = GpuRuleTier::TotalisticBS;
            break;
        case KernelTier::IntPatch:
            copy_exec_ops(GpuRuleTier::IntPatch);
            break;
        case KernelTier::Robdd3Lut:
        default:
            copy_exec_ops(GpuRuleTier::Robdd3Lut);
            break;
    }

    return plan;
}

}  // namespace golx::cuda
