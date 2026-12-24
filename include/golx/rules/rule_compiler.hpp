#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "golx/common/cpu_features.hpp"
#include "golx/common/types.hpp"
#include "golx/rules/rule_ir.hpp"

namespace golx {

struct TernaryLutOp {
    uint8_t dst = 0;
    uint8_t a = 0;
    uint8_t b = 0;
    uint8_t c = 0;
    uint8_t imm8 = 0;
};

struct TriRuleTables {
    // 262,144 entries = 2 MiB, indexed by ((may1_9 & 0x1FF) << 9) | (may0_9 & 0x1FF)
    // bit  0:      out_may1
    // bit  1:      out_may0
    // bit  2:      conflict_t1
    // bit  3:      conflict_t0
    // bits [8..16]:  force_on_t1
    // bits [17..25]: force_off_t1
    // bits [26..34]: force_on_t0
    // bits [35..43]: force_off_t0
    // bits [44..52]: bg_force_on
    // bits [53..61]: bg_force_off
    // bit  62:     bg_inconsistent
    std::vector<uint64_t> tri_ac;

    // CNF prime-implicate clauses for (y <-> lut(x_0..x_8)):
    //   prime_implicants_0: clauses forcing y=0 (k=9 is 0b01 = ~y)
    //   prime_implicants_1: clauses forcing y=1 (k=9 is 0b10 = +y)
    // Exact 20-bit literal packing for k in [0..9] (0..8 = se..nw, 9 = output):
    //   bits [2k .. 2k+1]: 0b00 = absent, 0b01 = ~x_k, 0b10 = +x_k
    std::vector<uint32_t> prime_implicants_0;
    std::vector<uint32_t> prime_implicants_1;

    bool use_tseitin_cnf() const {
        return (prime_implicants_0.size() + prime_implicants_1.size()) > 160;
    }
};

enum class KernelTier { B3S23Fast, TotalisticBS, IntPatch, Robdd3Lut };

namespace detail {

struct OrbitTable;

struct KernelPlan {
    std::shared_ptr<const OrbitTable> orbits;
    KernelTier tier = KernelTier::Robdd3Lut;
    uint32_t base_birth_mask = 0;
    uint32_t base_surv_mask = 0;

    // Compact register-allocated ops for fast L1-resident SIMD evaluation
    std::vector<TernaryLutOp> exec_ops;
    uint8_t exec_out_reg = 9;
    uint8_t exec_num_regs = 10;

    // SSA ops over full 512-entry LUT (used for Tseitin CNF in MiniCDCL)
    std::vector<TernaryLutOp> ssa_lut3_ops;
    uint8_t ssa_lut3_out_reg = 9;
};

// Fixed-size boards have zero outside the edges. The sparse variant reads
// adjacent columns directly and accepts two 34-bit rows including corners.
struct FixedKernels {
    using Board = void (*)(const uint64_t*, uint64_t*);
    using Tile = void (*)(const uint32_t*, const uint32_t*, const uint32_t*,
                          uint64_t, uint64_t, uint32_t*);
    Board board64;
    Board board128;
    Tile tile32;
    using OrbitBoard = void (*)(const OrbitTable&, const uint64_t*, uint64_t*);
    OrbitBoard orbit64;
    OrbitBoard orbit128;
    using OrbitTile = void (*)(const OrbitTable&, const uint32_t*, const uint32_t*, const uint32_t*,
                               uint64_t, uint64_t, uint32_t*);
    OrbitTile orbit_tile32;
};

extern const FixedKernels life_avx512;
extern const FixedKernels life_avx2;

// Updates the next phase only when it differs. Packed result: bits 0..7
// changed halo neighbours, bit 8 changed, bits 9..19 new live population.
uint32_t life_tile32_commit_avx512(const uint32_t* west, const uint32_t* center,
                                   const uint32_t* east, uint64_t top,
                                   uint64_t bottom, uint32_t* next);

inline bool supports_avx512_kernels(const CpuFeatures& cpu) {
    return cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl && cpu.bmi2;
}

inline const FixedKernels* fixed_kernels(const CpuFeatures& cpu) {
    if (supports_avx512_kernels(cpu)) return &life_avx512;
    if (cpu.avx2 && cpu.bmi2) return &life_avx2;
    return nullptr;
}

void step_8x64_avx512_impl(const KernelPlan& plan, const uint64_t* in_soa_rows_64x8,
                           uint64_t* out_soa_rows_64x8);
void step_tile32x32_avx512_impl(const KernelPlan& plan, const uint64_t in_halo_34rows[34],
                                uint32_t out_rows[32]);

void step_4x64_avx2_impl(const KernelPlan& plan, const uint64_t* in_soa_rows_64x4,
                         uint64_t* out_soa_rows_64x4);
void step_tile32x32_avx2_impl(const KernelPlan& plan, const uint64_t in_halo_34rows[34],
                              uint32_t out_rows[32]);

void step_64x64_scalar_impl(const KernelPlan& plan, const uint64_t in_rows[64],
                            uint64_t out_rows[64]);
void step_tile32x32_scalar_impl(const KernelPlan& plan, const uint64_t in_halo_34rows[34],
                                uint32_t out_rows[32]);

}  // namespace detail

class CompiledRule {
public:
    explicit CompiledRule(const RuleSpec& spec, const CpuFeatures& cpu = detect_cpu_features());

    KernelTier tier() const { return plan_.tier; }
    const RuleSpec& spec() const { return spec_; }
    const CpuFeatures& cpu() const { return cpu_; }

    const TriRuleTables& tri_tables() const;
    const detail::OrbitTable* orbit_table() const { return plan_.orbits.get(); }

    // Additional read-only accessors for Tseitin CNF, GPU rule plan & inspection
    const std::vector<TernaryLutOp>& exec_ops() const { return plan_.exec_ops; }
    uint8_t exec_out_reg() const { return plan_.exec_out_reg; }
    uint8_t exec_num_regs() const { return plan_.exec_num_regs; }
    const std::vector<TernaryLutOp>& lut3_ops() const { return plan_.ssa_lut3_ops; }
    uint8_t lut3_out_reg() const { return plan_.ssa_lut3_out_reg; }
    uint32_t base_birth_mask() const { return plan_.base_birth_mask; }
    uint32_t base_surv_mask() const { return plan_.base_surv_mask; }

    void step_8x64_avx512(const uint64_t* in_soa_rows_64x8, uint64_t* out_soa_rows_64x8) const;
    void step_4x64_avx2(const uint64_t* in_soa_rows_64x4, uint64_t* out_soa_rows_64x4) const;
    void step_64x64(const uint64_t in_rows[64], uint64_t out_rows[64]) const;
    void step_64x64_scalar(const uint64_t in_rows[64], uint64_t out_rows[64]) const;
    void step_tile32x32(const uint64_t in_halo_34rows[34], uint32_t out_rows[32]) const;

private:
    struct LazyTriState {
        std::once_flag once;
        TriRuleTables tables;
    };

    RuleSpec spec_;
    CpuFeatures cpu_;
    detail::KernelPlan plan_;
    std::shared_ptr<LazyTriState> tri_state_;
};

}  // namespace golx
