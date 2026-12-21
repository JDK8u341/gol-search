#include "golx/rules/rule_compiler.hpp"
#include "isotropic.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace golx {
namespace {

struct BddNode {
    uint8_t var = 0;
    uint32_t lo = 0;
    uint32_t hi = 0;
    uint16_t support = 0;
};

struct BddBuilder {
    std::array<uint8_t, 512> lut{};
    std::array<uint8_t, 9> order{};
    std::vector<BddNode> nodes;
    std::unordered_map<uint64_t, uint32_t> uniq;

    BddBuilder(const std::array<uint8_t, 512>& l, const std::array<uint8_t, 9>& ord)
        : lut(l), order(ord) {
        nodes.push_back(BddNode{0, 0, 0, 0});  // 0 = FALSE
        nodes.push_back(BddNode{0, 1, 1, 0});  // 1 = TRUE
    }

    uint32_t make_node(uint8_t var, uint32_t lo, uint32_t hi) {
        if (lo == hi) return lo;
        uint64_t key = (static_cast<uint64_t>(var) << 56) |
                       (static_cast<uint64_t>(lo) << 28) |
                       static_cast<uint64_t>(hi);
        auto it = uniq.find(key);
        if (it != uniq.end()) return it->second;
        uint32_t id = static_cast<uint32_t>(nodes.size());
        uint16_t sup = static_cast<uint16_t>((1u << var) | nodes[lo].support | nodes[hi].support);
        nodes.push_back(BddNode{var, lo, hi, sup});
        uniq.emplace(key, id);
        return id;
    }

    uint32_t build(int level, uint16_t val_mask) {
        if (level == 9) {
            return lut[val_mask & 0x1FFu] ? 1u : 0u;
        }
        uint8_t v = order[static_cast<size_t>(level)];
        uint32_t lo = build(level + 1, val_mask);
        uint32_t hi = build(level + 1, static_cast<uint16_t>(val_mask | (1u << v)));
        return make_node(v, lo, hi);
    }

    uint8_t eval(uint32_t u, uint16_t vals) const {
        while (u >= 2) {
            const BddNode& n = nodes[u];
            u = ((vals >> n.var) & 1u) ? n.hi : n.lo;
        }
        return static_cast<uint8_t>(u);
    }
};

struct Lut3Compiler {
    const BddBuilder& bdd;
    std::vector<int> reg_of;
    std::vector<TernaryLutOp> ops;
    uint8_t next_reg = 9;

    explicit Lut3Compiler(const BddBuilder& b)
        : bdd(b), reg_of(b.nodes.size(), -1) {}

    bool is_primary_var_node(uint32_t u, uint8_t& var_out) const {
        if (u < 2) return false;
        const BddNode& n = bdd.nodes[u];
        if (n.lo == 0 && n.hi == 1) {
            var_out = n.var;
            return true;
        }
        return false;
    }

    uint8_t emit_node(uint32_t u) {
        if (u < 2) {
            uint8_t dst = next_reg++;
            ops.push_back(TernaryLutOp{dst, 0, 0, 0, static_cast<uint8_t>(u ? 0xFF : 0x00)});
            return dst;
        }
        if (reg_of[u] >= 0) {
            return static_cast<uint8_t>(reg_of[u]);
        }

        const BddNode& n = bdd.nodes[u];
        if (n.lo == 0 && n.hi == 1) {
            return n.var;  // Primary input register 0..8
        }

        uint16_t sup = n.support;
        if (std::popcount(static_cast<unsigned>(sup)) <= 3) {
            uint8_t vars[3]{0, 0, 0};
            int cnt = 0;
            for (uint8_t k = 0; k < 9 && cnt < 3; ++k) {
                if ((sup >> k) & 1u) vars[cnt++] = k;
            }
            // Pad unused slots with variables NOT in sup
            for (int s = cnt; s < 3; ++s) {
                for (uint8_t cand = 0; cand < 9; ++cand) {
                    if (!((sup >> cand) & 1u) &&
                        (s == 0 || cand != vars[0]) &&
                        (s <= 1 || cand != vars[1])) {
                        vars[s] = cand;
                        break;
                    }
                }
            }
            uint8_t imm8 = 0;
            for (int idx = 0; idx < 8; ++idx) {
                uint16_t vals = 0;
                if (idx & 4) vals |= static_cast<uint16_t>(1u << vars[0]);
                if (idx & 2) vals |= static_cast<uint16_t>(1u << vars[1]);
                if (idx & 1) vals |= static_cast<uint16_t>(1u << vars[2]);
                if (bdd.eval(u, vals)) {
                    imm8 |= static_cast<uint8_t>(1u << idx);
                }
            }
            uint8_t dst = next_reg++;
            ops.push_back(TernaryLutOp{dst, vars[0], vars[1], vars[2], imm8});
            reg_of[u] = dst;
            return dst;
        }

        // Collapse 1-level child with constant sibling into single 3-LUT if possible
        if (n.lo <= 1 && n.hi >= 2 && reg_of[n.hi] < 0) {
            const BddNode& nh = bdd.nodes[n.hi];
            if (nh.lo <= 1 || nh.hi <= 1) {
                uint32_t child = (nh.lo <= 1) ? nh.hi : nh.lo;
                uint8_t r_child = emit_node(child);
                uint8_t imm8 = 0;
                for (int idx = 0; idx < 8; ++idx) {
                    uint8_t va = (idx >> 2) & 1;
                    uint8_t vb = (idx >> 1) & 1;
                    uint8_t vc = idx & 1;
                    uint8_t out_bit = 0;
                    if (va == 0) {
                        out_bit = static_cast<uint8_t>(n.lo);
                    } else {
                        if (vb == 0) {
                            out_bit = (nh.lo <= 1) ? static_cast<uint8_t>(nh.lo) : vc;
                        } else {
                            out_bit = (nh.hi <= 1) ? static_cast<uint8_t>(nh.hi) : vc;
                        }
                    }
                    if (out_bit) imm8 |= static_cast<uint8_t>(1u << idx);
                }
                uint8_t dst = next_reg++;
                ops.push_back(TernaryLutOp{dst, n.var, nh.var, r_child, imm8});
                reg_of[u] = dst;
                return dst;
            }
        }
        if (n.hi <= 1 && n.lo >= 2 && reg_of[n.lo] < 0) {
            const BddNode& nl = bdd.nodes[n.lo];
            if (nl.lo <= 1 || nl.hi <= 1) {
                uint32_t child = (nl.lo <= 1) ? nl.hi : nl.lo;
                uint8_t r_child = emit_node(child);
                uint8_t imm8 = 0;
                for (int idx = 0; idx < 8; ++idx) {
                    uint8_t va = (idx >> 2) & 1;
                    uint8_t vb = (idx >> 1) & 1;
                    uint8_t vc = idx & 1;
                    uint8_t out_bit = 0;
                    if (va == 1) {
                        out_bit = static_cast<uint8_t>(n.hi);
                    } else {
                        if (vb == 0) {
                            out_bit = (nl.lo <= 1) ? static_cast<uint8_t>(nl.lo) : vc;
                        } else {
                            out_bit = (nl.hi <= 1) ? static_cast<uint8_t>(nl.hi) : vc;
                        }
                    }
                    if (out_bit) imm8 |= static_cast<uint8_t>(1u << idx);
                }
                uint8_t dst = next_reg++;
                ops.push_back(TernaryLutOp{dst, n.var, nl.var, r_child, imm8});
                reg_of[u] = dst;
                return dst;
            }
        }

        // General ITE(n.var, hi, lo)
        if (n.lo <= 1) {
            uint8_t r_hi = emit_node(n.hi);
            uint8_t imm8 = (n.lo == 0) ? 0xC0u : 0xCFu;  // (a & b) | (!a & lo)
            uint8_t dst = next_reg++;
            ops.push_back(TernaryLutOp{dst, n.var, r_hi, 0, imm8});
            reg_of[u] = dst;
            return dst;
        }
        if (n.hi <= 1) {
            uint8_t r_lo = emit_node(n.lo);
            uint8_t imm8 = (n.hi == 0) ? 0x0Cu : 0xFCu;  // (a & hi) | (!a & b)
            uint8_t dst = next_reg++;
            ops.push_back(TernaryLutOp{dst, n.var, r_lo, 0, imm8});
            reg_of[u] = dst;
            return dst;
        }

        uint8_t r_lo = emit_node(n.lo);
        uint8_t r_hi = emit_node(n.hi);
        uint8_t dst = next_reg++;
        ops.push_back(TernaryLutOp{dst, n.var, r_hi, r_lo, 0xCAu});  // (a & b) | (!a & c)
        reg_of[u] = dst;
        return dst;
    }
};

void compile_lut_to_3lut(const std::array<uint8_t, 512>& lut,
                         std::vector<TernaryLutOp>& out_ops,
                         uint8_t& out_reg) {
    static constexpr std::array<std::array<uint8_t, 9>, 3> kOrderings = {{
        {8, 6, 1, 3, 4, 7, 5, 2, 0},
        {0, 1, 2, 3, 4, 5, 6, 7, 8},
        {8, 7, 6, 5, 4, 3, 2, 1, 0},
    }};

    bool has_best = false;
    std::vector<TernaryLutOp> best_ops;
    uint8_t best_reg = 9;

    for (const auto& ord : kOrderings) {
        BddBuilder bdd(lut, ord);
        uint32_t root = bdd.build(0, 0);
        Lut3Compiler comp(bdd);
        uint8_t r = comp.emit_node(root);
        if (comp.ops.empty()) {
            // Root was a single primary variable; materialize into reg 9
            uint8_t dst = comp.next_reg++;
            comp.ops.push_back(TernaryLutOp{dst, r, 0, 0, 0xF0u});
            r = dst;
        }
        if (!has_best || comp.ops.size() < best_ops.size()) {
            has_best = true;
            best_ops = std::move(comp.ops);
            best_reg = r;
        }
    }

    out_ops = std::move(best_ops);
    out_reg = best_reg;
}

void compact_registers(const std::vector<TernaryLutOp>& ssa_ops, uint8_t ssa_out_reg,
                       std::vector<TernaryLutOp>& exec_ops, uint8_t& exec_out_reg,
                       uint8_t& exec_num_regs) {
    if (ssa_ops.empty()) {
        exec_ops.clear();
        exec_out_reg = ssa_out_reg;
        exec_num_regs = 10;
        return;
    }

    uint8_t max_ssa = 8;
    for (const auto& op : ssa_ops) {
        max_ssa = std::max(max_ssa, op.dst);
    }
    std::vector<int> last_use(static_cast<size_t>(max_ssa) + 1, -1);
    for (size_t i = 0; i < ssa_ops.size(); ++i) {
        const auto& op = ssa_ops[i];
        last_use[op.a] = static_cast<int>(i);
        last_use[op.b] = static_cast<int>(i);
        last_use[op.c] = static_cast<int>(i);
    }
    last_use[ssa_out_reg] = static_cast<int>(ssa_ops.size());

    std::vector<uint8_t> phys(static_cast<size_t>(max_ssa) + 1, 0);
    for (uint8_t i = 0; i < 9; ++i) phys[i] = i;

    std::vector<uint8_t> free_regs;
    uint8_t next_phys = 9;

    exec_ops.clear();
    exec_ops.reserve(ssa_ops.size());

    for (size_t i = 0; i < ssa_ops.size(); ++i) {
        const auto& op = ssa_ops[i];
        uint8_t pa = phys[op.a];
        uint8_t pb = phys[op.b];
        uint8_t pc = phys[op.c];

        uint8_t pdst = 0;
        if (!free_regs.empty()) {
            pdst = free_regs.back();
            free_regs.pop_back();
        } else {
            pdst = next_phys++;
        }
        phys[op.dst] = pdst;
        exec_ops.push_back(TernaryLutOp{pdst, pa, pb, pc, op.imm8});

        auto maybe_free = [&](uint8_t ssa_reg) {
            if (ssa_reg >= 9 && last_use[ssa_reg] == static_cast<int>(i)) {
                free_regs.push_back(phys[ssa_reg]);
                last_use[ssa_reg] = -1;  // free at most once if duplicated in a,b,c
            }
        };
        maybe_free(op.a);
        maybe_free(op.b);
        maybe_free(op.c);
    }

    exec_out_reg = phys[ssa_out_reg];
    exec_num_regs = next_phys;
}

void compute_prime_implicants_for_value(const std::array<uint8_t, 512>& lut, uint8_t target,
                                        std::vector<uint32_t>& out_clauses) {
    struct Cube {
        uint16_t care;
        uint16_t val;
    };

    std::vector<Cube> current;
    current.reserve(512);
    for (uint16_t x = 0; x < 512; ++x) {
        if (lut[x] == target) {
            current.push_back(Cube{0x1FFu, x});
        }
    }

    std::vector<Cube> primes;
    while (!current.empty()) {
        std::sort(current.begin(), current.end(), [](const Cube& a, const Cube& b) {
            if (a.care != b.care) return a.care < b.care;
            return a.val < b.val;
        });
        current.erase(std::unique(current.begin(), current.end(), [](const Cube& a, const Cube& b) {
                          return a.care == b.care && a.val == b.val;
                      }),
                      current.end());

        std::vector<uint8_t> merged(current.size(), 0);
        std::vector<Cube> next;

        // Partition by identical care_mask
        size_t i = 0;
        while (i < current.size()) {
            size_t j = i + 1;
            while (j < current.size() && current[j].care == current[i].care) {
                ++j;
            }
            for (size_t a = i; a < j; ++a) {
                for (size_t b = a + 1; b < j; ++b) {
                    uint16_t diff = static_cast<uint16_t>(current[a].val ^ current[b].val);
                    if (diff != 0 && (diff & static_cast<uint16_t>(diff - 1)) == 0) {
                        merged[a] = 1;
                        merged[b] = 1;
                        uint16_t new_care = static_cast<uint16_t>(current[a].care & ~diff);
                        uint16_t new_val = static_cast<uint16_t>(current[a].val & new_care);
                        next.push_back(Cube{new_care, new_val});
                    }
                }
            }
            i = j;
        }

        for (size_t k = 0; k < current.size(); ++k) {
            if (!merged[k]) {
                primes.push_back(current[k]);
            }
        }
        current = std::move(next);
    }

    out_clauses.clear();
    out_clauses.reserve(primes.size());
    for (const Cube& p : primes) {
        uint32_t packed = 0;
        for (int k = 0; k < 9; ++k) {
            if ((p.care >> k) & 1u) {
                // Clause (~cube | out): val==1 -> ~x_k (0b01), val==0 -> +x_k (0b10)
                uint32_t code = ((p.val >> k) & 1u) ? 0b01u : 0b10u;
                packed |= (code << (2 * k));
            }
        }
        // k = 9: output literal (+y for target==1, ~y for target==0)
        uint32_t out_code = (target == 1) ? 0b10u : 0b01u;
        packed |= (out_code << 18);
        out_clauses.push_back(packed);
    }
}

void build_tri_rule_tables(const RuleSpec& spec, TriRuleTables& tbl) {
    constexpr size_t kTriTableSize = 262144;  // 2^18
    constexpr uint64_t kConflictDefault = (1ULL << 2) | (1ULL << 3) | (1ULL << 62);
    tbl.tri_ac.assign(kTriTableSize, kConflictDefault);

    struct DpState {
        uint16_t and1_t1;
        uint16_t and0_t1;
        uint16_t and1_t0;
        uint16_t and0_t0;
        uint16_t bg_and1;
        uint16_t bg_and0;
        uint8_t flags;  // bit0=can_1, bit1=can_0, bit2=bg_can
    };

    static constexpr int kPow3[10] = {1, 3, 9, 27, 81, 243, 729, 2187, 6561, 19683};
    std::vector<DpState> dp(kPow3[9]);

    for (int t = 0; t < kPow3[9]; ++t) {
        int tmp = t;
        int unk_k = -1;
        uint16_t may1_9 = 0;
        uint16_t may0_9 = 0;
        for (int k = 0; k < 9; ++k) {
            int d = tmp % 3;
            tmp /= 3;
            if (d == 0) {
                may0_9 |= static_cast<uint16_t>(1u << k);
            } else if (d == 1) {
                may1_9 |= static_cast<uint16_t>(1u << k);
            } else {
                may1_9 |= static_cast<uint16_t>(1u << k);
                may0_9 |= static_cast<uint16_t>(1u << k);
                if (unk_k < 0) unk_k = k;
            }
        }

        DpState st{};
        if (unk_k < 0) {
            uint16_t x = may1_9;
            uint16_t nx = static_cast<uint16_t>((~x) & 0x1FFu);
            uint8_t y = spec.lut[x];
            uint8_t c = static_cast<uint8_t>((x >> 8) & 1u);
            if (y == 1) {
                st.flags |= 1u;
                st.and1_t1 = x;
                st.and0_t1 = nx;
                st.and1_t0 = 0x1FFu;
                st.and0_t0 = 0x1FFu;
            } else {
                st.flags |= 2u;
                st.and1_t0 = x;
                st.and0_t0 = nx;
                st.and1_t1 = 0x1FFu;
                st.and0_t1 = 0x1FFu;
            }
            if (y == c) {
                st.flags |= 4u;
                st.bg_and1 = x;
                st.bg_and0 = nx;
            } else {
                st.bg_and1 = 0x1FFu;
                st.bg_and0 = 0x1FFu;
            }
        } else {
            const DpState& s0 = dp[static_cast<size_t>(t - 2 * kPow3[unk_k])];
            const DpState& s1 = dp[static_cast<size_t>(t - kPow3[unk_k])];
            st.flags = static_cast<uint8_t>(s0.flags | s1.flags);
            st.and1_t1 = static_cast<uint16_t>(s0.and1_t1 & s1.and1_t1);
            st.and0_t1 = static_cast<uint16_t>(s0.and0_t1 & s1.and0_t1);
            st.and1_t0 = static_cast<uint16_t>(s0.and1_t0 & s1.and1_t0);
            st.and0_t0 = static_cast<uint16_t>(s0.and0_t0 & s1.and0_t0);
            st.bg_and1 = static_cast<uint16_t>(s0.bg_and1 & s1.bg_and1);
            st.bg_and0 = static_cast<uint16_t>(s0.bg_and0 & s1.bg_and0);
        }
        dp[static_cast<size_t>(t)] = st;

        uint64_t entry = 0;
        const bool can1 = (st.flags & 1u) != 0;
        const bool can0 = (st.flags & 2u) != 0;
        const bool bg_can = (st.flags & 4u) != 0;

        if (can1) {
            entry |= 1ULL;
            entry |= (static_cast<uint64_t>(st.and1_t1 & 0x1FFu) << 8);
            entry |= (static_cast<uint64_t>(st.and0_t1 & 0x1FFu) << 17);
        } else {
            entry |= (1ULL << 2);  // conflict_t1
        }

        if (can0) {
            entry |= (1ULL << 1);
            entry |= (static_cast<uint64_t>(st.and1_t0 & 0x1FFu) << 26);
            entry |= (static_cast<uint64_t>(st.and0_t0 & 0x1FFu) << 35);
        } else {
            entry |= (1ULL << 3);  // conflict_t0
        }

        if (bg_can) {
            entry |= (static_cast<uint64_t>(st.bg_and1 & 0x1FFu) << 44);
            entry |= (static_cast<uint64_t>(st.bg_and0 & 0x1FFu) << 53);
        } else {
            entry |= (1ULL << 62);  // bg_inconsistent
        }

        size_t idx = (static_cast<size_t>(may1_9 & 0x1FFu) << 9) |
                     static_cast<size_t>(may0_9 & 0x1FFu);
        tbl.tri_ac[idx] = entry;
    }

    compute_prime_implicants_for_value(spec.lut, 0, tbl.prime_implicants_0);
    compute_prime_implicants_for_value(spec.lut, 1, tbl.prime_implicants_1);
}

}  // namespace

CompiledRule::CompiledRule(const RuleSpec& spec, const CpuFeatures& cpu)
    : spec_(spec), cpu_(cpu), tri_state_(std::make_shared<LazyTriState>()) {
    compile_lut_to_3lut(spec_.lut, plan_.ssa_lut3_ops, plan_.ssa_lut3_out_reg);

    if (spec_.kind == RuleKind::IsotropicINT || spec_.kind == RuleKind::GeneralMAP) {
        auto table = std::make_shared<detail::OrbitTable>();
        if (detail::build_orbits(*table, [&](unsigned m) { return spec_.lut[m]; })) {
            plan_.orbits = std::move(table);
        }
    }
    if (spec_.kind == RuleKind::B3S23) {
        plan_.tier = KernelTier::B3S23Fast;
        plan_.base_birth_mask = spec_.birth_mask;
        plan_.base_surv_mask = spec_.surv_mask;
        compact_registers(plan_.ssa_lut3_ops, plan_.ssa_lut3_out_reg,
                          plan_.exec_ops, plan_.exec_out_reg, plan_.exec_num_regs);
    } else if (spec_.kind == RuleKind::TotalisticBS) {
        plan_.tier = KernelTier::TotalisticBS;
        plan_.base_birth_mask = spec_.birth_mask;
        plan_.base_surv_mask = spec_.surv_mask;
        compact_registers(plan_.ssa_lut3_ops, plan_.ssa_lut3_out_reg,
                          plan_.exec_ops, plan_.exec_out_reg, plan_.exec_num_regs);
    } else if (spec_.kind == RuleKind::IsotropicINT) {
        plan_.base_birth_mask = spec_.birth_mask;
        plan_.base_surv_mask = spec_.surv_mask;

        std::array<uint8_t, 512> patch_lut{};
        for (uint16_t idx = 0; idx < 512; ++idx) {
            uint16_t c = (idx >> 8) & 1u;
            int pop = std::popcount(static_cast<unsigned>(idx & 0xFFu));
            uint32_t mask = c ? plan_.base_surv_mask : plan_.base_birth_mask;
            uint8_t base_val = static_cast<uint8_t>((mask >> pop) & 1u);
            patch_lut[idx] = static_cast<uint8_t>(spec_.lut[idx] ^ base_val);
        }

        std::vector<TernaryLutOp> patch_ssa;
        uint8_t patch_ssa_out = 9;
        compile_lut_to_3lut(patch_lut, patch_ssa, patch_ssa_out);

        if (patch_ssa.size() + 10 <= plan_.ssa_lut3_ops.size()) {
            plan_.tier = KernelTier::IntPatch;
            compact_registers(patch_ssa, patch_ssa_out,
                              plan_.exec_ops, plan_.exec_out_reg, plan_.exec_num_regs);
        } else {
            plan_.tier = KernelTier::Robdd3Lut;
            compact_registers(plan_.ssa_lut3_ops, plan_.ssa_lut3_out_reg,
                              plan_.exec_ops, plan_.exec_out_reg, plan_.exec_num_regs);
        }
    } else {
        plan_.tier = KernelTier::Robdd3Lut;
        plan_.base_birth_mask = spec_.birth_mask;
        plan_.base_surv_mask = spec_.surv_mask;
        compact_registers(plan_.ssa_lut3_ops, plan_.ssa_lut3_out_reg,
                          plan_.exec_ops, plan_.exec_out_reg, plan_.exec_num_regs);
    }
}

const TriRuleTables& CompiledRule::tri_tables() const {
    std::call_once(tri_state_->once, [&]() {
        build_tri_rule_tables(spec_, tri_state_->tables);
    });
    return tri_state_->tables;
}

void CompiledRule::step_8x64_avx512(const uint64_t* in_soa_rows_64x8,
                                    uint64_t* out_soa_rows_64x8) const {
    const bool has_avx512_isa = detail::supports_avx512_kernels(cpu_);
    const bool has_avx2_isa = cpu_.avx2 && cpu_.bmi2;
    if (has_avx512_isa) {
        detail::step_8x64_avx512_impl(plan_, in_soa_rows_64x8, out_soa_rows_64x8);
        return;
    }
    if (has_avx2_isa) {
        alignas(32) uint64_t in4_a[64 * 4];
        alignas(32) uint64_t in4_b[64 * 4];
        alignas(32) uint64_t out4_a[64 * 4];
        alignas(32) uint64_t out4_b[64 * 4];
        for (int y = 0; y < 64; ++y) {
            for (int k = 0; k < 4; ++k) {
                in4_a[y * 4 + k] = in_soa_rows_64x8[y * 8 + k];
                in4_b[y * 4 + k] = in_soa_rows_64x8[y * 8 + 4 + k];
            }
        }
        detail::step_4x64_avx2_impl(plan_, in4_a, out4_a);
        detail::step_4x64_avx2_impl(plan_, in4_b, out4_b);
        for (int y = 0; y < 64; ++y) {
            for (int k = 0; k < 4; ++k) {
                out_soa_rows_64x8[y * 8 + k] = out4_a[y * 4 + k];
                out_soa_rows_64x8[y * 8 + 4 + k] = out4_b[y * 4 + k];
            }
        }
        return;
    }
    uint64_t in1[64], out1[64];
    for (int lane = 0; lane < 8; ++lane) {
        for (int y = 0; y < 64; ++y) in1[y] = in_soa_rows_64x8[y * 8 + lane];
        detail::step_64x64_scalar_impl(plan_, in1, out1);
        for (int y = 0; y < 64; ++y) out_soa_rows_64x8[y * 8 + lane] = out1[y];
    }
}

void CompiledRule::step_4x64_avx2(const uint64_t* in_soa_rows_64x4,
                                  uint64_t* out_soa_rows_64x4) const {
    if (cpu_.avx2 && cpu_.bmi2) {
        detail::step_4x64_avx2_impl(plan_, in_soa_rows_64x4, out_soa_rows_64x4);
        return;
    }
    uint64_t in1[64], out1[64];
    for (int lane = 0; lane < 4; ++lane) {
        for (int y = 0; y < 64; ++y) in1[y] = in_soa_rows_64x4[y * 4 + lane];
        detail::step_64x64_scalar_impl(plan_, in1, out1);
        for (int y = 0; y < 64; ++y) out_soa_rows_64x4[y * 4 + lane] = out1[y];
    }
}

void CompiledRule::step_64x64(const uint64_t in_rows[64], uint64_t out_rows[64]) const {
    if (const auto* fixed = detail::fixed_kernels(cpu_)) {
        if (plan_.tier == KernelTier::B3S23Fast) return fixed->board64(in_rows, out_rows);
        if (plan_.orbits) return fixed->orbit64(*plan_.orbits, in_rows, out_rows);
    }
    step_64x64_scalar(in_rows, out_rows);
}

void CompiledRule::step_64x64_scalar(const uint64_t in_rows[64], uint64_t out_rows[64]) const {
    detail::step_64x64_scalar_impl(plan_, in_rows, out_rows);
}

void CompiledRule::step_tile32x32(const uint64_t in_halo_34rows[34], uint32_t out_rows[32]) const {
    const bool has_avx512_isa = detail::supports_avx512_kernels(cpu_);
    if (has_avx512_isa) {
        detail::step_tile32x32_avx512_impl(plan_, in_halo_34rows, out_rows);
    } else if (cpu_.avx2 && cpu_.bmi2) {
        detail::step_tile32x32_avx2_impl(plan_, in_halo_34rows, out_rows);
    } else {
        detail::step_tile32x32_scalar_impl(plan_, in_halo_34rows, out_rows);
    }
}

}  // namespace golx
