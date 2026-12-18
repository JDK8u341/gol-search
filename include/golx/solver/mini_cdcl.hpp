#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

#include "golx/rules/rule_compiler.hpp"

namespace golx {

// -----------------------------------------------------------------------------
// MiniCDCL: Fast, self-contained incremental CDCL SAT solver.
//   - Signed 1-based literal convention (+v for var v true, -v for var v false).
//   - 2-Watched Literals with inline blocker & zero-deref binary propagation.
//   - 1-UIP conflict analysis with recursive clause minimization.
//   - VSIDS binary-heap branching with phase saving.
//   - Luby restarts, Glucose LBD-based clause database reduction, and
//     incremental assumption solving (preserving learned clauses).
// -----------------------------------------------------------------------------
class MiniCDCL {
public:
    explicit MiniCDCL(int num_vars = 0);

    int new_var();
    void add_clause(std::span<const int> lits);
    void add_clause(std::initializer_list<int> lits) {
        add_clause(std::span<const int>(lits.begin(), lits.size()));
    }

    bool solve(std::span<const int> assumptions = {});
    bool solve(std::initializer_list<int> assumptions) {
        return solve(std::span<const int>(assumptions.begin(), assumptions.size()));
    }

    // Returns +1 (true), -1 (false), or 0 (unassigned) for 1-based `var`.
    int value(int var) const;

    void reset(int num_vars = 0);

    int num_vars() const { return nvars_; }
    size_t num_clauses() const { return num_clauses_; }
    uint64_t conflicts() const { return conflicts_; }
    uint64_t propagations() const { return propagations_; }

    void set_conflict_limit(uint64_t max_conflicts) { conflict_limit_ = max_conflicts; }
    bool interrupted() const { return interrupted_; }

    // Subset of negated assumptions involved when UNSAT is proved via assumptions.
    const std::vector<int>& conflict_assumptions() const { return conflict_assump_; }

private:
    static constexpr uint32_t kLitUndef = UINT32_MAX;
    static constexpr uint32_t kBinaryCRef = UINT32_MAX;
    static constexpr uint32_t kDecisionReason = UINT32_MAX;
    static constexpr uint32_t kBinReason = UINT32_MAX - 2u;

    struct Watch {
        uint32_t cref = kBinaryCRef;
        uint32_t blocker = 0;
    };

    int nvars_ = 0;
    bool ok_ = true;
    bool interrupted_ = false;
    size_t num_clauses_ = 0;
    uint64_t conflicts_ = 0;
    uint64_t propagations_ = 0;
    uint64_t conflict_limit_ = 0;

    // Literal helpers: internal var = v-1, internal lit = (var << 1) | sign (0=+, 1=-)
    static uint32_t to_lit(int s) {
        return (s > 0) ? (static_cast<uint32_t>(s - 1) << 1)
                       : ((static_cast<uint32_t>(-s - 1) << 1) | 1u);
    }
    static int to_ext(uint32_t l) {
        const int v = static_cast<int>(l >> 1) + 1;
        return (l & 1u) ? -v : v;
    }

    // Assignment: 0 = True, 1 = False, 2 = Undef
    std::vector<uint8_t> assign_;
    std::vector<uint8_t> saved_phase_;
    std::vector<int> level_;
    std::vector<uint32_t> reason_;
    std::vector<uint32_t> bin_other_;

    std::vector<uint32_t> trail_;
    std::vector<uint32_t> trail_lim_;
    uint32_t qhead_ = 0;

    // Clauses & watches
    std::vector<uint32_t> clause_mem_;
    std::vector<uint32_t> learnt_crefs_;
    std::vector<std::vector<Watch>> watches_;
    uint32_t conflict_bin_[2]{};

    // VSIDS binary max-heap over variables [0 .. nvars_-1]
    std::vector<double> activity_;
    double var_inc_ = 1.0;
    std::vector<int> heap_;
    std::vector<int> heap_pos_;

    // Clause-DB reduction & LBD helpers
    double max_learnts_ = 2000.0;
    std::vector<uint8_t> seen_;
    std::vector<uint32_t> lbd_mark_;
    uint32_t lbd_counter_ = 0;
    std::vector<uint32_t> analyze_toclear_;
    std::vector<uint32_t> analyze_stack_;
    std::vector<uint32_t> tmp_lits_;
    std::vector<int> conflict_assump_;

    bool lit_is_true(uint32_t l) const { return (assign_[l >> 1] ^ (l & 1u)) == 0; }
    bool lit_is_false(uint32_t l) const { return (assign_[l >> 1] ^ (l & 1u)) == 1; }
    bool lit_is_undef(uint32_t l) const { return assign_[l >> 1] >= 2; }
    int decision_level() const { return static_cast<int>(trail_lim_.size()); }

    void ensure_var(int v_idx);
    void unchecked_enqueue(uint32_t l, uint32_t rsn, uint32_t bin_lit = 0);
    void cancel_until(int lvl);
    uint32_t propagate();

    uint32_t alloc_clause(const uint32_t* lits, uint32_t sz, bool learnt, uint32_t lbd);
    void attach_clause(uint32_t cref);
    void detach_watches_for_deleted();
    void reduce_db();

    void analyze(uint32_t confl_cref,
                 std::vector<uint32_t>& out_learnt,
                 int& out_btlevel,
                 int& out_lbd);
    bool lit_redundant(uint32_t p, uint64_t abstract_level);
    void analyze_final(uint32_t p, std::vector<int>& out_conflict);

    void bump_var_activity(int v);
    void decay_var_activity() { var_inc_ *= (1.0 / 0.95); }
    void heap_insert(int v);
    void heap_percolate_up(int i);
    void heap_percolate_down(int i);
    int pick_branch_var();
};

// -----------------------------------------------------------------------------
// 3x3 Cell Transition CNF Encoder
//   `in_lits` is in canonical RuleSpec::lut order:
//     0=se, 1=s, 2=sw, 3=e, 4=w, 5=ne, 6=n, 7=nw, 8=c
//   `out_lit` is the signed 1-based literal for the next-generation cell.
//
//   Uses TriRuleTables prime implicants when !use_tseitin_cnf(), and compact
//   ROBDD-based Tseitin CNF when use_tseitin_cnf() is true.
// -----------------------------------------------------------------------------
class CellTransitionEncoder {
public:
    explicit CellTransitionEncoder(const CompiledRule& rule);

    void encode(MiniCDCL& solver, const std::array<int, 9>& in_lits, int out_lit) const;

private:
    const CompiledRule& rule_;
    bool use_tseitin_ = false;
    struct TseitinGate {
        uint8_t dst = 0;
        std::array<uint8_t, 3> inputs{};
        uint8_t num_inputs = 0;
        std::vector<uint8_t> clauses;  // packed 4-var clauses (2 bits/pos: 01=~, 10=+)
    };
    std::vector<TseitinGate> tseitin_gates_;
    uint8_t tseitin_out_reg_ = 9;
    uint8_t tseitin_max_reg_ = 9;

    void build_tseitin_dag();
};

void encode_cell_transition(MiniCDCL& solver,
                            const CompiledRule& rule,
                            const std::array<int, 9>& in_lits,
                            int out_lit);

}  // namespace golx
