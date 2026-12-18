#include "golx/solver/mini_cdcl.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <unordered_map>

namespace golx {
namespace {

constexpr uint32_t kNoConflict = UINT32_MAX;
constexpr uint32_t kBinaryConflict = UINT32_MAX - 1u;

double luby(double y, int x) {
    int size = 1;
    int seq = 0;
    while (size < x + 1) {
        ++seq;
        size = 2 * size + 1;
    }
    while (size - 1 != x) {
        size = (size - 1) >> 1;
        --seq;
        x = x % size;
    }
    return std::pow(y, seq);
}

}  // namespace

// =============================================================================
// MiniCDCL
// =============================================================================

MiniCDCL::MiniCDCL(int num_vars) {
    reset(num_vars);
}

void MiniCDCL::reset(int num_vars) {
    nvars_ = 0;
    ok_ = true;
    interrupted_ = false;
    num_clauses_ = 0;
    conflicts_ = 0;
    propagations_ = 0;
    conflict_limit_ = 0;
    var_inc_ = 1.0;
    max_learnts_ = 2000.0;
    lbd_counter_ = 0;
    qhead_ = 0;

    assign_.clear();
    saved_phase_.clear();
    level_.clear();
    reason_.clear();
    bin_other_.clear();
    trail_.clear();
    trail_lim_.clear();
    clause_mem_.clear();
    learnt_crefs_.clear();
    watches_.clear();
    activity_.clear();
    heap_.clear();
    heap_pos_.clear();
    seen_.clear();
    lbd_mark_.clear();
    analyze_toclear_.clear();
    analyze_stack_.clear();
    tmp_lits_.clear();
    conflict_assump_.clear();

    for (int i = 0; i < num_vars; ++i) {
        new_var();
    }
}

int MiniCDCL::new_var() {
    const int v = nvars_++;
    assign_.push_back(2);       // Undef
    saved_phase_.push_back(1);  // Default False
    level_.push_back(0);
    reason_.push_back(kDecisionReason);
    bin_other_.push_back(0);
    watches_.emplace_back();
    watches_.emplace_back();
    activity_.push_back(0.0);
    heap_pos_.push_back(-1);
    seen_.push_back(0);
    lbd_mark_.push_back(0);
    heap_insert(v);
    return v + 1;
}

void MiniCDCL::ensure_var(int v_idx) {
    while (nvars_ <= v_idx) {
        new_var();
    }
}

int MiniCDCL::value(int var) const {
    if (var <= 0 || var > nvars_) return 0;
    const uint8_t a = assign_[var - 1];
    if (a == 0) return 1;
    if (a == 1) return -1;
    return 0;
}

void MiniCDCL::heap_percolate_up(int i) {
    const int v = heap_[i];
    const double act = activity_[v];
    while (i > 0) {
        const int p = (i - 1) >> 1;
        const int pv = heap_[p];
        if (activity_[pv] >= act) break;
        heap_[i] = pv;
        heap_pos_[pv] = i;
        i = p;
    }
    heap_[i] = v;
    heap_pos_[v] = i;
}

void MiniCDCL::heap_percolate_down(int i) {
    const int n = static_cast<int>(heap_.size());
    const int v = heap_[i];
    const double act = activity_[v];
    while (true) {
        const int left = (i << 1) + 1;
        if (left >= n) break;
        const int right = left + 1;
        int child = left;
        if (right < n && activity_[heap_[right]] > activity_[heap_[left]]) {
            child = right;
        }
        if (act >= activity_[heap_[child]]) break;
        const int cv = heap_[child];
        heap_[i] = cv;
        heap_pos_[cv] = i;
        i = child;
    }
    heap_[i] = v;
    heap_pos_[v] = i;
}

void MiniCDCL::heap_insert(int v) {
    if (heap_pos_[v] >= 0) return;
    const int idx = static_cast<int>(heap_.size());
    heap_.push_back(v);
    heap_pos_[v] = idx;
    heap_percolate_up(idx);
}

void MiniCDCL::bump_var_activity(int v) {
    activity_[v] += var_inc_;
    if (activity_[v] > 1e100) {
        for (double& a : activity_) a *= 1e-100;
        var_inc_ *= 1e-100;
    }
    if (heap_pos_[v] >= 0) {
        heap_percolate_up(heap_pos_[v]);
    }
}

int MiniCDCL::pick_branch_var() {
    while (!heap_.empty()) {
        const int v = heap_[0];
        const int last = heap_.back();
        heap_.pop_back();
        if (!heap_.empty()) {
            heap_[0] = last;
            heap_pos_[last] = 0;
            heap_percolate_down(0);
        }
        heap_pos_[v] = -1;
        if (assign_[v] >= 2) {
            return v;
        }
    }
    return -1;
}

void MiniCDCL::unchecked_enqueue(uint32_t l, uint32_t rsn, uint32_t bin_lit) {
    const uint32_t v = l >> 1;
    assign_[v] = static_cast<uint8_t>(l & 1u);
    saved_phase_[v] = static_cast<uint8_t>(l & 1u);
    level_[v] = decision_level();
    reason_[v] = rsn;
    bin_other_[v] = bin_lit;
    trail_.push_back(l);
}

void MiniCDCL::cancel_until(int lvl) {
    if (decision_level() <= lvl) return;
    const uint32_t target = trail_lim_[lvl];
    for (uint32_t c = static_cast<uint32_t>(trail_.size()); c > target;) {
        --c;
        const uint32_t l = trail_[c];
        const int v = static_cast<int>(l >> 1);
        saved_phase_[v] = static_cast<uint8_t>(l & 1u);
        assign_[v] = 2;
        reason_[v] = kDecisionReason;
        heap_insert(v);
    }
    trail_.resize(target);
    trail_lim_.resize(lvl);
    qhead_ = target;
}

uint32_t MiniCDCL::alloc_clause(const uint32_t* lits, uint32_t sz, bool learnt, uint32_t lbd) {
    const uint32_t cref = static_cast<uint32_t>(clause_mem_.size());
    clause_mem_.push_back(sz);
    clause_mem_.push_back((lbd << 2) | (learnt ? 1u : 0u));
    for (uint32_t i = 0; i < sz; ++i) {
        clause_mem_.push_back(lits[i]);
    }
    return cref;
}

void MiniCDCL::attach_clause(uint32_t cref) {
    const uint32_t* lits = &clause_mem_[cref + 2];
    watches_[lits[0]].push_back(Watch{cref, lits[1]});
    watches_[lits[1]].push_back(Watch{cref, lits[0]});
}

void MiniCDCL::add_clause(std::span<const int> lits) {
    if (decision_level() > 0) {
        cancel_until(0);
    }
    if (!ok_) return;

    tmp_lits_.clear();
    tmp_lits_.reserve(lits.size());
    for (int s : lits) {
        if (s == 0) continue;
        ensure_var(std::abs(s) - 1);
        tmp_lits_.push_back(to_lit(s));
    }

    std::sort(tmp_lits_.begin(), tmp_lits_.end());

    size_t write_idx = 0;
    uint32_t prev = kLitUndef;
    for (size_t i = 0; i < tmp_lits_.size(); ++i) {
        const uint32_t p = tmp_lits_[i];
        if (lit_is_true(p) || p == (prev ^ 1u)) {
            return;  // Clause is already satisfied or tautological
        }
        if (lit_is_false(p) || p == prev) {
            continue;
        }
        tmp_lits_[write_idx++] = p;
        prev = p;
    }
    tmp_lits_.resize(write_idx);

    if (tmp_lits_.empty()) {
        ok_ = false;
        return;
    }
    if (tmp_lits_.size() == 1) {
        unchecked_enqueue(tmp_lits_[0], kDecisionReason);
        if (propagate() != kNoConflict) {
            ok_ = false;
        }
        return;
    }
    if (tmp_lits_.size() == 2) {
        watches_[tmp_lits_[0]].push_back(Watch{kBinaryCRef, tmp_lits_[1]});
        watches_[tmp_lits_[1]].push_back(Watch{kBinaryCRef, tmp_lits_[0]});
        ++num_clauses_;
        return;
    }

    const uint32_t cref = alloc_clause(tmp_lits_.data(),
                                       static_cast<uint32_t>(tmp_lits_.size()),
                                       false,
                                       0);
    attach_clause(cref);
    ++num_clauses_;
}

uint32_t MiniCDCL::propagate() {
    uint32_t confl = kNoConflict;
    uint32_t num_props = 0;

    while (qhead_ < trail_.size()) {
        const uint32_t p = trail_[qhead_++];
        const uint32_t false_lit = p ^ 1u;
        ++num_props;

        auto& ws = watches_[false_lit];
        size_t i = 0;
        size_t j = 0;
        const size_t n = ws.size();

        while (i < n) {
            const Watch w = ws[i++];
            if (lit_is_true(w.blocker)) {
                ws[j++] = w;
                continue;
            }
            if (w.cref == kBinaryCRef) {
                ws[j++] = w;
                if (lit_is_false(w.blocker)) {
                    while (i < n) ws[j++] = ws[i++];
                    ws.resize(j);
                    conflict_bin_[0] = false_lit;
                    conflict_bin_[1] = w.blocker;
                    qhead_ = static_cast<uint32_t>(trail_.size());
                    propagations_ += num_props;
                    return kBinaryConflict;
                }
                unchecked_enqueue(w.blocker, kBinReason, false_lit);
                continue;
            }

            uint32_t* c = &clause_mem_[w.cref];
            const uint32_t sz = c[0];
            uint32_t* clits = c + 2;

            if (clits[0] == false_lit) {
                clits[0] = clits[1];
                clits[1] = false_lit;
            }
            const uint32_t first = clits[0];
            if (lit_is_true(first)) {
                ws[j++] = Watch{w.cref, first};
                continue;
            }

            bool found_watch = false;
            for (uint32_t k = 2; k < sz; ++k) {
                if (!lit_is_false(clits[k])) {
                    clits[1] = clits[k];
                    clits[k] = false_lit;
                    watches_[clits[1]].push_back(Watch{w.cref, first});
                    found_watch = true;
                    break;
                }
            }
            if (found_watch) continue;

            ws[j++] = Watch{w.cref, first};
            if (lit_is_false(first)) {
                while (i < n) ws[j++] = ws[i++];
                ws.resize(j);
                confl = w.cref;
                qhead_ = static_cast<uint32_t>(trail_.size());
                propagations_ += num_props;
                return confl;
            }
            unchecked_enqueue(first, w.cref);
        }
        ws.resize(j);
    }

    propagations_ += num_props;
    return confl;
}

bool MiniCDCL::lit_redundant(uint32_t p, uint64_t abstract_level) {
    analyze_stack_.clear();
    analyze_stack_.push_back(p);
    const size_t top = analyze_toclear_.size();

    while (!analyze_stack_.empty()) {
        const uint32_t cur = analyze_stack_.back();
        analyze_stack_.pop_back();
        const uint32_t rsn = reason_[cur >> 1];

        auto check_lit = [&](uint32_t q) -> bool {
            const uint32_t qv = q >> 1;
            if (!seen_[qv] && level_[qv] > 0) {
                if (reason_[qv] != kDecisionReason &&
                    ((1ULL << (level_[qv] & 63)) & abstract_level) != 0) {
                    seen_[qv] = 1;
                    analyze_stack_.push_back(q);
                    analyze_toclear_.push_back(q);
                } else {
                    for (size_t k = top; k < analyze_toclear_.size(); ++k) {
                        seen_[analyze_toclear_[k] >> 1] = 0;
                    }
                    analyze_toclear_.resize(top);
                    return false;
                }
            }
            return true;
        };

        if (rsn == kBinReason) {
            if (!check_lit(bin_other_[cur >> 1])) return false;
        } else {
            const uint32_t* c = &clause_mem_[rsn];
            const uint32_t sz = c[0];
            const uint32_t* clits = c + 2;
            for (uint32_t i = 1; i < sz; ++i) {
                if (!check_lit(clits[i])) return false;
            }
        }
    }
    return true;
}

void MiniCDCL::analyze(uint32_t confl_cref,
                       std::vector<uint32_t>& out_learnt,
                       int& out_btlevel,
                       int& out_lbd) {
    int path_c = 0;
    uint32_t p = kLitUndef;

    out_learnt.clear();
    out_learnt.push_back(0);  // Reserve index 0 for asserting literal
    int index = static_cast<int>(trail_.size()) - 1;

    do {
        auto process_lit = [&](uint32_t q) {
            const uint32_t qv = q >> 1;
            if (!seen_[qv] && level_[qv] > 0) {
                bump_var_activity(static_cast<int>(qv));
                seen_[qv] = 1;
                if (level_[qv] >= decision_level()) {
                    ++path_c;
                } else {
                    out_learnt.push_back(q);
                }
            }
        };

        if (confl_cref == kBinaryConflict) {
            process_lit(conflict_bin_[0]);
            process_lit(conflict_bin_[1]);
        } else if (confl_cref == kBinReason) {
            process_lit(bin_other_[p >> 1]);
        } else {
            const uint32_t* c = &clause_mem_[confl_cref];
            const uint32_t sz = c[0];
            const uint32_t* clits = c + 2;
            const uint32_t start = (p == kLitUndef) ? 0u : 1u;
            for (uint32_t i = start; i < sz; ++i) {
                process_lit(clits[i]);
            }
        }

        while (!seen_[trail_[index] >> 1]) {
            --index;
        }
        p = trail_[index];
        --index;
        confl_cref = reason_[p >> 1];
        seen_[p >> 1] = 0;
        --path_c;
    } while (path_c > 0);

    out_learnt[0] = p ^ 1u;

    // Recursive clause minimization
    analyze_toclear_ = out_learnt;
    uint64_t abstract_level = 0;
    for (size_t i = 1; i < out_learnt.size(); ++i) {
        abstract_level |= (1ULL << (level_[out_learnt[i] >> 1] & 63));
    }

    size_t j = 1;
    for (size_t i = 1; i < out_learnt.size(); ++i) {
        const uint32_t q = out_learnt[i];
        if (reason_[q >> 1] == kDecisionReason || !lit_redundant(q, abstract_level)) {
            out_learnt[j++] = q;
        }
    }
    out_learnt.resize(j);

    for (uint32_t q : analyze_toclear_) {
        seen_[q >> 1] = 0;
    }

    // Backtrack level & second watch placement
    if (out_learnt.size() == 1) {
        out_btlevel = 0;
    } else {
        size_t max_i = 1;
        for (size_t i = 2; i < out_learnt.size(); ++i) {
            if (level_[out_learnt[i] >> 1] > level_[out_learnt[max_i] >> 1]) {
                max_i = i;
            }
        }
        std::swap(out_learnt[1], out_learnt[max_i]);
        out_btlevel = level_[out_learnt[1] >> 1];
    }

    // Compute LBD
    ++lbd_counter_;
    int lbd = 0;
    for (uint32_t q : out_learnt) {
        const int lv = level_[q >> 1];
        if (lbd_mark_[lv] != lbd_counter_) {
            lbd_mark_[lv] = lbd_counter_;
            ++lbd;
        }
    }
    out_lbd = lbd;
}

void MiniCDCL::analyze_final(uint32_t p, std::vector<int>& out_conflict) {
    out_conflict.clear();
    out_conflict.push_back(to_ext(p));
    if (decision_level() == 0) return;

    seen_[p >> 1] = 1;
    for (int i = static_cast<int>(trail_.size()) - 1; i >= static_cast<int>(trail_lim_[0]); --i) {
        const uint32_t x = trail_[i] >> 1;
        if (seen_[x]) {
            const uint32_t rsn = reason_[x];
            if (rsn == kDecisionReason) {
                out_conflict.push_back(to_ext(trail_[i] ^ 1u));
            } else if (rsn == kBinReason) {
                const uint32_t ov = bin_other_[x] >> 1;
                if (level_[ov] > 0) seen_[ov] = 1;
            } else {
                const uint32_t* c = &clause_mem_[rsn];
                const uint32_t sz = c[0];
                const uint32_t* clits = c + 2;
                for (uint32_t j = 1; j < sz; ++j) {
                    const uint32_t ov = clits[j] >> 1;
                    if (level_[ov] > 0) seen_[ov] = 1;
                }
            }
            seen_[x] = 0;
        }
    }
    seen_[p >> 1] = 0;
}

void MiniCDCL::detach_watches_for_deleted() {
    for (auto& ws : watches_) {
        size_t j = 0;
        for (size_t i = 0; i < ws.size(); ++i) {
            const Watch& w = ws[i];
            if (w.cref == kBinaryCRef || (clause_mem_[w.cref + 1] & 2u) == 0) {
                ws[j++] = w;
            }
        }
        ws.resize(j);
    }
}

void MiniCDCL::reduce_db() {
    if (learnt_crefs_.size() < 64) return;

    std::sort(learnt_crefs_.begin(), learnt_crefs_.end(),
              [&](uint32_t a, uint32_t b) {
                  const uint32_t lbd_a = clause_mem_[a + 1] >> 2;
                  const uint32_t lbd_b = clause_mem_[b + 1] >> 2;
                  if (lbd_a != lbd_b) return lbd_a < lbd_b;
                  return clause_mem_[a] < clause_mem_[b];
              });

    const size_t limit = learnt_crefs_.size() / 2;
    size_t kept = 0;
    bool any_deleted = false;

    for (size_t i = 0; i < learnt_crefs_.size(); ++i) {
        const uint32_t cref = learnt_crefs_[i];
        const uint32_t lbd = clause_mem_[cref + 1] >> 2;
        const uint32_t head_lit = clause_mem_[cref + 2];
        const bool locked = (assign_[head_lit >> 1] == (head_lit & 1u)) &&
                            (reason_[head_lit >> 1] == cref);

        if (i < limit || lbd <= 2 || locked) {
            learnt_crefs_[kept++] = cref;
        } else {
            clause_mem_[cref + 1] |= 2u;  // Mark deleted
            any_deleted = true;
        }
    }
    learnt_crefs_.resize(kept);

    if (any_deleted) {
        detach_watches_for_deleted();
    }
}

bool MiniCDCL::solve(std::span<const int> assumptions) {
    interrupted_ = false;
    conflict_assump_.clear();
    cancel_until(0);
    if (!ok_) return false;

    for (int s : assumptions) {
        if (s != 0) ensure_var(std::abs(s) - 1);
    }

    if (learnt_crefs_.empty()) {
        max_learnts_ = std::max(2000.0, static_cast<double>(num_clauses_) / 3.0);
    }

    std::vector<uint32_t> learnt;
    const uint64_t start_conflicts = conflicts_;
    int curr_restarts = 0;

    while (true) {
        const uint64_t rest_base = static_cast<uint64_t>(luby(2.0, curr_restarts)) * 100ULL;
        uint64_t conflicts_in_restart = 0;

        while (true) {
            const uint32_t confl = propagate();
            if (confl != kNoConflict) {
                ++conflicts_;
                ++conflicts_in_restart;

                if (decision_level() == 0) {
                    ok_ = false;
                    cancel_until(0);
                    return false;
                }
                if (conflict_limit_ > 0 && (conflicts_ - start_conflicts) >= conflict_limit_) {
                    interrupted_ = true;
                    cancel_until(0);
                    return false;
                }

                int btlevel = 0;
                int lbd = 0;
                analyze(confl, learnt, btlevel, lbd);
                cancel_until(btlevel);

                if (learnt.size() == 1) {
                    unchecked_enqueue(learnt[0], kDecisionReason);
                } else if (learnt.size() == 2) {
                    watches_[learnt[0]].push_back(Watch{kBinaryCRef, learnt[1]});
                    watches_[learnt[1]].push_back(Watch{kBinaryCRef, learnt[0]});
                    unchecked_enqueue(learnt[0], kBinReason, learnt[1]);
                } else {
                    const uint32_t lcref = alloc_clause(learnt.data(),
                                                        static_cast<uint32_t>(learnt.size()),
                                                        true,
                                                        static_cast<uint32_t>(lbd));
                    learnt_crefs_.push_back(lcref);
                    attach_clause(lcref);
                    unchecked_enqueue(learnt[0], lcref);
                }
                decay_var_activity();
            } else {
                if (conflicts_in_restart >= rest_base) {
                    cancel_until(0);
                    ++curr_restarts;
                    break;
                }
                if (learnt_crefs_.size() >= static_cast<size_t>(max_learnts_)) {
                    reduce_db();
                    max_learnts_ *= 1.1;
                }

                uint32_t next_lit = kLitUndef;
                while (decision_level() < static_cast<int>(assumptions.size())) {
                    const int s = assumptions[decision_level()];
                    if (s == 0) {
                        trail_lim_.push_back(static_cast<uint32_t>(trail_.size()));
                        continue;
                    }
                    const uint32_t p = to_lit(s);
                    if (lit_is_true(p)) {
                        trail_lim_.push_back(static_cast<uint32_t>(trail_.size()));
                    } else if (lit_is_false(p)) {
                        analyze_final(p ^ 1u, conflict_assump_);
                        cancel_until(0);
                        return false;
                    } else {
                        next_lit = p;
                        break;
                    }
                }

                if (next_lit == kLitUndef) {
                    const int v = pick_branch_var();
                    if (v < 0) {
                        return true;  // Satisfiable!
                    }
                    next_lit = (static_cast<uint32_t>(v) << 1) | saved_phase_[v];
                }

                trail_lim_.push_back(static_cast<uint32_t>(trail_.size()));
                unchecked_enqueue(next_lit, kDecisionReason);
            }
        }
    }
}

// =============================================================================
// CellTransitionEncoder & encode_cell_transition
// =============================================================================

CellTransitionEncoder::CellTransitionEncoder(const CompiledRule& rule) : rule_(rule) {
    const TriRuleTables& tri = rule_.tri_tables();
    use_tseitin_ = tri.use_tseitin_cnf();
    if (use_tseitin_) {
        build_tseitin_dag();
    }
}

void CellTransitionEncoder::build_tseitin_dag() {
    tseitin_gates_.clear();
    const auto& ops = rule_.lut3_ops();
    tseitin_out_reg_ = rule_.lut3_out_reg();
    tseitin_max_reg_ = std::max<uint8_t>(9, tseitin_out_reg_);

    for (const auto& op : ops) {
        tseitin_max_reg_ = std::max(tseitin_max_reg_, op.dst);

        // Identify which of (a, b, c) actually affect op.imm8, and merge duplicate regs.
        uint8_t raw_regs[3] = {op.a, op.b, op.c};
        bool dep[3] = {
            ((op.imm8 ^ (op.imm8 >> 4)) & 0x0Fu) != 0,
            ((op.imm8 ^ (op.imm8 >> 2)) & 0x33u) != 0,
            ((op.imm8 ^ (op.imm8 >> 1)) & 0x55u) != 0,
        };

        TseitinGate gate;
        gate.dst = op.dst;
        int map_raw_to_compact[3] = {-1, -1, -1};
        for (int i = 0; i < 3; ++i) {
            if (!dep[i]) continue;
            int found = -1;
            for (uint8_t j = 0; j < gate.num_inputs; ++j) {
                if (gate.inputs[j] == raw_regs[i]) {
                    found = j;
                    break;
                }
            }
            if (found < 0) {
                found = gate.num_inputs;
                gate.inputs[gate.num_inputs++] = raw_regs[i];
            }
            map_raw_to_compact[i] = found;
        }

        // Build compact truth table over gate.num_inputs (0..3) variables
        const uint8_t K = gate.num_inputs;
        uint8_t tt[8]{};
        for (int m = 0; m < (1 << K); ++m) {
            int va = (map_raw_to_compact[0] >= 0) ? ((m >> map_raw_to_compact[0]) & 1) : 0;
            int vb = (map_raw_to_compact[1] >= 0) ? ((m >> map_raw_to_compact[1]) & 1) : 0;
            int vc = (map_raw_to_compact[2] >= 0) ? ((m >> map_raw_to_compact[2]) & 1) : 0;
            tt[m] = (op.imm8 >> ((va << 2) | (vb << 1) | vc)) & 1u;
        }

        // Minimize prime implicates for target = 0 and target = 1 over K inputs (K <= 3).
        for (uint8_t target = 0; target <= 1; ++target) {
            struct Cube { uint8_t care; uint8_t val; };
            std::vector<Cube> cur;
            for (int m = 0; m < (1 << K); ++m) {
                if (tt[m] == target) cur.push_back(Cube{static_cast<uint8_t>((1u << K) - 1u), static_cast<uint8_t>(m)});
            }
            std::vector<Cube> primes;
            while (!cur.empty()) {
                std::sort(cur.begin(), cur.end(), [](const Cube& x, const Cube& y) {
                    return (x.care != y.care) ? (x.care < y.care) : (x.val < y.val);
                });
                cur.erase(std::unique(cur.begin(), cur.end(), [](const Cube& x, const Cube& y) {
                    return x.care == y.care && x.val == y.val;
                }), cur.end());

                std::vector<uint8_t> merged(cur.size(), 0);
                std::vector<Cube> nxt;
                for (size_t a = 0; a < cur.size(); ++a) {
                    for (size_t b = a + 1; b < cur.size(); ++b) {
                        if (cur[a].care != cur[b].care) continue;
                        uint8_t diff = static_cast<uint8_t>(cur[a].val ^ cur[b].val);
                        if (diff != 0 && (diff & static_cast<uint8_t>(diff - 1)) == 0) {
                            merged[a] = 1;
                            merged[b] = 1;
                            uint8_t nc = static_cast<uint8_t>(cur[a].care & ~diff);
                            nxt.push_back(Cube{nc, static_cast<uint8_t>(cur[a].val & nc)});
                        }
                    }
                }
                for (size_t i = 0; i < cur.size(); ++i) {
                    if (!merged[i]) primes.push_back(cur[i]);
                }
                cur = std::move(nxt);
            }

            // Pack each prime implicate: bits [2i..2i+1] for i=0..2 (01=~, 10=+), bits [6..7] for dst
            for (const Cube& p : primes) {
                uint8_t packed = static_cast<uint8_t>((target ? 0b10u : 0b01u) << 6);
                for (uint8_t i = 0; i < K; ++i) {
                    if ((p.care >> i) & 1u) {
                        uint8_t code = ((p.val >> i) & 1u) ? 0b01u : 0b10u;
                        packed |= static_cast<uint8_t>(code << (2 * i));
                    }
                }
                gate.clauses.push_back(packed);
            }
        }
        tseitin_gates_.push_back(std::move(gate));
    }
}

void CellTransitionEncoder::encode(MiniCDCL& solver,
                                   const std::array<int, 9>& in_lits,
                                   int out_lit) const {
    if (!use_tseitin_) {
        const TriRuleTables& tri = rule_.tri_tables();
        std::array<int, 10> clause{};

        auto emit_pi = [&](uint32_t pi) {
            int len = 0;
            for (int k = 0; k < 9; ++k) {
                const uint32_t code = (pi >> (2 * k)) & 3u;
                if (code == 1u) {
                    clause[len++] = -in_lits[k];
                } else if (code == 2u) {
                    clause[len++] = in_lits[k];
                }
            }
            const uint32_t out_code = (pi >> 18) & 3u;
            if (out_code == 1u) {
                clause[len++] = -out_lit;
            } else if (out_code == 2u) {
                clause[len++] = out_lit;
            }
            if (len > 0) {
                solver.add_clause(std::span<const int>(clause.data(), static_cast<size_t>(len)));
            }
        };

        for (uint32_t pi : tri.prime_implicants_0) emit_pi(pi);
        for (uint32_t pi : tri.prime_implicants_1) emit_pi(pi);
        return;
    }

    // Tseitin CNF over CompiledRule's SSA 3-LUT DAG
    if (tseitin_out_reg_ < 9) {
        const int x = in_lits[tseitin_out_reg_];
        solver.add_clause({-out_lit, x});
        solver.add_clause({out_lit, -x});
        return;
    }

    std::vector<int> reg_lit(static_cast<size_t>(tseitin_max_reg_) + 1, 0);
    for (int i = 0; i < 9; ++i) {
        reg_lit[i] = in_lits[i];
    }
    reg_lit[tseitin_out_reg_] = out_lit;

    for (const auto& gate : tseitin_gates_) {
        if (reg_lit[gate.dst] == 0) {
            reg_lit[gate.dst] = solver.new_var();
        }
        const int z = reg_lit[gate.dst];
        std::array<int, 4> clause{};
        for (uint8_t packed : gate.clauses) {
            int len = 0;
            for (uint8_t i = 0; i < gate.num_inputs; ++i) {
                const uint8_t code = (packed >> (2 * i)) & 3u;
                const int xl = reg_lit[gate.inputs[i]];
                if (code == 1u) {
                    clause[len++] = -xl;
                } else if (code == 2u) {
                    clause[len++] = xl;
                }
            }
            const uint8_t zcode = (packed >> 6) & 3u;
            if (zcode == 1u) {
                clause[len++] = -z;
            } else if (zcode == 2u) {
                clause[len++] = z;
            }
            if (len > 0) {
                solver.add_clause(std::span<const int>(clause.data(), static_cast<size_t>(len)));
            }
        }
    }
}

void encode_cell_transition(MiniCDCL& solver,
                            const CompiledRule& rule,
                            const std::array<int, 9>& in_lits,
                            int out_lit) {
    CellTransitionEncoder encoder(rule);
    encoder.encode(solver, in_lits, out_lit);
}

}  // namespace golx
