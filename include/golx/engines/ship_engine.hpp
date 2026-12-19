#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "golx/common/types.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"

namespace golx {

enum class ShipSymmetry {
    C1,
    Even,
    Odd,
    Gutter,
    Diag,
};

struct ShipConfig {
    Velocity velocity{0, 1, 3};
    ShipSymmetry sym = ShipSymmetry::C1;
    int width = 5;
    int max_width = 12;
    int lookahead = 3;
    int jumpahead = 1;
    int threads = 1;
    uint64_t seed = 1;
    double max_time_sec = 0.0;      // 0 = unlimited until solved/exhausted
    size_t max_solutions = 1;       // 0 = exhaust all up to max_width
    uint64_t native_conflict_budget = 256;
    bool exhaustive_wide = false;
    std::vector<Pattern2D> initial_partials;
};

struct ShipResult {
    std::string rule;
    Velocity velocity;
    uint64_t nodes_explored = 0;
    uint64_t native_solved = 0;
    uint64_t cdcl_escalations = 0;
    uint64_t nogood_hits = 0;
    double elapsed_sec = 0.0;
    bool exhausted = false;
    int best_partial_depth = 0;
    std::string best_partial_rle;
    std::vector<SearchRecord> records;
};

Velocity parse_velocity(const std::string& vel_str);
ShipSymmetry parse_ship_symmetry(const std::string& s);
std::string ship_symmetry_name(ShipSymmetry sym);

ShipResult run_ship_search(const ShipConfig& cfg,
                           const RuleSpec& rule,
                           const CompiledRule& compiled);

}  // namespace golx
