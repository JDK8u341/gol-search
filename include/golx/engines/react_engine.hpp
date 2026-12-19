#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "golx/common/types.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"

namespace golx {

enum class ReactMode { Drifter, Catalyst };

struct ReactConfig {
    ReactMode mode = ReactMode::Drifter;
    std::string input_text;
    bool classic_mode = false;
    std::string catalysts_text;
    int max_changed = 12;
    int max_width = 32;
    int max_height = 32;
    int max_gen = 64;
    int max_restore_gen = 32;
    bool complete_background = true;
    bool drop_incomplete = false;
    bool skip_stable = false;
    bool skip_fizzle = false;
    int min_period = 0;
    int threads = 1;
    uint64_t seed = 1;
    size_t max_outcomes = 64;  // 0 = exhaust
    double max_time_sec = 0.0;
    bool use_gpu = false;
};

struct ReactResult {
    std::string rule;
    ReactMode mode = ReactMode::Drifter;
    uint64_t nodes_explored = 0;
    uint64_t prunes_changed = 0;
    uint64_t prunes_consistency = 0;
    uint64_t nogood_hits = 0;
    double elapsed_sec = 0.0;
    bool exhausted = false;
    std::vector<SearchRecord> records;
};

ReactResult run_react_search(const ReactConfig& cfg,
                             const RuleSpec& rule,
                             const CompiledRule& compiled);

}  // namespace golx
