#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "golx/common/types.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"

namespace golx {

struct SoupConfig {
    uint64_t soups = 100000;
    std::string seed = "golx_seed";
    std::string symmetry = "C1";
    int threads = 1;
    int stage_a_max_gen = 256;
    int max_gen = 25000;
    bool use_hashsoup = true;
    bool allow_glider_peeling = false;
    bool use_gpu = false;
    bool use_baseline_cuda = false;
    size_t sample_count = 100;
};

struct SoupResult {
    std::string rule;
    std::string symmetry;
    std::string seed;
    uint64_t soups_completed = 0;
    uint64_t stage_a_stabilized = 0;
    uint64_t stage_b_promoted = 0;
    uint64_t total_objects = 0;
    double elapsed_sec = 0.0;
    double soups_per_sec = 0.0;
    std::vector<uint64_t> sample_indices;
    std::map<uint64_t, std::map<std::string, uint64_t>> sample_censuses;
    std::map<std::string, uint64_t> census;
    std::vector<SearchRecord> records;
};

SoupResult run_soup_search(const SoupConfig& cfg,
                           const RuleSpec& rule,
                           const CompiledRule& compiled);

}  // namespace golx
