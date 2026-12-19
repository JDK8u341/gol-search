#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "golx/common/types.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"

namespace golx {

enum class GunMode { Soup, Reaction };

struct GunConfig {
    GunMode mode = GunMode::Soup;
    uint64_t soups = 100000;
    std::string seed = "golx_gun_";
    std::string symmetry = "C1";
    int width = 16;
    int height = 16;
    int density_pct = 50;
    bool use_hashsoup = true;
    std::string input_rle;
    std::string catalysts_rle;
    int screen_gen = 512;
    int max_gen = 4096;
    int min_period = 4;
    int max_period = 256;
    size_t max_solutions = 10;
    double max_time_sec = 0.0;
    int threads = 1;
    bool use_gpu = false;
};

struct GunRecord {
    std::string type = "gun";
    std::string rule;
    std::string apgcode;
    std::string rle;
    int gun_period = 0;
    int emission_period = 0;
    int ship_period = 0;
    int ship_dx = 0;
    int ship_dy = 0;
    int ships_per_cycle = 0;
    std::string ship_apgcode;
    int core_pop = 0;
    int core_width = 0;
    int core_height = 0;
    int settle_gen = 0;
    uint64_t source_index = 0;
    bool verified = false;
    std::string backend = "cpu";
};

struct GunResult {
    std::string rule;
    GunMode mode = GunMode::Soup;
    uint64_t candidates_tested = 0;
    uint64_t candidates_screened_in = 0;
    double elapsed_sec = 0.0;
    double candidates_per_sec = 0.0;
    bool exhausted = false;
    std::string backend = "cpu";
    std::vector<GunRecord> records;
};

GunResult run_gun_search(const GunConfig& cfg,
                         const RuleSpec& rule,
                         const CompiledRule& compiled);

bool verify_gun_pattern(const Pattern2D& pat,
                        const RuleSpec& rule,
                        const CompiledRule& compiled,
                        GunRecord& out_record,
                        int expected_period = 0,
                        int max_period = 512);

}  // namespace golx
