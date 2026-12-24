// Modified for Gol Desktop: opt-in progress counters.
#include "golx/progress.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "golx/common/cpu_features.hpp"
#include "golx/common/hashsoup.hpp"
#include "golx/common/rle.hpp"
#include "golx/common/types.hpp"
#include "golx/core/apgcode.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/cuda/soup_cuda.hpp"
#include "golx/engines/gun_engine.hpp"
#include "../engines/gun_cli_context.hpp"
#include "../engines/soup_cli_context.hpp"
#include "golx/engines/react_engine.hpp"
#include "golx/engines/ship_engine.hpp"
#include "golx/engines/soup_engine.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"

namespace {

using namespace golx;

// =============================================================================
// Utilities: Strings, Files, Parsing, JSON Formatting
// =============================================================================

std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string to_lower_copy(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    std::string tail = to_lower_copy(s.substr(s.size() - suffix.size()));
    return tail == to_lower_copy(suffix);
}

std::string read_stream_all(std::istream& is) {
    std::ostringstream oss;
    oss << is.rdbuf();
    return oss.str();
}

std::string read_file_or_stdin(const std::string& path) {
    if (path == "-") {
        return read_stream_all(std::cin);
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open input file: " + path);
    }
    return read_stream_all(ifs);
}

void write_text_file(const std::string& path, const std::string& content) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Cannot open output file for writing: " + path);
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!ofs) {
        throw std::runtime_error("Failed writing output file: " + path);
    }
}

int parse_int_arg(const std::string& val, const std::string& flag) {
    if (val.empty()) {
        throw std::invalid_argument("Missing integer value for " + flag);
    }
    size_t idx = 0;
    long long parsed = 0;
    try {
        parsed = std::stoll(val, &idx, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid integer '" + val + "' for " + flag);
    }
    if (idx != val.size()) {
        throw std::invalid_argument("Invalid integer '" + val + "' for " + flag);
    }
    if (parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Integer out of range '" + val + "' for " + flag);
    }
    return static_cast<int>(parsed);
}

uint64_t parse_u64_arg(const std::string& val, const std::string& flag) {
    if (val.empty() || val[0] == '-') {
        throw std::invalid_argument("Invalid unsigned integer '" + val + "' for " + flag);
    }
    size_t idx = 0;
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(val, &idx, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid unsigned integer '" + val + "' for " + flag);
    }
    if (idx != val.size()) {
        throw std::invalid_argument("Invalid unsigned integer '" + val + "' for " + flag);
    }
    return static_cast<uint64_t>(parsed);
}

double parse_double_arg(const std::string& val, const std::string& flag) {
    if (val.empty()) {
        throw std::invalid_argument("Missing numeric value for " + flag);
    }
    size_t idx = 0;
    double parsed = 0.0;
    try {
        parsed = std::stod(val, &idx);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid number '" + val + "' for " + flag);
    }
    if (idx != val.size()) {
        throw std::invalid_argument("Invalid number '" + val + "' for " + flag);
    }
    return parsed;
}

bool parse_bool01_arg(const std::string& val, const std::string& flag) {
    const std::string low = to_lower_copy(trim_copy(val));
    if (low == "1" || low == "true" || low == "yes" || low == "on") return true;
    if (low == "0" || low == "false" || low == "no" || low == "off") return false;
    throw std::invalid_argument("Expected 0 or 1 for " + flag + ", got '" + val + "'");
}

uint64_t parse_seed_u64(const std::string& s) {
    const std::string t = trim_copy(s);
    if (t.empty()) return 1ULL;
    bool all_digits = true;
    for (char ch : t) {
        if (!std::isdigit(static_cast<unsigned char>(ch))) {
            all_digits = false;
            break;
        }
    }
    if (all_digits) {
        try {
            uint64_t v = std::stoull(t);
            return v == 0 ? 1ULL : v;
        } catch (...) {
        }
    }
    // FNV-1a 64-bit hash for arbitrary string seeds
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char ch : t) {
        h ^= ch;
        h *= 1099511628211ULL;
    }
    return h == 0 ? 1ULL : h;
}

std::pair<int, int> parse_wxh_arg(const std::string& val, const std::string& flag) {
    const std::string low = to_lower_copy(trim_copy(val));
    size_t xpos = low.find('x');
    if (xpos == std::string::npos) xpos = low.find('*');
    if (xpos == std::string::npos) {
        throw std::invalid_argument("Expected WxH format (e.g. 32x32) for " + flag + ", got '" + val + "'");
    }
    int w = parse_int_arg(low.substr(0, xpos), flag + " width");
    int h = parse_int_arg(low.substr(xpos + 1), flag + " height");
    if (w <= 0 || h <= 0) {
        throw std::invalid_argument("Dimensions must be positive for " + flag);
    }
    return {w, h};
}

enum class BackendPref { Cpu, Gpu, Auto };

BackendPref parse_backend_arg(const std::string& val, const std::string& flag) {
    const std::string low = to_lower_copy(trim_copy(val));
    if (low == "cpu") return BackendPref::Cpu;
    if (low == "gpu") return BackendPref::Gpu;
    if (low == "auto") return BackendPref::Auto;
    throw std::invalid_argument("Invalid value '" + val + "' for " + flag + " (expected cpu, gpu, or auto)");
}

std::string require_value(int& i, int argc, char** argv, const std::string& flag) {
    if (i + 1 >= argc) {
        throw std::invalid_argument("Option " + flag + " requires an argument");
    }
    return argv[++i];
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

const char* rule_kind_name(RuleKind k) {
    switch (k) {
        case RuleKind::B3S23: return "B3S23";
        case RuleKind::TotalisticBS: return "TotalisticBS";
        case RuleKind::IsotropicINT: return "IsotropicINT";
        case RuleKind::GeneralMAP: return "GeneralMAP";
    }
    return "Unknown";
}

const char* kernel_tier_name(KernelTier t) {
    switch (t) {
        case KernelTier::B3S23Fast: return "B3S23Fast";
        case KernelTier::TotalisticBS: return "TotalisticBS";
        case KernelTier::IntPatch: return "IntPatch";
        case KernelTier::Robdd3Lut: return "Robdd3Lut";
    }
    return "Unknown";
}

std::string serialize_soup_json(const SoupResult& res, int max_gen) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\n";
    oss << "  \"type\": \"census\",\n";
    oss << "  \"rule\": \"" << json_escape(res.rule) << "\",\n";
    oss << "  \"sym\": \"" << json_escape(res.symmetry) << "\",\n";
    oss << "  \"seed\": \"" << json_escape(res.seed) << "\",\n";
    oss << "  \"soups\": " << res.soups_completed << ",\n";
    oss << "  \"max_gen\": " << max_gen << ",\n";
    oss << "  \"elapsed_sec\": " << res.elapsed_sec << ",\n";
    oss << "  \"soups_per_sec\": " << res.soups_per_sec << ",\n";
    oss << "  \"stage_a_stabilized\": " << res.stage_a_stabilized << ",\n";
    oss << "  \"stage_b_promoted\": " << res.stage_b_promoted << ",\n";
    oss << "  \"total_objects\": " << res.total_objects << ",\n";

    oss << "  \"sample_indices\": [";
    for (size_t i = 0; i < res.sample_indices.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << res.sample_indices[i];
    }
    oss << "],\n";

    oss << "  \"sample_censuses\": {\n";
    size_t sc_idx = 0;
    for (const auto& [idx, cmap] : res.sample_censuses) {
        oss << "    \"" << idx << "\": {";
        size_t j = 0;
        for (const auto& [code, cnt] : cmap) {
            if (j > 0) oss << ", ";
            oss << "\"" << json_escape(code) << "\": " << cnt;
            ++j;
        }
        oss << "}";
        if (++sc_idx < res.sample_censuses.size()) oss << ",";
        oss << "\n";
    }
    oss << "  },\n";

    oss << "  \"census\": {\n";
    size_t c_idx = 0;
    for (const auto& [code, cnt] : res.census) {
        oss << "    \"" << json_escape(code) << "\": " << cnt;
        if (++c_idx < res.census.size()) oss << ",";
        oss << "\n";
    }
    oss << "  }\n";
    oss << "}\n";
    return oss.str();
}

std::string serialize_ship_record_json(const SearchRecord& rec) {
    std::ostringstream oss;
    oss << "{"
        << "\"type\": \"" << json_escape(rec.type.empty() ? "ship" : rec.type) << "\", "
        << "\"rule\": \"" << json_escape(rec.rule) << "\", "
        << "\"apgcode\": \"" << json_escape(rec.apgcode) << "\", "
        << "\"period\": " << rec.period << ", "
        << "\"dx\": " << rec.dx << ", "
        << "\"dy\": " << rec.dy << ", "
        << "\"completed\": " << (rec.completed ? "true" : "false") << ", "
        << "\"verified\": " << (rec.verified ? "true" : "false") << ", "
        << "\"rle\": \"" << json_escape(rec.rle) << "\""
        << "}";
    return oss.str();
}

template <typename Rec>
std::string serialize_react_record_json(const Rec& rec, const ReactConfig& cfg) {
    const std::string mode_str = (cfg.mode == ReactMode::Catalyst) ? "catalyst" : "drifter";
    const std::string type_str = rec.type.empty()
                                     ? ((cfg.mode == ReactMode::Catalyst) ? "catalyst" : "react")
                                     : rec.type;
    int eff_max_gen = cfg.max_gen;
    if constexpr (requires { rec.max_gen; }) {
        if (rec.max_gen > 0) eff_max_gen = rec.max_gen;
    }
    std::ostringstream oss;
    oss << "{"
        << "\"type\": \"" << json_escape(type_str) << "\", "
        << "\"mode\": \"" << mode_str << "\", "
        << "\"rule\": \"" << json_escape(rec.rule) << "\", "
        << "\"apgcode\": \"" << json_escape(rec.apgcode) << "\", "
        << "\"period\": " << rec.period << ", "
        << "\"dx\": " << rec.dx << ", "
        << "\"dy\": " << rec.dy << ", "
        << "\"completed\": " << (rec.completed ? "true" : "false") << ", "
        << "\"verified\": " << (rec.verified ? "true" : "false") << ", "
        << "\"max_gen\": " << eff_max_gen;
    if (cfg.mode == ReactMode::Catalyst) {
        oss << ", \"max_restore_gen\": " << cfg.max_restore_gen;
    } else {
        oss << ", \"max_changed\": " << cfg.max_changed
            << ", \"max_width\": " << cfg.max_width
            << ", \"max_height\": " << cfg.max_height;
    }
    if constexpr (requires { rec.active_rle; }) {
        if (!rec.active_rle.empty()) {
            oss << ", \"active_rle\": \"" << json_escape(rec.active_rle) << "\"";
        }
    }
    if constexpr (requires { rec.catalyst_rles; }) {
        if (!rec.catalyst_rles.empty()) {
            oss << ", \"catalyst_rles\": [";
            for (size_t k = 0; k < rec.catalyst_rles.size(); ++k) {
                if (k > 0) oss << ", ";
                oss << "\"" << json_escape(rec.catalyst_rles[k]) << "\"";
            }
            oss << "]";
        }
    }
    oss << ", \"rle\": \"" << json_escape(rec.rle) << "\""
        << "}";
    return oss.str();
}

std::string serialize_gun_record_json(const GunRecord& rec) {
    std::ostringstream oss;
    oss << "{"
        << "\"type\": \"" << json_escape(rec.type.empty() ? "gun" : rec.type) << "\", "
        << "\"rule\": \"" << json_escape(rec.rule) << "\", "
        << "\"apgcode\": \"" << json_escape(rec.apgcode) << "\", "
        << "\"gun_period\": " << rec.gun_period << ", "
        << "\"emission_period\": " << rec.emission_period << ", "
        << "\"ship_period\": " << rec.ship_period << ", "
        << "\"ship_dx\": " << rec.ship_dx << ", "
        << "\"ship_dy\": " << rec.ship_dy << ", "
        << "\"ships_per_cycle\": " << rec.ships_per_cycle << ", "
        << "\"ship_apgcode\": \"" << json_escape(rec.ship_apgcode) << "\", "
        << "\"core_pop\": " << rec.core_pop << ", "
        << "\"core_width\": " << rec.core_width << ", "
        << "\"core_height\": " << rec.core_height << ", "
        << "\"settle_gen\": " << rec.settle_gen << ", "
        << "\"source_index\": " << rec.source_index << ", "
        << "\"verified\": " << (rec.verified ? "true" : "false") << ", "
        << "\"backend\": \"" << json_escape(rec.backend.empty() ? "cpu" : rec.backend) << "\", "
        << "\"rle\": \"" << json_escape(rec.rle) << "\""
        << "}";
    return oss.str();
}

std::string serialize_ship_partial_json(const ShipResult& res) {
    std::ostringstream oss;
    oss << "{"
        << "\"type\": \"ship_partial\", "
        << "\"rule\": \"" << json_escape(res.rule) << "\", "
        << "\"dx\": " << res.velocity.dx << ", "
        << "\"dy\": " << res.velocity.dy << ", "
        << "\"period\": " << res.velocity.period << ", "
        << "\"best_partial_depth\": " << res.best_partial_depth << ", "
        << "\"rle\": \"" << json_escape(res.best_partial_rle) << "\""
        << "}\n";
    return oss.str();
}

template <typename Rec, typename Fn>
std::string serialize_records_file(const std::vector<Rec>& records,
                                   bool jsonl_format,
                                   Fn&& format_one) {
    std::ostringstream oss;
    if (jsonl_format) {
        for (const auto& rec : records) {
            oss << format_one(rec) << "\n";
        }
    } else {
        oss << "[\n";
        for (size_t i = 0; i < records.size(); ++i) {
            oss << "  " << format_one(records[i]);
            if (i + 1 < records.size()) oss << ",";
            oss << "\n";
        }
        oss << "]\n";
    }
    return oss.str();
}

// =============================================================================
// Help Messages
// =============================================================================

void print_global_help() {
    std::cout <<
R"(golx — High-Performance Multi-Rule Cellular Automaton Search Suite

Usage:
  golx <subcommand> [options]

Subcommands:
  soup       Random soup census & ash statistics (apgsearch/apgmera class)
  ship       Spaceship & knightship search (ikpx2 class)
  react      Drifter, oscillator, & catalyst reaction search (dr/drift class)
  gun        Periodic glider/spaceship gun search (soup & reaction modes)
  verify     Independent RLE verification under exact 512-LUT rule semantics
  rule-info  Inspect parsed rule (B/S, INT, MAP), symmetries, & compiled tier
  bench      Micro-benchmark for rule compilation & bit-sliced step throughput

Run 'golx <subcommand> --help' for subcommand options.
)";
}

void print_soup_help() {
    std::cout <<
R"(Usage: golx soup [options]

Options:
  --rule <R>                 Rule string: B/S, Hensel INT, or MAP (default: B3/S23)
  -n, --soups <N>            Number of soups to simulate (default: 100000)
  -s, --seed <str>           Catagolue hashsoup seed prefix (default: golx_seed)
  --sym <S>                  Soup symmetry (C1, D2_+1, D2_+2, D4_+1, ...) (default: C1)
  --max-gen <N>              Max generations for Stage B stabilization (default: 25000)
  --stage-a-gen <N>          Stage A L1-SIMD generation cap (default: 256)
  --threads <N>              Worker thread count (default: 1)
  --use-hashsoup <0|1>       Use SHA-256 Catagolue hashsoup (1) or fast PRNG (0) (default: 1)
  --sample-count <K>         Number of soup indices to record per-soup census (default: 100)
  --allow-glider-peeling <0|1> Enable conservative Stage A glider peeling (default: 0)
  --gpu                      Enable CUDA GPU acceleration (alias for --backend gpu)
  --gpu-baseline             Use unoptimized baseline CUDA prototype for benchmarking
  --backend <cpu|gpu|auto>   Execution backend (default: cpu)
  --progress-stream          Stream @lut/@golx/@record machine-readable progress to stderr
  --json <path>              Write census JSON output to <path>
  --out <path>               Alias / additional JSON output path
  -h, --help                 Show this help message
)";
}

void print_ship_help() {
    std::cout <<
R"(Usage: golx ship [options] [partial.rle ...]

Options:
  --rule <R>                 Rule string: B/S, Hensel INT, or MAP (default: B3/S23)
  -v, --velocity <V>         Target velocity: e.g. c/3, c/4d, (2,1)c/6 (default: c/3)
  --sym <S>                  Symmetry: c1, even, odd, gutter, diag (default: c1)
  -w, --width <W>            Starting search width (default: 5)
  -x, --max-width <Wmax>     Maximum search width for adaptive widening (default: 12)
  -l, --lookahead <L>        Lookahead rows (default: 3)
  -j, --jumpahead <J>        Committed rows per search step (default: 1)
  --threads <N>              Worker thread count (default: 1)
  --seed <S>                 PRNG / Zobrist seed (default: 1)
  --max-time <sec>           Time limit in seconds, 0 = unlimited (default: 0)
  --max-solutions <K>        Stop after K ships, 0 = exhaust up to max-width (default: 1)
  --native-budget <N>        Conflict budget before MiniCDCL escalation (default: 256)
  --exhaustive-wide          Keep full branching in wide (>= 12) stages instead of capped wide mode
  --partial-out <path>       Write best partial pattern (RLE or JSON if *.json/*.jsonl)
  --show-partials            Print best partial depth and RLE to stdout when available
  --progress-stream          Stream @lut/@golx/@record machine-readable progress to stderr
  --json <path>              Write JSON array (or JSONL if *.jsonl) to <path>
  -h, --help                 Show this help message
)";
}

void print_react_help() {
    std::cout <<
R"(Usage: golx react [options]

Options:
  --rule <R>                 Rule string: B/S, Hensel INT, or MAP (default: B3/S23)
  --mode <drifter|catalyst>  Search mode (default: drifter)
  --input <file>             Input dr/drift.cfg/RLE/LifeHistory file ('-' = stdin)
  --classic                  Force classic Dean Hickerson 'dr' stdin/file grammar
  --catalysts <lib.rle>      Concatenated RLE catalyst library (--mode catalyst)
  --max-changed <C>          Max changed cells in perturbation wavefront (default: 12)
  --max-size <WxH>           Max perturbation bounding box WxH (default: 32x32)
  --max-gen <G>              Max reaction simulation generations (default: 64)
  --max-restore-gen <G>      Max generation for catalyst restoration (default: 32)
  --complete <0|1>           Complete partial background via MiniCDCL (default: 1)
  --drop-incomplete          Omit records that could not be completed
  --skip-stable              Skip period-1 stable restorations
  --skip-fizzle              Skip outcomes returning to original background
  --min-period <P>           Minimum oscillator period to report (default: 0)
  --max-outcomes <K>         Stop after K outcomes, 0 = exhaust (default: 64)
  --max-time <sec>           Time limit in seconds, 0 = unlimited (default: 0)
  --threads <N>              Worker thread count (default: 1)
  --seed <S>                 PRNG seed (default: 1)
  --gpu                      Enable CUDA GPU acceleration for catalyst mode
  --backend <cpu|gpu|auto>   Execution backend (default: cpu)
  --progress-stream          Stream @lut/@golx/@record machine-readable progress to stderr
  --json <path>              Write JSON array (or JSONL if *.jsonl) to <path>
  -h, --help                 Show this help message
)";
}

void print_gun_help() {
    std::cout <<
R"(Usage: golx gun [options]

Options:
  --rule <R>                 Rule string: B/S, Hensel INT, or MAP (default: B3/S23)
  --mode <soup|reaction>     Search mode (default: soup)
  -n, --soups <N>            Number of soups in soup mode (default: 100000)
  -s, --seed <str>           Seed prefix for hashsoup/PRNG (default: golx_gun_)
  --sym <S>                  Symmetry (soup: C1, D2_+1, ...; reaction: C1, D2_+1, D2_+2, C2_1, C2_2, C2_4)
  --size <WxH>               Soup box size WxH with 1 <= W,H <= 48 (default: 16x16)
  --density <P>              Soup density percentage 1..99 when --use-hashsoup 0 (default: 50)
  --use-hashsoup <0|1>       Use SHA-256 Catagolue hashsoup (1) or fast PRNG (0) (default: 1)
  --input <file.rle>         Input active RLE file ('-' = stdin) (required for --mode reaction)
  --catalysts <lib.rle>      Concatenated RLE catalyst library (--mode reaction)
  --screen-gen <G>           Screening evolution horizon (default: 512)
  --max-gen <G>              Max evolution/settle generations (default: 4096)
  --min-period <P>           Minimum gun period (default: 4)
  --max-period <P>           Maximum gun period (default: 256)
  --max-solutions <K>        Stop after K verified guns, 0 = exhaust (default: 10)
  --max-time <sec>           Time limit in seconds, 0 = unlimited (default: 0)
  --threads <N>              Worker thread count (default: 1)
  --gpu                      Enable CUDA GPU screening acceleration
  --backend <cpu|gpu|auto>   Execution backend (default: cpu)
  --progress-stream          Stream @lut/@golx/@record machine-readable progress to stderr
  --json <path>              Write JSON array (or JSONL if *.jsonl) to <path>
  -h, --help                 Show this help message
)";
}

void print_verify_help() {
    std::cout <<
R"(Usage: golx verify [options] [pattern.rle]

Options:
  --rule <R>                 Rule string (overrides RLE header rule if specified; default: B3/S23)
  --rle <file>               RLE pattern file ('-' or omitted = read stdin)
  --gun                      Verify pattern as a periodic glider/spaceship gun
  --period <P>               Expected exact minimal period P (0 = auto-detect) (default: 0)
  --dx <X>                   Expected X displacement after P generations (default: 0)
  --dy <Y>                   Expected Y displacement after P generations (default: 0)
  --max-gen <G>              Max generations for auto-detect stabilization (default: 1024)
  --progress-stream          Stream @lut/@golx machine-readable progress to stderr
  -h, --help                 Show this help message
)";
}

void print_rule_info_help() {
    std::cout <<
R"(Usage: golx rule-info [--rule <R>] [rule] [--json <path>]

Options:
  --rule <R>                 Rule string: B/S, Hensel INT, MAP..., or 128-hex (default: B3/S23)
  --progress-stream          Stream @lut/@golx machine-readable progress to stderr
  --json <path>              Optional JSON output path
  -h, --help                 Show this help message
)";
}

void print_bench_help() {
    std::cout <<
R"(Usage: golx bench [options]

Options:
  --rule <R>                 Rule string to benchmark (default: B3/S23)
  --threads <N>              Thread count for throughput micro-benchmark (default: 1)
  --soups <N>                Number of 64x64 soups for BatchGrid8x64 bench (default: 8192)
  --gens <G>                 Generations per soup in BatchGrid8x64 bench (default: 256)
  --progress-stream          Stream @lut/@golx machine-readable progress to stderr
  -h, --help                 Show this help message
)";
}

// =============================================================================
// Subcommand: soup
// =============================================================================

int cmd_soup(int argc, char** argv) {
    std::string rule_str = "B3/S23";
    std::string json_path;
    std::string out_path;
    SoupConfig cfg;
    bool has_gpu_flag = false;
    bool explicit_backend_cpu = false;
    bool explicit_backend_gpu = false;
    BackendPref backend_pref = BackendPref::Cpu;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_soup_help();
            return 0;
        } else if (arg == "--rule") {
            rule_str = require_value(i, argc, argv, arg);
        } else if (arg == "-n" || arg == "--soups") {
            cfg.soups = parse_u64_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "-s" || arg == "--seed") {
            cfg.seed = require_value(i, argc, argv, arg);
        } else if (arg == "--sym") {
            cfg.symmetry = require_value(i, argc, argv, arg);
        } else if (arg == "--max-gen") {
            cfg.max_gen = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.max_gen <= 0) throw std::invalid_argument("--max-gen must be > 0");
        } else if (arg == "--stage-a-gen") {
            cfg.stage_a_max_gen = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.stage_a_max_gen < 0) throw std::invalid_argument("--stage-a-gen must be >= 0");
        } else if (arg == "--threads") {
            cfg.threads = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.threads <= 0) throw std::invalid_argument("--threads must be > 0");
        } else if (arg == "--use-hashsoup") {
            cfg.use_hashsoup = parse_bool01_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--sample-count") {
            cfg.sample_count = static_cast<size_t>(parse_u64_arg(require_value(i, argc, argv, arg), arg));
        } else if (arg == "--allow-glider-peeling") {
            cfg.allow_glider_peeling = parse_bool01_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--gpu") {
            has_gpu_flag = true;
            cfg.use_gpu = true;
        } else if (arg == "--gpu-baseline") {
            has_gpu_flag = true;
            cfg.use_gpu = true;
            cfg.use_baseline_cuda = true;
        } else if (arg == "--backend") {
            backend_pref = parse_backend_arg(require_value(i, argc, argv, arg), arg);
            explicit_backend_cpu = (backend_pref == BackendPref::Cpu);
            explicit_backend_gpu = (backend_pref == BackendPref::Gpu);
        } else if (arg == "--progress-stream" || arg == "--stream-progress") {
            desktop::enabled.store(true, std::memory_order_relaxed);
        } else if (arg == "--json") {
            json_path = require_value(i, argc, argv, arg);
        } else if (arg == "--out") {
            out_path = require_value(i, argc, argv, arg);
        } else {
            throw std::invalid_argument("Unknown option for 'soup': " + arg);
        }
    }

    if ((has_gpu_flag || cfg.use_baseline_cuda) && explicit_backend_cpu) {
        throw std::invalid_argument("Cannot combine --gpu/--gpu-baseline with --backend cpu");
    }
    if (backend_pref == BackendPref::Gpu || backend_pref == BackendPref::Auto) {
        cfg.use_gpu = true;
    }

    // Standalone startup only. Both the original first availability probe and
    // the original parse/CPU compilation precede run_soup_search's timer.
    // For an eligible opt-in, exchange their order so the already-needed CPU
    // plan can constrain the driver before that same first probe. No timed
    // device/host setup runs here. Progress mode always keeps its old order.
    const bool plan_first = detail::soup_cli_queue_requested(
        cfg, desktop::enabled.load(std::memory_order_relaxed));
    bool cuda_avail = false;
    const auto preflight = [&] {
        cuda_avail = cuda::is_cuda_available();
        if (explicit_backend_gpu && !cuda_avail)
            std::cerr << "[golx] note: CUDA unavailable, falling back to CPU\n";
    };
    if (!plan_first) preflight();

    // With progress disabled, rule preparation has no user-visible outputs.
    // On failure emit the original CUDA warning (if any) before rethrowing.
    // Each successful or exceptional CLI path performs the old probe once.
    const auto checked = [&](auto&& prepare) {
        try { return prepare(); }
        catch (...) { if (plan_first) preflight(); throw; }
    };
    const RuleSpec rule = checked([&] { return parse_rule(rule_str); });
    if (!plan_first) desktop::send_rule(rule);
    const CompiledRule compiled = checked([&] { return CompiledRule(rule); });
    detail::SoupCliQueueScope queue(plan_first &&
        detail::soup_cli_only_ordinary_streams(compiled,cfg.max_gen,cfg.soups));
    if (plan_first) {
        preflight();
        desktop::send_rule(rule);  // disabled in this branch, like the original
    }

    // Keep the public search and all its clocks, probes, setup and fallback.
    // The CLI owns the temporary setting; it restores it even on exceptions.
    const SoupResult res = run_soup_search(cfg, rule, compiled);
    queue.restore();

    const char* eff_backend = "cpu";
    if (cuda_avail && cfg.max_gen > 0) {
        if (cfg.use_baseline_cuda) eff_backend = "gpu-baseline";
        else if (cfg.use_gpu) eff_backend = "gpu";
    }

    std::cout << "[golx soup] rule=" << res.rule
              << " sym=" << res.symmetry
              << " seed=" << res.seed
              << " backend=" << eff_backend
              << " soups=" << res.soups_completed
              << " threads=" << cfg.threads
              << " elapsed=" << std::fixed << std::setprecision(4) << res.elapsed_sec << "s"
              << " rate=" << std::setprecision(1) << res.soups_per_sec << " soups/s\n";
    std::cout << "  stage_a_stabilized=" << res.stage_a_stabilized
              << " stage_b_promoted=" << res.stage_b_promoted
              << " total_objects=" << res.total_objects
              << " unique_apgcodes=" << res.census.size() << "\n";

    std::vector<std::pair<uint64_t, std::string>> ranked;
    ranked.reserve(res.census.size());
    for (const auto& [code, cnt] : res.census) {
        ranked.emplace_back(cnt, code);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const size_t top_k = std::min<size_t>(10, ranked.size());
    for (size_t i = 0; i < top_k; ++i) {
        std::cout << "  " << std::setw(10) << ranked[i].first << "  " << ranked[i].second << "\n";
    }

    if (!json_path.empty() || !out_path.empty()) {
        const std::string json_str = serialize_soup_json(res, cfg.max_gen);
        if (!json_path.empty()) write_text_file(json_path, json_str);
        if (!out_path.empty() && out_path != json_path) write_text_file(out_path, json_str);
    }
    return 0;
}

// =============================================================================
// Subcommand: ship
// =============================================================================

int cmd_ship(int argc, char** argv) {
    std::string rule_str = "B3/S23";
    std::string json_path;
    std::string partial_out_path;
    bool show_partials = false;
    std::vector<std::string> partial_files;
    ShipConfig cfg;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_ship_help();
            return 0;
        } else if (arg == "--rule") {
            rule_str = require_value(i, argc, argv, arg);
        } else if (arg == "-v" || arg == "--velocity") {
            cfg.velocity = parse_velocity(require_value(i, argc, argv, arg));
        } else if (arg == "--sym") {
            cfg.sym = parse_ship_symmetry(require_value(i, argc, argv, arg));
        } else if (arg == "-w" || arg == "--width") {
            cfg.width = parse_int_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "-x" || arg == "--max-width") {
            cfg.max_width = parse_int_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "-l" || arg == "--lookahead") {
            cfg.lookahead = parse_int_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "-j" || arg == "--jumpahead") {
            cfg.jumpahead = parse_int_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--threads") {
            cfg.threads = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.threads <= 0) throw std::invalid_argument("--threads must be > 0");
        } else if (arg == "--seed") {
            cfg.seed = parse_seed_u64(require_value(i, argc, argv, arg));
        } else if (arg == "--max-time") {
            cfg.max_time_sec = parse_double_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.max_time_sec < 0.0) throw std::invalid_argument("--max-time must be >= 0");
        } else if (arg == "--max-solutions") {
            cfg.max_solutions = static_cast<size_t>(parse_u64_arg(require_value(i, argc, argv, arg), arg));
        } else if (arg == "--native-budget") {
            cfg.native_conflict_budget = parse_u64_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--exhaustive-wide") {
            cfg.exhaustive_wide = true;
        } else if (arg == "--partial-out") {
            partial_out_path = require_value(i, argc, argv, arg);
        } else if (arg == "--show-partials") {
            show_partials = true;
        } else if (arg == "--progress-stream" || arg == "--stream-progress") {
            desktop::enabled.store(true, std::memory_order_relaxed);
        } else if (arg == "--json") {
            json_path = require_value(i, argc, argv, arg);
        } else if (arg.size() > 1 && arg[0] == '-') {
            throw std::invalid_argument("Unknown option for 'ship': " + arg);
        } else {
            partial_files.push_back(arg);
        }
    }

    for (const std::string& pfile : partial_files) {
        std::string txt = read_file_or_stdin(pfile);
        Pattern2D pat = parse_rle(txt);
        if (pat.cells.empty()) {
            throw std::runtime_error("Partial RLE file contains no live cells: " + pfile);
        }
        cfg.initial_partials.push_back(std::move(pat));
    }

    const RuleSpec rule = parse_rule(rule_str);
    desktop::send_rule(rule);
    const CompiledRule compiled(rule);
    if (desktop::enabled) desktop::serialize<SearchRecord> = serialize_ship_record_json;
    const ShipResult res = run_ship_search(cfg, rule, compiled);

    std::cout << "[golx ship] rule=" << res.rule
              << " vel=(" << res.velocity.dx << "," << res.velocity.dy << ")/" << res.velocity.period
              << " sym=" << ship_symmetry_name(cfg.sym)
              << " width=" << cfg.width << ".." << cfg.max_width
              << " threads=" << cfg.threads
              << " elapsed=" << std::fixed << std::setprecision(4) << res.elapsed_sec << "s\n";
    std::cout << "  solutions=" << res.records.size()
              << " nodes=" << res.nodes_explored
              << " native=" << res.native_solved
              << " cdcl=" << res.cdcl_escalations
              << " nogoods=" << res.nogood_hits
              << " exhausted=" << (res.exhausted ? "true" : "false") << "\n";
    if ((res.records.empty() || show_partials) && res.best_partial_depth > 0) {
        std::cout << "  best_partial_depth=" << res.best_partial_depth << "\n";
    }
    if (show_partials && !res.best_partial_rle.empty()) {
        std::cout << res.best_partial_rle;
        if (res.best_partial_rle.back() != '\n') std::cout << "\n";
    }

    for (size_t i = 0; i < res.records.size(); ++i) {
        const auto& rec = res.records[i];
        std::cout << "  [" << i << "] " << rec.apgcode
                  << " p=" << rec.period
                  << " (" << rec.dx << "," << rec.dy << ")\n"
                  << rec.rle;
    }

    if (!partial_out_path.empty() && !res.best_partial_rle.empty()) {
        if (ends_with_ci(partial_out_path, ".json") || ends_with_ci(partial_out_path, ".jsonl")) {
            write_text_file(partial_out_path, serialize_ship_partial_json(res));
        } else {
            write_text_file(partial_out_path, res.best_partial_rle);
        }
    }

    if (!json_path.empty()) {
        const bool is_jsonl = ends_with_ci(json_path, ".jsonl");
        const std::string out = serialize_records_file(
            res.records, is_jsonl, [](const SearchRecord& r) { return serialize_ship_record_json(r); });
        write_text_file(json_path, out);
    }
    return 0;
}

// =============================================================================
// Subcommand: react
// =============================================================================

int cmd_react(int argc, char** argv) {
    std::string rule_str = "B3/S23";
    std::string input_path;
    std::string catalysts_path;
    std::string json_path;
    bool has_input = false;
    bool has_gpu_flag = false;
    bool explicit_backend_cpu = false;
    bool explicit_backend_gpu = false;
    BackendPref backend_pref = BackendPref::Cpu;
    ReactConfig cfg;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_react_help();
            return 0;
        } else if (arg == "--rule") {
            rule_str = require_value(i, argc, argv, arg);
        } else if (arg == "--mode") {
            std::string m = to_lower_copy(trim_copy(require_value(i, argc, argv, arg)));
            if (m == "drifter" || m == "drift" || m == "dr") {
                cfg.mode = ReactMode::Drifter;
            } else if (m == "catalyst" || m == "cat") {
                cfg.mode = ReactMode::Catalyst;
            } else {
                throw std::invalid_argument("Unknown react mode '" + m + "' (expected drifter or catalyst)");
            }
        } else if (arg == "--input") {
            input_path = require_value(i, argc, argv, arg);
            has_input = true;
        } else if (arg == "--classic") {
            cfg.classic_mode = true;
        } else if (arg == "--catalysts") {
            catalysts_path = require_value(i, argc, argv, arg);
        } else if (arg == "--max-changed") {
            cfg.max_changed = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.max_changed <= 0) throw std::invalid_argument("--max-changed must be > 0");
        } else if (arg == "--max-size") {
            auto [w, h] = parse_wxh_arg(require_value(i, argc, argv, arg), arg);
            cfg.max_width = w;
            cfg.max_height = h;
        } else if (arg == "--max-gen") {
            cfg.max_gen = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.max_gen <= 0) throw std::invalid_argument("--max-gen must be > 0");
        } else if (arg == "--max-restore-gen") {
            cfg.max_restore_gen = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.max_restore_gen <= 0) throw std::invalid_argument("--max-restore-gen must be > 0");
        } else if (arg == "--complete") {
            cfg.complete_background = parse_bool01_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--drop-incomplete") {
            cfg.drop_incomplete = true;
        } else if (arg == "--skip-stable") {
            cfg.skip_stable = true;
        } else if (arg == "--skip-fizzle") {
            cfg.skip_fizzle = true;
        } else if (arg == "--min-period") {
            cfg.min_period = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.min_period < 0) throw std::invalid_argument("--min-period must be >= 0");
        } else if (arg == "--max-outcomes") {
            cfg.max_outcomes = static_cast<size_t>(parse_u64_arg(require_value(i, argc, argv, arg), arg));
        } else if (arg == "--max-time") {
            cfg.max_time_sec = parse_double_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.max_time_sec < 0.0) throw std::invalid_argument("--max-time must be >= 0");
        } else if (arg == "--threads") {
            cfg.threads = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.threads <= 0) throw std::invalid_argument("--threads must be > 0");
        } else if (arg == "--seed") {
            cfg.seed = parse_seed_u64(require_value(i, argc, argv, arg));
        } else if (arg == "--gpu") {
            has_gpu_flag = true;
            cfg.use_gpu = true;
        } else if (arg == "--backend") {
            backend_pref = parse_backend_arg(require_value(i, argc, argv, arg), arg);
            explicit_backend_cpu = (backend_pref == BackendPref::Cpu);
            explicit_backend_gpu = (backend_pref == BackendPref::Gpu);
        } else if (arg == "--progress-stream" || arg == "--stream-progress") {
            desktop::enabled.store(true, std::memory_order_relaxed);
        } else if (arg == "--json") {
            json_path = require_value(i, argc, argv, arg);
        } else {
            throw std::invalid_argument("Unknown option for 'react': " + arg);
        }
    }

    if (has_gpu_flag && explicit_backend_cpu) {
        throw std::invalid_argument("Cannot combine --gpu with --backend cpu");
    }
    if (backend_pref == BackendPref::Gpu || backend_pref == BackendPref::Auto) {
        cfg.use_gpu = true;
    }

    if (has_input) {
        cfg.input_text = read_file_or_stdin(input_path);
    } else if (cfg.classic_mode) {
        cfg.input_text = read_stream_all(std::cin);
    } else {
        throw std::invalid_argument("'react' requires --input <file|-> (or --classic reading stdin)");
    }

    if (trim_copy(cfg.input_text).empty()) {
        throw std::runtime_error("Empty input provided to 'golx react'");
    }

    // Reject comment-only / whitespace-only inputs across all react modes, and empty RLEs
    {
        bool has_content = false;
        bool looks_dr_or_cfg = cfg.classic_mode;
        std::istringstream iss(cfg.input_text);
        std::string ln;
        while (std::getline(iss, ln)) {
            std::string t = trim_copy(ln);
            if (t.empty() || t[0] == '#' || t[0] == ';') continue;
            has_content = true;
            if ((t[0] == 'r' && t.size() > 1 &&
                 (std::isdigit(static_cast<unsigned char>(t[1])) || t[1] == ' ' || t[1] == '-')) ||
                t == "pattern:" || t == "pattern =" || t == "pattern=" ||
                t.rfind("max-changed", 0) == 0 || t.rfind("size", 0) == 0 ||
                t.rfind("symmetry", 0) == 0) {
                looks_dr_or_cfg = true;
            }
        }
        if (!has_content) {
            throw std::runtime_error("Comment-only or empty input provided to 'golx react'");
        }
        if (cfg.mode == ReactMode::Catalyst || !looks_dr_or_cfg) {
            Pattern2D check_pat = parse_rle(cfg.input_text);
            if (check_pat.cells.empty()) {
                throw std::runtime_error("Input RLE contains no live cells");
            }
        }
    }

    if (!catalysts_path.empty()) {
        cfg.catalysts_text = read_file_or_stdin(catalysts_path);
    }

    const bool cuda_avail = cuda::is_cuda_available();
    const char* eff_backend = "cpu";
    if (cfg.mode == ReactMode::Drifter) {
        if (explicit_backend_gpu) {
            std::cerr << "[golx] note: react --mode drifter executes on CPU\n";
        }
    } else {
        if (explicit_backend_gpu && !cuda_avail) {
            std::cerr << "[golx] note: CUDA unavailable, falling back to CPU\n";
        }
        if (cfg.use_gpu && cuda_avail) {
            eff_backend = "gpu";
        }
    }

    const RuleSpec rule = parse_rule(rule_str);
    desktop::send_rule(rule);
    const CompiledRule compiled(rule);
    if (desktop::enabled) desktop::serialize<SearchRecord> = [&cfg](const SearchRecord& r) { return serialize_react_record_json(r, cfg); };
    ReactResult res = run_react_search(cfg, rule, compiled);

    if (cfg.drop_incomplete) {
        res.records.erase(
            std::remove_if(res.records.begin(), res.records.end(),
                           [](const SearchRecord& r) { return !r.completed; }),
            res.records.end());
    }

    const char* mode_name = (res.mode == ReactMode::Catalyst) ? "catalyst" : "drifter";
    std::cout << "[golx react] rule=" << res.rule
              << " mode=" << mode_name
              << " backend=" << eff_backend
              << " threads=" << cfg.threads
              << " elapsed=" << std::fixed << std::setprecision(4) << res.elapsed_sec << "s\n";
    std::cout << "  outcomes=" << res.records.size()
              << " nodes=" << res.nodes_explored
              << " prunes_chg=" << res.prunes_changed
              << " prunes_cons=" << res.prunes_consistency
              << " nogoods=" << res.nogood_hits
              << " exhausted=" << (res.exhausted ? "true" : "false") << "\n";

    for (size_t i = 0; i < res.records.size(); ++i) {
        const auto& rec = res.records[i];
        std::cout << "  [" << i << "] type=" << rec.type
                  << " apgcode=" << (rec.apgcode.empty() ? "-" : rec.apgcode)
                  << " p=" << rec.period
                  << " completed=" << (rec.completed ? "true" : "false") << "\n"
                  << rec.rle;
    }

    if (!json_path.empty()) {
        const bool is_jsonl = ends_with_ci(json_path, ".jsonl");
        const std::string out = serialize_records_file(
            res.records, is_jsonl, [&](const SearchRecord& r) { return serialize_react_record_json(r, cfg); });
        write_text_file(json_path, out);
    }
    return 0;
}

// =============================================================================
// Subcommand: gun
// =============================================================================

int cmd_gun(int argc, char** argv) {
    std::string rule_str = "B3/S23";
    std::string input_path;
    std::string catalysts_path;
    std::string json_path;
    bool has_input = false;
    bool has_gpu_flag = false;
    bool explicit_backend_cpu = false;
    bool explicit_backend_gpu = false;
    BackendPref backend_pref = BackendPref::Cpu;
    GunConfig cfg;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_gun_help();
            return 0;
        } else if (arg == "--rule") {
            rule_str = require_value(i, argc, argv, arg);
        } else if (arg == "--mode") {
            std::string m = to_lower_copy(trim_copy(require_value(i, argc, argv, arg)));
            if (m == "soup") {
                cfg.mode = GunMode::Soup;
            } else if (m == "reaction" || m == "react") {
                cfg.mode = GunMode::Reaction;
            } else {
                throw std::invalid_argument("Unknown gun mode '" + m + "' (expected soup or reaction)");
            }
        } else if (arg == "-n" || arg == "--soups") {
            cfg.soups = parse_u64_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "-s" || arg == "--seed") {
            cfg.seed = require_value(i, argc, argv, arg);
        } else if (arg == "--sym") {
            cfg.symmetry = require_value(i, argc, argv, arg);
        } else if (arg == "--size") {
            auto [w, h] = parse_wxh_arg(require_value(i, argc, argv, arg), arg);
            if (w < 1 || w > 48 || h < 1 || h > 48) {
                throw std::invalid_argument("gun --size width and height must be in [1, 48]");
            }
            cfg.width = w;
            cfg.height = h;
        } else if (arg == "--density") {
            cfg.density_pct = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.density_pct < 1 || cfg.density_pct > 99) {
                throw std::invalid_argument("gun --density must be in [1, 99]");
            }
        } else if (arg == "--use-hashsoup") {
            cfg.use_hashsoup = parse_bool01_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--input") {
            input_path = require_value(i, argc, argv, arg);
            has_input = true;
        } else if (arg == "--catalysts") {
            catalysts_path = require_value(i, argc, argv, arg);
        } else if (arg == "--screen-gen") {
            cfg.screen_gen = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.screen_gen <= 0) throw std::invalid_argument("--screen-gen must be > 0");
        } else if (arg == "--max-gen") {
            cfg.max_gen = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.max_gen <= 0) throw std::invalid_argument("--max-gen must be > 0");
        } else if (arg == "--min-period") {
            cfg.min_period = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.min_period < 1) throw std::invalid_argument("--min-period must be >= 1");
        } else if (arg == "--max-period") {
            cfg.max_period = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.max_period < 1) throw std::invalid_argument("--max-period must be >= 1");
        } else if (arg == "--max-solutions") {
            cfg.max_solutions = static_cast<size_t>(parse_u64_arg(require_value(i, argc, argv, arg), arg));
        } else if (arg == "--max-time") {
            cfg.max_time_sec = parse_double_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.max_time_sec < 0.0) throw std::invalid_argument("--max-time must be >= 0");
        } else if (arg == "--threads") {
            cfg.threads = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (cfg.threads <= 0) throw std::invalid_argument("--threads must be > 0");
        } else if (arg == "--gpu") {
            has_gpu_flag = true;
            cfg.use_gpu = true;
        } else if (arg == "--backend") {
            backend_pref = parse_backend_arg(require_value(i, argc, argv, arg), arg);
            explicit_backend_cpu = (backend_pref == BackendPref::Cpu);
            explicit_backend_gpu = (backend_pref == BackendPref::Gpu);
        } else if (arg == "--progress-stream" || arg == "--stream-progress") {
            desktop::enabled.store(true, std::memory_order_relaxed);
        } else if (arg == "--json") {
            json_path = require_value(i, argc, argv, arg);
        } else {
            throw std::invalid_argument("Unknown option for 'gun': " + arg);
        }
    }

    if (has_gpu_flag && explicit_backend_cpu) {
        throw std::invalid_argument("Cannot combine --gpu with --backend cpu");
    }
    if (backend_pref == BackendPref::Gpu || backend_pref == BackendPref::Auto) {
        cfg.use_gpu = true;
    }
    if (cfg.max_period < cfg.min_period) {
        throw std::invalid_argument("--max-period must be >= --min-period");
    }

    if (cfg.mode == GunMode::Reaction) {
        if (!has_input) {
            throw std::invalid_argument("'gun --mode reaction' requires --input <file.rle|->");
        }
        cfg.input_rle = read_file_or_stdin(input_path);
        if (trim_copy(cfg.input_rle).empty()) {
            throw std::runtime_error("Empty input RLE provided to 'golx gun --mode reaction'");
        }
    } else if (has_input) {
        cfg.input_rle = read_file_or_stdin(input_path);
    }

    if (!catalysts_path.empty()) {
        cfg.catalysts_rle = read_file_or_stdin(catalysts_path);
    }

    // On the original route this preflight serves only to print the
    // explicit-GPU fallback warning. It must NOT initialize CUDA before
    // the timer in the opt-in serial route: its cost is fully charged.
    const bool maybe_serial=detail::gun_cli_queue_requested(cfg,desktop::enabled.load());
    const auto preflight=[&]{
        if(explicit_backend_gpu && !cuda::is_cuda_available())detail::warn_gun_cuda_fallback();
    };
    if(!maybe_serial)preflight();
    const auto checked=[&](auto make){
        try{return make();}
        catch(...){if(maybe_serial)preflight();throw;}
    };
    const RuleSpec rule=checked([&]{return parse_rule(rule_str);});
    desktop::send_rule(rule);
    const CompiledRule compiled=checked([&]{return CompiledRule(rule);});
    const bool serial=maybe_serial && detail::gun_cli_serial_screen(compiled);
    if(maybe_serial && !serial)preflight();
    if (desktop::enabled.load(std::memory_order_relaxed)) {
        desktop::serialize<GunRecord> = serialize_gun_record_json;
    }
    const GunResult res=serial
        ? detail::run_standalone_serial_queue(cfg,rule,compiled,explicit_backend_gpu)
        : run_gun_search(cfg,rule,compiled);

    const char* mode_name = (res.mode == GunMode::Reaction) ? "reaction" : "soup";
    std::cout << "[golx gun] rule=" << res.rule
              << " mode=" << mode_name
              << " backend=" << res.backend
              << " threads=" << cfg.threads
              << " tested=" << res.candidates_tested
              << " screened=" << res.candidates_screened_in
              << " elapsed=" << std::fixed << std::setprecision(4) << res.elapsed_sec << "s"
              << " rate=" << std::setprecision(1) << res.candidates_per_sec << " cands/s\n";
    std::cout << "  guns=" << res.records.size()
              << " exhausted=" << (res.exhausted ? "true" : "false") << "\n";

    for (size_t i = 0; i < res.records.size(); ++i) {
        const auto& rec = res.records[i];
        std::cout << "  [" << i << "] " << rec.apgcode
                  << " p=" << rec.gun_period
                  << " ship=" << rec.ship_apgcode
                  << " ship_p=" << rec.ship_period
                  << " (" << rec.ship_dx << "," << rec.ship_dy << ")"
                  << " x" << rec.ships_per_cycle << "\n"
                  << rec.rle;
    }

    if (!json_path.empty()) {
        const bool is_jsonl = ends_with_ci(json_path, ".jsonl");
        const std::string out = serialize_records_file(
            res.records, is_jsonl, [](const GunRecord& r) { return serialize_gun_record_json(r); });
        write_text_file(json_path, out);
    }
    return 0;
}

// =============================================================================
// Subcommand: verify (Independent eval_lut + SparseTileGrid + encode_apgcode)
// =============================================================================

std::vector<std::pair<int, int>> normalize_coords(const std::vector<std::pair<int, int>>& pts,
                                                  int* out_min_x = nullptr,
                                                  int* out_min_y = nullptr) {
    if (pts.empty()) return {};
    int min_x = pts[0].first, min_y = pts[0].second;
    for (const auto& [x, y] : pts) {
        min_x = std::min(min_x, x);
        min_y = std::min(min_y, y);
    }
    if (out_min_x) *out_min_x = min_x;
    if (out_min_y) *out_min_y = min_y;
    std::vector<std::pair<int, int>> out;
    out.reserve(pts.size());
    for (const auto& [x, y] : pts) {
        out.emplace_back(x - min_x, y - min_y);
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return std::tie(a.second, a.first) < std::tie(b.second, b.first);
    });
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// Independent reference step using exact eval_lut(rule, mask9)
std::vector<std::pair<int, int>> step_exact_eval_lut(const std::vector<std::pair<int, int>>& cells,
                                                     const RuleSpec& rule) {
    if (cells.empty()) return {};
    std::set<std::pair<int, int>> live(cells.begin(), cells.end());
    std::set<std::pair<int, int>> candidates;
    for (const auto& [x, y] : live) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                candidates.emplace(x + dx, y + dy);
            }
        }
    }
    // Canonical bit order: 0=se(+1,+1), 1=s(0,+1), 2=sw(-1,+1), 3=e(+1,0), 4=w(-1,0),
    //                      5=ne(+1,-1), 6=n(0,-1), 7=nw(-1,-1), 8=c(0,0)
    static constexpr int kDx[9] = {+1, 0, -1, +1, -1, +1, 0, -1, 0};
    static constexpr int kDy[9] = {+1, +1, +1, 0, 0, -1, -1, -1, 0};

    std::vector<std::pair<int, int>> next_cells;
    next_cells.reserve(live.size() + 16);
    for (const auto& [cx, cy] : candidates) {
        uint16_t mask9 = 0;
        for (int k = 0; k < 9; ++k) {
            if (live.count({cx + kDx[k], cy + kDy[k]})) {
                mask9 |= static_cast<uint16_t>(1u << k);
            }
        }
        if (eval_lut(rule, mask9) != 0) {
            next_cells.emplace_back(cx, cy);
        }
    }
    std::sort(next_cells.begin(), next_cells.end(), [](const auto& a, const auto& b) {
        return std::tie(a.second, a.first) < std::tie(b.second, b.first);
    });
    return next_cells;
}

int cmd_verify(int argc, char** argv) {
    std::string rule_str = "B3/S23";
    bool rule_explicit = false;
    bool gun_mode = false;
    std::string rle_path = "-";
    bool has_rle_arg = false;
    int expected_period = 0;
    int expected_dx = 0;
    int expected_dy = 0;
    int max_gen = 1024;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_verify_help();
            return 0;
        } else if (arg == "--rule") {
            rule_str = require_value(i, argc, argv, arg);
            rule_explicit = true;
        } else if (arg == "--rle") {
            rle_path = require_value(i, argc, argv, arg);
            has_rle_arg = true;
        } else if (arg == "--gun") {
            gun_mode = true;
        } else if (arg == "--period") {
            expected_period = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (expected_period < 0) throw std::invalid_argument("--period must be >= 0");
        } else if (arg == "--dx") {
            expected_dx = parse_int_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--dy") {
            expected_dy = parse_int_arg(require_value(i, argc, argv, arg), arg);
        } else if (arg == "--max-gen") {
            max_gen = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (max_gen <= 0) throw std::invalid_argument("--max-gen must be > 0");
        } else if (arg == "--progress-stream" || arg == "--stream-progress") {
            desktop::enabled.store(true, std::memory_order_relaxed);
        } else if (arg.size() > 1 && arg[0] == '-') {
            throw std::invalid_argument("Unknown option for 'verify': " + arg);
        } else if (!has_rle_arg) {
            rle_path = arg;
            has_rle_arg = true;
        } else {
            throw std::invalid_argument("Unexpected positional argument for 'verify': " + arg);
        }
    }

    const std::string rle_text = read_file_or_stdin(rle_path);
    std::string rle_rule;
    Pattern2D parsed = parse_rle(rle_text, &rle_rule);

    // Handle LifeHistory state mapping if multistate tokens are present:
    // 1=on/on, 2=bg-off/gen0-on, 3=bg-on/gen0-off
    Pattern2D pat;
    if (!parsed.lh_states.empty() && parsed.lh_states.size() == parsed.cells.size()) {
        for (size_t k = 0; k < parsed.cells.size(); ++k) {
            uint8_t st = parsed.lh_states[k];
            if (st == 1 || st == 2) {
                pat.cells.push_back(parsed.cells[k]);
            }
        }
        pat.width = parsed.width;
        pat.height = parsed.height;
    } else {
        pat = std::move(parsed);
    }

    if (pat.cells.empty()) {
        std::cerr << "[golx verify] FAIL: Empty pattern (no live cells)\n";
        return 1;
    }

    std::string effective_rule = rule_str;
    if (!rule_explicit && !rle_rule.empty() && to_lower_copy(rle_rule) != "lifehistory") {
        effective_rule = rle_rule;
    }

    const RuleSpec rule = parse_rule(effective_rule);
    desktop::send_rule(rule);
    if (rule.lut[0] != 0) {
        std::cerr << "[golx verify] FAIL: B0 rules flip empty space and are unsupported in bounded verification\n";
        return 1;
    }
    const CompiledRule compiled(rule);

    int init_min_x = 0, init_min_y = 0;
    const auto init_norm = normalize_coords(pat.cells, &init_min_x, &init_min_y);

    SparseTileGrid grid(&compiled);
    grid.load_pattern(pat);

    // Cross-check SparseTileGrid step(1) vs exact RuleSpec eval_lut()
    if (pat.cells.size() <= 4096) {
        SparseTileGrid chk1(&compiled);
        chk1.load_pattern(pat);
        chk1.step(1);
        Pattern2D sim1 = chk1.to_pattern();
        std::vector<std::pair<int, int>> lut1 = step_exact_eval_lut(pat.cells, rule);
        if (normalize_coords(sim1.cells) != normalize_coords(lut1)) {
            std::cerr << "[golx verify] FAIL: Internal SparseTileGrid vs eval_lut mismatch at generation 1\n";
            return 1;
        }
    }

    if (gun_mode) {
        GunRecord gun_rec;
        const int gun_max_p = (expected_period > 0) ? expected_period : max_gen;
        desktop::verifying = desktop::enabled.load(std::memory_order_relaxed);
        const bool gun_ok = verify_gun_pattern(pat, rule, compiled, gun_rec, expected_period, gun_max_p);
        desktop::verifying = false;
        desktop::report("verify", true);
        if (!gun_ok) {
            std::cerr << "[golx verify] FAIL: Pattern is not a valid periodic glider/spaceship gun";
            if (expected_period > 0) {
                std::cerr << " with period=" << expected_period;
            }
            std::cerr << " under rule " << rule.canonical_name << "\n";
            return 1;
        }
        std::cout << "[golx verify] OK gun rule=" << gun_rec.rule
                  << " apgcode=" << gun_rec.apgcode
                  << " gun_period=" << gun_rec.gun_period
                  << " ship_period=" << gun_rec.ship_period
                  << " ship_dx=" << gun_rec.ship_dx
                  << " ship_dy=" << gun_rec.ship_dy
                  << " ships_per_cycle=" << gun_rec.ships_per_cycle
                  << " ship_apgcode=" << gun_rec.ship_apgcode
                  << " core_pop=" << gun_rec.core_pop << "\n";
        return 0;
    }

    if (expected_period > 0) {
        for (int t = 1; t <= expected_period; ++t) {
            grid.step(1);
            desktop::advance("verify", 1, expected_period);
            if (grid.population() == 0) {
                std::cerr << "[golx verify] FAIL: Pattern died at generation " << t
                          << " before period=" << expected_period << "\n";
                return 1;
            }
            int64_t cur_min_x = 0, cur_min_y = 0;
            Pattern2D cur_pat = grid.to_pattern(&cur_min_x, &cur_min_y);
            auto cur_norm = normalize_coords(cur_pat.cells);
            if (t < expected_period) {
                if (cur_norm == init_norm) {
                    std::cerr << "[golx verify] FAIL: Pattern repeated prematurely at t=" << t
                              << " < period=" << expected_period << "\n";
                    return 1;
                }
            } else {
                const int64_t actual_dx = cur_min_x - static_cast<int64_t>(init_min_x);
                const int64_t actual_dy = cur_min_y - static_cast<int64_t>(init_min_y);
                if (cur_norm != init_norm || actual_dx != expected_dx || actual_dy != expected_dy) {
                    std::cerr << "[golx verify] FAIL: After period=" << expected_period
                              << ", expected shift=(" << expected_dx << "," << expected_dy
                              << "), got shift=(" << actual_dx << "," << actual_dy
                              << ") shape_match=" << (cur_norm == init_norm ? "true" : "false") << "\n";
                    return 1;
                }
            }
        }
        const std::string apg = encode_apgcode(pat, rule, std::max(expected_period * 2, 1024));
        std::cout << "[golx verify] OK rule=" << rule.canonical_name
                  << " apgcode=" << apg
                  << " period=" << expected_period
                  << " dx=" << expected_dx
                  << " dy=" << expected_dy
                  << " pop=" << init_norm.size() << "\n";
        return 0;
    }

    // Auto-detect period / stabilization up to max_gen
    const int max_p = std::min(max_gen, 4096);
    desktop::verifying = desktop::enabled;
    const auto pinfo = grid.detect_period_or_ship(compiled, max_p, max_gen);
    desktop::verifying = false;
    desktop::report("verify", true);
    if (!pinfo.periodic || pinfo.pathological) {
        std::cerr << "[golx verify] FAIL: Pattern did not stabilize or show periodicity within max_gen="
                  << max_gen << " under rule " << rule.canonical_name << "\n";
        return 1;
    }

    const std::string apg = encode_apgcode(pat, rule, std::max(max_gen, 1024));
    if (apg == "PATHOLOGICAL") {
        std::cerr << "[golx verify] FAIL: Pattern classified as PATHOLOGICAL under rule "
                  << rule.canonical_name << "\n";
        return 1;
    }

    std::cout << "[golx verify] OK rule=" << rule.canonical_name
              << " apgcode=" << apg
              << " period=" << pinfo.period
              << " dx=" << pinfo.dx
              << " dy=" << pinfo.dy
              << " pop=" << init_norm.size() << "\n";
    return 0;
}

// =============================================================================
// Subcommand: rule-info
// =============================================================================

int cmd_rule_info(int argc, char** argv) {
    std::string rule_str = "B3/S23";
    std::string json_path;
    bool got_pos = false;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_rule_info_help();
            return 0;
        } else if (arg == "--rule") {
            rule_str = require_value(i, argc, argv, arg);
        } else if (arg == "--progress-stream" || arg == "--stream-progress") {
            desktop::enabled.store(true, std::memory_order_relaxed);
        } else if (arg == "--json") {
            json_path = require_value(i, argc, argv, arg);
        } else if (arg.size() > 1 && arg[0] == '-') {
            throw std::invalid_argument("Unknown option for 'rule-info': " + arg);
        } else if (!got_pos) {
            rule_str = arg;
            got_pos = true;
        } else {
            throw std::invalid_argument("Unexpected positional argument for 'rule-info': " + arg);
        }
    }

    const CpuFeatures cpu = detect_cpu_features();
    const RuleSpec rule = parse_rule(rule_str);
    desktop::send_rule(rule);
    desktop::advance("rule", 1, 3);
    const CompiledRule compiled(rule, cpu);
    desktop::advance("rule", 1, 3);
    const TriRuleTables& tri = compiled.tri_tables();
    desktop::advance("rule", 1, 3);

    std::cout << "canonical_name:   " << rule.canonical_name << "\n";
    std::cout << "rule_kind:        " << rule_kind_name(rule.kind) << "\n";
    std::cout << "kernel_tier:      " << kernel_tier_name(compiled.tier()) << "\n";
    std::cout << "lut3_ops_count:   " << compiled.lut3_ops().size() << "\n";
    std::cout << "prime_implicants: p0=" << tri.prime_implicants_0.size()
              << " p1=" << tri.prime_implicants_1.size()
              << " use_tseitin_cnf=" << (tri.use_tseitin_cnf() ? "true" : "false") << "\n";
    std::cout << "symmetry:         is_totalistic=" << (rule.sym.is_totalistic ? 1 : 0)
              << " is_isotropic=" << (rule.sym.is_isotropic ? 1 : 0)
              << " rot90=" << (rule.sym.rot90 ? 1 : 0)
              << " rot180=" << (rule.sym.rot180 ? 1 : 0)
              << " flip_h=" << (rule.sym.flip_h ? 1 : 0)
              << " flip_v=" << (rule.sym.flip_v ? 1 : 0)
              << " flip_diag=" << (rule.sym.flip_diag ? 1 : 0)
              << " flip_anti=" << (rule.sym.flip_anti ? 1 : 0) << "\n";
    std::cout << "cpu_features:     avx2=" << (cpu.avx2 ? 1 : 0)
              << " avx512f=" << (cpu.avx512f ? 1 : 0)
              << " avx512bw=" << (cpu.avx512bw ? 1 : 0)
              << " avx512dq=" << (cpu.avx512dq ? 1 : 0)
              << " avx512vl=" << (cpu.avx512vl ? 1 : 0)
              << " avx512vpopcntdq=" << (cpu.avx512vpopcntdq ? 1 : 0)
              << " bmi2=" << (cpu.bmi2 ? 1 : 0) << "\n";

    if (!json_path.empty()) {
        std::ostringstream oss;
        oss << "{\n"
            << "  \"canonical_name\": \"" << json_escape(rule.canonical_name) << "\",\n"
            << "  \"rule_kind\": \"" << rule_kind_name(rule.kind) << "\",\n"
            << "  \"kernel_tier\": \"" << kernel_tier_name(compiled.tier()) << "\",\n"
            << "  \"lut3_ops_count\": " << compiled.lut3_ops().size() << ",\n"
            << "  \"prime_implicants_0\": " << tri.prime_implicants_0.size() << ",\n"
            << "  \"prime_implicants_1\": " << tri.prime_implicants_1.size() << ",\n"
            << "  \"use_tseitin_cnf\": " << (tri.use_tseitin_cnf() ? "true" : "false") << ",\n"
            << "  \"symmetry\": {\n"
            << "    \"is_totalistic\": " << (rule.sym.is_totalistic ? "true" : "false") << ",\n"
            << "    \"is_isotropic\": " << (rule.sym.is_isotropic ? "true" : "false") << ",\n"
            << "    \"rot90\": " << (rule.sym.rot90 ? "true" : "false") << ",\n"
            << "    \"rot180\": " << (rule.sym.rot180 ? "true" : "false") << ",\n"
            << "    \"flip_h\": " << (rule.sym.flip_h ? "true" : "false") << ",\n"
            << "    \"flip_v\": " << (rule.sym.flip_v ? "true" : "false") << ",\n"
            << "    \"flip_diag\": " << (rule.sym.flip_diag ? "true" : "false") << ",\n"
            << "    \"flip_anti\": " << (rule.sym.flip_anti ? "true" : "false") << "\n"
            << "  },\n"
            << "  \"cpu_features\": {\n"
            << "    \"avx2\": " << (cpu.avx2 ? "true" : "false") << ",\n"
            << "    \"avx512f\": " << (cpu.avx512f ? "true" : "false") << ",\n"
            << "    \"avx512bw\": " << (cpu.avx512bw ? "true" : "false") << ",\n"
            << "    \"avx512dq\": " << (cpu.avx512dq ? "true" : "false") << ",\n"
            << "    \"avx512vl\": " << (cpu.avx512vl ? "true" : "false") << ",\n"
            << "    \"avx512vpopcntdq\": " << (cpu.avx512vpopcntdq ? "true" : "false") << ",\n"
            << "    \"bmi2\": " << (cpu.bmi2 ? "true" : "false") << "\n"
            << "  }\n"
            << "}\n";
        write_text_file(json_path, oss.str());
    }
    return 0;
}

// =============================================================================
// Subcommand: bench
// =============================================================================

int cmd_bench(int argc, char** argv) {
    std::string rule_str = "B3/S23";
    int threads = 1;
    uint64_t soups = 8192;
    int gens = 256;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_bench_help();
            return 0;
        } else if (arg == "--rule") {
            rule_str = require_value(i, argc, argv, arg);
        } else if (arg == "--threads") {
            threads = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (threads <= 0) throw std::invalid_argument("--threads must be > 0");
        } else if (arg == "--soups") {
            soups = parse_u64_arg(require_value(i, argc, argv, arg), arg);
            if (soups == 0) throw std::invalid_argument("--soups must be > 0");
        } else if (arg == "--gens") {
            gens = parse_int_arg(require_value(i, argc, argv, arg), arg);
            if (gens <= 0) throw std::invalid_argument("--gens must be > 0");
        } else if (arg == "--progress-stream" || arg == "--stream-progress") {
            desktop::enabled.store(true, std::memory_order_relaxed);
        } else {
            throw std::invalid_argument("Unknown option for 'bench': " + arg);
        }
    }

    const CpuFeatures cpu = detect_cpu_features();

    const auto tc0 = std::chrono::steady_clock::now();
    const RuleSpec rule = parse_rule(rule_str);
    desktop::send_rule(rule);
    const CompiledRule compiled(rule, cpu);
    const auto tc1 = std::chrono::steady_clock::now();
    const double compile_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

    const auto tt0 = std::chrono::steady_clock::now();
    const TriRuleTables& tri = compiled.tri_tables();
    const auto tt1 = std::chrono::steady_clock::now();
    const double tri_ms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();

    // Benchmark 1: BatchGrid8x64 step throughput
    const SoupSeed base_seed = hashsoup("golx_bench_0", "C1");
    const uint64_t batches_total = std::max<uint64_t>(1ULL, (soups + 7ULL) / 8ULL);
    std::vector<uint64_t> checksums(static_cast<size_t>(threads), 0);

    const auto tb0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&, t]() {
                BatchGrid8x64 grid;
                const uint64_t b0 = (batches_total * static_cast<uint64_t>(t)) / static_cast<uint64_t>(threads);
                const uint64_t b1 = (batches_total * static_cast<uint64_t>(t + 1)) / static_cast<uint64_t>(threads);
                uint64_t local_chk = 0;
                for (uint64_t b = b0; b < b1; ++b) {
                    grid.clear();
                    for (int l = 0; l < 8; ++l) {
                        grid.load_seed(l, base_seed);
                        grid.lanes[static_cast<size_t>(24) * 8 + static_cast<size_t>(l)] ^= (b + static_cast<uint64_t>(l));
                    }
                    grid.step(compiled, cpu, gens);
                    local_chk ^= grid.lanes[32 * 8];
                    desktop::advance("batches", 1, batches_total);
                }
                checksums[static_cast<size_t>(t)] = local_chk;
            });
        }
        for (auto& th : workers) th.join();
    }
    const auto tb1 = std::chrono::steady_clock::now();
    const double batch_sec = std::chrono::duration<double>(tb1 - tb0).count();
    const double batch_cells = static_cast<double>(batches_total) * 8.0 * 64.0 * 64.0 * static_cast<double>(gens);
    const double batch_gcps = (batch_sec > 0.0) ? (batch_cells / batch_sec / 1e9) : 0.0;

    // Benchmark 2: SparseTileGrid step throughput on R-pentomino
    const Pattern2D rpent = parse_rle("b2o$2o$bo!");
    const int sparse_gens = std::max(gens, 512);
    const auto ts0 = std::chrono::steady_clock::now();
    uint64_t sparse_pop = 0;
    {
        SparseTileGrid sgrid(&compiled);
        sgrid.load_pattern(rpent, 0, 0);
        if (desktop::enabled) {
            desktop::done.store(0);
            desktop::report("sparse", true);
            for (int left = sparse_gens; left > 0;) {
                const int n = std::min(left, 32);
                sgrid.step(n);
                left -= n;
                desktop::advance("sparse", n, sparse_gens);
            }
        } else {
            sgrid.step(sparse_gens);
        }
        sparse_pop = sgrid.population();
    }
    const auto ts1 = std::chrono::steady_clock::now();
    const double sparse_sec = std::chrono::duration<double>(ts1 - ts0).count();
    const double sparse_gps = (sparse_sec > 0.0) ? (static_cast<double>(sparse_gens) / sparse_sec) : 0.0;

    uint64_t total_chk = 0;
    for (uint64_t c : checksums) total_chk ^= c;

    std::cout << "[golx bench] rule=" << rule.canonical_name
              << " tier=" << kernel_tier_name(compiled.tier())
              << " lut3_ops=" << compiled.lut3_ops().size()
              << " threads=" << threads << "\n";
    std::cout << std::fixed << std::setprecision(3)
              << "  compile_ms=" << compile_ms
              << " tri_tables_ms=" << tri_ms
              << " tri_ac_entries=" << tri.tri_ac.size() << "\n";
    std::cout << std::setprecision(4)
              << "  BatchGrid8x64: soups=" << (batches_total * 8ULL)
              << " gens=" << gens
              << " elapsed=" << batch_sec << "s"
              << " throughput=" << std::setprecision(3) << batch_gcps << " Gcell-steps/s"
              << " (chk=0x" << std::hex << total_chk << std::dec << ")\n";
    std::cout << std::setprecision(4)
              << "  SparseTileGrid: gens=" << sparse_gens
              << " elapsed=" << sparse_sec << "s"
              << " rate=" << std::setprecision(1) << sparse_gps << " gens/s"
              << " (final_pop=" << sparse_pop << ")\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_global_help();
        return 1;
    }

    const std::string sub = argv[1];
    if (sub == "-h" || sub == "--help" || sub == "help") {
        print_global_help();
        return 0;
    }
    if (sub == "--version" || sub == "-V") {
        std::cout << "golx 1.0.0\n";
        return 0;
    }

    desktop::reset();

    try {
        if (sub == "soup") {
            return cmd_soup(argc, argv);
        } else if (sub == "ship") {
            return cmd_ship(argc, argv);
        } else if (sub == "react") {
            return cmd_react(argc, argv);
        } else if (sub == "gun") {
            return cmd_gun(argc, argv);
        } else if (sub == "verify") {
            return cmd_verify(argc, argv);
        } else if (sub == "rule-info") {
            return cmd_rule_info(argc, argv);
        } else if (sub == "bench") {
            return cmd_bench(argc, argv);
        } else {
            std::cerr << "Unknown subcommand '" << sub << "'. Run 'golx --help' for usage.\n";
            return 2;
        }
    } catch (const std::exception& ex) {
        std::cerr << "[golx error] " << ex.what() << "\n";
        return 2;
    }
}
