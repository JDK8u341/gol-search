#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#include "golx/common/cpu_features.hpp"
#include "golx/common/hashsoup.hpp"
#include "golx/common/rle.hpp"
#include "golx/common/types.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/cuda/catalyst_cuda.hpp"
#include "golx/cuda/gpu_rule_plan.hpp"
#include "golx/cuda/gun_cuda.hpp"
#include "golx/cuda/soup_cuda.hpp"
#include "../src/cuda/period_history.hpp"
#include "../src/cuda/shape_match.hpp"
#include "golx/engines/gun_engine.hpp"
#include "golx/engines/react_engine.hpp"
#include "golx/engines/ship_engine.hpp"
#include "golx/engines/soup_engine.hpp"
#include "golx/progress.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

template <typename Fn>
bool throws_invalid_arg(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

std::string encode_map(const std::array<uint8_t, 512>& lut) {
    static constexpr char kB64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out = "MAP";
    for (int ch = 0; ch < 86; ++ch) {
        int val = 0;
        for (int b = 0; b < 6; ++b) {
            int map_idx = ch * 6 + b;
            int bit = 0;
            if (map_idx < 512) {
                uint16_t c = static_cast<uint16_t>((map_idx >> 4) & 1);
                uint16_t hi = static_cast<uint16_t>((map_idx >> 5) & 0xF);
                uint16_t lo = static_cast<uint16_t>(map_idx & 0xF);
                uint16_t idx = static_cast<uint16_t>((c << 8) | (hi << 4) | lo);
                bit = lut[idx] & 1u;
            }
            val = (val << 1) | bit;
        }
        out.push_back(kB64[val]);
    }
    return out;
}

std::string encode_hex128(const std::array<uint8_t, 512>& lut) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(128);
    for (int i = 0; i < 128; ++i) {
        int nib = 0;
        for (int b = 0; b < 4; ++b) {
            nib = (nib << 1) | (lut[static_cast<size_t>(i * 4 + b)] & 1u);
        }
        out.push_back(kHex[nib]);
    }
    return out;
}

void assert_soup_results_equal(const golx::SoupResult& a, const golx::SoupResult& b, const char* tag) {
    if (a.rule != b.rule || a.symmetry != b.symmetry || a.seed != b.seed ||
        a.soups_completed != b.soups_completed ||
        a.stage_a_stabilized != b.stage_a_stabilized ||
        a.stage_b_promoted != b.stage_b_promoted ||
        a.total_objects != b.total_objects ||
        a.census != b.census ||
        a.sample_indices != b.sample_indices ||
        a.sample_censuses != b.sample_censuses) {
        std::cerr << "[FAIL] Soup parity mismatch (" << tag << "): "
                  << "completed=" << a.soups_completed << "/" << b.soups_completed
                  << " stageA=" << a.stage_a_stabilized << "/" << b.stage_a_stabilized
                  << " stageB=" << a.stage_b_promoted << "/" << b.stage_b_promoted
                  << " objs=" << a.total_objects << "/" << b.total_objects
                  << " census_sz=" << a.census.size() << "/" << b.census.size()
                  << " samples_sz=" << a.sample_censuses.size() << "/" << b.sample_censuses.size()
                  << "\n";
        ++g_failures;
    }
}

void assert_react_results_equal(const golx::ReactResult& a, const golx::ReactResult& b, const char* tag) {
    CHECK(a.rule == b.rule);
    CHECK(a.mode == b.mode);
    if (a.records.size() != b.records.size()) {
        std::cerr << "[FAIL] React record count mismatch (" << tag << "): "
                  << a.records.size() << " vs " << b.records.size() << "\n";
        ++g_failures;
        return;
    }
    for (size_t i = 0; i < a.records.size(); ++i) {
        const auto& ra = a.records[i];
        const auto& rb = b.records[i];
        if (ra.type != rb.type || ra.rule != rb.rule || ra.apgcode != rb.apgcode ||
            ra.rle != rb.rle || ra.period != rb.period || ra.dx != rb.dx || ra.dy != rb.dy ||
            ra.completed != rb.completed || ra.verified != rb.verified ||
            ra.active_rle != rb.active_rle || ra.catalyst_rles != rb.catalyst_rles) {
            std::cerr << "[FAIL] React record mismatch at index " << i << " (" << tag << ")\n";
            ++g_failures;
        }
    }
}

void assert_gun_records_equal(const std::vector<golx::GunRecord>& a,
                              const std::vector<golx::GunRecord>& b,
                              const char* tag) {
    if (a.size() != b.size()) {
        std::cerr << "[FAIL] Gun record count mismatch (" << tag << "): "
                  << a.size() << " vs " << b.size() << "\n";
        ++g_failures;
        return;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const auto& ga = a[i];
        const auto& gb = b[i];
        if (ga.type != gb.type || ga.rule != gb.rule || ga.apgcode != gb.apgcode ||
            ga.rle != gb.rle || ga.gun_period != gb.gun_period ||
            ga.emission_period != gb.emission_period || ga.ship_period != gb.ship_period ||
            ga.ship_dx != gb.ship_dx || ga.ship_dy != gb.ship_dy ||
            ga.ships_per_cycle != gb.ships_per_cycle || ga.ship_apgcode != gb.ship_apgcode ||
            ga.core_pop != gb.core_pop || ga.core_width != gb.core_width ||
            ga.core_height != gb.core_height || ga.source_index != gb.source_index ||
            ga.verified != gb.verified) {
            std::cerr << "[FAIL] Gun record mismatch at index " << i << " (" << tag << ")\n";
            ++g_failures;
        }
    }
}

// =============================================================================
// 1. Exhaustive 512-Mask GPU-vs-CPU Rule Parity
// =============================================================================
template<class Index, int Height>
void check_stencil(const Index& index, int i, uint32_t (&rows)[Height]) {
    auto match = [&]() { return index.match([&](int y) { return rows[y]; }); };
    CHECK(match() == i);
    // Flip every bit, including the unused corners of the window.
    // The same entry must match exactly outside its Moore-2 halo.
    for (int y = 0; y < Height; ++y) {
        for (int x = 0; x < 16; ++x) {
            bool touches = false;
            for (int r = std::max(0, y - 2); r <= std::min(Height - 1, y + 2); ++r) {
                for (int c = std::max(0, x - 2); c <= std::min(15, x + 2); ++c) {
                    touches |= ((rows[r] >> c) & 1u) != 0u;
                }
            }
            rows[y] ^= 1u << x;
            CHECK((match() == i) == !touches);
            rows[y] ^= 1u << x;
        }
    }
}

void test_ash_index() {
    constexpr auto ash = golx::cuda::detail::make_ash_table();
    unsigned counts[golx::cuda::GpuAshStripPlan::kNumShapes]{};
    for (int i = 0; i < ash.count; ++i) {
        const auto& p = ash.patterns[i];
        ++counts[p.id];
        const int anchor = std::countr_zero(p.bits);
        CHECK(ash.index.anchor[i] == anchor);
        uint32_t rows[8]{};
        for (int y = 0; y < 4; ++y) {
            rows[y + 2] = ((p.bits >> (4 * y)) & 15u) << (7 - anchor);
        }
        check_stencil(ash.index, i, rows);
    }
    const unsigned expected[] = {1, 2, 2, 4, 4, 1, 2, 1};
    CHECK(std::equal(std::begin(counts), std::end(counts), std::begin(expected)));
}

void test_ship_index() {
    using namespace golx;
    using namespace golx::cuda;
    for (const char* text : {"B3/S23", "B3/S2-i34q", "B36/S23"}) {
        const auto table = build_gpu_ship_peel_table(CompiledRule(parse_rule(text)));
        const auto ships = cuda::detail::make_device_ships(&table);
        CHECK(table.num_entries > 0);
        for (unsigned i = 0; i < table.num_entries; ++i) {
            const auto& e = table.entries[i];
            const int anchor = std::countr_zero(e.bb);
            uint32_t rows[10]{};
            for (int y = 0; y < e.h; ++y) {
                rows[y + 2] = unsigned((e.bb >> (8 * y)) & 255u) << (7 - anchor);
            }
            CHECK(ships.index.anchor[i] == anchor);
            check_stencil(ships.index, i, rows);
        }
    }
    // Same 12-bit key, different suffixes, a duplicate and a disconnected shape.
    GpuShipPeelTable table{};
    table.num_entries = 4;
    table.entries[0].bb = 15;
    table.entries[0].w = 4;
    table.entries[0].h = 1;
    table.entries[1] = table.entries[0];
    table.entries[1].bb = 7;
    table.entries[1].w = 3;
    table.entries[2] = table.entries[1];
    table.entries[3] = table.entries[0];
    table.entries[3].bb = 9;
    const auto ships = cuda::detail::make_device_ships(&table);
    auto match = [&](uint32_t bits) {
        return ships.index.match([&](int y) { return y == 2 ? bits << 7 : 0u; });
    };
    CHECK(match(15) == 0);
    CHECK(match(7) == 1);
    CHECK(match(9) == -1);
}

void test_indexed_period_history() {
    // Include deliberate bucket collisions, resets without clearing memory,
    // wraparound, periods 1 and 32, and different populations at equal hash.
    golx::cuda::detail::PeriodHistory history{};
    struct Entry { uint64_t a, b; uint32_t pop; };
    Entry ref[32]{};
    uint32_t random = 0x723bda1u;
    for (int period = 1; period <= 40; ++period) {
        int count = 0, candidate = 0, expected = 0;
        for (int k = 0; k < 600; ++k) {
            random = random * 1664525u + 1013904223u;
            const unsigned v = k < 300 ? k % period : random >> 26;
            Entry e{uint64_t(v / 4) * 128 + (v & 1u), v >> 1, v & 2u};
            if (k % 107 == 0) ++e.pop;
            if (k % 121 == 0) ++e.b;
            auto equal = [&](int d) {
                const auto& prev = ref[(k - d) & 31];
                return prev.a == e.a && prev.b == e.b && prev.pop == e.pop;
            };
            const bool matched = expected && equal(expected);
            if (!matched) {
                expected = 0;
                for (int d = 1; d <= std::min(k, 32); ++d) {
                    if (equal(d)) { expected = d; break; }
                }
            }
            ref[k & 31] = e;
            CHECK(history.append(e.a, e.b, e.pop, count, candidate) == matched);
            CHECK(candidate == expected);
            CHECK(count == k + 1);
        }
    }
}

void test_gpu_rule_plan_and_512_masks() {
    using namespace golx;
    using namespace golx::cuda;

    const bool has_gpu = is_cuda_available();

    std::array<uint8_t, 512> asym_lut{};
    for (uint16_t m = 1; m < 512; ++m) {
        asym_lut[m] = static_cast<uint8_t>(((m * 37u + 13u) >> 3) & 1u);
    }
    std::array<uint8_t, 512> parity_lut{};
    for (uint16_t m = 1; m < 512; ++m) {
        parity_lut[m] = static_cast<uint8_t>(std::popcount(m) & 1);
    }
    std::array<uint8_t, 512> dense_lut{};
    for (uint16_t m = 0; m < 512; ++m) {
        dense_lut[m] = static_cast<uint8_t>((std::popcount(static_cast<uint16_t>(m ^ 0x15Au)) * 3 + (m & 7)) & 1);
    }

    auto verify_rule_512 = [&](const std::string& rule_str, bool check_lut512_override = false) {
        const RuleSpec spec = parse_rule(rule_str);
        const CompiledRule cr(spec);
        GpuRulePlan plan = build_gpu_rule_plan(cr);

        for (int m = 0; m < 512; ++m) {
            const uint8_t word_bit = static_cast<uint8_t>((plan.lut_words[m >> 5] >> (m & 31)) & 1u);
            CHECK(word_bit == (spec.lut[static_cast<size_t>(m)] & 1u));
        }
        if (plan.tier != GpuRuleTier::Lut512Fallback) {
            CHECK(plan.num_regs <= GpuRulePlan::kMaxGpuRegs);
            CHECK(plan.num_ops <= GpuRulePlan::kMaxGpuOps);
        }

        if (has_gpu) {
            uint8_t out_512[512]{};
            CHECK(eval_lut_masks_cuda(plan, out_512));
            for (uint16_t m = 0; m < 512; ++m) {
                if (out_512[m] != eval_lut(spec, m)) {
                    std::cerr << "[FAIL] 512-mask mismatch for rule '" << rule_str
                              << "' at mask " << m << "\n";
                    ++g_failures;
                    break;
                }
            }
            if (check_lut512_override) {
                GpuRulePlan fb = plan;
                fb.tier = GpuRuleTier::Lut512Fallback;
                fb.num_ops = 0;
                uint8_t fb_512[512]{};
                CHECK(eval_lut_masks_cuda(fb, fb_512));
                for (uint16_t m = 0; m < 512; ++m) {
                    if (fb_512[m] != eval_lut(spec, m)) {
                        std::cerr << "[FAIL] Lut512Fallback mismatch for rule '" << rule_str
                                  << "' at mask " << m << "\n";
                        ++g_failures;
                        break;
                    }
                }
            }
        } else {
            uint8_t out_512[512]{};
            CHECK(!eval_lut_masks_cuda(plan, out_512));
        }
    };

    // Representative tiers
    {
        const RuleSpec life = parse_rule("B3/S23");
        const CompiledRule cr_life(life);
        CHECK(build_gpu_rule_plan(cr_life).tier == GpuRuleTier::B3S23Fast);
        verify_rule_512("B3/S23", true);
    }
    {
        const RuleSpec hl = parse_rule("B36/S23");
        const CompiledRule cr_hl(hl);
        CHECK(build_gpu_rule_plan(cr_hl).tier == GpuRuleTier::TotalisticBS);
        verify_rule_512("B36/S23");
        verify_rule_512("B3678/S34678");
    }
    {
        const RuleSpec tlife = parse_rule("B3/S2-i34q");
        const CompiledRule cr_tlife(tlife);
        CHECK(build_gpu_rule_plan(cr_tlife).tier == GpuRuleTier::IntPatch);
        verify_rule_512("B3/S2-i34q", true);
    }
    verify_rule_512("B2e3-jnqr8/S234cijrty", true);

    // All 102 Hensel INT classes (51 Birth + 51 Survival)
    static constexpr const char* kLetters[9] = {
        "", "ce", "ceaikn", "ceaiknjqry", "ceaiknjqrytwz", "ceaiknjqry", "ceaikn", "ce", ""
    };
    int count_102 = 0;
    for (int side = 0; side < 2; ++side) {
        for (int k = 0; k <= 8; ++k) {
            std::string lets = kLetters[k];
            if (lets.empty()) {
                std::string r = (side == 0) ? ("B" + std::to_string(k) + "/S")
                                            : ("B/S" + std::to_string(k));
                verify_rule_512(r);
                ++count_102;
            } else {
                for (char ch : lets) {
                    std::string r = (side == 0)
                                        ? ("B" + std::to_string(k) + ch + "/S")
                                        : ("B/S" + std::to_string(k) + ch);
                    verify_rule_512(r);
                    ++count_102;
                }
            }
        }
    }
    CHECK(count_102 == 102);

    // Golly MAP (symmetric, asymmetric, parity/dense) + 128-hex + forced Lut512Fallback
    verify_rule_512(encode_map(parse_rule("B3/S23").lut));
    verify_rule_512(encode_map(asym_lut), true);
    verify_rule_512(encode_map(parity_lut), true);
    verify_rule_512(encode_map(dense_lut), true);
    verify_rule_512(encode_hex128(parse_rule("B3/S2-i34q").lut), true);
    verify_rule_512(encode_hex128(asym_lut), true);
}

// =============================================================================
// 2. hashsoup_batch_cuda vs CPU golx::hashsoup Parity
// =============================================================================
void test_hashsoup_batch_cuda() {
    using namespace golx;
    using namespace golx::cuda;

    const bool has_gpu = is_cuda_available();

    const std::vector<std::string> syms = {
        "C1", "G1", "D2_x", "D2_xo", "D2_+1", "D2_+2", "D2_+1_gO1s0",
        "C2_1", "C2_2", "C2_4", "D4_+1", "D4_+2", "D4_+4",
        "D8_1", "D8_4", "10x10", "H4_+1"
    };

    struct PrefixCase {
        std::string prefix;
        uint64_t start_idx;
        uint32_t count;
    };

    const std::vector<PrefixCase> cases = {
        {"k_test_", 0, 16},
        {"l_test_", 0, 16},  // C2_2 l_ prefix exception!
        {"@stripped_at_", 100, 16},
        {std::string(36, 'a') + "_", 0, 8},
        {std::string(52, 'b') + "_", 1000, 16},  // crosses 56-byte SHA-256 boundary!
        {std::string(64, 'c') + "_", 99999, 8},   // multi-block SHA-256
        {std::string(120, 'd') + "_", 1234567, 8},
    };

    for (const auto& sym : syms) {
        for (const auto& tc : cases) {
            std::vector<SoupSeed> gpu_seeds;
            if (!has_gpu) {
                CHECK(!hashsoup_batch_cuda(tc.prefix, sym, tc.start_idx, tc.count, gpu_seeds));
                continue;
            }
            CHECK(hashsoup_batch_cuda(tc.prefix, sym, tc.start_idx, tc.count, gpu_seeds));
            CHECK(gpu_seeds.size() == tc.count);
            for (uint32_t i = 0; i < tc.count; ++i) {
                const SoupSeed cpu_s = hashsoup(tc.prefix + std::to_string(tc.start_idx + i), sym);
                const SoupSeed& gpu_s = gpu_seeds[i];
                if (cpu_s.width != gpu_s.width || cpu_s.height != gpu_s.height ||
                    cpu_s.rows != gpu_s.rows) {
                    std::cerr << "[FAIL] hashsoup mismatch sym=" << sym
                              << " prefix_len=" << tc.prefix.size()
                              << " idx=" << (tc.start_idx + i) << "\n";
                    ++g_failures;
                    break;
                }
            }
        }
    }
}

// =============================================================================
// 3. run_soup_search GPU-vs-CPU Equivalence + Edge Cases + B0 Rejection
// =============================================================================
void test_soup_gpu_vs_cpu_equivalence() {
    using namespace golx;

    auto check_pair = [&](SoupConfig cfg, const std::string& rule_str, const char* tag) {
        const RuleSpec spec = parse_rule(rule_str);
        const CompiledRule cr(spec);
        cfg.use_gpu = false;
        const SoupResult r_cpu = run_soup_search(cfg, spec, cr);
        cfg.use_gpu = true;
        const SoupResult r_gpu = run_soup_search(cfg, spec, cr);
        assert_soup_results_equal(r_cpu, r_gpu, tag);
    };

    // B3/S23 across symmetries + fallback + PRNG
    {
        SoupConfig cfg;
        cfg.soups = 128;
        cfg.seed = "m5_b3s23_c1_";
        cfg.symmetry = "C1";
        cfg.threads = 2;
        cfg.stage_a_max_gen = 256;
        cfg.max_gen = 4000;
        cfg.sample_count = 32;
        check_pair(cfg, "B3/S23", "B3S23_C1");
    }
    {
        SoupConfig cfg;
        cfg.soups = 64;
        cfg.seed = "m5_d2p1_";
        cfg.symmetry = "D2_+1";
        cfg.threads = 2;
        cfg.max_gen = 3000;
        cfg.sample_count = 16;
        check_pair(cfg, "B3/S23", "B3S23_D2_+1");
    }
    {
        SoupConfig cfg;
        cfg.soups = 32;
        cfg.seed = "k_m5_c22_";
        cfg.symmetry = "C2_2";
        cfg.threads = 1;
        cfg.max_gen = 2000;
        cfg.sample_count = 8;
        check_pair(cfg, "B3/S23", "B3S23_C2_2_k");

        cfg.seed = "l_m5_c22_";
        check_pair(cfg, "B3/S23", "B3S23_C2_2_l");
    }
    {
        SoupConfig cfg;
        cfg.soups = 64;
        cfg.seed = "m5_10x10_";
        cfg.symmetry = "10x10";
        cfg.threads = 2;
        cfg.max_gen = 2000;
        cfg.sample_count = 64;
        // Verify empty-soup sample_censuses slots are preserved identically
        const RuleSpec life = parse_rule("B3/S23");
        const CompiledRule cr(life);
        cfg.use_gpu = false;
        const SoupResult r_cpu = run_soup_search(cfg, life, cr);
        cfg.use_gpu = true;
        const SoupResult r_gpu = run_soup_search(cfg, life, cr);
        assert_soup_results_equal(r_cpu, r_gpu, "B3S23_10x10_empty_samples");
        CHECK(r_cpu.sample_censuses.size() == 64);
        bool saw_empty_sample = false;
        for (const auto& [idx, sc] : r_cpu.sample_censuses) {
            (void)idx;
            if (sc.empty()) {
                saw_empty_sample = true;
                break;
            }
        }
        CHECK(saw_empty_sample);
    }
    {
        SoupConfig cfg;
        cfg.soups = 32;
        cfg.seed = "m5_8x32_";
        cfg.symmetry = "8x32";
        cfg.threads = 2;
        cfg.max_gen = 1500;
        cfg.sample_count = 8;
        check_pair(cfg, "B3/S23", "B3S23_8x32_fallback");
    }
    {
        SoupConfig cfg;
        cfg.soups = 64;
        cfg.seed = "m5_prng_";
        cfg.symmetry = "C1";
        cfg.use_hashsoup = false;
        cfg.threads = 4;
        cfg.max_gen = 2000;
        cfg.sample_count = 16;
        check_pair(cfg, "B3/S23", "B3S23_PRNG_t4");
    }

    // TotalisticBS, INT (IntPatch & Robdd3Lut), MAP (sym & asym), 128-hex
    {
        SoupConfig cfg;
        cfg.soups = 64;
        cfg.seed = "m5_hl_";
        cfg.symmetry = "C1";
        cfg.threads = 2;
        cfg.max_gen = 2000;
        cfg.sample_count = 16;
        check_pair(cfg, "B36/S23", "HighLife_C1");
    }
    {
        SoupConfig cfg;
        cfg.soups = 64;
        cfg.seed = "m5_tlife_";
        cfg.symmetry = "C1";
        cfg.threads = 2;
        cfg.max_gen = 2000;
        cfg.sample_count = 16;
        check_pair(cfg, "B3/S2-i34q", "INT_tlife_C1");
    }
    {
        SoupConfig cfg;
        cfg.soups = 24;
        cfg.seed = "m5_semiexp_";
        cfg.symmetry = "C1";
        cfg.threads = 2;
        cfg.stage_a_max_gen = 64;
        cfg.max_gen = 300;
        cfg.sample_count = 8;
        check_pair(cfg, "B2e3-jnqr8/S234cijrty", "INT_semi_explosive");
    }
    {
        const RuleSpec life = parse_rule("B3/S23");
        std::array<uint8_t, 512> asym_lut = life.lut;
        asym_lut[0x0FE] = 1;  // break all non-identity D8 symmetries
        asym_lut[0x001] = 1;  // se=1 only -> birth asymmetry (lut[0] still 0!)

        SoupConfig cfg;
        cfg.soups = 32;
        cfg.seed = "m5_map_";
        cfg.symmetry = "C1";
        cfg.threads = 2;
        cfg.stage_a_max_gen = 64;
        cfg.max_gen = 240;
        cfg.sample_count = 8;
        check_pair(cfg, encode_map(life.lut), "MAP_B3S23");
        check_pair(cfg, encode_map(asym_lut), "MAP_asymmetric");
        check_pair(cfg, encode_hex128(parse_rule("B3/S2-i34q").lut), "HEX128_tlife");
    }

    // Edge cases: max_gen == 0, stage_a_max_gen == 0 (even & odd max_gen), odd max_gen
    {
        SoupConfig cfg;
        cfg.soups = 16;
        cfg.seed = "m5_edge_";
        cfg.symmetry = "C1";
        cfg.threads = 1;
        cfg.sample_count = 16;

        cfg.max_gen = 0;
        cfg.stage_a_max_gen = 256;
        check_pair(cfg, "B3/S23", "edge_maxgen_0");

        cfg.stage_a_max_gen = 0;
        cfg.max_gen = 200;
        check_pair(cfg, "B3/S23", "edge_stageA0_even");

        cfg.stage_a_max_gen = 0;
        cfg.max_gen = 257;
        check_pair(cfg, "B3/S23", "edge_stageA0_odd");

        cfg.stage_a_max_gen = 64;
        cfg.max_gen = 257;
        check_pair(cfg, "B3/S23", "edge_odd_maxgen_257");
        check_pair(cfg, "B3/S2-i34q", "edge_odd_maxgen_257_INT");
    }

    // B0 rejection on both CPU and GPU
    {
        const RuleSpec b0 = parse_rule("B0/S23");
        const CompiledRule cr_b0(b0);
        SoupConfig cfg;
        cfg.soups = 8;
        cfg.use_gpu = false;
        CHECK(throws_invalid_arg([&] { (void)run_soup_search(cfg, b0, cr_b0); }));
        cfg.use_gpu = true;
        CHECK(throws_invalid_arg([&] { (void)run_soup_search(cfg, b0, cr_b0); }));
    }

#ifdef GOLX_HAS_CUDA
    // Regression (Gate 2): RAII StreamSyncGuard synchronizes active streams on callback throw
    if (cuda::is_cuda_available()) {
        const RuleSpec life = parse_rule("B3/S23");
        const CompiledRule cr_life(life);
        const cuda::GpuRulePlan plan = cuda::build_gpu_rule_plan(cr_life);
        cuda::GpuSoupBatchConfig bcfg;
        bcfg.total_soups = 4096;
        bcfg.seed_prefix = "g2_syncguard_";
        bcfg.symmetry = "C1";
        bcfg.use_hashsoup = true;
        bcfg.eff_stage_a_max = 128;
        bcfg.max_gen = 1000;
        bcfg.stage_b_max_delta = 768;
        bcfg.batch_size = 512;

        bool threw = false;
        try {
            (void)cuda::eval_soups_pipeline_cuda(
                plan,
                bcfg,
                [](const std::vector<cuda::GpuSoupResultItem>&, uint64_t, uint64_t) {
                    throw std::runtime_error("intentional_stream_sync_guard_abort");
                },
                {});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);

        // Immediate subsequent GPU soup search must succeed with exact CPU parity & zero CUDA errors
        SoupConfig post_cfg;
        post_cfg.soups = 128;
        post_cfg.seed = "g2_post_throw_";
        post_cfg.symmetry = "C1";
        post_cfg.threads = 2;
        post_cfg.max_gen = 2000;
        post_cfg.sample_count = 16;
        check_pair(post_cfg, "B3/S23", "post_stream_sync_guard_parity");
    }
#endif
}

// =============================================================================
// 4. run_react_search (--mode catalyst & drifter) GPU-vs-CPU Equivalence
// =============================================================================
void test_catalyst_and_drifter_gpu_vs_cpu() {
    using namespace golx;

    // B3/S23 catalyst: glider + eater1 & block (>= 64 1-cat and >= 64 2-cat candidates)
    {
        const RuleSpec life = parse_rule("B3/S23");
        const CompiledRule cr_life(life);
        ReactConfig cfg;
        cfg.mode = ReactMode::Catalyst;
        cfg.input_text = "x = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n";
        cfg.catalysts_text =
            "#N eater1\nx = 4, y = 4, rule = B3/S23\n2o$obo$2bo$2b2o!\n"
            "#N block\nx = 2, y = 2, rule = B3/S23\n2o$2o!\n";
        cfg.max_changed = 24;
        cfg.max_width = 24;
        cfg.max_height = 24;
        cfg.max_gen = 40;
        cfg.max_restore_gen = 32;
        cfg.max_outcomes = 32;  // forces 2-catalyst search too since 1-cat has < 32 outcomes
        cfg.max_time_sec = 20.0;

        cfg.use_gpu = false;
        cfg.threads = 1;
        const ReactResult r_cpu = run_react_search(cfg, life, cr_life);
        cfg.use_gpu = true;
        cfg.threads = 2;
        const ReactResult r_gpu = run_react_search(cfg, life, cr_life);

        CHECK(r_cpu.nodes_explored >= 128);
        CHECK(!r_cpu.records.empty());
        assert_react_results_equal(r_cpu, r_gpu, "catalyst_B3S23_1and2");
    }

    // INT catalyst: B3/S2-i34q glider + eater1 / block
    {
        const RuleSpec tlife = parse_rule("B3/S2-i34q");
        const CompiledRule cr_tlife(tlife);
        ReactConfig cfg;
        cfg.mode = ReactMode::Catalyst;
        cfg.input_text = "x = 3, y = 3, rule = B3/S2-i34q\nbo$2bo$3o!\n";
        cfg.catalysts_text =
            "#N eater1\nx = 4, y = 4, rule = B3/S2-i34q\n2o$obo$2bo$2b2o!\n"
            "#N block\nx = 2, y = 2, rule = B3/S2-i34q\n2o$2o!\n";
        cfg.max_changed = 24;
        cfg.max_width = 24;
        cfg.max_height = 24;
        cfg.max_gen = 40;
        cfg.max_restore_gen = 32;
        cfg.max_outcomes = 16;
        cfg.max_time_sec = 20.0;

        cfg.use_gpu = false;
        cfg.threads = 1;
        const ReactResult r_cpu = run_react_search(cfg, tlife, cr_tlife);
        cfg.use_gpu = true;
        cfg.threads = 2;
        const ReactResult r_gpu = run_react_search(cfg, tlife, cr_tlife);

        CHECK(r_cpu.nodes_explored >= 64);
        assert_react_results_equal(r_cpu, r_gpu, "catalyst_INT_tlife");
    }

    // ReactMode::Drifter parity (use_gpu=false vs use_gpu=true)
    {
        const RuleSpec life = parse_rule("B3/S23");
        const CompiledRule cr_life(life);
        ReactConfig cfg;
        cfg.mode = ReactMode::Drifter;
        cfg.classic_mode = true;
        cfg.input_text =
            "c3\n"
            "h3\n"
            "w3\n"
            "skipstable\n"
            "skipfizzle\n"
            "r40 40\n"
            "ooo\n"
            ".1.\n"
            "ooo!\n";
        cfg.complete_background = true;
        cfg.drop_incomplete = true;
        cfg.max_outcomes = 4;
        cfg.max_time_sec = 10.0;

        cfg.use_gpu = false;
        const ReactResult r_cpu = run_react_search(cfg, life, cr_life);
        cfg.use_gpu = true;
        const ReactResult r_gpu = run_react_search(cfg, life, cr_life);

        CHECK(!r_cpu.records.empty());
        assert_react_results_equal(r_cpu, r_gpu, "drifter_B3S23_fallback");
    }

    // Regression (Gate 2): catalyst max_time_sec timeout sets exhausted == false on CPU & GPU
    {
        const RuleSpec life = parse_rule("B3/S23");
        const CompiledRule cr_life(life);
        ReactConfig cfg;
        cfg.mode = ReactMode::Catalyst;
        cfg.input_text = "x = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n";
        cfg.catalysts_text =
            "#N eater1\nx = 4, y = 4, rule = B3/S23\n2o$obo$2bo$2b2o!\n"
            "#N block\nx = 2, y = 2, rule = B3/S23\n2o$2o!\n";
        cfg.max_changed = 24;
        cfg.max_width = 24;
        cfg.max_height = 24;
        cfg.max_gen = 64;
        cfg.max_restore_gen = 48;
        cfg.max_outcomes = 0;
        cfg.max_time_sec = 1e-6;

        cfg.use_gpu = false;
        cfg.threads = 1;
        const ReactResult r_cpu1 = run_react_search(cfg, life, cr_life);
        CHECK(!r_cpu1.exhausted);

        cfg.threads = 2;
        const ReactResult r_cpu2 = run_react_search(cfg, life, cr_life);
        CHECK(!r_cpu2.exhausted);

        cfg.use_gpu = true;
        cfg.threads = 2;
        const ReactResult r_gpu = run_react_search(cfg, life, cr_life);
        CHECK(!r_gpu.exhausted);
    }
}

// =============================================================================
// 5. Glider Gun Verification & Search (CPU & GPU)
// =============================================================================
void test_gun_verification_and_search() {
    using namespace golx;

    const RuleSpec life = parse_rule("B3/S23");
    const CompiledRule cr_life(life);

    // Positive: Gosper glider gun (p30) and Simkin glider gun (p120)
    const std::string gosper_rle =
        "x = 36, y = 9, rule = B3/S23\n"
        "24bo11b$22bobo11b$12b2o6b2o12b2o$11bo3bo4b2o12b2o$"
        "2o8bo5bo3b2o14b$2o8bo3bob2o4bobo11b$10bo5bo7bo11b$11bo3bo20b$12b2o!\n";
    {
        GunRecord rec;
        CHECK(verify_gun_pattern(parse_rle(gosper_rle), life, cr_life, rec, 0, 512));
        CHECK(rec.verified);
        CHECK(rec.gun_period == 30);
        CHECK(rec.emission_period == 30);
        CHECK(rec.ship_period == 4);
        CHECK(rec.ships_per_cycle == 1);
        CHECK(rec.core_pop == 36);
        CHECK(rec.apgcode.rfind("yl30_", 0) == 0);
        GunRecord fixed;
        CHECK(verify_gun_pattern(parse_rle(gosper_rle), life, cr_life, fixed, 30, 512));
        CHECK(fixed.verified);
        CHECK(fixed.apgcode == rec.apgcode);
        CHECK(fixed.rle == rec.rle);
        CHECK(fixed.gun_period == rec.gun_period);
        CHECK(fixed.ship_period == rec.ship_period);
        CHECK(fixed.ship_dx == rec.ship_dx && fixed.ship_dy == rec.ship_dy);
    }

    const std::string simkin_rle =
        "x = 33, y = 20, rule = B3/S23\n"
        "2o5b2o$2o5b2o2$4b2o$4b2o5$22b2ob2o$21bo5bo$21bo6bo2b2o$21b3o3bo3b2o$"
        "26bo4$20b2o$20bo$21b3o$23bo!\n";
    {
        GunRecord rec;
        CHECK(verify_gun_pattern(parse_rle(simkin_rle), life, cr_life, rec, 0, 512));
        CHECK(rec.verified);
        CHECK(rec.gun_period == 120);
        CHECK(rec.ship_period == 4);
        CHECK(rec.ships_per_cycle == 1);
        CHECK(rec.apgcode.rfind("yl120_", 0) == 0);
        GunRecord fixed;
        CHECK(verify_gun_pattern(parse_rle(simkin_rle), life, cr_life, fixed, 120, 512));
        CHECK(fixed.verified);
        CHECK(fixed.apgcode == rec.apgcode);
        CHECK(fixed.rle == rec.rle);
        CHECK(fixed.gun_period == rec.gun_period);
        CHECK(fixed.ship_period == rec.ship_period);
        CHECK(fixed.ship_dx == rec.ship_dx && fixed.ship_dy == rec.ship_dy);
    }

    // Negative checks
    {
        GunRecord rec;
        CHECK(!verify_gun_pattern(parse_rle("3o!"), life, cr_life, rec));                 // blinker
        CHECK(!verify_gun_pattern(parse_rle("bo$2bo$3o!"), life, cr_life, rec));          // glider
        CHECK(!verify_gun_pattern(parse_rle("3o5$5bo$6bo$4b3o!"), life, cr_life, rec));  // blinker+glider
        CHECK(!verify_gun_pattern(parse_rle(gosper_rle), life, cr_life, rec, 29, 512));   // wrong period
        CHECK(!verify_gun_pattern(parse_rle(gosper_rle), life, cr_life, rec, 60, 512));   // non-minimal period

        // Regression (Gate 2): ok_2 bounds safety with expected_period=0, max_period=512
        // (early transient / blinker+spark / intercepted stream with max_cand_p < 170)
        CHECK(!verify_gun_pattern(parse_rle("3o5$5b2o!"), life, cr_life, rec, 0, 512));
        CHECK(!verify_gun_pattern(parse_rle("2o$2o5$5b2o!"), life, cr_life, rec, 0, 512));
        {
            Pattern2D intercepted = parse_rle(gosper_rle);
            intercepted.cells.emplace_back(35, 21);
            intercepted.cells.emplace_back(36, 21);
            intercepted.cells.emplace_back(35, 22);
            intercepted.cells.emplace_back(36, 22);
            intercepted.width = 37;
            intercepted.height = 23;
            CHECK(!verify_gun_pattern(intercepted, life, cr_life, rec, 0, 512));
        }

        const RuleSpec b0 = parse_rule("B0/S23");
        const CompiledRule cr_b0(b0);
        CHECK(throws_invalid_arg([&] {
            GunRecord tmp;
            (void)verify_gun_pattern(parse_rle(gosper_rle), b0, cr_b0, tmp);
        }));
    }

    // Input validation checks
    {
        GunConfig bad;
        bad.mode = GunMode::Reaction;
        bad.input_rle = "";
        CHECK(throws_invalid_arg([&] { (void)run_gun_search(bad, life, cr_life); }));

        bad.input_rle = "bo$2bo$3o!";
        bad.symmetry = "D8_1";
        CHECK(throws_invalid_arg([&] { (void)run_gun_search(bad, life, cr_life); }));

        bad.mode = GunMode::Soup;
        bad.symmetry = "C1";
        bad.width = 0;
        CHECK(throws_invalid_arg([&] { (void)run_gun_search(bad, life, cr_life); }));
        bad.width = 49;
        CHECK(throws_invalid_arg([&] { (void)run_gun_search(bad, life, cr_life); }));
        bad.width = 16;
        bad.height = 0;
        CHECK(throws_invalid_arg([&] { (void)run_gun_search(bad, life, cr_life); }));
        bad.height = 49;
        CHECK(throws_invalid_arg([&] { (void)run_gun_search(bad, life, cr_life); }));
        bad.height = 16;
        bad.density_pct = 0;
        CHECK(throws_invalid_arg([&] { (void)run_gun_search(bad, life, cr_life); }));
        bad.density_pct = 100;
        CHECK(throws_invalid_arg([&] { (void)run_gun_search(bad, life, cr_life); }));

        const RuleSpec b0 = parse_rule("B0/S23");
        const CompiledRule cr_b0(b0);
        GunConfig g_b0;
        CHECK(throws_invalid_arg([&] { (void)run_gun_search(g_b0, b0, cr_b0); }));
    }

    // GunMode::Reaction on B3/S23 using a Gosper-component seed (missing its right 2x2 block)
    {
        const std::string gosper_incomplete_rle =
            "x = 25, y = 9, rule = B3/S23\n"
            "24bo$22bobo$12b2o6b2o$11bo3bo4b2o$2o8bo5bo3b2o$2o8bo3bob2o4bobo$"
            "10bo5bo7bo$11bo3bo$12b2o!\n";
        GunRecord pre_chk;
        CHECK(!verify_gun_pattern(parse_rle(gosper_incomplete_rle), life, cr_life, pre_chk));

        GunConfig cfg;
        cfg.mode = GunMode::Reaction;
        cfg.input_rle = gosper_incomplete_rle;
        cfg.catalysts_rle = "2o$2o!\n";
        cfg.symmetry = "C1";
        cfg.screen_gen = 256;
        cfg.max_gen = 1024;
        cfg.min_period = 4;
        cfg.max_period = 256;
        cfg.max_solutions = 0;  // exhaust deterministically
        cfg.threads = 2;

        cfg.use_gpu = false;
        const GunResult r_cpu = run_gun_search(cfg, life, cr_life);
        cfg.use_gpu = true;
        const GunResult r_gpu = run_gun_search(cfg, life, cr_life);

        CHECK(r_cpu.exhausted && r_gpu.exhausted);
        CHECK(r_cpu.backend == "cpu");
        CHECK(r_gpu.backend == (cuda::is_cuda_available() ? "gpu" : "cpu"));
        CHECK(!r_cpu.records.empty());
        for (const auto& gr : r_cpu.records) {
            CHECK(gr.verified);
            GunRecord rechk;
            CHECK(verify_gun_pattern(parse_rle(gr.rle), life, cr_life, rechk, gr.gun_period, 512));
        }
        assert_gun_records_equal(r_cpu.records, r_gpu.records, "gun_reaction_B3S23_exhausted");

        // Cover the delayed checkpoint and both sides of the period-30
        // cutoff. A time budget keeps the original sequential probe order.
        cfg.use_gpu = false;
        cfg.screen_gen = 80;
        cfg.max_gen = 160;
        for (int limit : {15, 16, 29, 30}) {
            cfg.max_period = limit;
            cfg.max_time_sec = 0;
            const auto shared = run_gun_search(cfg, life, cr_life);
            cfg.max_time_sec = 3600;
            const auto serial = run_gun_search(cfg, life, cr_life);
            CHECK(shared.exhausted && serial.exhausted);
            CHECK(shared.candidates_tested == serial.candidates_tested);
            CHECK(shared.records.empty() == (limit < 30));
            assert_gun_records_equal(shared.records, serial.records, "gun_delayed_checkpoint");
            for (const auto& gun : shared.records) {
                CHECK(gun.gun_period == 30 && gun.settle_gen == 64);
            }
        }
    }

    // GunMode::Soup on INT (B3/S2-i34q, D2_+1): deterministic exhausted range CPU vs GPU parity
    {
        const RuleSpec tlife = parse_rule("B3/S2-i34q");
        const CompiledRule cr_tlife(tlife);

        GunConfig cfg;
        cfg.mode = GunMode::Soup;
        cfg.soups = 4096;
        cfg.seed = "m5_int_gun_";
        cfg.symmetry = "D2_+1";
        cfg.screen_gen = 512;
        cfg.max_gen = 2048;
        cfg.min_period = 4;
        cfg.max_period = 256;
        cfg.max_solutions = 0;  // exhaust full 4096 soups
        cfg.threads = 2;

        cfg.use_gpu = false;
        const GunResult r_cpu = run_gun_search(cfg, tlife, cr_tlife);
        cfg.use_gpu = true;
        const GunResult r_gpu = run_gun_search(cfg, tlife, cr_tlife);

        CHECK(r_cpu.exhausted && r_gpu.exhausted);
        CHECK(r_cpu.candidates_tested == 4096 && r_gpu.candidates_tested == 4096);
        CHECK(r_cpu.backend == "cpu");
        CHECK(r_gpu.backend == (cuda::is_cuda_available() ? "gpu" : "cpu"));
        CHECK(!r_cpu.records.empty());
        for (const auto& gr : r_cpu.records) {
            CHECK(gr.verified);
            GunRecord rechk;
            CHECK(verify_gun_pattern(parse_rle(gr.rle), tlife, cr_tlife, rechk, gr.gun_period, 512));
        }
        assert_gun_records_equal(r_cpu.records, r_gpu.records, "gun_soup_INT_D2_+1");
    }
}

// =============================================================================
// 6. Seamless CPU Fallback & Non-CUDA Stubs
// =============================================================================
void test_cpu_fallback_and_stubs() {
    using namespace golx;
    using namespace golx::cuda;

#ifndef GOLX_HAS_CUDA
    CHECK(!is_cuda_available());
    const RuleSpec life = parse_rule("B3/S23");
    const CompiledRule cr_life(life);
    const GpuRulePlan plan = build_gpu_rule_plan(cr_life);

    uint8_t out_512[512]{};
    CHECK(!eval_lut_masks_cuda(plan, out_512));

    std::vector<SoupSeed> seeds;
    CHECK(!hashsoup_batch_cuda("k_", "C1", 0, 8, seeds));

    std::vector<CudaSoupOutcome> soup_out;
    std::vector<SoupSeed> in_seeds(4);
    CHECK(!eval_soups_stage_a_cuda(life.lut, in_seeds, 16, soup_out));
    CHECK(!eval_soups_stage_a_cuda_baseline(life.lut, in_seeds, 16, soup_out));

    GpuSoupBatchConfig bcfg;
    bcfg.total_soups = 4;
    CHECK(!eval_soups_pipeline_cuda(plan, bcfg, [](const auto&, uint64_t, uint64_t) {}, {}));

    std::vector<CudaCatalystCandidate> ccands(1);
    std::vector<CudaCatalystOutcome> couts;
    CHECK(!eval_catalyst_batch_cuda(plan, ccands, 32, 16, 24, 24, couts));

    CudaGunSoupRequest greq;
    greq.count = 4;
    std::vector<CudaGunCandidateHit> ghits;
    CHECK(!screen_guns_soup_cuda(plan, greq, ghits));

    std::vector<std::array<uint64_t, 64>> gseeds(2);
    std::vector<uint8_t> gflags;
    CHECK(!screen_guns_reaction_cuda(plan, gseeds, 64, 4, 64, gflags));
#else
    // Under GOLX_HAS_CUDA, ensure is_cuda_available() is callable and consistent
    (void)is_cuda_available();
#endif
}

// =============================================================================
// 7. Streaming Protocol (progress.hpp), exhaustive_wide & gun Streaming
// =============================================================================
struct ScopedStderrCapture {
    int saved_fd = -1;
    int read_fd = -1;
    std::string captured;
    std::thread reader;

    ScopedStderrCapture() {
        std::fflush(stderr);
        int fds[2]{-1, -1};
#ifdef _WIN32
        if (_pipe(fds, 65536, _O_BINARY) != 0) return;
        saved_fd = _dup(_fileno(stderr));
        if (saved_fd < 0 || _dup2(fds[1], _fileno(stderr)) != 0) {
            if (saved_fd >= 0) _close(saved_fd);
            _close(fds[0]);
            _close(fds[1]);
            saved_fd = -1;
            return;
        }
        _close(fds[1]);
#else
        if (pipe(fds) != 0) return;
        saved_fd = dup(fileno(stderr));
        if (saved_fd < 0 || dup2(fds[1], fileno(stderr)) < 0) {
            if (saved_fd >= 0) close(saved_fd);
            close(fds[0]);
            close(fds[1]);
            saved_fd = -1;
            return;
        }
        close(fds[1]);
#endif
        read_fd = fds[0];
        reader = std::thread([this]() {
            char buf[4096];
            while (true) {
#ifdef _WIN32
                int n = _read(read_fd, buf, static_cast<unsigned int>(sizeof(buf)));
#else
                ssize_t n = read(read_fd, buf, sizeof(buf));
#endif
                if (n <= 0) break;
                captured.append(buf, static_cast<size_t>(n));
            }
        });
    }

    std::string stop() {
        if (saved_fd >= 0) {
            std::fflush(stderr);
#ifdef _WIN32
            _dup2(saved_fd, _fileno(stderr));
            _close(saved_fd);
#else
            dup2(saved_fd, fileno(stderr));
            close(saved_fd);
#endif
            saved_fd = -1;
        }
        if (reader.joinable()) reader.join();
        if (read_fd >= 0) {
#ifdef _WIN32
            _close(read_fd);
#else
            close(read_fd);
#endif
            read_fd = -1;
        }
        return captured;
    }

    ~ScopedStderrCapture() {
        if (saved_fd >= 0 || read_fd >= 0 || reader.joinable()) {
            (void)stop();
        }
    }
};

std::vector<std::string> split_lines_trim_cr(const std::string& s) {
    std::vector<std::string> lines;
    std::istringstream iss(s);
    std::string ln;
    while (std::getline(iss, ln)) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (!ln.empty()) lines.push_back(std::move(ln));
    }
    return lines;
}

bool is_valid_lut_line(const std::string& ln) {
    if (ln.size() != 5 + 512 || ln.rfind("@lut ", 0) != 0) return false;
    for (size_t i = 5; i < ln.size(); ++i) {
        if (ln[i] != '0' && ln[i] != '1') return false;
    }
    return true;
}

bool is_valid_golx_line(const std::string& ln, std::string* out_phase = nullptr,
                        uint64_t* out_done = nullptr, uint64_t* out_nodes = nullptr) {
    if (ln.rfind("@golx ", 0) != 0) return false;
    std::istringstream iss(ln.substr(6));
    std::string phase;
    std::string d_str, n_str, extra;
    if (!(iss >> phase >> d_str >> n_str) || (iss >> extra)) return false;
    auto is_uint = [](const std::string& t) {
        if (t.empty()) return false;
        for (char ch : t) {
            if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
        }
        return true;
    };
    if (!is_uint(d_str) || !is_uint(n_str)) return false;
    if (out_phase) *out_phase = phase;
    if (out_done) *out_done = std::stoull(d_str);
    if (out_nodes) *out_nodes = std::stoull(n_str);
    return true;
}

void test_progress_streaming_and_exhaustive_wide() {
    using namespace golx;

    const bool orig_enabled = desktop::enabled.load(std::memory_order_relaxed);
    const auto orig_gun_ser = desktop::serialize<GunRecord>;
    const auto orig_search_ser = desktop::serialize<SearchRecord>;

    const RuleSpec life = parse_rule("B3/S23");
    const CompiledRule cr_life(life);

    // 1. desktop::reset() preserves enabled & serialize<T>, clears counters/next_report_ms/verifying
    {
        desktop::enabled.store(true, std::memory_order_relaxed);
        desktop::serialize<GunRecord> = [](const GunRecord& r) {
            return "{\"type\":\"gun\",\"apgcode\":\"" + r.apgcode + "\"}";
        };
        desktop::done.store(77, std::memory_order_relaxed);
        desktop::nodes.store(8888, std::memory_order_relaxed);
        desktop::next_report_ms.store(999999999999LL, std::memory_order_relaxed);
        desktop::verifying = true;

        desktop::reset();
        CHECK(desktop::enabled.load(std::memory_order_relaxed) == true);
        CHECK(static_cast<bool>(desktop::serialize<GunRecord>));
        CHECK(desktop::done.load(std::memory_order_relaxed) == 0);
        CHECK(desktop::nodes.load(std::memory_order_relaxed) == 0);
        CHECK(desktop::next_report_ms.load(std::memory_order_relaxed) == 0);
        CHECK(desktop::verifying == false);
    }

    // 2. Sequential run_*_search calls reset counters cleanly
    {
        ScopedStderrCapture cap;
        desktop::enabled.store(true, std::memory_order_relaxed);

        SoupConfig scfg;
        scfg.soups = 32;
        scfg.seed = "m7b_seq_a_";
        scfg.max_gen = 200;
        scfg.sample_count = 4;
        (void)run_soup_search(scfg, life, cr_life);
        CHECK(desktop::done.load(std::memory_order_relaxed) == 32);

        scfg.soups = 16;
        scfg.seed = "m7b_seq_b_";
        (void)run_soup_search(scfg, life, cr_life);
        CHECK(desktop::done.load(std::memory_order_relaxed) == 16);

        const std::string out = cap.stop();
        const auto lines = split_lines_trim_cr(out);
        CHECK(!lines.empty());
        for (const auto& ln : lines) {
            CHECK(is_valid_golx_line(ln));
        }
    }

    // 3. Multi-threaded concurrency on desktop::output_mutex() (zero deadlock, zero torn lines)
    {
        desktop::reset();
        desktop::enabled.store(true, std::memory_order_relaxed);
        desktop::serialize<SearchRecord> = [](const SearchRecord& r) {
            return "{\"type\":\"ship\",\"apgcode\":\"" + r.apgcode + "\",\"period\":" +
                   std::to_string(r.period) + "}";
        };
        SearchRecord dummy;
        dummy.type = "ship";
        dummy.apgcode = "xq4_153";
        dummy.period = 4;

        ScopedStderrCapture cap;
        constexpr int kThreads = 6;
        constexpr int kIters = 40;
        std::vector<std::thread> ths;
        ths.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            ths.emplace_back([&]() {
                for (int i = 0; i < kIters; ++i) {
                    desktop::send_rule(life);
                    desktop::visit(1);
                    desktop::report("search", true);
                    desktop::found(dummy);
                }
            });
        }
        for (auto& th : ths) th.join();
        const std::string out = cap.stop();

        const auto lines = split_lines_trim_cr(out);
        int lut_cnt = 0;
        int golx_cnt = 0;
        int rec_cnt = 0;
        for (const auto& ln : lines) {
            if (ln.rfind("@lut ", 0) == 0) {
                CHECK(is_valid_lut_line(ln));
                ++lut_cnt;
            } else if (ln.rfind("@golx ", 0) == 0) {
                std::string ph;
                CHECK(is_valid_golx_line(ln, &ph));
                CHECK(ph == "search");
                ++golx_cnt;
            } else if (ln.rfind("@record ", 0) == 0) {
                CHECK(ln.size() > 10 && ln[8] == '{' && ln.back() == '}');
                ++rec_cnt;
            } else {
                std::cerr << "[FAIL] Unexpected/interleaved line in concurrent stream: " << ln << "\n";
                ++g_failures;
            }
        }
        CHECK(lut_cnt == kThreads * kIters);
        CHECK(rec_cnt == kThreads * kIters);
        CHECK(golx_cnt >= kThreads * kIters);
    }

    // 4. ShipConfig::exhaustive_wide = true compiles & runs cleanly
    {
        desktop::enabled.store(false, std::memory_order_relaxed);
        ShipConfig cfg;
        cfg.velocity = parse_velocity("c/4d");
        cfg.sym = ShipSymmetry::C1;
        cfg.width = 3;
        cfg.max_width = 5;
        cfg.threads = 2;
        cfg.max_solutions = 1;
        cfg.max_time_sec = 5.0;
        cfg.exhaustive_wide = true;
        const ShipResult r_narrow = run_ship_search(cfg, life, cr_life);
        CHECK(!r_narrow.records.empty());
        if (!r_narrow.records.empty()) {
            CHECK(r_narrow.records[0].period == 4);
        }

        // Exercise cur_width >= 12 with exhaustive_wide = true briefly
        ShipConfig cfg_w12;
        cfg_w12.velocity = parse_velocity("c/4d");
        cfg_w12.sym = ShipSymmetry::C1;
        cfg_w12.width = 12;
        cfg_w12.max_width = 12;
        cfg_w12.threads = 1;
        cfg_w12.max_solutions = 1;
        cfg_w12.max_time_sec = 0.05;
        cfg_w12.exhaustive_wide = true;
        const ShipResult r_w12 = run_ship_search(cfg_w12, life, cr_life);
        CHECK(r_w12.velocity.period == 4);
    }

    // 5. gun_engine streaming callbacks: unique records within max_solutions, zero duplicate/overflow @record
    {
        const RuleSpec tlife = parse_rule("B3/S2-i34q");
        const CompiledRule cr_tlife(tlife);

        desktop::reset();
        desktop::enabled.store(true, std::memory_order_relaxed);
        desktop::serialize<GunRecord> = [](const GunRecord& rec) {
            return "{\"type\":\"gun\",\"rule\":\"" + rec.rule + "\",\"apgcode\":\"" +
                   rec.apgcode + "\",\"gun_period\":" + std::to_string(rec.gun_period) +
                   ",\"source_index\":" + std::to_string(rec.source_index) + "}";
        };

        GunConfig cfg;
        cfg.mode = GunMode::Soup;
        cfg.soups = 4096;
        cfg.seed = "m5_int_gun_";
        cfg.symmetry = "D2_+1";
        cfg.screen_gen = 512;
        cfg.max_gen = 2048;
        cfg.min_period = 4;
        cfg.max_period = 256;
        cfg.max_solutions = 2;  // m5_int_gun_ has 4 guns; verify truncation + zero overflow @record
        cfg.threads = 2;
        cfg.use_gpu = false;

        ScopedStderrCapture cap;
        const GunResult res = run_gun_search(cfg, tlife, cr_tlife);
        const std::string out = cap.stop();

        CHECK(res.records.size() == 2);
        CHECK(desktop::done.load(std::memory_order_relaxed) == 2);

        const auto lines = split_lines_trim_cr(out);
        std::vector<std::string> rec_lines;
        uint64_t last_done = 0;
        uint64_t last_nodes = 0;
        int golx_lines = 0;
        for (const auto& ln : lines) {
            if (ln.rfind("@golx ", 0) == 0) {
                std::string ph;
                uint64_t d = 0, n = 0;
                CHECK(is_valid_golx_line(ln, &ph, &d, &n));
                CHECK(ph == "search");
                CHECK(d >= last_done && n >= last_nodes);
                last_done = d;
                last_nodes = n;
                ++golx_lines;
            } else if (ln.rfind("@record ", 0) == 0) {
                rec_lines.push_back(ln);
            } else {
                std::cerr << "[FAIL] Unexpected gun stream line: " << ln << "\n";
                ++g_failures;
            }
        }
        CHECK(golx_lines >= 2);
        CHECK(last_done == 2);
        CHECK(last_nodes > 0);
        CHECK(rec_lines.size() == res.records.size());
        if (rec_lines.size() == 2) {
            CHECK(rec_lines[0] != rec_lines[1]);
        }
    }

    desktop::serialize<GunRecord> = orig_gun_ser;
    desktop::serialize<SearchRecord> = orig_search_ser;
    desktop::enabled.store(orig_enabled, std::memory_order_relaxed);
    desktop::reset();
}

}  // namespace

int main() {
    test_ash_index();
    test_ship_index();
    test_indexed_period_history();
    test_gpu_rule_plan_and_512_masks();
    test_hashsoup_batch_cuda();
    test_soup_gpu_vs_cpu_equivalence();
    test_catalyst_and_drifter_gpu_vs_cpu();
    test_gun_verification_and_search();
    test_cpu_fallback_and_stubs();
    test_progress_streaming_and_exhaustive_wide();

    if (g_failures == 0) {
        std::cout << "[test_cuda_and_gun] ALL TESTS PASSED (cuda_available="
                  << (golx::cuda::is_cuda_available() ? "true" : "false") << ")\n";
        return 0;
    }
    std::cerr << "[test_cuda_and_gun] " << g_failures << " FAILURES\n";
    return 1;
}
