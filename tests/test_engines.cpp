#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "golx/common/hashsoup.hpp"
#include "golx/common/rle.hpp"
#include "golx/common/types.hpp"
#include "golx/core/apgcode.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/engines/react_engine.hpp"
#include "golx/engines/ship_engine.hpp"
#include "golx/engines/soup_engine.hpp"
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

bool verify_ship_record(const golx::SearchRecord& rec, const golx::CompiledRule& cr) {
    using namespace golx;
    if (rec.rle.empty() || rec.period <= 0 || (rec.dx == 0 && rec.dy == 0)) return false;
    Pattern2D pat = parse_rle(rec.rle);
    if (pat.cells.empty()) return false;

    SparseTileGrid grid(&cr);
    grid.load_pattern(pat, 0, 0);
    int64_t x0 = 0, y0 = 0;
    Pattern2D p0 = grid.to_pattern(&x0, &y0);

    for (int t = 1; t < rec.period; ++t) {
        grid.step(1);
        int64_t xt = 0, yt = 0;
        Pattern2D pt = grid.to_pattern(&xt, &yt);
        if (pt.cells.empty() || pt.cells == p0.cells) return false;
    }
    grid.step(1);
    int64_t xp = 0, yp = 0;
    Pattern2D pp = grid.to_pattern(&xp, &yp);
    return pp.cells == p0.cells && (xp - x0) == rec.dx && (yp - y0) == rec.dy;
}

void test_soup_engine() {
    using namespace golx;

    const RuleSpec life = parse_rule("B3/S23");
    const CompiledRule cr_life(life);

    SoupConfig cfg1;
    cfg1.soups = 200;
    cfg1.seed = "engine_test_";
    cfg1.symmetry = "C1";
    cfg1.threads = 1;
    cfg1.sample_count = 10;

    SoupResult r1 = run_soup_search(cfg1, life, cr_life);
    CHECK(r1.soups_completed == 200);
    CHECK(r1.total_objects > 0);
    CHECK(r1.census.count("xs4_33") > 0 || r1.census.count("xp2_7") > 0);
    CHECK(r1.sample_indices.size() == 10);

    // Determinism across thread counts
    SoupConfig cfg2 = cfg1;
    cfg2.threads = 2;
    SoupResult r2 = run_soup_search(cfg2, life, cr_life);
    CHECK(r2.soups_completed == 200);
    CHECK(r1.census == r2.census);

    // INT tlife soup census
    const RuleSpec tlife = parse_rule("B3/S2-i34q");
    const CompiledRule cr_tlife(tlife);
    SoupConfig cfg_int;
    cfg_int.soups = 100;
    cfg_int.seed = "int_soup_";
    cfg_int.symmetry = "C1";
    cfg_int.threads = 2;
    cfg_int.sample_count = 5;
    SoupResult r_int = run_soup_search(cfg_int, tlife, cr_tlife);
    CHECK(r_int.soups_completed == 100);
    CHECK(r_int.total_objects > 0);
    CHECK(!r_int.census.empty());

    // Regression: Tile24/Tile48 rim wakeup & D2_+1 multi-tile symmetry parity + exact max_gen stopping
    {
        SoupConfig cfg_d2;
        cfg_d2.soups = 64;
        cfg_d2.seed = "rim_wake_d2_";
        cfg_d2.symmetry = "D2_+1";
        cfg_d2.threads = 2;
        cfg_d2.max_gen = 5000;
        cfg_d2.sample_count = 16;
        SoupResult r_d2 = run_soup_search(cfg_d2, life, cr_life);
        CHECK(r_d2.soups_completed == 64);
        CHECK(r_d2.total_objects > 0);
        CHECK(r_d2.sample_indices.size() == 16);

        // Cross-check a deterministic C1 batch with tight max_gen=50 (bounded evolution)
        SoupConfig cfg_short;
        cfg_short.soups = 32;
        cfg_short.seed = "short_maxgen_";
        cfg_short.symmetry = "C1";
        cfg_short.threads = 1;
        cfg_short.stage_a_max_gen = 32;
        cfg_short.max_gen = 50;
        cfg_short.sample_count = 8;
        SoupResult r_short = run_soup_search(cfg_short, life, cr_life);
        CHECK(r_short.soups_completed == 32);
    }

    // Regression (Challenger Shard 1): Stage A->B handoff parity across stage_a_max_gen=64 vs 66
    // and stage_a_max_gen=0 cross-check on both B3/S23 and MAP(B3/S23).
    {
        SoupConfig cfg64;
        cfg64.soups = 5;
        cfg64.seed = "fuzz_";
        cfg64.symmetry = "C1";
        cfg64.threads = 1;
        cfg64.stage_a_max_gen = 64;
        cfg64.max_gen = 250;
        cfg64.sample_count = 5;

        SoupConfig cfg66 = cfg64;
        cfg66.stage_a_max_gen = 66;

        const SoupResult r64 = run_soup_search(cfg64, life, cr_life);
        const SoupResult r66 = run_soup_search(cfg66, life, cr_life);
        CHECK(r64.soups_completed == 5 && r66.soups_completed == 5);
        CHECK(r64.census == r66.census);
        CHECK(r64.census.count("xp2_s01110szw222") == 1 && r64.census.at("xp2_s01110szw222") == 2);
        CHECK(r64.census.count("xp2_70ggg07") == 0);

        const RuleSpec life_map = parse_rule(encode_map(life.lut));
        const CompiledRule cr_life_map(life_map);

        SoupConfig cfg0 = cfg64;
        cfg0.stage_a_max_gen = 0;
        cfg0.max_gen = 253;

        const SoupResult r0_bs = run_soup_search(cfg0, life, cr_life);
        const SoupResult r0_map = run_soup_search(cfg0, life_map, cr_life_map);
        CHECK(r0_bs.soups_completed == 5 && r0_map.soups_completed == 5);
        CHECK(r0_bs.census == r0_map.census);
        CHECK(r0_bs.census.count("xp2_s01110szw222") == 1 && r0_bs.census.at("xp2_s01110szw222") == 2);
        CHECK(r0_bs.census.count("xp2_70ggg07") == 0);
    }

    // Regression (Gate 2 Reviewer Test A): allow_glider_peeling=false with Stage B peeling /
    // approaching glider ray clearance must match brute-force single-grid SparseTileGrid census.
    {
        SoupConfig cfg_peel;
        cfg_peel.soups = 10;
        cfg_peel.seed = "bench_B1_t1_";
        cfg_peel.symmetry = "C1";
        cfg_peel.threads = 1;
        cfg_peel.stage_a_max_gen = 64;
        cfg_peel.max_gen = 4000;
        cfg_peel.allow_glider_peeling = false;
        cfg_peel.sample_count = 10;

        const SoupResult r_peel = run_soup_search(cfg_peel, life, cr_life);
        CHECK(r_peel.soups_completed == 10);
        CHECK(r_peel.stage_b_promoted >= 8);

        std::map<std::string, uint64_t> brute_census;
        for (uint64_t i = 0; i < cfg_peel.soups; ++i) {
            const SoupSeed seed_bits = hashsoup(cfg_peel.seed + std::to_string(i), cfg_peel.symmetry);
            Pattern2D seed_pat;
            seed_pat.width = seed_bits.width;
            seed_pat.height = seed_bits.height;
            for (int r = 0; r < seed_bits.height; ++r) {
                for (int c = 0; c < seed_bits.width; ++c) {
                    if ((seed_bits.rows[static_cast<size_t>(r)] >> c) & 1ULL) {
                        seed_pat.cells.emplace_back(c, r);
                    }
                }
            }
            SparseTileGrid sgrid(&cr_life);
            sgrid.load_pattern(seed_pat, 0, 0);
            sgrid.step(cfg_peel.max_gen);
            Pattern2D final_pat = sgrid.to_pattern();
            auto comps = extract_moore_components(final_pat);
            for (const auto& c : comps) {
                const std::string code = encode_apgcode(c.pattern, cr_life, 256);
                if (!code.empty()) brute_census[code] += 1;
            }
        }
        CHECK(r_peel.census == brute_census);
    }
}

void test_ship_engine() {
    using namespace golx;

    const RuleSpec life = parse_rule("B3/S23");
    const CompiledRule cr_life(life);

    // 1. c/4d glider in B3/S23
    {
        ShipConfig cfg;
        cfg.velocity = parse_velocity("c/4d");
        cfg.sym = ShipSymmetry::C1;
        cfg.width = 3;
        cfg.max_width = 5;
        cfg.lookahead = 3;
        cfg.threads = 2;
        cfg.max_solutions = 1;
        cfg.max_time_sec = 10.0;

        ShipResult res = run_ship_search(cfg, life, cr_life);
        CHECK(!res.records.empty());
        if (!res.records.empty()) {
            CHECK(verify_ship_record(res.records[0], cr_life));
        }
    }

    // 2. c/3 orthogonal Turtle in B3/S23 (--sym even)
    {
        ShipConfig cfg;
        cfg.velocity = parse_velocity("c/3");
        cfg.sym = ShipSymmetry::Even;
        cfg.width = 8;
        cfg.max_width = 10;
        cfg.lookahead = 3;
        cfg.threads = 4;
        cfg.max_solutions = 1;
        cfg.max_time_sec = 20.0;

        ShipResult res = run_ship_search(cfg, life, cr_life);
        CHECK(!res.records.empty());
        if (!res.records.empty()) {
            CHECK(res.records[0].period == 3);
            CHECK(verify_ship_record(res.records[0], cr_life));
        }
    }

    // 3. INT rule (B3/S2-i34q) c/5 orthogonal spaceship
    {
        const RuleSpec tlife = parse_rule("B3/S2-i34q");
        const CompiledRule cr_tlife(tlife);
        ShipConfig cfg;
        cfg.velocity = parse_velocity("c/5");
        cfg.sym = ShipSymmetry::C1;
        cfg.width = 3;
        cfg.max_width = 5;
        cfg.lookahead = 3;
        cfg.threads = 2;
        cfg.max_solutions = 1;
        cfg.max_time_sec = 10.0;

        ShipResult res = run_ship_search(cfg, tlife, cr_tlife);
        CHECK(!res.records.empty());
        if (!res.records.empty()) {
            CHECK(res.records[0].period == 5);
            CHECK(verify_ship_record(res.records[0], cr_tlife));
        }
    }

    // 4. Non-isotropic MAP rule: verify velocity orientation is preserved (not rotated across disallowed D8 ops)
    {
        // Start from B3/S23, break all D8 symmetries except identity by toggling a 7-neighbor birth bit
        // that never occurs in a glider.
        std::array<uint8_t, 512> asym_lut = life.lut;
        // 7 neighbors: c=0, se=0 (mask9 = 0b011111110) -> breaks rot90/rot180/flip_h/flip_v/flip_diag/flip_anti!
        asym_lut[0x0FE] = 1;
        const RuleSpec asym = parse_rule(encode_map(asym_lut));
        CHECK(!asym.sym.is_isotropic && !asym.sym.rot90 && !asym.sym.flip_h && !asym.sym.flip_v);
        const CompiledRule cr_asym(asym);

        ShipConfig cfg;
        cfg.velocity = Velocity{1, 1, 4};  // exact (+1, +1)/4
        cfg.sym = ShipSymmetry::C1;
        cfg.width = 3;
        cfg.max_width = 5;
        cfg.lookahead = 3;
        cfg.threads = 1;
        cfg.max_solutions = 1;
        cfg.max_time_sec = 10.0;

        ShipResult res = run_ship_search(cfg, asym, cr_asym);
        CHECK(res.velocity.dx == 1 && res.velocity.dy == 1 && res.velocity.period == 4);
        CHECK(!res.records.empty());
        if (!res.records.empty()) {
            CHECK(res.records[0].dx == 1 && res.records[0].dy == 1 && res.records[0].period == 4);
            CHECK(verify_ship_record(res.records[0], cr_asym));
        }
    }

    // 5. Regression: diagonal c/4d initial_partials support
    {
        ShipConfig cfg;
        cfg.velocity = parse_velocity("c/4d");
        cfg.sym = ShipSymmetry::C1;
        cfg.width = 3;
        cfg.max_width = 5;
        cfg.lookahead = 3;
        cfg.threads = 1;
        cfg.max_solutions = 1;
        cfg.max_time_sec = 10.0;
        cfg.initial_partials.push_back(parse_rle("bo$2bo$3o!"));

        ShipResult res = run_ship_search(cfg, life, cr_life);
        CHECK(!res.records.empty());
        if (!res.records.empty()) {
            CHECK(verify_ship_record(res.records[0], cr_life));
        }
    }

    // 6. Regression: oblique (-1,-2)c/6 & (2,1)c/6 complete knightship (Sir Robin) seeding
    {
        const std::string sir_robin_rle =
            "x = 31, y = 78, rule = B3/S23\n"
            "3b3o$3bo2bo$3bob2ob2o$2b2o7b2o$bo5bo4bo$bo5bob2o3bo$o5bo3bobobo$o4b2o"
            "3bobobo$bo3bo3bo$bobobobo2bobo$8bobob2o$6b2o5bo2b2o$13b5o$10bo2bo4bo$"
            "10bobob2o$9b2ob2o3b2o$12bo2b2o$12b2obobo$13bo2b2obo$10b2obo5bo$11b4ob"
            "3o$15bo2bobo$18bobo$19b2o$11b3o5bo2bo$22bo$16b2o4bo$11bo4bo3bo$11b3o2b"
            "obo$14bo2b3o$11bo2bo2bo2bo$19b2o2bo$12b3o3bob3obo$12b2o6bobobo$17bo$17b"
            "o3bo$23bob2o$20b4o$19bo3bo3bo$20b3ob4o$22bob4o$18b5ob5o$18bo2bo5bo$18b"
            "ob2o5b2o$18bo3bo4bob2o$22bo3bo$19b3o2$20b3o$19bo3bo$20bob2o$22b3o$17b"
            "3o4b2o$17b2o2bob2o$19b2o3bo$21bo$18b8o$17bo5bo2bo$21bo2bobo$18bob2o2b"
            "3o$24b3o$28b2o$22b2o4bo$23bo2bobo$20b2o3b2ob2o$21b2o3bobo$21b3o2bobo$"
            "22bob2o2bo$22bobobo$26bo3bo$23b2o3bo$23b4o$26b3o$26b3o$27b2o$24b3o$24b"
            "o$25b2o!\n";
        const Pattern2D sir_robin = parse_rle(sir_robin_rle);

        // Exact velocity (-1,-2)c/6 starting below Sir Robin's 28-col sheared span
        {
            ShipConfig cfg;
            cfg.velocity = parse_velocity("(-1,-2)c/6");
            cfg.sym = ShipSymmetry::C1;
            cfg.width = 26;
            cfg.max_width = 61;
            cfg.lookahead = 3;
            cfg.threads = 2;
            cfg.max_solutions = 1;
            cfg.max_time_sec = 5.0;
            cfg.initial_partials.push_back(sir_robin);

            ShipResult res = run_ship_search(cfg, life, cr_life);
            CHECK(!res.records.empty());
            if (!res.records.empty()) {
                CHECK(res.records[0].period == 6);
                CHECK(verify_ship_record(res.records[0], cr_life));
            }
        }

        // Canonical rotated velocity (2,1)c/6 (auto-detects valid D8 orientation)
        {
            ShipConfig cfg;
            cfg.velocity = parse_velocity("(2,1)c/6");
            cfg.sym = ShipSymmetry::C1;
            cfg.width = 28;
            cfg.max_width = 32;
            cfg.lookahead = 3;
            cfg.threads = 1;
            cfg.max_solutions = 1;
            cfg.max_time_sec = 5.0;
            cfg.initial_partials.push_back(sir_robin);

            ShipResult res = run_ship_search(cfg, life, cr_life);
            CHECK(!res.records.empty());
            if (!res.records.empty()) {
                CHECK(res.records[0].period == 6);
                CHECK(verify_ship_record(res.records[0], cr_life));
            }
        }
    }

    // 7. Regression: oblique (-1,-2)c/6 unfinished partial (almost.rle) resumes & advances
    {
        const std::string almost_rle =
            "x = 38, y = 68, rule = B3/S23\n"
            "3b3o$3bo2bo$3bob2ob2o$2b2o7b2o$bo5bo4bo$bo5bob2o3bo$o5bo3bobobo$o4b2o"
            "3bobobo$bo3bo3bo$bobobobo2bobo$8bobob2o$6b2o5bo2b2o$13b5o$10bo2bo4bo$"
            "10bobob2o$9b2ob2o3b2o$12bo2b2o$12b2obobo$13bo2b2obo$10b2obo5bo$11b4ob"
            "3o$15bo2bobo$18bobo$19b2o$11b3o5bo2bo$22bo$16b2o4bo$11bo4bo3bo$11b3o2b"
            "obo$14bo2b3o$11bo2bo2bo2bo$19b2o2bo$12b3o3bob3obo$12b2o6bobobo$17bo$17b"
            "o3bo$23bob2o$20b4o$19bo3bo3bo$20b3ob4o$22bob4o$18b5ob5o$18bo2bo5bo$18b"
            "ob2o5b2o$18bo3bo4bob2o$22bo3bo$19b3o2$20b3o$20bo$21b3o$24bo$22b3o$21b"
            "o3b2o$21b3obo$25bob2o$20bo5bo2bo$20bo2b2o2b2obo$20b3o5bo2bo$21bo9bo3b"
            "3o$21b3o3bo2bo2b2ob2o$21b2ob2obo2bo2b2o$23b3obobo3b2o$29bobobo$25b7ob"
            "o$25bobo6bo$31b4o2bo$33bo2b2o!\n";
        ShipConfig cfg;
        cfg.velocity = parse_velocity("(-1,-2)c/6");
        cfg.sym = ShipSymmetry::C1;
        cfg.width = 2;
        cfg.max_width = 30;
        cfg.lookahead = 3;
        cfg.threads = 2;
        cfg.max_solutions = 1;
        cfg.max_time_sec = 4.0;
        cfg.initial_partials.push_back(parse_rle(almost_rle));

        ShipResult res = run_ship_search(cfg, life, cr_life);
        CHECK(res.nodes_explored > 0);
        CHECK(!res.exhausted || !res.records.empty());
        CHECK(res.best_partial_depth >= 65);
        CHECK(!res.best_partial_rle.empty());
    }
}

void test_react_engine() {
    using namespace golx;
    const RuleSpec life = parse_rule("B3/S23");
    const CompiledRule cr_life(life);

    // 1. Classic drifter mode (stillater, --complete 0 and --complete 1)
    {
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
        cfg.complete_background = false;
        cfg.max_outcomes = 4;
        cfg.max_time_sec = 10.0;

        ReactResult r_partial = run_react_search(cfg, life, cr_life);
        CHECK(!r_partial.records.empty());

        cfg.complete_background = true;
        cfg.drop_incomplete = true;
        ReactResult r_comp = run_react_search(cfg, life, cr_life);
        CHECK(!r_comp.records.empty());
        for (const auto& rec : r_comp.records) {
            if (!rec.completed) continue;
            Pattern2D p = parse_rle(rec.rle);
            CHECK(!p.cells.empty());
            if (rec.period > 0) {
                SparseTileGrid g(&cr_life);
                g.load_pattern(p);
                auto info = g.detect_period_or_ship(cr_life, rec.period + 2, rec.period + 2);
                CHECK(info.periodic && info.period == rec.period);
            }
        }
    }

    // 2. INT rule B3/S23-a5 spark oscillators
    {
        const RuleSpec a5 = parse_rule("B3/S23-a5");
        const CompiledRule cr_a5(a5);
        ReactConfig cfg;
        cfg.mode = ReactMode::Drifter;
        cfg.input_text = "x = 1, y = 1, rule = LifeHistory\nC!\n";
        cfg.max_changed = 6;
        cfg.max_width = 4;
        cfg.max_height = 4;
        cfg.max_gen = 60;
        cfg.complete_background = true;
        cfg.max_outcomes = 4;
        cfg.max_time_sec = 10.0;

        ReactResult res = run_react_search(cfg, a5, cr_a5);
        CHECK(res.nodes_explored > 0);
        CHECK(!res.records.empty());
    }

    // 3. Catalyst placement mode: glider + eater1
    {
        ReactConfig cfg;
        cfg.mode = ReactMode::Catalyst;
        cfg.input_text = "x = 3, y = 3, rule = B3/S23\nbo$2bo$3o!\n";
        cfg.catalysts_text = "#N eater1\nx = 4, y = 4, rule = B3/S23\n2o$obo$2bo$2b2o!\n";
        cfg.max_changed = 24;
        cfg.max_width = 24;
        cfg.max_height = 24;
        cfg.max_gen = 40;
        cfg.max_restore_gen = 40;
        cfg.max_outcomes = 2;
        cfg.max_time_sec = 10.0;

        ReactResult res = run_react_search(cfg, life, cr_life);
        CHECK(!res.records.empty());
        if (!res.records.empty()) {
            CHECK(res.records[0].completed);
            Pattern2D pat = parse_rle(res.records[0].rle);
            CHECK(pat.cells.size() == 12);  // 5 (glider) + 7 (eater1)
        }
    }

    // 4. Regression: >64x64 LifeHistory input (128x128 extended wavefront path)
    {
        ReactConfig cfg;
        cfg.mode = ReactMode::Drifter;
        cfg.input_text =
            "x = 72, y = 72, rule = LifeHistory\n"
            "2A$2A60$63b7F$63b2F3A2F$63b2F.B.2F$63b2F3A2F$63b7F!\n";
        cfg.max_changed = 12;
        cfg.max_width = 8;
        cfg.max_height = 8;
        cfg.max_gen = 32;
        cfg.complete_background = false;
        cfg.max_outcomes = 4;
        cfg.max_time_sec = 10.0;

        ReactResult res = run_react_search(cfg, life, cr_life);
        CHECK(res.nodes_explored > 0);
        CHECK(!res.records.empty());
    }

    // 5. Regression: exact --max-gen stopping (max_gen = 5)
    {
        ReactConfig cfg;
        cfg.mode = ReactMode::Drifter;
        cfg.input_text = "x = 3, y = 3, rule = LifeHistory\n3A$.B.$3A!\n";
        cfg.max_changed = 12;
        cfg.max_width = 8;
        cfg.max_height = 8;
        cfg.max_gen = 5;
        cfg.complete_background = false;
        cfg.max_outcomes = 16;
        cfg.max_time_sec = 5.0;

        ReactResult res = run_react_search(cfg, life, cr_life);
        for (const auto& rec : res.records) {
            CHECK(rec.period <= 5);
        }
    }

    // 6. Regression (Gate 2 Reviewer Test B): --complete 1 with min_period > 0 keeps max_gen
    // (period == 0) outcomes when skip_maxgen == false.
    {
        const RuleSpec a5 = parse_rule("B3/S23-a5");
        const CompiledRule cr_a5(a5);
        ReactConfig cfg;
        cfg.mode = ReactMode::Drifter;
        cfg.input_text = "x = 1, y = 1, rule = LifeHistory\nC!\n";
        cfg.max_changed = 6;
        cfg.max_width = 4;
        cfg.max_height = 4;
        cfg.max_gen = 4;
        cfg.complete_background = true;
        cfg.drop_incomplete = true;
        cfg.skip_stable = true;
        cfg.skip_fizzle = true;
        cfg.min_period = 2;
        cfg.max_outcomes = 16;
        cfg.max_time_sec = 5.0;

        ReactResult res = run_react_search(cfg, a5, cr_a5);
        bool saw_maxgen = false;
        for (const auto& rec : res.records) {
            if (rec.period == 0) {
                saw_maxgen = true;
                CHECK(rec.completed);
            }
        }
        CHECK(saw_maxgen);
    }
}

}  // namespace

int main() {
    test_soup_engine();
    test_ship_engine();
    test_react_engine();
    if (g_failures == 0) {
        std::cout << "[test_engines] ALL TESTS PASSED\n";
        return 0;
    }
    std::cerr << "[test_engines] " << g_failures << " FAILURES\n";
    return 1;
}
