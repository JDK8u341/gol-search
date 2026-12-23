#include <random>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "golx/common/cpu_features.hpp"
#include "golx/common/hashsoup.hpp"
#include "golx/common/rle.hpp"
#include "golx/common/types.hpp"
#include "golx/core/apgcode.hpp"
#include "golx/core/bit_sim.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"
#include "golx/solver/mini_cdcl.hpp"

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

void test_hashsoup_parity() {
    using namespace golx;

    // Cross-checked against independent Python Catagolue SHA-256 hashsoup("k_test0", "C1")
    const SoupSeed s_c1 = hashsoup("k_test0", "C1");
    CHECK(s_c1.width == 16 && s_c1.height == 16);
    static constexpr uint64_t kExpectedC1[16] = {
        0x7828, 0xdbdc, 0x977c, 0x9d5b, 0x3003, 0xfb5d, 0x8a7b, 0xaaf3,
        0x2d06, 0xdd34, 0xccd2, 0x71a4, 0xa113, 0x8333, 0x284f, 0x3db2,
    };
    int pop = 0;
    for (int y = 0; y < 16; ++y) {
        CHECK(s_c1.rows[static_cast<size_t>(y)] == kExpectedC1[y]);
        pop += std::popcount(s_c1.rows[static_cast<size_t>(y)]);
    }
    CHECK(pop == 131);

    // D2_+1: 16 wide x 31 tall, vertical reflection symmetry around row 15
    const SoupSeed s_d2 = hashsoup("k_test0", "D2_+1");
    CHECK(s_d2.width == 16 && s_d2.height == 31);
    for (int y = 0; y < 31; ++y) {
        CHECK(s_d2.rows[static_cast<size_t>(y)] == s_d2.rows[static_cast<size_t>(30 - y)]);
    }

    // D4_+1: 31 wide x 31 tall, horizontal and vertical reflection symmetry
    const SoupSeed s_d4 = hashsoup("k_test0", "D4_+1");
    CHECK(s_d4.width == 31 && s_d4.height == 31);
    for (int y = 0; y < 31; ++y) {
        uint64_t row = s_d4.rows[static_cast<size_t>(y)];
        CHECK(row == s_d4.rows[static_cast<size_t>(30 - y)]);
        for (int x = 0; x < 31; ++x) {
            bool b_left = ((row >> x) & 1ULL) != 0;
            bool b_right = ((row >> (30 - x)) & 1ULL) != 0;
            CHECK(b_left == b_right);
        }
    }
}

void test_batch_grid_8x64() {
    using namespace golx;
    const CpuFeatures cpu = detect_cpu_features();
    const RuleSpec life = parse_rule("B3/S23");
    const CompiledRule cr_life(life, cpu);

    const Pattern2D block = parse_rle("2o$2o!");
    const Pattern2D blinker = parse_rle("3o!");
    const Pattern2D glider = parse_rle("bo$2bo$3o!");
    const Pattern2D lwss = parse_rle("bo2bo$o$o3bo$4o!");

    BatchGrid8x64 bg;
    bg.clear();
    bg.load_pattern(0, block, true);
    bg.load_pattern(1, blinker, true);
    bg.load_pattern(2, glider, true);
    bg.load_pattern(3, lwss, true);
    bg.load_seed(4, hashsoup("batch_test", "C1"));
    // Lane 5: empty
    bg.set_lane_active(5, true);
    // Lane 6: border touching at (0, 10)
    Pattern2D border_pat;
    border_pat.width = 2;
    border_pat.height = 2;
    border_pat.cells = {{0, 10}, {1, 10}, {0, 11}, {1, 11}};
    bg.load_pattern(6, border_pat, false);
    // Lane 7: inactive
    bg.set_lane_active(7, false);

    bg.step(cr_life, cpu, 2);
    uint8_t p2 = 0, border = 0, empty = 0;
    bg.check_status(p2, border, empty);
    CHECK((p2 & (1u << 0)) != 0);     // block p1 -> p2 stable
    CHECK((p2 & (1u << 1)) != 0);     // blinker p2 -> p2 stable
    CHECK((p2 & (1u << 2)) == 0);     // glider moves
    CHECK((empty & (1u << 5)) != 0);  // lane 5 empty
    CHECK((border & (1u << 6)) != 0); // lane 6 touches border

    // Also test tlife (B3/S2-i34q) T-tetromino c/5 in BatchGrid8x64
    const RuleSpec tlife = parse_rule("B3/S2-i34q");
    const CompiledRule cr_tlife(tlife, cpu);
    bg.clear();
    const Pattern2D t_ship = parse_rle("3o$bo!");
    bg.load_pattern(0, t_ship, true);
    int min_x0 = 0, min_y0 = 0;
    Pattern2D p0 = bg.to_pattern(0, &min_x0, &min_y0);
    bg.step(cr_tlife, cpu, 5);
    int min_x5 = 0, min_y5 = 0;
    Pattern2D p5 = bg.to_pattern(0, &min_x5, &min_y5);
    CHECK(p0.cells == p5.cells);
    CHECK(min_x5 - min_x0 == 0 && min_y5 - min_y0 == 1);
}

void test_life_simd_boards() {
    using namespace golx;
    const auto cpu = detect_cpu_features();
    const CompiledRule rule(parse_rule("B3/S23"), CpuFeatures{});
    const CompiledRule patch(parse_rule("B3/S2-i34q"), CpuFeatures{});
    const CompiledRule general(parse_rule("B2e3-jnqr8/S234cijrty"), CpuFeatures{});
    auto exercise = [&](const detail::FixedKernels& kernels) {
        uint64_t rnd = 42;
        auto next = [&]() {
            rnd ^= rnd << 13;
            rnd ^= rnd >> 7;
            rnd ^= rnd << 17;
            return rnd;
        };
        for (int trial = 0; trial < 20; ++trial) {
            uint64_t in[256], out[256], ref[64];
            for (auto& r : in) r = next();
            kernels.board64(in, out);
            rule.step_64x64_scalar(in, ref);
            for (int y = 0; y < 64; ++y) CHECK(out[y] == ref[y]);

            kernels.board128(in, out);
            auto live = [&](int x, int y) {
                if (x < 0 || x >= 128 || y < 0 || y >= 128) return 0;
                return int((in[2 * y + x / 64] >> (x % 64)) & 1u);
            };
            for (int y = 0; y < 128; ++y) {
                for (int x = 0; x < 128; ++x) {
                    int sum = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) sum += live(x + dx, y + dy);
                    }
                    const bool expected = sum == 3 || (sum == 4 && live(x, y));
                    CHECK(((out[2 * y + x / 64] >> (x % 64)) & 1u) == expected);
                }
            }
            uint32_t west[32], center[32], east[32], actual[32], expected[32];
            uint64_t halo[34];
            halo[0] = next() & 0x3ffffffffULL;
            halo[33] = next() & 0x3ffffffffULL;
            for (int y = 0; y < 32; ++y) {
                west[y] = static_cast<uint32_t>(next());
                center[y] = static_cast<uint32_t>(next());
                east[y] = static_cast<uint32_t>(next());
                halo[y + 1] = (west[y] >> 31) | (uint64_t(center[y]) << 1) |
                              (uint64_t(east[y] & 1u) << 33);
            }
            kernels.tile32(west, center, east, halo[0], halo[33], actual);
            rule.step_tile32x32(halo, expected);
            for (int y = 0; y < 32; ++y) CHECK(actual[y] == expected[y]);
            for (const auto* int_rule : {&patch, &general}) {
                const auto* table = int_rule->orbit_table();
                CHECK(table != nullptr);
                if (!table) continue;
                kernels.orbit_tile32(*table, west, center, east, halo[0], halo[33], actual);
                int_rule->step_tile32x32(halo, expected);
                for (int y = 0; y < 32; ++y) CHECK(actual[y] == expected[y]);
            }
        }
    };
    if (cpu.avx2 && cpu.bmi2) exercise(detail::life_avx2);
    if (detail::supports_avx512_kernels(cpu)) exercise(detail::life_avx512);
}

void test_fused_sparse_tile_commit() {
    if (!golx::detail::supports_avx512_kernels(golx::detect_cpu_features())) return;
using A=std::array<uint32_t,32>;std::mt19937_64 rng(59499);
for(int i=0;i<22000;++i){
A w,c,e,prev,out,sav; for(A* a:{&w,&c,&e,&prev})for(auto& x:*a)x=rng();
auto top=rng()&0x3ffffffffULL, bot=rng()&0x3ffffffffULL;golx::detail::life_avx512.tile32(w.data(),c.data(),e.data(),top,bot,out.data());
if(i%3==0)prev=out;
if(i%3==1){prev=out;prev[(i/3)%32]^=1u<<(i%32);}
sav=prev;auto got=golx::detail::life_tile32_commit_avx512(w.data(),c.data(),e.data(),top,bot,prev.data());
unsigned any=0,pop=0;for(int y=0;y<32;++y){any|=out[y]^sav[y];pop+=std::popcount(out[y]);}
auto n=out[0]^sav[0],s=out[31]^sav[31];unsigned flags=(n&1)|((n!=0)<<1)|((n>>31)<<2)|((any&1)<<3)|((any>>31)<<4)|((s&1)<<5)|((s!=0)<<6)|((s>>31)<<7);
unsigned expected=any?((pop<<9)|256|flags):0;CHECK(prev==out);CHECK(got==expected);}
}

void test_sparse_grid_against_dense_lut() {
    using namespace golx;
    // Cross positive and negative seams, grow past the initial hash table,
    // wake dormant neighbours and edit either phase, including idempotent edits.
    constexpr int size = 320, origin = 160;
    for (const char* name : {"B3/S23", "B36/S23", "B3/S2-i34q", "B2e3-jnqr8/S234cijrty"}) {
        const RuleSpec rule = parse_rule(name);
        const CompiledRule compiled(rule);
        SparseTileGrid grid(&compiled);
        std::vector<uint8_t> board(size * size), next(size * size);
        auto set = [&](int x, int y, bool alive) {
            board[(origin + y) * size + origin + x] = alive;
            grid.set_cell(x, y, alive);
            grid.set_cell(x, y, alive);
        };
        uint32_t seed = 123456789;
        for (int y = -96; y <= 96; y += 32) {
            for (int x = -96; x <= 96; x += 32) {
                for (int i = -3; i < 4; ++i) {
                    for (int j = -3; j < 4; ++j) {
                        seed = seed * 1664525u + 1013904223u;
                        if (seed >> 31) set(x + i, y + j, true);
                    }
                }
            }
        }
        for (int g = 0; g < 36; ++g) {
            if (g == 21 || g == 26) {
                set(-1, -32, true);
                set(0, -32, false);
                set(0, -33, true);
            }
            uint64_t pop = 0;
            int left = size, top = size, right = -1, bottom = -1;
            for (int y = 1; y < size - 1; ++y) {
                for (int x = 1; x < size - 1; ++x) {
                    const int k = y * size + x;
                    if (board[k]) {
                        CHECK(grid.get_cell(x - origin, y - origin));
                        left = std::min(left, x);
                        top = std::min(top, y);
                        right = std::max(right, x);
                        bottom = std::max(bottom, y);
                        ++pop;
                    }
                    const auto* r = &board[k];
                    int mask = r[0] * 256 + r[-size-1] * 128 + r[-size] * 64 + r[-size+1] * 32
                             + r[-1] * 16 + r[1] * 8 + r[size-1] * 4 + r[size] * 2 + r[size+1];
                    next[k] = rule.lut[mask];
                }
            }
            int64_t x0, y0, x1, y1;
            CHECK(grid.bounding_box(x0, y0, x1, y1) == (pop > 0));
            if (pop > 0) {
                CHECK(x0 == left - origin && y0 == top - origin);
                CHECK(x1 == right - origin && y1 == bottom - origin);
            }
            CHECK(grid.population() == pop);
            CHECK(grid.to_pattern().cells.size() == pop);
            grid.step();
            board.swap(next);
        }
        grid.clear();
        CHECK(grid.population() == 0);
        grid.step(5);
        CHECK(grid.population() == 0);
    }
}

void test_sparse_component_seams() {
    using namespace golx;
    // Four independent components exercise all eight neighbour links.
    // The isolated cell at (-64, -64) makes the bounding box exceed 64.
    SparseTileGrid grid;
    grid.set_cell(-64, -64, true);
    for (int x = -2; x <= 66; x += 2) grid.set_cell(x, 0, true);
    for (int y = -2; y <= 66; y += 2) grid.set_cell(32, y, true);
    for (int d = -2; d <= 2; ++d) {
        grid.set_cell(d, 32 + d, true);
        grid.set_cell(64 + d, 32 - d, true);
    }
    grid.set_cell(3, 35, true);
    grid.set_cell(3, 35, false);
    const auto comps = extract_moore_components(grid);
    CHECK(comps.size() == 4);
    if (comps.size() != 4) return;
    // Preserve unsigned tile order for seeds and (y, x) order within each component.
    CHECK(comps[0].min_x == -2 && comps[0].max_x == 66);
    CHECK(comps[0].min_y == -2 && comps[0].max_y == 66);
    CHECK(comps[0].pattern.cells.size() == 69);
    CHECK(comps[1].min_x == -2 && comps[1].min_y == 30);
    CHECK(comps[2].min_x == 62 && comps[2].min_y == 30);
    CHECK(comps[3].min_x == -64 && comps[3].min_y == -64);
    CHECK(comps[1].pattern.cells.size() == 5 && comps[2].pattern.cells.size() == 5);
    uint64_t seen = 0;
    for (const auto& c : comps) {
        int64_t prev_x = -1, prev_y = -1;
        for (auto [x, y] : c.pattern.cells) {
            CHECK(y > prev_y || (y == prev_y && x > prev_x));
            CHECK(grid.get_cell(c.min_x + x, c.min_y + y));
            prev_x = x;
            prev_y = y;
            ++seen;
        }
    }
    CHECK(seen == grid.population());
}

void test_sparse_tile_grid_and_components() {
    using namespace golx;
    const RuleSpec life = parse_rule("B3/S23");
    const CompiledRule cr_life(life);

    // Place glider at (30, 30) so it crosses tile seam (31 -> 32) and negative-to-positive seams
    const Pattern2D glider = parse_rle("bo$2bo$3o!");
    SparseTileGrid grid(&cr_life);
    grid.load_pattern(glider, 30, 30);
    auto info_g = grid.detect_period_or_ship(cr_life, 64, 64);
    CHECK(info_g.periodic && info_g.period == 4 && info_g.dx == 1 && info_g.dy == 1);

    // Step across tile boundary for 100 gens -> should shift (+25, +25)
    grid.clear();
    grid.load_pattern(glider, -3, -3);
    grid.step(100);
    int64_t mx = 0, my = 0;
    Pattern2D after100 = grid.to_pattern(&mx, &my);
    CHECK(after100.cells == glider.cells);
    CHECK(mx == 22 && my == 22);

    // LWSS across negative tile coords
    const Pattern2D lwss = parse_rle("bo2bo$o$o3bo$4o!");
    grid.clear();
    grid.load_pattern(lwss, -1, -1);
    auto info_l = grid.detect_period_or_ship(cr_life, 64, 64);
    CHECK(info_l.periodic && info_l.period == 4 && info_l.dx == -2 && info_l.dy == 0);

    // Pulsar p=3
    const Pattern2D pulsar = parse_rle(
        "2b3o3b3o2b2$o4bobo4bo$o4bobo4bo$o4bobo4bo$2b3o3b3o2b2$"
        "2b3o3b3o2b$o4bobo4bo$o4bobo4bo$o4bobo4bo2$2b3o3b3o!");
    grid.clear();
    grid.load_pattern(pulsar, 0, 0);
    auto info_p = grid.detect_period_or_ship(cr_life, 64, 64);
    CHECK(info_p.periodic && info_p.period == 3 && info_p.dx == 0 && info_p.dy == 0);

    // tlife T-tetromino c/5
    const RuleSpec tlife = parse_rule("B3/S2-i34q");
    const CompiledRule cr_tlife(tlife);
    SparseTileGrid tgrid(&cr_tlife);
    tgrid.load_pattern(parse_rle("3o$bo!"), 0, 0);
    auto info_t = tgrid.detect_period_or_ship(cr_tlife, 64, 64);
    CHECK(info_t.periodic && info_t.period == 5 && info_t.dx == 0 && info_t.dy == 1);

    // Transient pattern settling at gen 28 -> p=1: tests max_steps (64) > max_period (8)
    Pattern2D transient;
    transient.width = 4;
    transient.height = 4;
    transient.cells = {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {1, 2}, {2, 2}, {0, 3}, {1, 3}, {3, 3}};
    grid.clear();
    grid.load_pattern(transient, 0, 0);
    auto info_tr = grid.detect_period_or_ship(cr_life, /*max_period=*/8, /*max_steps=*/64);
    CHECK(info_tr.periodic && info_tr.period == 1 && info_tr.dx == 0 && info_tr.dy == 0);

    // Moore halo component separation (<= 2 Chebyshev)
    Pattern2D two_sep;
    two_sep.cells = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {4, 0}, {5, 0}, {4, 1}, {5, 1}};
    CHECK(extract_moore_components(two_sep).size() == 2);

    Pattern2D two_halo_touch;
    two_halo_touch.cells = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {3, 0}, {4, 0}, {3, 1}, {4, 1}};
    auto comps = extract_moore_components(two_halo_touch);
    CHECK(comps.size() == 1);
    auto split = split_pseudo_components(comps[0].pattern, life, &cr_life, 64);
    CHECK(split.size() == 2);
}

void test_wechsler_strips() {
    using namespace golx;
    RuleSymmetry identity{};
    Pattern2D p;
    CHECK(encode_wechsler(p, identity) == "0");
    p.cells = {{-2, -5}, {-2, -5}, {0, -1}, {-1, 0}, {-2, 10}};
    // First and last strips, one empty strip, duplicate coordinates,
    // and a bounding box that does not start at the origin.
    CHECK(encode_wechsler(p, identity) == "10gz01zz1");
    RuleSymmetry reflected{};
    reflected.flip_h = true;
    CHECK(encode_wechsler(p, reflected) == "10gz01zz1");

    p.cells = {{0, 0}, {40, 0}, {81, 0}};
    CHECK(encode_wechsler(p, identity) == "1yz1yz01");
    p.cells = {{0, 0}, {0, 10}};
    CHECK(encode_wechsler(p, identity) == "1zz1");
    RuleSymmetry transpose{};
    transpose.flip_diag = true;
    CHECK(encode_wechsler(p, transpose) == "1y51");
    p.cells.clear();
    for (int x = 0; x < 1280; ++x) p.cells.emplace_back(x, 0);
    CHECK(encode_wechsler(p, identity) == std::string(1280, '1'));
    p.cells.emplace_back(1280, 0);
    CHECK(encode_wechsler(p, identity) == "#");
    CHECK(encode_wechsler(p, transpose) != "#");
    p.cells = {{0, 0}, {197, 197}};
    CHECK(encode_wechsler(p, identity) != "#");
    p.cells.back() = {198, 197};
    CHECK(encode_wechsler(p, identity) == "#");
}

void test_bitmap_cycles_against_sparse_grid() {
    using namespace golx;
    uint64_t seed = 0x125954bb98b3c71aULL;
    for (const char* text : {"B3/S23", "B3/S2-i34q", "B2e3-jnqr8/S234cijrty"}) {
        const auto spec = parse_rule(text);
        const CompiledRule fast(spec), scalar(spec, CpuFeatures{});
        for (int i = 0; i < 64; ++i) {
            Pattern2D p;
            for (int y = 0; y < 4; ++y) {
                for (int x = 0; x < 5; ++x) {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    if (seed & 1) p.cells.emplace_back(x - 3, y - 2);
                }
            }
            if (i % 4 == 0) p.cells.emplace_back(58, 58);
            if (!p.cells.empty()) p.cells.push_back(p.cells.front());
            const int limit = i % 16;
            CHECK(encode_apgcode(p, fast, limit) == encode_apgcode(p, scalar, limit));
        }
    }
    const CompiledRule life(parse_rule("B3/S23"));
    CHECK(encode_apgcode(parse_rle("3o!"), life, 1) == "PATHOLOGICAL");
    CHECK(encode_apgcode(parse_rle("3o!"), life, 2) == "xp2_7");
    // A pair of blinkers expands onto both edges of the fixed board.
    Pattern2D edge;
    for (int x : {-31, 30}) {
        for (int y = -1; y <= 1; ++y) edge.cells.emplace_back(x, y);
    }
    const CompiledRule scalar(life.spec(), CpuFeatures{});
    CHECK(encode_apgcode(edge, life, 2) == encode_apgcode(edge, scalar, 2));
}

void test_apgcode_and_fast_cache() {
    using namespace golx;
    const RuleSpec life = parse_rule("B3/S23");
    const CompiledRule cr_life(life);

    CHECK(encode_apgcode(parse_rle("2o$2o!"), cr_life) == "xs4_33");
    CHECK(encode_apgcode(parse_rle("3o!"), cr_life) == "xp2_7");
    CHECK(encode_apgcode(parse_rle("bo$2bo$3o!"), cr_life) == "xq4_153");
    CHECK(encode_apgcode(parse_rle("bo2bo$o$o3bo$4o!"), cr_life) == "xq4_6frc");
    CHECK(encode_apgcode(parse_rle("b2o$o2bo$b2o!"), cr_life) == "xs6_696");
    CHECK(encode_apgcode(parse_rle("bo$obo$obo$bo!"), cr_life) == "xs6_696");
    CHECK(encode_apgcode(parse_rle("2o$obo$bo!"), cr_life) == "xs5_253");
    CHECK(encode_apgcode(parse_rle("bo$obo$bo!"), cr_life) == "xs4_252");

    // Gosper glider gun -> linear growth ("zz_LINEAR")
    const Pattern2D gosper_gun = parse_rle(
        "24bo11b$22bobo11b$12b2o6b2o12b2o$11bo3bo4b2o12b2o$2o8bo5bo3b2o14b$"
        "2o8bo3bob2o4bobo11b$10bo5bo7bo11b$11bo3bo20b$12b2o!");
    CHECK(encode_apgcode(gosper_gun, cr_life, 2048) == "zz_LINEAR");

    // Symmetry-gated Wechsler encoding on non-isotropic MAP rule
    std::array<uint8_t, 512> asym_lut{};
    asym_lut[1] = 1;  // breaks flip_h
    const RuleSpec asym = parse_rule(encode_map(asym_lut));
    CHECK(!asym.sym.flip_h && !asym.sym.is_isotropic);
    Pattern2D pat_l = parse_rle("o$o$2o!");
    Pattern2D pat_r = parse_rle("bo$bo$2o!");
    CHECK(encode_wechsler(pat_l, life.sym) == encode_wechsler(pat_r, life.sym));
    CHECK(encode_wechsler(pat_l, asym.sym) != encode_wechsler(pat_r, asym.sym));

    // FastAshCache hit/miss test
    FastAshCache cache(1024);
    cache.preseed(life, &cr_life);
    const Pattern2D block = parse_rle("2o$2o!");
    const Pattern2D blinker = parse_rle("3o!");
    CHECK(cache.get_or_encode(block, life, &cr_life) == "xs4_33");
    CHECK(cache.get_or_encode(blinker, life, &cr_life) == "xp2_7");
    CHECK(cache.hits() >= 2);
}

void test_mini_cdcl_and_cell_encoder() {
    using namespace golx;

    // Basic incremental assumption solving & reset
    MiniCDCL sat(3);
    sat.add_clause({1, 2});
    sat.add_clause({-1, 3});
    sat.add_clause({-2, -3});
    CHECK(sat.solve());
    CHECK(sat.solve({1}));
    CHECK(sat.value(3) == 1);
    CHECK(sat.value(2) == -1);
    CHECK(!sat.solve({1, 2}));
    CHECK(sat.solve({-1}));

    sat.reset(2);
    sat.add_clause({1});
    sat.add_clause({-1});
    CHECK(!sat.solve());

    // Verify CellTransitionEncoder on B3/S23 (prime implicants) AND dense XOR MAP (Tseitin CNF)
    std::array<uint8_t, 512> xor_lut{};
    for (uint16_t m = 1; m < 512; ++m) {
        xor_lut[m] = static_cast<uint8_t>(std::popcount(m) & 1);
    }

    const std::vector<RuleSpec> enc_rules = {
        parse_rule("B3/S23"),
        parse_rule("B3/S2-i34q"),
        parse_rule(encode_map(xor_lut)),
    };

    for (const RuleSpec& spec : enc_rules) {
        const CompiledRule cr(spec);
        if (spec.kind == RuleKind::GeneralMAP) {
            CHECK(cr.tri_tables().use_tseitin_cnf());
        }
        CellTransitionEncoder enc(cr);
        MiniCDCL s(10);
        std::array<int, 9> in_vars{1, 2, 3, 4, 5, 6, 7, 8, 9};
        enc.encode(s, in_vars, 10);

        for (uint16_t m = 0; m < 512; ++m) {
            std::vector<int> assump;
            assump.reserve(10);
            for (int k = 0; k < 9; ++k) {
                assump.push_back(((m >> k) & 1u) ? in_vars[k] : -in_vars[k]);
            }
            CHECK(s.solve(assump));
            int expected = eval_lut(spec, m) ? 1 : -1;
            CHECK(s.value(10) == expected);

            assump.push_back(expected > 0 ? -10 : 10);
            CHECK(!s.solve(assump));
        }
    }
}

}  // namespace

int main() {
    test_hashsoup_parity();
    test_batch_grid_8x64();
    test_sparse_tile_grid_and_components();
    test_sparse_component_seams();
    test_life_simd_boards();
    test_sparse_grid_against_dense_lut();
    test_fused_sparse_tile_commit();
    test_wechsler_strips();
    test_bitmap_cycles_against_sparse_grid();
    test_apgcode_and_fast_cache();
    test_mini_cdcl_and_cell_encoder();
    if (g_failures == 0) {
        std::cout << "[test_core_solver] ALL TESTS PASSED\n";
        return 0;
    }
    std::cerr << "[test_core_solver] " << g_failures << " FAILURES\n";
    return 1;
}
