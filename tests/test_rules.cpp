#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "golx/common/cpu_features.hpp"
#include "golx/common/rle.hpp"
#include "golx/rules/rule_compiler.hpp"
#include "golx/rules/rule_ir.hpp"
#include "../src/rules/isotropic.hpp"
#include "../src/engines/drifter_windows.hpp"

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

void test_rule_parsing_and_symmetries() {
    using namespace golx;

    const RuleSpec life = parse_rule("B3/S23");
    const RuleSpec life_lower = parse_rule("b3s23");
    const RuleSpec life_alias = parse_rule("Life");
    const RuleSpec life_map = parse_rule(
        "MAPARYXfhZofugWaH7oaIDogBZofuhogOiAaIDogIAAgAAWaH7oaIDogGiA6ICAAIAAaIDogIAAgACAAIAAAAAAAA");
    const RuleSpec life_hex = parse_rule(encode_hex128(life.lut));

    CHECK(life.kind == RuleKind::B3S23);
    CHECK(life.lut == life_lower.lut);
    CHECK(life.lut == life_alias.lut);
    CHECK(life.lut == life_map.lut);
    CHECK(life.lut == life_hex.lut);
    CHECK(life.sym.is_totalistic);
    CHECK(life.sym.is_isotropic);
    CHECK(life.sym.rot90 && life.sym.rot180 && life.sym.flip_h && life.sym.flip_v &&
          life.sym.flip_diag && life.sym.flip_anti);

    const RuleSpec hl = parse_rule("B36/S23");
    CHECK(hl.kind == RuleKind::TotalisticBS);
    CHECK(hl.sym.is_totalistic && hl.sym.is_isotropic);

    const RuleSpec tlife1 = parse_rule("B3/S2-i34q");
    const RuleSpec tlife2 = parse_rule("b3s2ceakn34q");
    const RuleSpec tlife_map = parse_rule(encode_map(tlife1.lut));
    CHECK(tlife1.kind == RuleKind::IsotropicINT);
    CHECK(tlife1.lut == tlife2.lut);
    CHECK(tlife1.lut == tlife_map.lut);
    CHECK(!tlife1.sym.is_totalistic && tlife1.sym.is_isotropic);

    const RuleSpec int1 = parse_rule("B3aijr4cek/S2-i3-a4q");
    const RuleSpec int2 = parse_rule("b3AIJR4CEK/s2ceakn3ceiknjqry4q");
    CHECK(int1.kind == RuleKind::IsotropicINT);
    CHECK(int1.lut == int2.lut);

    // Exhaustively check all 102 isotropic Hensel classes (51 Birth + 51 Survival)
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
                RuleSpec sp = parse_rule(r);
                CHECK(sp.sym.is_isotropic);
                int ones = 0;
                for (uint8_t v : sp.lut) ones += v;
                CHECK(ones > 0);
                ++count_102;
            } else {
                for (char ch : lets) {
                    std::string r = (side == 0)
                                        ? ("B" + std::to_string(k) + ch + "/S")
                                        : ("B/S" + std::to_string(k) + ch);
                    RuleSpec sp = parse_rule(r);
                    CHECK(sp.sym.is_isotropic);
                    int ones = 0;
                    for (uint8_t v : sp.lut) ones += v;
                    CHECK(ones > 0);
                    ++count_102;
                }
            }
        }
    }
    CHECK(count_102 == 102);

    // Non-isotropic MAP rule symmetry flags:
    // Rule fires ONLY when se (bit 0) == 1 (breaks rot90, rot180, flip_h, flip_v, flip_anti; preserves flip_diag!)
    std::array<uint8_t, 512> asym_lut{};
    asym_lut[1] = 1;  // only se=1, all others 0
    RuleSpec asym = parse_rule(encode_map(asym_lut));
    CHECK(asym.kind == RuleKind::GeneralMAP);
    CHECK(!asym.sym.is_isotropic);
    CHECK(!asym.sym.is_totalistic);
    CHECK(!asym.sym.rot90);
    CHECK(!asym.sym.rot180);
    CHECK(!asym.sym.flip_h);
    CHECK(!asym.sym.flip_v);
    CHECK(asym.sym.flip_diag);
    CHECK(!asym.sym.flip_anti);
}

template <typename Fn>
bool throws_exception(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

void test_malformed_rules_and_rles() {
    using namespace golx;
    CHECK(throws_exception([] { (void)parse_rule(""); }));
    CHECK(throws_exception([] { (void)parse_rule("B3/S23/1"); }));
    CHECK(throws_exception([] { (void)parse_rule(std::string(127, 'a')); }));
    CHECK(throws_exception([] { (void)parse_rule(std::string(127, '0')); }));
    CHECK(throws_exception([] { (void)parse_rule("B3z/S23"); }));
    CHECK(throws_exception([] { (void)parse_rule("MAPinvalid"); }));

    CHECK(throws_exception([] { (void)parse_rle("x = -1, y = 2, rule = B3/S23\no!"); }));
    CHECK(throws_exception([] { (void)parse_rle("x = 2, y = -1, rule = B3/S23\no!"); }));
    CHECK(throws_exception([] { (void)parse_rle("x = 2, y = 2, rule = B3/S23\n@!"); }));
}

// Helper to populate a 3x3 neighborhood around (cx, cy) on a 64x64 grid
void set_nb_64x64(uint64_t rows[64], int cx, int cy, uint16_t mask9) {
    // canonical bits: 0=se(+1,+1), 1=s(0,+1), 2=sw(-1,+1), 3=e(+1,0), 4=w(-1,0),
    //                 5=ne(+1,-1), 6=n(0,-1), 7=nw(-1,-1), 8=c(0,0)
    static constexpr int kDx[9] = {+1, 0, -1, +1, -1, +1, 0, -1, 0};
    static constexpr int kDy[9] = {+1, +1, +1, 0, 0, -1, -1, -1, 0};
    for (int k = 0; k < 9; ++k) {
        if ((mask9 >> k) & 1u) {
            int x = cx + kDx[k];
            int y = cy + kDy[k];
            rows[y] |= (1ULL << x);
        }
    }
}

void test_compiled_kernels_all_512() {
    using namespace golx;
    const CpuFeatures cpu = detect_cpu_features();

    std::array<uint8_t, 512> parity_lut{};
    for (uint16_t m = 1; m < 512; ++m) {
        parity_lut[m] = static_cast<uint8_t>(std::popcount(m) & 1);
    }
    // Also test a biased asymmetric MAP rule (lut[0]==0, lut[1]==1, mixed bits)
    std::array<uint8_t, 512> asym_lut{};
    for (uint16_t m = 1; m < 512; ++m) {
        asym_lut[m] = static_cast<uint8_t>(((m * 37u + 13u) >> 3) & 1u);
    }

    const std::vector<std::string> rules = {
        "B3/S23",
        "B36/S23",
        "B3/S2-i34q",
        "B3aijr4cek/S2-i3-a4q",
        "B2e3-jnqr8/S234cijrty",
        "B3/S23-a5",
        encode_map(parity_lut),
        encode_map(asym_lut),
    };

    for (const std::string& rstr : rules) {
        const RuleSpec spec = parse_rule(rstr);
        const CompiledRule cr(spec, cpu);

        if (spec.kind == RuleKind::B3S23) CHECK(cr.tier() == KernelTier::B3S23Fast);
        else if (spec.kind == RuleKind::TotalisticBS) CHECK(cr.tier() == KernelTier::TotalisticBS);
        else if (rstr == "B2e3-jnqr8/S234cijrty") CHECK(cr.tier() == KernelTier::Robdd3Lut);
        else if (spec.kind == RuleKind::IsotropicINT) CHECK(cr.tier() == KernelTier::IntPatch);
        else CHECK(cr.tier() == KernelTier::Robdd3Lut);

        // Verify all 512 neighborhoods in all 8 lanes (AVX-512), 4 lanes (AVX2), scalar, and tile32x32!
        for (int batch = 0; batch < 512; batch += 8) {
            alignas(64) uint64_t in_soa8[64 * 8]{};
            alignas(64) uint64_t out_soa8[64 * 8]{};
            alignas(32) uint64_t in_soa4[64 * 4]{};
            alignas(32) uint64_t out_soa4[64 * 4]{};

            for (int lane = 0; lane < 8; ++lane) {
                uint16_t mask9 = static_cast<uint16_t>(batch + lane);
                uint64_t single[64]{};
                set_nb_64x64(single, 17, 23, mask9);
                for (int y = 0; y < 64; ++y) {
                    in_soa8[y * 8 + lane] = single[y];
                    if (lane < 4) in_soa4[y * 4 + lane] = single[y];
                }

                uint64_t out_scalar[64]{};
                cr.step_64x64_scalar(single, out_scalar);
                uint8_t expected = eval_lut(spec, mask9);
                uint8_t got_scalar = static_cast<uint8_t>((out_scalar[23] >> 17) & 1ULL);
                CHECK(got_scalar == expected);

                // Check 32x32 tile at both interior (10,12) and boundary (0,0) / (31,31)
                for (auto [tx, ty] : std::vector<std::pair<int, int>>{{10, 12}, {0, 0}, {31, 31}}) {
                    uint64_t halo[34]{};
                    static constexpr int kDx[9] = {+1, 0, -1, +1, -1, +1, 0, -1, 0};
                    static constexpr int kDy[9] = {+1, +1, +1, 0, 0, -1, -1, -1, 0};
                    for (int k = 0; k < 9; ++k) {
                        if ((mask9 >> k) & 1u) {
                            int hx = (tx + 1) + kDx[k];
                            int hy = (ty + 1) + kDy[k];
                            halo[hy] |= (1ULL << hx);
                        }
                    }
                    uint32_t tile_out[32]{};
                    cr.step_tile32x32(halo, tile_out);
                    uint8_t got_tile = static_cast<uint8_t>((tile_out[ty] >> tx) & 1u);
                    CHECK(got_tile == expected);
                }
            }

            if (cpu.avx512f) {
                cr.step_8x64_avx512(in_soa8, out_soa8);
                for (int lane = 0; lane < 8; ++lane) {
                    uint16_t mask9 = static_cast<uint16_t>(batch + lane);
                    uint8_t got = static_cast<uint8_t>((out_soa8[23 * 8 + lane] >> 17) & 1ULL);
                    CHECK(got == eval_lut(spec, mask9));
                }
            }

            if (cpu.avx2) {
                cr.step_4x64_avx2(in_soa4, out_soa4);
                for (int lane = 0; lane < 4; ++lane) {
                    uint16_t mask9 = static_cast<uint16_t>(batch + lane);
                    uint8_t got = static_cast<uint8_t>((out_soa4[23 * 4 + lane] >> 17) & 1ULL);
                    CHECK(got == eval_lut(spec, mask9));
                }
            }
        }
    }
}

void test_orbit_circuits() {
    using namespace golx;
    for (const char* name : {"B2e3-jnqr8/S234cijrty", "B3/S2-i34q", "B01c/S23-a5", "B2-a3/S12"}) {
        const auto rule = parse_rule(name);
        detail::OrbitTable table{};
        CHECK(detail::build_orbits(table, [&](unsigned i) { return rule.lut[i]; }));
        CHECK(table.parity_orbits == (std::string(name) == "B2e3-jnqr8/S234cijrty" ||
                                      std::string(name) == "B2-a3/S12"));
        CHECK(table.sparse_orbits == (std::string(name) == "B2e3-jnqr8/S234cijrty"));
        CHECK(table.life_patch == (std::string(name) == "B3/S2-i34q"));
        for (unsigned mask = 0; mask < 512; ++mask) {
            auto eval = [&](auto circuit) {
                auto bit = [=](int n) { return uint64_t(0) - ((mask >> n) & 1u); };
                return circuit(table, bit(0), bit(1), bit(2), bit(3), bit(4),
                               bit(5), bit(6), bit(7), bit(8));
            };
            uint64_t expected = uint64_t(0) - rule.lut[mask];
            CHECK(eval(detail::eval_orbits<uint64_t>) == expected);
            if (table.sparse_orbits) CHECK(eval(detail::eval_sparse_orbits<uint64_t>) == expected);
            if (table.parity_orbits) CHECK(eval(detail::eval_parity_orbits<uint64_t>) == expected);
            if (table.life_patch) {
                const int n = std::popcount(mask & 255u);
                const uint64_t life = uint64_t(0) - (n == 3 || (n == 2 && mask >= 256));
                CHECK((life ^ eval(detail::life_correction<uint64_t>)) == expected);
            }
        }
        // Flipping a single orientation of a three-cell corner breaks D4.
        CHECK(!detail::build_orbits(table, [&](unsigned i) { return rule.lut[i] ^ (i == 7); }));
    }
}

void test_fixed_int_boards() {
    using namespace golx;
    const auto cpu = detect_cpu_features();
    uint64_t seed = 0x79a0d9d1e48d66b9ULL;
    uint64_t in[256], out[256];
    for (auto& r : in) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        r = seed;
    }
    for (const char* text : {"B3/S2-i34q", "B2i34q/S23", "B2e3-jnqr8/S234cijrty", "B01c/S23-a5"}) {
        const auto rule = parse_rule(text);
        const CompiledRule compiled(rule, cpu);
        const auto* table = compiled.orbit_table();
        CHECK(table != nullptr);
        if (!table) continue;
        auto check_board = [&](int n) {
            auto live = [&](int x, int y) {
                if (x < 0 || y < 0 || x >= n || y >= n) return 0;
                return int((in[y * (n / 64) + x / 64] >> (x % 64)) & 1u);
            };
            for (int y = 0; y < n; ++y) {
                for (int x = 0; x < n; ++x) {
                    int m = live(x, y);
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx || dy) m = (m << 1) | live(x + dx, y + dy);
                        }
                    }
                    CHECK(((out[y * (n / 64) + x / 64] >> (x % 64)) & 1u) == rule.lut[m]);
                }
            }
        };
        auto exercise = [&](const detail::FixedKernels& kernels) {
            kernels.orbit64(*table, in, out);
            check_board(64);
            kernels.orbit128(*table, in, out);
            check_board(128);
        };
        if (cpu.avx2 && cpu.bmi2) exercise(detail::life_avx2);
        if (detail::supports_avx512_kernels(cpu)) exercise(detail::life_avx512);
        compiled.step_64x64(in, out);
        check_board(64);
    }
}

void test_tri_state_dp_and_prime_implicants() {
    using namespace golx;

    std::array<uint8_t, 512> asym_lut{};
    for (uint16_t m = 1; m < 512; ++m) {
        asym_lut[m] = static_cast<uint8_t>(((m * 29u + 7u) >> 2) & 1u);
    }

    const std::vector<std::string> rules = {
        "B3/S23",
        "B3/S2-i34q",
        encode_map(asym_lut),
    };

    for (const std::string& rstr : rules) {
        const RuleSpec spec = parse_rule(rstr);
        const CompiledRule cr(spec);
        const TriRuleTables& tt = cr.tri_tables();
        CHECK(tt.tri_ac.size() == 262144);
        detail::DrifterWindows windows;
        windows.build(tt);
        CHECK(windows.read(0, 7, 7) == detail::DrifterWindows::conflict);
        CHECK(windows.read(7, 7, 0) == detail::DrifterWindows::conflict);

        // Brute-force verify all 3^9 = 19,683 valid ternary states
        for (int t = 0; t < 19683; ++t) {
            uint16_t may1 = 0;
            uint16_t may0 = 0;
            int tmp = t;
            for (int k = 0; k < 9; ++k) {
                int d = tmp % 3;
                tmp /= 3;
                if (d == 0) {         // Known0
                    may0 |= static_cast<uint16_t>(1u << k);
                } else if (d == 1) {  // Known1
                    may1 |= static_cast<uint16_t>(1u << k);
                } else {              // Unknown
                    may1 |= static_cast<uint16_t>(1u << k);
                    may0 |= static_cast<uint16_t>(1u << k);
                }
            }

            uint64_t entry = tt.tri_ac[(static_cast<size_t>(may1) << 9) | may0];

            // Pack the row windows directly in spatial order.
            const int bit_order[9] = {7, 6, 5, 4, 8, 3, 2, 1, 0};
            unsigned rows[3] = {};
            for (int i = 0; i < 9; ++i) {
                const unsigned bit = 1u << bit_order[i];
                if (may1 & bit) rows[i / 3] |= 8u << (i % 3);
                if (may0 & bit) rows[i / 3] |= 1u << (i % 3);
            }
            const unsigned packed = windows.read(rows[0], rows[1], rows[2]);
            CHECK((packed & 511u) == ((entry >> 44) & may1 & may0));
            CHECK(((packed >> 9) & 511u) == ((entry >> 53) & may1 & may0));
            CHECK(((packed >> 18) & 1u) == ((entry >> 62) & 1u));
            CHECK((packed >> 19) == (entry & 3u));

            bool can0 = false, can1 = false;
            uint16_t and1_t1 = 0x1FFu, and0_t1 = 0x1FFu;
            uint16_t and1_t0 = 0x1FFu, and0_t0 = 0x1FFu;
            uint16_t and1_bg = 0x1FFu, and0_bg = 0x1FFu;
            bool has_t1 = false, has_t0 = false, has_bg = false;

            for (uint16_t m = 0; m < 512; ++m) {
                // Check if assignment m is compatible with (may1, may0)
                if ((m & ~may1) != 0) continue;
                if (((~m & 0x1FFu) & ~may0) != 0) continue;

                uint8_t out = eval_lut(spec, m);
                uint16_t n_m = static_cast<uint16_t>(~m & 0x1FFu);
                if (out == 1) {
                    can1 = true;
                    has_t1 = true;
                    and1_t1 &= m;
                    and0_t1 &= n_m;
                } else {
                    can0 = true;
                    has_t0 = true;
                    and1_t0 &= m;
                    and0_t0 &= n_m;
                }
                uint8_t center = static_cast<uint8_t>((m >> 8) & 1u);
                if (out == center) {
                    has_bg = true;
                    and1_bg &= m;
                    and0_bg &= n_m;
                }
            }

            CHECK(((entry >> 0) & 1ULL) == (can1 ? 1ULL : 0ULL));
            CHECK(((entry >> 1) & 1ULL) == (can0 ? 1ULL : 0ULL));
            CHECK(((entry >> 2) & 1ULL) == (!has_t1 ? 1ULL : 0ULL));
            CHECK(((entry >> 3) & 1ULL) == (!has_t0 ? 1ULL : 0ULL));
            if (has_t1) {
                CHECK(((entry >> 8) & 0x1FFULL) == and1_t1);
                CHECK(((entry >> 17) & 0x1FFULL) == and0_t1);
            }
            if (has_t0) {
                CHECK(((entry >> 26) & 0x1FFULL) == and1_t0);
                CHECK(((entry >> 35) & 0x1FFULL) == and0_t0);
            }
            CHECK(((entry >> 62) & 1ULL) == (!has_bg ? 1ULL : 0ULL));
            if (has_bg) {
                CHECK(((entry >> 44) & 0x1FFULL) == and1_bg);
                CHECK(((entry >> 53) & 0x1FFULL) == and0_bg);
            }
        }

        // Verify prime implicants exactness over all 512 truth-table assignments
        auto clause_satisfied = [](uint32_t packed, uint16_t m, uint8_t y) -> bool {
            uint16_t full = static_cast<uint16_t>(m | (static_cast<uint16_t>(y) << 9));
            for (int k = 0; k < 10; ++k) {
                uint32_t code = (packed >> (2 * k)) & 3u;
                if (code == 0) continue;
                bool bit = ((full >> k) & 1u) != 0;
                if (code == 1 && !bit) return true;  // ~x_k
                if (code == 2 && bit) return true;   // +x_k
            }
            return false;
        };

        for (uint16_t m = 0; m < 512; ++m) {
            uint8_t expected = eval_lut(spec, m);
            bool sat_expected = true;
            for (uint32_t cl : tt.prime_implicants_0) {
                if (!clause_satisfied(cl, m, expected)) sat_expected = false;
            }
            for (uint32_t cl : tt.prime_implicants_1) {
                if (!clause_satisfied(cl, m, expected)) sat_expected = false;
            }
            CHECK(sat_expected);

            bool sat_flipped = true;
            uint8_t flipped = static_cast<uint8_t>(expected ^ 1u);
            for (uint32_t cl : tt.prime_implicants_0) {
                if (!clause_satisfied(cl, m, flipped)) sat_flipped = false;
            }
            for (uint32_t cl : tt.prime_implicants_1) {
                if (!clause_satisfied(cl, m, flipped)) sat_flipped = false;
            }
            CHECK(!sat_flipped);
        }
    }

    // Dense 9-variable XOR parity rule must trigger use_tseitin_cnf() (> 160 prime implicants)
    std::array<uint8_t, 512> xor_lut{};
    for (uint16_t m = 1; m < 512; ++m) {
        xor_lut[m] = static_cast<uint8_t>(std::popcount(m) & 1);
    }
    const CompiledRule cr_xor(parse_rule(encode_map(xor_lut)));
    CHECK(cr_xor.tri_tables().use_tseitin_cnf());
}

}  // namespace

int main() {
    test_rule_parsing_and_symmetries();
    test_malformed_rules_and_rles();
    test_compiled_kernels_all_512();
    test_orbit_circuits();
    test_fixed_int_boards();
    test_tri_state_dp_and_prime_implicants();
    if (g_failures == 0) {
        std::cout << "[test_rules] ALL TESTS PASSED\n";
        return 0;
    }
    std::cerr << "[test_rules] " << g_failures << " FAILURES\n";
    return 1;
}
