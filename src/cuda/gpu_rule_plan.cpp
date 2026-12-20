#include "golx/cuda/gpu_rule_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "golx/common/rle.hpp"
#include "golx/core/apgcode.hpp"
#include "golx/rules/rule_compiler.hpp"

namespace golx::cuda {
namespace {

inline int ctz64_u(uint64_t x) {
    return std::countr_zero(x);
}

inline int clz64_u(uint64_t x) {
    return std::countl_zero(x);
}

std::vector<Pattern2D> generate_all_d8_orientations(const Pattern2D& pat) {
    std::vector<Pattern2D> out;
    for (int op = 0; op < 8; ++op) {
        std::vector<std::pair<int, int>> pts;
        pts.reserve(pat.cells.size());
        int minx = 1000000, miny = 1000000;
        int maxx = -1000000, maxy = -1000000;
        for (auto [x, y] : pat.cells) {
            int nx = x, ny = y;
            switch (op) {
                case 0: nx = x; ny = y; break;
                case 1: nx = -y; ny = x; break;
                case 2: nx = -x; ny = -y; break;
                case 3: nx = y; ny = -x; break;
                case 4: nx = -x; ny = y; break;
                case 5: nx = x; ny = -y; break;
                case 6: nx = y; ny = x; break;
                case 7: nx = -y; ny = -x; break;
            }
            pts.emplace_back(nx, ny);
            minx = std::min(minx, nx);
            maxx = std::max(maxx, nx);
            miny = std::min(miny, ny);
            maxy = std::max(maxy, ny);
        }
        for (auto& p : pts) {
            p.first -= minx;
            p.second -= miny;
        }
        std::sort(pts.begin(), pts.end());
        bool dup = false;
        for (const auto& ex : out) {
            if (ex.cells == pts) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            Pattern2D o;
            o.width = maxx - minx + 1;
            o.height = maxy - miny + 1;
            o.cells = std::move(pts);
            out.push_back(std::move(o));
        }
    }
    return out;
}

bool pack_norm_bb64(const uint64_t rows[64], uint64_t& out_bb, int& out_x0, int& out_y0, int& out_w, int& out_h) {
    int y0 = 64, y1 = -1;
    uint64_t or_x = 0ULL;
    for (int y = 0; y < 64; ++y) {
        if (rows[y] != 0ULL) {
            if (y0 == 64) y0 = y;
            y1 = y;
            or_x |= rows[y];
        }
    }
    if (or_x == 0ULL) return false;
    const int x0 = ctz64_u(or_x);
    const int x1 = 63 - clz64_u(or_x);
    const int w = x1 - x0 + 1;
    const int h = y1 - y0 + 1;
    if (w > 6 || h > 6) return false;
    uint64_t bb = 0ULL;
    for (int y = y0; y <= y1; ++y) {
        bb |= ((rows[y] >> x0) & 0x3FULL) << ((y - y0) * 8);
    }
    out_bb = bb;
    out_x0 = x0;
    out_y0 = y0;
    out_w = w;
    out_h = h;
    return true;
}

bool is_valid_small_ash_pattern(const Pattern2D& pat,
                                const CompiledRule& compiled,
                                int& out_period) {
    if (pat.cells.empty() || pat.width > 8 || pat.height > 8) return false;
    uint64_t cur[64]{};
    uint64_t nxt[64]{};
    uint64_t gen0[64]{};
    constexpr int ox = 24;
    constexpr int oy = 24;
    for (auto [x, y] : pat.cells) {
        cur[oy + y] |= (1ULL << (ox + x));
        gen0[oy + y] |= (1ULL << (ox + x));
    }
    for (int t = 1; t <= 2; ++t) {
        compiled.step_64x64_scalar(cur, nxt);
        std::memcpy(cur, nxt, sizeof(cur));
        bool eq = true;
        for (int y = 0; y < 64; ++y) {
            if (cur[y] != gen0[y]) {
                eq = false;
                break;
            }
        }
        if (eq) {
            out_period = t;
            return true;
        }
    }
    return false;
}

}  // namespace

GpuRulePlan build_gpu_rule_plan(const CompiledRule& compiled) {
    GpuRulePlan plan{};

    const auto& lut = compiled.spec().lut;
    for (int i = 0; i < 512; ++i) {
        if (lut[static_cast<size_t>(i)] != 0) {
            plan.lut_words[i >> 5] |= (1u << (i & 31));
        }
    }

    plan.birth_mask = compiled.base_birth_mask();
    plan.surv_mask = compiled.base_surv_mask();

    auto copy_exec_ops = [&](GpuRuleTier target_tier) {
        const auto& ops = compiled.exec_ops();
        const uint8_t num_regs = compiled.exec_num_regs();
        const uint8_t out_reg = compiled.exec_out_reg();
        if (ops.size() > static_cast<size_t>(GpuRulePlan::kMaxGpuOps) ||
            num_regs > static_cast<uint8_t>(GpuRulePlan::kMaxGpuRegs) ||
            out_reg >= num_regs) {
            plan.tier = GpuRuleTier::Lut512Fallback;
            plan.num_ops = 0;
            plan.out_reg = 9;
            plan.num_regs = 10;
            return;
        }
        for (size_t i = 0; i < ops.size(); ++i) {
            const TernaryLutOp& src = ops[i];
            if (src.dst >= GpuRulePlan::kMaxGpuRegs ||
                src.a >= GpuRulePlan::kMaxGpuRegs ||
                src.b >= GpuRulePlan::kMaxGpuRegs ||
                src.c >= GpuRulePlan::kMaxGpuRegs) {
                plan.tier = GpuRuleTier::Lut512Fallback;
                plan.num_ops = 0;
                plan.out_reg = 9;
                plan.num_regs = 10;
                return;
            }
            plan.ops[i] = GpuLut3Op{src.dst, src.a, src.b, src.c, src.imm8, {0, 0, 0}};
        }
        plan.tier = target_tier;
        plan.num_ops = static_cast<uint16_t>(ops.size());
        plan.out_reg = out_reg;
        plan.num_regs = num_regs;
    };

    switch (compiled.tier()) {
        case KernelTier::B3S23Fast:
            plan.tier = GpuRuleTier::B3S23Fast;
            break;
        case KernelTier::TotalisticBS:
            plan.tier = GpuRuleTier::TotalisticBS;
            break;
        case KernelTier::IntPatch:
            copy_exec_ops(GpuRuleTier::IntPatch);
            break;
        case KernelTier::Robdd3Lut:
        default:
            copy_exec_ops(GpuRuleTier::Robdd3Lut);
            break;
    }

    return plan;
}

GpuShipPeelTable build_gpu_ship_peel_table(const CompiledRule& compiled,
                                           std::vector<std::string>* out_class_apgcodes) {
    GpuShipPeelTable tbl{};
    if (out_class_apgcodes) out_class_apgcodes->clear();
    if (compiled.spec().lut[0] != 0) return tbl;

    // Candidate small spaceships to test dynamically against the active rule:
    //   1. Glider (xq4_153 in B3/S23, B3/S2-i34q, HighLife, etc.)
    //   2. T-tetromino ship (xq5_27 in B3/S2-i34q)
    //   3. Diagonal c/4 INT ship (xq4_1ba4 in B3/S2-i34q)
    //   4. LWSS (xq4_6frc in B3/S23, etc.)
    //   5. MWSS (xq4_27dee6 in B3/S23, <= 6x5)
    static constexpr const char* kShipSeeds[] = {
        "bo$2bo$3o!",
        "bo$2o$bo!",
        "2o$b2o$3bo$b2o!",
        "bo2bo$o$o3bo$4o!",
        "3bo$bo3bo$o$o4bo$5o!",
    };

    std::vector<std::string> class_codes;

    auto get_or_add_class = [&](const std::string& code) -> int {
        for (size_t i = 0; i < class_codes.size(); ++i) {
            if (class_codes[i] == code) return static_cast<int>(i);
        }
        if (static_cast<int>(class_codes.size()) >= GpuShipPeelTable::kMaxClasses) return -1;
        class_codes.push_back(code);
        return static_cast<int>(class_codes.size() - 1);
    };

    for (const char* rle : kShipSeeds) {
        const Pattern2D base = parse_rle(rle);
        const auto oris = generate_all_d8_orientations(base);

        for (const Pattern2D& ori : oris) {
            uint64_t cur[64]{};
            uint64_t nxt[64]{};
            constexpr int ox = 28;
            constexpr int oy = 28;
            for (auto [x, y] : ori.cells) {
                cur[oy + y] |= (1ULL << (ox + x));
            }
            uint64_t bb0 = 0;
            int x0 = 0, y0 = 0, w0 = 0, h0 = 0;
            if (!pack_norm_bb64(cur, bb0, x0, y0, w0, h0)) continue;

            struct PhaseRec {
                uint64_t bb;
                uint8_t w;
                uint8_t h;
            };
            std::vector<PhaseRec> phases;
            phases.push_back(PhaseRec{bb0, static_cast<uint8_t>(w0), static_cast<uint8_t>(h0)});

            int found_p = 0;
            int found_dx = 0;
            int found_dy = 0;
            bool ok = true;

            for (int t = 1; t <= 12; ++t) {
                compiled.step_64x64_scalar(cur, nxt);
                std::memcpy(cur, nxt, sizeof(cur));
                uint64_t bb = 0;
                int cx = 0, cy = 0, cw = 0, ch = 0;
                if (!pack_norm_bb64(cur, bb, cx, cy, cw, ch)) {
                    ok = false;
                    break;
                }
                if (cx < 4 || cx + cw > 60 || cy < 4 || cy + ch > 60) {
                    ok = false;
                    break;
                }
                if (bb == bb0 && cw == w0 && ch == h0) {
                    found_p = t;
                    found_dx = cx - x0;
                    found_dy = cy - y0;
                    break;
                }
                phases.push_back(PhaseRec{bb, static_cast<uint8_t>(cw), static_cast<uint8_t>(ch)});
            }

            if (!ok || found_p <= 0 || (found_dx == 0 && found_dy == 0)) continue;
            // Require strictly orthogonal or 45-degree diagonal unit-direction velocity
            if (found_dx != 0 && found_dy != 0 && std::abs(found_dx) != std::abs(found_dy)) continue;
            if (std::abs(found_dx) > 4 || std::abs(found_dy) > 4) continue;

            const std::string code = encode_apgcode(ori, compiled, 32);
            if (code.empty() || code == "PATHOLOGICAL" || code.rfind("xq", 0) != 0) continue;
            const int cls_idx = get_or_add_class(code);
            if (cls_idx < 0) continue;

            for (const PhaseRec& pr : phases) {
                bool dup = false;
                for (uint32_t e = 0; e < tbl.num_entries; ++e) {
                    if (tbl.entries[e].bb == pr.bb &&
                        tbl.entries[e].w == pr.w &&
                        tbl.entries[e].h == pr.h) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                if (static_cast<int>(tbl.num_entries) >= GpuShipPeelTable::kMaxEntries) break;
                tbl.entries[tbl.num_entries++] = GpuShipEntry{
                    pr.bb,
                    pr.w,
                    pr.h,
                    static_cast<int8_t>(found_dx),
                    static_cast<int8_t>(found_dy),
                    static_cast<uint8_t>(found_p),
                    static_cast<uint8_t>(cls_idx),
                    {0, 0},
                };
            }
        }
    }

    tbl.num_classes = static_cast<uint32_t>(class_codes.size());
    if (out_class_apgcodes) {
        *out_class_apgcodes = std::move(class_codes);
    }
    return tbl;
}

GpuAshStripPlan build_gpu_ash_strip_plan(const RuleSpec& rule,
                                         const CompiledRule& compiled,
                                         std::string out_shape_apgcodes[GpuAshStripPlan::kNumShapes]) {
    GpuAshStripPlan plan{};
    for (int i = 0; i < GpuAshStripPlan::kNumShapes; ++i) {
        out_shape_apgcodes[i].clear();
    }
    if (rule.lut[0] != 0) return plan;

    // Must match GPU shape IDs 0..7 in gpu_kernels_common.cuh!
    static constexpr const char* kShapeRles[GpuAshStripPlan::kNumShapes] = {
        "2o$2o!",               // 0: block (2x2)
        "3o!",                  // 1: blinker (3x1 / 1x3)
        "b2o$o2bo$b2o!",        // 2: beehive (4x3 / 3x4)
        "b2o$o2bo$bobo$2bo!",   // 3: loaf (4x4, 4 oris)
        "2o$obo$bo!",           // 4: boat (3x3, 4 oris)
        "bo$obo$bo!",           // 5: tub (3x3, 1 ori)
        "2o$obo$b2o!",          // 6: ship (3x3, 2 oris)
        "b2o$o2bo$o2bo$b2o!",   // 7: pond (4x4, 1 ori)
    };

    for (int s = 0; s < GpuAshStripPlan::kNumShapes; ++s) {
        const Pattern2D base = parse_rle(kShapeRles[s]);
        const auto oris = generate_all_d8_orientations(base);
        bool all_ok = !oris.empty();
        std::string common_code;
        for (const Pattern2D& o : oris) {
            int period = 0;
            if (!is_valid_small_ash_pattern(o, compiled, period)) {
                all_ok = false;
                break;
            }
            const std::string code = encode_apgcode(o, compiled, 16);
            if (code.empty() || code == "PATHOLOGICAL" || code == "xs0_0") {
                all_ok = false;
                break;
            }
            if (common_code.empty()) {
                common_code = code;
            } else if (common_code != code) {
                // Asymmetric rule maps different orientations to different apgcodes: skip GPU strip safely.
                all_ok = false;
                break;
            }
        }
        if (all_ok && !common_code.empty()) {
            plan.enable_mask |= (1u << s);
            out_shape_apgcodes[s] = common_code;
        }
    }

    return plan;
}

}  // namespace golx::cuda
