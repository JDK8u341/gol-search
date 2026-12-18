#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace golx {

enum class RuleKind { B3S23, TotalisticBS, IsotropicINT, GeneralMAP };

struct RuleSymmetry {
    bool is_totalistic = false;
    bool is_isotropic = false;
    bool rot90 = false;
    bool rot180 = false;
    bool flip_h = false;
    bool flip_v = false;
    bool flip_diag = false;
    bool flip_anti = false;
};

struct RuleSpec {
    std::string canonical_name;
    RuleKind kind = RuleKind::B3S23;
    RuleSymmetry sym{};
    std::array<uint8_t, 512> lut{};
    uint32_t birth_mask = 0;
    uint32_t surv_mask = 0;
};

RuleSpec parse_rule(const std::string& rule_str);

inline uint8_t eval_lut(const RuleSpec& r, uint16_t mask9) {
    return r.lut[mask9 & 0x1FFu];
}

}  // namespace golx
