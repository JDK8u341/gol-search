#include "golx/rules/rule_ir.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

namespace golx {
namespace {

// Indexed by Golly MAP index:
// map_idx = (nw<<8)|(n<<7)|(ne<<6)|(w<<5)|(c<<4)|(e<<3)|(sw<<2)|(s<<1)|se
constexpr const char kSquareLord[513] =
    "_ceaccaieaeaknja_ceaccaieaeaknjaekejanaairerririekejanaairerriri"
    "ccknncqnaijaqnwaccknncqnaijaqnwakykkqyqjrtjnzrqakykkqyqjrtjnzrqa"
    "ekirkyrtejerkkjnekirkyrtejerkkjnekejjkrnejecjyccekejjkrnejecjycc"
    "anriqyzraariqjqaanriqyzraariqjqajkjywkqkrnccqkncjkjywkqkrnccqknc"
    "cnkqccnnkqkqyykjcnkqccnnkqkqyykjaqjwinaarzjqtrnaaqjwinaarzjqtrna"
    "ccyyccyennkjyekeccyyccyennkjyekenykknejeirykrikenykknejeirykrike"
    "aqrznyirjwjqkkykaqrznyirjwjqkkykaqrqajiarqcnnkccaqrqajiarqcnnkcc"
    "intrneriaanajekeintrneriaanajekeajnkaeaeiaccaec_ajnkaeaeiaccaec_";

constexpr const char* kIntLetters[9] = {
    "",               // 0
    "ce",             // 1
    "ceaikn",         // 2
    "ceaiknjqry",     // 3
    "ceaiknjqrytwz",  // 4
    "ceaiknjqry",     // 5
    "ceaikn",         // 6
    "ce",             // 7
    ""                // 8
};

// Permute canonical lut index <-> Golly MAP index
// canonical idx: (c<<8)|(nw<<7)|(n<<6)|(ne<<5)|(w<<4)|(e<<3)|(sw<<2)|(s<<1)|se
// map_idx:       (nw<<8)|(n<<7)|(ne<<6)|(w<<5)|(c<<4)|(e<<3)|(sw<<2)|(s<<1)|se
constexpr uint16_t map_idx_to_canon(uint16_t map_idx) {
    uint16_t c = (map_idx >> 4) & 1u;
    uint16_t hi4 = (map_idx >> 5) & 0xFu;
    uint16_t lo4 = map_idx & 0xFu;
    return static_cast<uint16_t>((c << 8) | (hi4 << 4) | lo4);
}

constexpr uint16_t canon_to_map_idx(uint16_t idx) {
    uint16_t c = (idx >> 8) & 1u;
    uint16_t hi4 = (idx >> 4) & 0xFu;
    uint16_t lo4 = idx & 0xFu;
    return static_cast<uint16_t>((hi4 << 5) | (c << 4) | lo4);
}

inline int popcount8_neighbors(uint16_t idx) {
    return std::popcount(static_cast<unsigned>(idx & 0xFFu));
}

inline std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

int b64_val(char ch) {
    if (ch >= 'A' && ch <= 'Z') return ch - 'A';
    if (ch >= 'a' && ch <= 'z') return 26 + (ch - 'a');
    if (ch >= '0' && ch <= '9') return 52 + (ch - '0');
    if (ch == '+') return 62;
    if (ch == '/') return 63;
    return -1;
}

int hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
    return -1;
}

uint16_t transform_canon_idx(uint16_t idx, int mode) {
    // canonical bits:
    // 8=c, 7=nw, 6=n, 5=ne, 4=w, 3=e, 2=sw, 1=s, 0=se
    uint16_t c  = (idx >> 8) & 1u;
    uint16_t nw = (idx >> 7) & 1u;
    uint16_t n  = (idx >> 6) & 1u;
    uint16_t ne = (idx >> 5) & 1u;
    uint16_t w  = (idx >> 4) & 1u;
    uint16_t e  = (idx >> 3) & 1u;
    uint16_t sw = (idx >> 2) & 1u;
    uint16_t s  = (idx >> 1) & 1u;
    uint16_t se = (idx >> 0) & 1u;

    uint16_t r_nw = nw, r_n = n, r_ne = ne, r_w = w, r_e = e, r_sw = sw, r_s = s, r_se = se;
    switch (mode) {
        case 0:  // rot90 CW
            r_nw = sw; r_n = w;  r_ne = nw;
            r_w  = s;            r_e  = n;
            r_sw = se; r_s = e;  r_se = ne;
            break;
        case 1:  // rot180
            r_nw = se; r_n = s;  r_ne = sw;
            r_w  = e;            r_e  = w;
            r_sw = ne; r_s = n;  r_se = nw;
            break;
        case 2:  // flip_h (left <-> right)
            r_nw = ne; r_n = n;  r_ne = nw;
            r_w  = e;            r_e  = w;
            r_sw = se; r_s = s;  r_se = sw;
            break;
        case 3:  // flip_v (top <-> bottom)
            r_nw = sw; r_n = s;  r_ne = se;
            r_w  = w;            r_e  = e;
            r_sw = nw; r_s = n;  r_se = ne;
            break;
        case 4:  // flip_diag (main diagonal transpose)
            r_nw = nw; r_n = w;  r_ne = sw;
            r_w  = n;            r_e  = s;
            r_sw = ne; r_s = e;  r_se = se;
            break;
        case 5:  // flip_anti (anti-diagonal)
            r_nw = se; r_n = e;  r_ne = ne;
            r_w  = s;            r_e  = n;
            r_sw = sw; r_s = w;  r_se = nw;
            break;
        default:
            break;
    }
    return static_cast<uint16_t>((c << 8) | (r_nw << 7) | (r_n << 6) | (r_ne << 5) |
                                 (r_w << 4) | (r_e << 3) | (r_sw << 2) | (r_s << 1) | r_se);
}

RuleSymmetry compute_symmetry(const std::array<uint8_t, 512>& lut) {
    RuleSymmetry sym{};
    sym.rot90 = true;
    sym.rot180 = true;
    sym.flip_h = true;
    sym.flip_v = true;
    sym.flip_diag = true;
    sym.flip_anti = true;

    for (uint16_t idx = 0; idx < 512; ++idx) {
        uint8_t v = lut[idx];
        if (lut[transform_canon_idx(idx, 0)] != v) sym.rot90 = false;
        if (lut[transform_canon_idx(idx, 1)] != v) sym.rot180 = false;
        if (lut[transform_canon_idx(idx, 2)] != v) sym.flip_h = false;
        if (lut[transform_canon_idx(idx, 3)] != v) sym.flip_v = false;
        if (lut[transform_canon_idx(idx, 4)] != v) sym.flip_diag = false;
        if (lut[transform_canon_idx(idx, 5)] != v) sym.flip_anti = false;
    }
    sym.is_isotropic = sym.rot90 && sym.flip_h;

    sym.is_totalistic = true;
    uint8_t seen[2][9]{};
    uint8_t val[2][9]{};
    for (uint16_t idx = 0; idx < 512; ++idx) {
        uint16_t c = (idx >> 8) & 1u;
        int pop = popcount8_neighbors(idx);
        if (!seen[c][pop]) {
            seen[c][pop] = 1;
            val[c][pop] = lut[idx];
        } else if (val[c][pop] != lut[idx]) {
            sym.is_totalistic = false;
            break;
        }
    }
    return sym;
}

std::string encode_map_string(const std::array<uint8_t, 512>& lut) {
    static constexpr char kB64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out = "MAP";
    out.reserve(89);
    for (int ch_idx = 0; ch_idx < 86; ++ch_idx) {
        int val = 0;
        for (int b = 0; b < 6; ++b) {
            int bit_pos = ch_idx * 6 + b;
            int bit = 0;
            if (bit_pos < 512) {
                uint16_t canon_idx = map_idx_to_canon(static_cast<uint16_t>(bit_pos));
                bit = lut[canon_idx] & 1u;
            }
            val = (val << 1) | bit;
        }
        out.push_back(kB64[val]);
    }
    return out;
}

std::string encode_canonical_int(const std::array<uint8_t, 512>& lut) {
    std::string out;
    for (int side = 0; side < 2; ++side) {
        out.push_back(side == 0 ? 'B' : 'S');
        for (int k = 0; k <= 8; ++k) {
            std::string present;
            for (uint16_t map_idx = 0; map_idx < 512; ++map_idx) {
                if (((map_idx >> 4) & 1u) != static_cast<uint16_t>(side)) continue;
                uint16_t canon_idx = map_idx_to_canon(map_idx);
                if (popcount8_neighbors(canon_idx) != k) continue;
                if (lut[canon_idx]) {
                    char ch = kSquareLord[map_idx];
                    if (present.find(ch) == std::string::npos) {
                        present.push_back(ch);
                    }
                }
            }
            if (present.empty()) continue;
            out.push_back(static_cast<char>('0' + k));
            const char* all_chars = kIntLetters[k];
            if (all_chars[0] == '\0') continue;

            std::string pos;
            std::string neg;
            for (const char* p = all_chars; *p; ++p) {
                if (present.find(*p) != std::string::npos) {
                    pos.push_back(*p);
                } else {
                    neg.push_back(*p);
                }
            }
            std::sort(pos.begin(), pos.end());
            std::sort(neg.begin(), neg.end());
            if (neg.empty()) {
                // All classes for count k are present: no letters needed
            } else if (neg.size() + 1 < pos.size()) {
                out.push_back('-');
                out += neg;
            } else {
                out += pos;
            }
        }
        if (side == 0) out.push_back('/');
    }
    return out;
}

bool is_b3s23_lut(const std::array<uint8_t, 512>& lut) {
    for (uint16_t idx = 0; idx < 512; ++idx) {
        uint16_t c = (idx >> 8) & 1u;
        int pop = popcount8_neighbors(idx);
        uint8_t expected = (pop == 3 || (c == 1 && pop == 2)) ? 1u : 0u;
        if (lut[idx] != expected) return false;
    }
    return true;
}

void compute_bs_masks(const std::array<uint8_t, 512>& lut,
                      uint32_t& birth_mask, uint32_t& surv_mask) {
    birth_mask = 0;
    surv_mask = 0;
    for (int side = 0; side < 2; ++side) {
        for (int k = 0; k <= 8; ++k) {
            int ones = 0;
            int total = 0;
            for (uint16_t idx = 0; idx < 512; ++idx) {
                if (((idx >> 8) & 1u) != static_cast<uint16_t>(side)) continue;
                if (popcount8_neighbors(idx) != k) continue;
                ++total;
                if (lut[idx]) ++ones;
            }
            if (ones * 2 > total) {
                if (side == 0) birth_mask |= (1u << k);
                else surv_mask |= (1u << k);
            }
        }
    }
}

bool is_valid_int_letter_for_count(int count, char ch) {
    if (count < 0 || count > 8) return false;
    const char* allowed = kIntLetters[count];
    for (const char* p = allowed; *p; ++p) {
        if (*p == ch) return true;
    }
    return false;
}

void parse_bs_or_int_into_lut(const std::string& raw, std::array<uint8_t, 512>& lut) {
    std::string s = to_lower_copy(raw);
    for (char& ch : s) {
        if (ch == 'v') ch = 'r';
    }

    // Track per (side 0=B / 1=S, count 0..8) allowed letter mask
    bool count_present[2][9]{};
    bool count_negated[2][9]{};
    std::string count_letters[2][9];

    bool has_b = (s.find('b') != std::string::npos);
    bool has_s = (s.find('s') != std::string::npos);
    int side = 0;
    if (!has_b && !has_s && s.find('/') != std::string::npos) {
        // Classic Conway S/B notation like "23/3"
        side = 1;
    }

    int cur_count = -1;
    bool neg_mode = false;
    bool saw_anything = false;

    for (size_t i = 0; i < s.size(); ++i) {
        char ch = s[i];
        if (std::isspace(static_cast<unsigned char>(ch))) continue;
        if (ch == 'b') {
            side = 0;
            cur_count = -1;
            neg_mode = false;
            saw_anything = true;
        } else if (ch == 's') {
            side = 1;
            cur_count = -1;
            neg_mode = false;
            saw_anything = true;
        } else if (ch == '/') {
            side = 1 - side;
            cur_count = -1;
            neg_mode = false;
        } else if (ch >= '0' && ch <= '8') {
            cur_count = ch - '0';
            neg_mode = false;
            count_present[side][cur_count] = true;
            saw_anything = true;
        } else if (ch == '-') {
            if (cur_count < 0) {
                throw std::invalid_argument("Invalid '-' without neighbor count in rule: " + raw);
            }
            neg_mode = true;
            count_negated[side][cur_count] = true;
        } else if (ch >= 'a' && ch <= 'z') {
            if (cur_count < 0 || !is_valid_int_letter_for_count(cur_count, ch)) {
                throw std::invalid_argument("Invalid INT letter '" + std::string(1, ch) +
                                            "' in rule: " + raw);
            }
            count_letters[side][cur_count].push_back(ch);
            if (neg_mode) {
                // '-' remains active for subsequent letters on the same digit
            }
        } else {
            throw std::invalid_argument("Unexpected character in rule: " + raw);
        }
    }

    if (!saw_anything) {
        throw std::invalid_argument("Empty rule specification: " + raw);
    }

    lut.fill(0);
    for (uint16_t map_idx = 0; map_idx < 512; ++map_idx) {
        int s_idx = (map_idx >> 4) & 1u;
        uint16_t canon_idx = map_idx_to_canon(map_idx);
        int pop = popcount8_neighbors(canon_idx);
        if (!count_present[s_idx][pop]) {
            lut[canon_idx] = 0;
            continue;
        }
        const std::string& lets = count_letters[s_idx][pop];
        if (lets.empty() && !count_negated[s_idx][pop]) {
            lut[canon_idx] = 1;
        } else {
            char lord_ch = kSquareLord[map_idx];
            bool in_list = (lets.find(lord_ch) != std::string::npos);
            lut[canon_idx] = count_negated[s_idx][pop] ? (in_list ? 0u : 1u) : (in_list ? 1u : 0u);
        }
    }
}

}  // namespace

RuleSpec parse_rule(const std::string& rule_str) {
    std::string trimmed = trim_copy(rule_str);
    if (trimmed.empty()) {
        throw std::invalid_argument("Rule string cannot be empty");
    }

    std::string lower = to_lower_copy(trimmed);
    if (lower == "life" || lower == "conway") {
        trimmed = "B3/S23";
    } else if (lower == "highlife") {
        trimmed = "B36/S23";
    } else if (lower == "tlife") {
        trimmed = "B3/S2-i34q";
    } else if (lower == "day & night" || lower == "dayandnight") {
        trimmed = "B3678/S34678";
    }

    RuleSpec spec{};

    // Check Golly MAP format
    if (trimmed.size() >= 3 &&
        (trimmed[0] == 'M' || trimmed[0] == 'm') &&
        (trimmed[1] == 'A' || trimmed[1] == 'a') &&
        (trimmed[2] == 'P' || trimmed[2] == 'p')) {
        std::string payload = trimmed.substr(3);
        if (payload.size() != 86) {
            throw std::invalid_argument("MAP rule must have exactly 86 base64 characters after MAP");
        }
        spec.lut.fill(0);
        for (int ch_idx = 0; ch_idx < 86; ++ch_idx) {
            int v = b64_val(payload[static_cast<size_t>(ch_idx)]);
            if (v < 0) {
                throw std::invalid_argument("Invalid base64 character in MAP rule");
            }
            for (int b = 0; b < 6; ++b) {
                int bit_pos = ch_idx * 6 + b;
                if (bit_pos < 512) {
                    uint8_t bit = static_cast<uint8_t>((v >> (5 - b)) & 1);
                    uint16_t canon_idx = map_idx_to_canon(static_cast<uint16_t>(bit_pos));
                    spec.lut[canon_idx] = bit;
                }
            }
        }
    } else {
        // Check 128-hex-char raw 512-bit LUT (optional 0x prefix)
        std::string hex_part = trimmed;
        if (hex_part.size() == 130 && hex_part[0] == '0' &&
            (hex_part[1] == 'x' || hex_part[1] == 'X')) {
            hex_part = hex_part.substr(2);
        }
        bool is_hex128 = (hex_part.size() == 128);
        if (is_hex128) {
            for (char ch : hex_part) {
                if (hex_val(ch) < 0) {
                    is_hex128 = false;
                    break;
                }
            }
        }
        if (is_hex128) {
            for (int i = 0; i < 128; ++i) {
                int nib = hex_val(hex_part[static_cast<size_t>(i)]);
                for (int b = 0; b < 4; ++b) {
                    int idx = i * 4 + b;
                    spec.lut[static_cast<size_t>(idx)] = static_cast<uint8_t>((nib >> (3 - b)) & 1);
                }
            }
        } else {
            parse_bs_or_int_into_lut(trimmed, spec.lut);
        }
    }

    spec.sym = compute_symmetry(spec.lut);
    compute_bs_masks(spec.lut, spec.birth_mask, spec.surv_mask);

    if (is_b3s23_lut(spec.lut)) {
        spec.kind = RuleKind::B3S23;
        spec.canonical_name = "B3/S23";
    } else if (spec.sym.is_totalistic) {
        spec.kind = RuleKind::TotalisticBS;
        spec.canonical_name = encode_canonical_int(spec.lut);
    } else if (spec.sym.is_isotropic) {
        spec.kind = RuleKind::IsotropicINT;
        spec.canonical_name = encode_canonical_int(spec.lut);
    } else {
        spec.kind = RuleKind::GeneralMAP;
        spec.canonical_name = encode_map_string(spec.lut);
    }

    return spec;
}

}  // namespace golx
