#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define GOLX_HD __host__ __device__
#else
#define GOLX_HD
#endif

namespace golx::detail {

// A D4-invariant rule has 51 neighbourhoods per centre state. Store each
// output as an affine function of the centre, with 0/-1 masks that also
// sign-extend to 64-bit words. The table fits in CUDA constant memory.
struct OrbitTable {
    struct Entry {
        int32_t birth, flip;

        template<class Word>
        GOLX_HD Word apply(Word c) const { return Word(birth) ^ (Word(flip) & c); }
    };
    Entry values[51];
    Entry two_i, four_q;
    bool life_patch;
    bool parity_orbits;
    bool sparse_orbits;
};

// In cyclic order a quartet has six classes: 0, 1, 2 adjacent, 3, 4 and
// 2 opposite. The 36 pairs split into 51 orbits by relative orientation.
template<class Word>
struct Quartet {
    Word odd, adjacent, opposite, many;

    GOLX_HD Quartet(Word a, Word b, Word c, Word d)
        : odd(a ^ b ^ c ^ d), adjacent((a ^ c) & (b ^ d)), opposite(a ^ b),
          many((a & b) | ((a ^ b) & c)) {}

    GOLX_HD Word select(Word zero, Word one, Word two, Word three, Word four, Word opp) const {
        const Word uniform = (many & four) | (~many & zero);
        const Word even = (opposite & opp) | (~opposite & uniform);
        const Word pair = (adjacent & two) | (~adjacent & even);
        const Word single = (many & three) | (~many & one);
        return (odd & single) | (~odd & pair);
    }
};

template<class Word>
GOLX_HD inline Word eval_orbits(const OrbitTable& table, Word se, Word s, Word sw,
                                Word e, Word w, Word ne, Word n, Word nw, Word c) {
    const Quartet<Word> edges(n, e, s, w), corners(ne, se, sw, nw);
    // Treat a triple as its missing singleton when computing incidence.
    const Word ie = edges.odd & edges.many;
    const Word ic = corners.odd & corners.many;
    n = n ^ ie; e = e ^ ie; s = s ^ ie; w = w ^ ie;
    ne = ne ^ ic; se = se ^ ic; sw = sw ^ ic; nw = nw ^ ic;
    const Word touch = (n & (nw | ne)) | (e & (ne | se)) |
                       (s & (se | sw)) | (w & (sw | nw));
    const Word edge_between = (n & nw & ne) | (e & ne & se) | (s & se & sw) | (w & sw & nw);
    const Word corner_between = (ne & n & e) | (se & e & s) | (sw & s & w) | (nw & w & n);

    auto value = [&](unsigned i) { return table.values[i].apply(c); };
    auto pair = [&](Word bit, unsigned x, unsigned y) {
        return (~bit & value(x)) | (bit & value(y));
    };
    auto triple = [&](Word both, unsigned x, unsigned y, unsigned z) {
        return (~both & pair(touch, x, y)) | (both & value(z));
    };
    return edges.select(
        corners.select(value(0), value(1), value(2), value(3), value(4), value(5)),
        corners.select(value(6), pair(touch,7,8), triple(edge_between,9,10,11),
                       pair(touch,12,13), value(14), value(15)),
        corners.select(value(16), triple(corner_between,17,18,19), pair(edge_between,20,21),
                       triple(corner_between,22,23,24), value(25), pair(corner_between,26,27)),
        corners.select(value(28), pair(touch,29,30), triple(edge_between,31,32,33),
                       pair(touch,34,35), value(36), value(37)),
        corners.select(value(38), value(39), value(40), value(41), value(42), value(43)),
        corners.select(value(44), value(45), pair(edge_between,46,47), value(48), value(49), value(50)));
}

// In a second family of rules the relative orientation of the two
// quartets matters only through the parity of contacts on the 8-cell
// ring. A singleton touching both neighbours has the same parity as a
// singleton touching neither. Apart from the full ring, counts above
// four give zero. The compiler checks these restrictions on all masks.
template<class Word>
GOLX_HD inline Word eval_parity_orbits(const OrbitTable& table, Word se, Word s, Word sw,
                                      Word e, Word w, Word ne, Word n, Word nw, Word c) {
    const Quartet<Word> edges(n, e, s, w), corners(ne, se, sw, nw);
    const Word parity = ((n ^ e) & ne) ^ ((e ^ s) & se) ^ ((s ^ w) & sw) ^ ((w ^ n) & nw);
    auto value = [&](unsigned i) { return table.values[i].apply(c); };
    auto orient = [&](unsigned even, unsigned odd) {
        return (~parity & value(even)) | (parity & value(odd));
    };
    const Word zero(0);
    const Word no_corners = ~(ne | se | sw | nw);
    const Word one_corner = corners.odd & ~corners.many;
    return edges.select(
        corners.select(value(0), value(1), value(2), value(3), value(4), value(5)),
        corners.select(value(6), orient(7, 8), orient(9, 10), orient(12, 13), zero, value(15)),
        corners.select(value(16), orient(17, 18), value(20), zero, zero, value(26)),
        (no_corners & value(28)) | (one_corner & orient(29, 30)),
        (no_corners & value(38)) | ((ne & se & sw & nw) & value(42)),
        corners.select(value(44), value(45), value(46), zero, zero, value(50)));
}

// A smaller family has nonzero output only at counts 2, 3, 4 and
// 8. Count two distinguishes adjacent edges. At three, a mixed
// triple is exceptional when the pair is opposite or touches the
// singleton once. The four-cell cases below share one output.
// Each class still has independent birth and survival bits.
template<class Word>
GOLX_HD inline Word eval_sparse_orbits(const OrbitTable& table, Word se, Word s, Word sw,
                                      Word e, Word w, Word ne, Word n, Word nw, Word c) {
    const Quartet<Word> edges(n, e, s, w), corners(ne, se, sw, nw);
    const Word e0 = ~(n | e | s | w);
    const Word c0 = ~(ne | se | sw | nw);
    const Word e1 = edges.odd & ~edges.many;
    const Word c1 = corners.odd & ~corners.many;
    const Word e3 = edges.odd & edges.many;
    const Word c3 = corners.odd & corners.many;
    const Word ea = edges.adjacent, ca = corners.adjacent;
    const Word eo = edges.opposite & ~(edges.odd | ea);
    const Word co = corners.opposite & ~(corners.odd | ca);
    const Word parity = ((n ^ e) & ne) ^ ((e ^ s) & se) ^ ((s ^ w) & sw) ^ ((w ^ n) & nw);
    const Word two = (e0 & (ca | co)) | (e1 & c1) | (eo & c0);
    const Word mixed = (ea & c1) | (ca & e1);
    const Word three = (e0 & c3) | (c0 & e3) | (mixed & ~parity);
    const Word special = (eo & c1) | (co & e1) | (mixed & parity);
    const Word c4 = ne & se & sw & nw;
    const Word four = (e0 & c4) | (e1 & c3 & parity) | (eo & ca) | (e3 & c1);
    return (two & table.values[2].apply(c)) | (ea & c0 & table.values[16].apply(c)) |
           (three & table.values[3].apply(c)) | (special & table.values[15].apply(c)) |
           (four & table.values[4].apply(c)) | (c4 & n & e & s & w & table.values[42].apply(c));
}

// An inexpensive correction for rules differing from Life only at 2i
// (two opposite edges) and/or 4q (two opposite corners plus two adjacent
// edges meeting at one of the live corners). Supports both centre states.
template<class Word>
GOLX_HD inline Word life_correction(const OrbitTable& table, Word se, Word s, Word sw,
                                     Word e, Word w, Word ne, Word n, Word nw, Word c) {
    const Word v = n ^ s, h = e ^ w, cross = n ^ e;
    const Word two_i = cross & ~(v | h | nw | ne | sw | se);
    const Word east_diag = (ne & sw) & ~(nw | se);
    const Word west_diag = (nw & se) & ~(ne | sw);
    const Word four_q = (v & h) & ((cross & west_diag) | (~cross & east_diag));
    return (two_i & table.two_i.apply(c)) | (four_q & table.four_q.apply(c));
}

template<class Lookup>
inline bool build_orbits(OrbitTable& table, Lookup lut) {
    // Each line belongs to one edge class, in eval_orbits order. Bit 0 is
    // SE and bit 7 is NW. Bit 8 selects survival instead of birth.
    constexpr unsigned representatives[51] = {
        0, 1, 5, 37, 165, 36,
        2, 12, 3, 49, 13, 7, 39, 53, 167, 38,
        10, 50, 14, 11, 51, 15, 47, 55, 117, 175, 46, 54,
        26, 27, 58, 31, 59, 93, 119, 63, 191, 62,
        90, 91, 95, 127, 255, 126,
        24, 25, 29, 57, 61, 189, 60
    };
    for (unsigned i = 0; i < 51; ++i) {
        const int birth = lut(representatives[i]), stay = lut(representatives[i] + 256);
        table.values[i] = {-birth, -(birth ^ stay)};
    }
    table.two_i = table.values[44];
    table.two_i.flip ^= -1; // Life survives at 2i.
    table.four_q = table.values[27];
    table.life_patch = true;
    table.parity_orbits = true;
    table.sparse_orbits = true;
    // Only select a circuit after checking the entire rule, including MAP
    // inputs and centre bit, without consulting a name or a heuristic.
    for (unsigned i = 0; i < 16; ++i) {
        constexpr uint32_t se = 0xAAAAAAAAu, s = 0xCCCCCCCCu, sw = 0xF0F0F0F0u;
        constexpr uint32_t e = 0xFF00FF00u, w = 0xFFFF0000u;
        const uint32_t ne = 0u - (i & 1u), n = 0u - ((i >> 1) & 1u);
        const uint32_t nw = 0u - ((i >> 2) & 1u), c = 0u - (i >> 3);
        const uint32_t word = eval_orbits(table, se, s, sw, e, w, ne, n, nw, c);
        if (table.parity_orbits &&
            word != eval_parity_orbits(table, se, s, sw, e, w, ne, n, nw, c)) {
            table.parity_orbits = false;
        }
        if (table.sparse_orbits &&
            word != eval_sparse_orbits(table, se, s, sw, e, w, ne, n, nw, c)) {
            table.sparse_orbits = false;
        }
        const uint32_t corrected = word ^ life_correction(table, se, s, sw, e, w, ne, n, nw, c);
        for (unsigned bit = 0; bit < 32; ++bit) {
            const unsigned m = 32 * i + bit;
            if (((word >> bit) & 1u) != unsigned(lut(m))) return false;
            unsigned count = 0;
            for (unsigned x = m & 255u; x; x &= x - 1) ++count;
            const bool life = count == 3 || (count == 2 && m >= 256);
            if (((corrected >> bit) & 1u) != life) table.life_patch = false;
        }
    }
    return true;
}

}  // namespace golx::detail

#undef GOLX_HD
