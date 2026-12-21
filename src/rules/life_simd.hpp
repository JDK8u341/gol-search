#pragma once

#include <cstdint>
#include <cstring>

namespace golx::detail {

// Reduce each row once to two bit planes of horizontal sums. Adjacent
// vectors then supply the rows above and below without redoing the shifts.
// In particular, all 32 bits of a sparse tile row fit in one SIMD lane.
template<class Ops>
struct LifeSimd {
    using V = typename Ops::V;

    struct Row {
        V cell, sum, carry;

        Row(V w, V c, V e) : cell(c), sum(Ops::sum(w, c, e)), carry(Ops::carry(w, c, e)) {}
    };

    template<int row_bytes, int blocks, class Loader, class Word>
    static void step(Row above, Row below, Loader load, Word* out) {
        Row cur = load(0);
        for (int i = 0; i < blocks; ++i) {
            const Row next = (i + 1 < blocks) ? load(i + 1) : below;
            const V result = Ops::eval(cur.cell,
                Ops::template north<row_bytes>(above.sum, cur.sum), cur.sum,
                Ops::template south<row_bytes>(cur.sum, next.sum),
                Ops::template north<row_bytes>(above.carry, cur.carry), cur.carry,
                Ops::template south<row_bytes>(cur.carry, next.carry));
            std::memcpy(out + i * (sizeof(V) / sizeof(Word)), &result, sizeof(V));
            above = cur;
            cur = next;
        }
    }

    template<int width>
    static void board(const uint64_t* in, uint64_t* out) {
        static_assert(width == 64 || width == 128);
        const Row zero(V{}, V{}, V{});
        step<width / 8, width * width / (8 * sizeof(V))>(zero, zero, [&](int i) {
            V c, w, e;
            std::memcpy(&c, in + i * (sizeof(V) / 8), sizeof(c));
            Ops::template sides<width>(c, w, e);
            return Row(w, c, e);
        }, out);
    }

    static void tile(const uint32_t* west, const uint32_t* center, const uint32_t* east,
                     uint64_t top, uint64_t bottom, uint32_t* out) {
        auto halo = [](uint64_t r) {
            return Row(Ops::broadcast(r), Ops::broadcast(r >> 1), Ops::broadcast(r >> 2));
        };
        step<4, 128 / sizeof(V)>(halo(top), halo(bottom), [&](int i) {
            V w, c, e;
            const int offset = i * (sizeof(V) / 4);
            std::memcpy(&w, west + offset, sizeof(w));
            std::memcpy(&c, center + offset, sizeof(c));
            std::memcpy(&e, east + offset, sizeof(e));
            return Row(Ops::left(w, c), c, Ops::right(c, e));
        }, out);
    }
};

}  // namespace golx::detail
