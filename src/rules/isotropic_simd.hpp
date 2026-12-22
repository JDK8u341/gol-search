#pragma once

#include <cstdint>
#include <cstring>

#include "isotropic.hpp"

namespace golx::detail {

// Keep the orbit circuit shared by scalar, CUDA and both x86 vector widths.
// The wrapper also works on MSVC, whose intrinsic types have no bit operators.
template<class Ops>
struct OrbitSimd {
    using V = typename Ops::V;

    struct Bits {
        V v;
        Bits(V x) : v(x) {}
        explicit Bits(int x) : v(Ops::broadcast(x)) {}
        Bits operator&(Bits b) const { return Ops::bit_and(v, b.v); }
        Bits operator|(Bits b) const { return Ops::bit_or(v, b.v); }
        Bits operator^(Bits b) const { return Ops::bit_xor(v, b.v); }
        Bits operator~() const { return *this ^ Bits(-1); }
    };

    template<int width>
    static V eval(const OrbitTable& table, V n, V c, V s) {
        if (!table.values[0].birth && Ops::empty(Ops::bit_or(n, Ops::bit_or(c, s)))) return V{};
        V nw, ne, w, e, sw, se;
        Ops::template sides<width>(n, nw, ne);
        Ops::template sides<width>(c, w, e);
        Ops::template sides<width>(s, sw, se);
        return eval_neighbours(table, se, s, sw, e, w, ne, n, nw, c);
    }

    static V eval_neighbours(const OrbitTable& table, V se, V s, V sw, V e, V w, V ne, V n, V nw, V c) {
        if (table.life_patch) {
            const V life = Ops::eval(c, Ops::sum(nw, n, ne), Ops::sum(w, c, e), Ops::sum(sw, s, se),
                                     Ops::carry(nw, n, ne), Ops::carry(w, c, e), Ops::carry(sw, s, se));
            return Ops::bit_xor(life, life_correction<Bits>(table, se, s, sw, e, w, ne, n, nw, c).v);
        }
        if (table.sparse_orbits) {
            return eval_sparse_orbits<Bits>(table, se, s, sw, e, w, ne, n, nw, c).v;
        }
        if (table.parity_orbits) {
            return eval_parity_orbits<Bits>(table, se, s, sw, e, w, ne, n, nw, c).v;
        }
        return eval_orbits<Bits>(table, se, s, sw, e, w, ne, n, nw, c).v;
    }

    // A 34-bit halo row normally takes a full 64-bit lane. Keep just
    // its three shifted 32-bit slices so we can process twice as many
    // rows at a time, including the corners of neighbouring tiles.
    static void tile(const OrbitTable& table, const uint32_t* west, const uint32_t* center,
                     const uint32_t* east, uint64_t top, uint64_t bottom, uint32_t* out) {
        constexpr int lanes = sizeof(V) / 4;
        struct Row { V w, c, e; };
        auto halo = [](uint64_t r) {
            return Row{Ops::broadcast(r), Ops::broadcast(r >> 1), Ops::broadcast(r >> 2)};
        };
        auto load = [&](int y) {
            V w, c, e;
            std::memcpy(&w, west + y, sizeof(w));
            std::memcpy(&c, center + y, sizeof(c));
            std::memcpy(&e, east + y, sizeof(e));
            return Row{Ops::left(w, c), c, Ops::right(c, e)};
        };
        Row prev = halo(top), cur = load(0);
        for (int y = 0; y < 32; y += lanes) {
            const Row next = (y + lanes < 32) ? load(y + lanes) : halo(bottom);
            const V value = eval_neighbours(table,
                Ops::template south<4>(cur.e, next.e),
                Ops::template south<4>(cur.c, next.c),
                Ops::template south<4>(cur.w, next.w),
                cur.e, cur.w,
                Ops::template north<4>(prev.e, cur.e),
                Ops::template north<4>(prev.c, cur.c),
                Ops::template north<4>(prev.w, cur.w), cur.c);
            std::memcpy(out + y, &value, sizeof(value));
            prev = cur;
            cur = next;
        }
    }

    template<int width>
    static void board(const OrbitTable& table, const uint64_t* in, uint64_t* out) {
        constexpr int words = sizeof(V) / 8;
        constexpr int count = width * width / (8 * sizeof(V));
        V prev{}, c;
        std::memcpy(&c, in, sizeof(V));
        for (int i = 0; i < count; ++i) {
            V next{};
            if (i + 1 < count) std::memcpy(&next, in + (i + 1) * words, sizeof(V));
            const V n = Ops::template north<width / 8>(prev, c);
            const V s = Ops::template south<width / 8>(c, next);
            const V result = eval<width>(table, n, c, s);
            std::memcpy(out + i * words, &result, sizeof(V));
            prev = c;
            c = next;
        }
    }
};

}  // namespace golx::detail
