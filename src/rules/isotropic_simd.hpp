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
        if (table.life_patch) {
            const V life = Ops::eval(c, Ops::sum(nw, n, ne), Ops::sum(w, c, e), Ops::sum(sw, s, se),
                                     Ops::carry(nw, n, ne), Ops::carry(w, c, e), Ops::carry(sw, s, se));
            return Ops::bit_xor(life, life_correction<Bits>(table, se, s, sw, e, w, ne, n, nw, c).v);
        }
        return eval_orbits<Bits>(table, se, s, sw, e, w, ne, n, nw, c).v;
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
