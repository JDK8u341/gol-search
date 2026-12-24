#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include "golx/rules/rule_ir.hpp"
#include "../src/cuda/column_orbits.hpp"
#include "../src/rules/isotropic.hpp"

template<int W>
bool check_row(const golx::RuleSpec& rule, const std::array<uint32_t,W>& n,
               const std::array<uint32_t,W>& c, const std::array<uint32_t,W>& s,
               uint32_t mask) {
    std::array<uint32_t,W> out = c; // masked-out packed words must remain unchanged
    golx::cuda::detail::center_orbit_columns<W>(n.data(), c.data(), s.data(), out.data(), mask);
    auto bit = [](const auto& row, int x) {
        return x < 0 || x >= W*32 ? 0u : (row[x/32] >> (x%32)) & 1u;
    };
    for (int x=0; x<W*32; ++x) {
        const unsigned m = bit(s,x+1) | (bit(s,x)<<1) | (bit(s,x-1)<<2) |
            (bit(c,x+1)<<3) | (bit(c,x-1)<<4) | (bit(n,x+1)<<5) |
            (bit(n,x)<<6) | (bit(n,x-1)<<7) | (bit(c,x)<<8);
        const auto expected = (mask & (1u << (x/32))) ? rule.lut[m] : bit(c,x);
        if (bit(out,x) != expected) return false;
    }
    return true;
}

template<int W>
bool run(const golx::RuleSpec& rule) {
    std::mt19937 rng(123+W);
    for (int i=0; i<1000; ++i) {
        std::array<uint32_t,W> n{}, c{}, s{};
        for (int i=0;i<W;++i) { n[i]=rng(); c[i]=rng(); s[i]=rng(); }
        if (!check_row<W>(rule,n,c,s,rng())) return false;
    }
    // Every neighbourhood, centred immediately on both sides of every word seam.
    for (int k=0; k<W; ++k) for (int x : {32*k,32*k+1,32*k+30,32*k+31}) {
        for (unsigned m=0;m<512;++m) {
            std::array<uint32_t,W> n{}, c{}, s{};
            auto put=[&](auto& r,int dx,int b) {
                const int j=x+dx;
                if(j>=0&&j<W*32&& (m & (1u<<b))) r[j/32] |= 1u<<(j%32);
            };
            put(s,1,0);put(s,0,1);put(s,-1,2);put(c,1,3);put(c,-1,4);
            put(n,1,5);put(n,0,6);put(n,-1,7);put(c,0,8);
            if (!check_row<W>(rule,n,c,s,~0u)) return false;
        }
    }
    return true;
}

int main() {
    auto r=golx::parse_rule("B3/S2-i34q");
    golx::detail::OrbitTable t{};
    if (!golx::detail::build_orbits(t,[&](unsigned i){return r.lut[i];}) ||
        !t.life_patch || t.two_i.birth || t.four_q.birth || t.two_i.flip!=-1 || t.four_q.flip!=-1)
        return 1;
    if (!run<1>(r) || !run<2>(r) || !run<4>(r) || !run<8>(r)) return 2;
    std::cout << "all tLife neighbourhoods at packed seams, random rows and masks passed\n";
}
