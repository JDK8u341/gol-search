// Certified independent finite motifs in an infinite radius-one, quiescent plane.
// The fast path refuses any ambiguous motif, phase split, or approaching pair.
#pragma once
#include "golx/rules/rule_compiler.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <numeric>
#include <vector>
namespace golx::detail::forest {
constexpr unsigned max_period=16;
struct Bounds { int16_t x0,y0,x1,y1; };
struct Orbit { std::array<Bounds,max_period> box{}; int8_t dx=0,dy=0; uint8_t p=0; };
inline bool connected2(uint64_t bb) {
    if (!bb) return false;
    constexpr uint64_t r=0x7f7f7f7f7f7f7f7full,l=0xfefefefefefefefeull;
    uint64_t old=0, seen=bb&(~bb+1ull);
    while(seen!=old) {
        old=seen;
        uint64_t h=seen|((seen&r)<<1)|((seen&l)>>1);
        h=h|((h&r)<<1)|((h&l)>>1);
        seen=bb&(h|(h<<8)|(h>>8)|(h<<16)|(h>>16));
    }
    return seen==bb;
}
inline bool boxmask(const uint64_t in[64], Bounds& box, uint64_t& bb) {
    uint64_t cols=0; int lo=64, hi=-1;
    for(int y=0;y<64;++y) if(in[y]){cols|=in[y];lo=std::min(lo,y);hi=y;}
    if(!cols || hi-lo>=8) return false;
    const int x=std::countr_zero(cols), end=63-std::countl_zero(cols);
    if(end-x>=8) return false;
    bb=0; for(int y=lo;y<=hi;++y)bb|=(in[y]>>x)<<(8*(y-lo));
    box={int16_t(x-24),int16_t(lo-24),int16_t(end-24),int16_t(hi-24)};
    return true;
}
inline Orbit certify(const CompiledRule& cr, uint64_t start) {
    Orbit o{};if(!start||cr.spec().lut[0]||!connected2(start))return o;
    alignas(64) uint64_t board[2][64]{};
    for(int y=0;y<8;++y)board[0][24+y]=((start>>(8*y))&255ull)<<24;
    uint64_t b; if(!boxmask(board[0],o.box[0],b)||b!=start) return {};
    for(int t=1;t<=int(max_period);++t) {
        // Even a light-speed front for sixteen steps stays strictly in-bounds.
        cr.step_64x64(board[(t-1)&1],board[t&1]); Bounds bounds{};
        if(!boxmask(board[t&1],bounds,b))return {};
        if(b==start){o.p=uint8_t(t);o.dx=int8_t(bounds.x0);o.dy=int8_t(bounds.y0);return o;}
        if(t==int(max_period)||!connected2(b))return {};
        o.box[t]=bounds;
    }
    return {};
}
struct Actor {int64_t x,y; Orbit shape;};
inline bool permanently_separate(const Actor& a,const Actor& b) {
    if(!a.shape.p||!b.shape.p)return false;
    const auto& A=a.shape; const auto&B=b.shape;
    const int cycle=std::lcm(int(A.p),int(B.p));
    const int rx=A.dx*(cycle/A.p)-B.dx*(cycle/B.p);
    const int ry=A.dy*(cycle/A.p)-B.dy*(cycle/B.p);
    for(int t=0;t<cycle;++t) {
        const auto &s=A.box[t%A.p],&r=B.box[t%B.p];
        const int64_t x=a.x-b.x+(t/A.p)*A.dx-(t/B.p)*B.dx;
        const int64_t y=a.y-b.y+(t/A.p)*A.dy-(t/B.p)*B.dy;
        if((rx<=0 && x+s.x1+2<r.x0)||(rx>=0 && x+s.x0>r.x1+2)||
           (ry<=0 && y+s.y1+2<r.y0)||(ry>=0 && y+s.y0>r.y1+2))continue;
        return false;
    }
    return true;
}
class Cache {
    struct Entry {uint64_t bb=0; Orbit orbit{};};
    std::vector<Entry> slots;
public:
    Orbit get(uint64_t bb,const CompiledRule& cr) {
        if(!bb) return {};
        if(slots.empty())slots.resize(1024);
        auto key=bb^(bb>>27); key*=0x9e3779b97f4a7c15ull;
        auto&e=slots[key>>(64-10)];
        if(e.bb!=bb){e.bb=bb;e.orbit=certify(cr,bb);}
        return e.orbit;
    }
};
} // namespace golx::detail::forest
