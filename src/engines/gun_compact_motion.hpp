#pragma once
#include "golx/common/types.hpp"
#include "golx/rules/rule_compiler.hpp"
#include <array>
#include <bit>
#include <cstring>
#include <cstdint>
namespace golx::detail {
// Radius-one, B0-free rules only. Since the previous state had no occupied
// boundary cell, the current fixed-board step exactly matches the infinite grid.
// Border contact delegates all decisions to the unbounded baseline.
inline bool compact_motion(const Pattern2D& shape,const CompiledRule& rule,int horizon,
                           int64_t& dx,int64_t& dy) {
    dx=dy=0;
    if(shape.width<1 || shape.height<1 || shape.width>60 || shape.height>60 ||
       shape.cells.empty() || horizon<1)return false;
    alignas(64) uint64_t rows[3][64]={};
    const int ox=(64-shape.width)/2,oy=(64-shape.height)/2;
    uint64_t orig[64]{};
    for(auto [x,y]:shape.cells) {
        if(unsigned(x)>=unsigned(shape.width)||unsigned(y)>=unsigned(shape.height))return false;
        orig[y]|=uint64_t{1}<<x;
    }
    for(int y=0;y<shape.height;++y)rows[0][oy+y]=orig[y]<<ox;
    for(int t=1;t<=horizon;++t) {
        uint64_t* dst=rows[t%3];const uint64_t* cur=rows[(t-1)%3];
        rule.step_64x64(cur,dst);
        // An already periodic stationary trajectory cannot revisit the
        // starting shape by nonzero translation in its infinite future.
        if(std::memcmp(dst,cur,sizeof(rows[0]))==0 || (t>=2 && std::memcmp(dst,rows[(t-2)%3],sizeof(rows[0]))==0))return true;
        uint64_t bits=0;
        for(int y=0;y<64;++y)bits|=dst[y];
        if(!bits)return true;
        if(dst[0]||dst[63]||(bits&0x8000000000000001ULL))return false;
        const int x0=std::countr_zero(bits);
        if(64-std::countl_zero(bits)-x0!=shape.width)continue;
        int y0=0;while(!dst[y0])++y0;
        if(y0+shape.height>64 || !dst[y0+shape.height-1])continue;
        bool same=true;
        for(int y=0;y<shape.height&&same;++y)same=dst[y0+y]==(orig[y]<<x0);
        for(int y=y0+shape.height;y<64&&same;++y)same=(dst[y]==0);
        if(same){dx=x0-ox;dy=y0-oy;return true;}
    }
    return true;
}
}
