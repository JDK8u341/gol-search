// Eight exact generations of a 48x48 core in a 64x64 input cone, eight independent lanes.
// Applies only to a truth-table-certified Life rule with a centre-only 2i/4q toggle.
#pragma once
#include <cstdint>
#include <immintrin.h>
#include "../rules/isotropic.hpp"
namespace golx::detail {
inline bool center_orbit_toggle(const OrbitTable* o) {
    return o && o->life_patch && o->two_i.birth==0 && o->four_q.birth==0 &&
           o->two_i.flip==-1 && o->four_q.flip==-1;
}
#if defined(__GNUC__) || defined(__clang__)
#define GOLX_OR48 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
struct Or48Row {__m512i c,w,e,sum,carry;};
GOLX_OR48 inline Or48Row or48_row(__m512i c) {
    const auto w=_mm512_slli_epi64(c,1),e=_mm512_srli_epi64(c,1);
    return {c,w,e,_mm512_ternarylogic_epi64(w,c,e,0x96),_mm512_ternarylogic_epi64(w,c,e,0xe8)};
}
GOLX_OR48 inline __m512i or48_step(Or48Row n,Or48Row c,Or48Row s) {
    const auto b0=_mm512_ternarylogic_epi64(n.sum,c.sum,s.sum,0x96);
    const auto ca=_mm512_ternarylogic_epi64(n.sum,c.sum,s.sum,0xe8);
    const auto sb=_mm512_ternarylogic_epi64(n.carry,c.carry,s.carry,0x96);
    const auto cb=_mm512_ternarylogic_epi64(n.carry,c.carry,s.carry,0xe8);
    const auto eq1=_mm512_ternarylogic_epi64(cb,sb,ca,0x06);
    const auto eq2=_mm512_ternarylogic_epi64(cb,sb,ca,0x18);
    const auto life=_mm512_ternarylogic_epi64(b0,eq1,_mm512_and_si512(eq2,c.c),0xca);
    const auto v=_mm512_xor_si512(n.c,s.c),h=_mm512_xor_si512(c.w,c.e);
    const auto cross=_mm512_xor_si512(n.c,c.e);
    const auto corners=_mm512_or_si512(_mm512_or_si512(n.w,n.e),_mm512_or_si512(s.w,s.e));
    const auto i2=_mm512_andnot_si512(_mm512_ternarylogic_epi64(v,h,corners,0xfe),cross);
    const auto ep=_mm512_xor_si512(n.e,s.e),wp=_mm512_xor_si512(n.w,s.w);
    const auto diag=_mm512_xor_si512(n.e,n.w),orient=_mm512_xor_si512(n.w,cross);
    const auto q4=_mm512_andnot_si512(orient,_mm512_and_si512(_mm512_ternarylogic_epi64(v,h,diag,0x80),_mm512_and_si512(wp,ep)));
    return _mm512_xor_si512(life,_mm512_and_si512(c.c,_mm512_or_si512(i2,q4)));
}
// No VPOPCNTDQ requirement on Skylake/Cascade Lake server CPUs.
GOLX_OR48 inline __m512i or48_pop(__m512i x) {
    const auto lut=_mm512_broadcast_i32x4(_mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4));
    const auto lo=_mm512_set1_epi8(15);
    const auto bytes=_mm512_add_epi8(_mm512_shuffle_epi8(lut,_mm512_and_si512(x,lo)),
                    _mm512_shuffle_epi8(lut,_mm512_and_si512(_mm512_srli_epi16(x,4),lo)));
    return _mm512_sad_epu8(bytes,_mm512_setzero_si512());
}
template<class Out>
GOLX_OR48 inline void center_orbit_tile48(const uint64_t* input,const uint64_t* previous,
                                        const uint8_t* has_previous,int count,Out& out) {
    // At step k only rows k..63-k influence the final core; no padding is needed.
    // OR of all differences to a fixed parity reference equals OR of successive
    // differences along that parity's chain, per cell. The ping-pong old value
    // therefore also supplies the exact diff, with no independent history scan.
    alignas(64) __m512i even[64],odd[64]{},diff[48]{};
    int top=64,bottom=-1;
    const auto mask=_mm512_set1_epi64(0xffffffffffffull);
    for(int y=0;y<64;++y) {
        even[y]=_mm512_loadu_si512(input+y*8);
        if(_mm512_test_epi64_mask(even[y],even[y])){if(y<top)top=y;bottom=y;}
    }
    // Life and both corrections have a quiescent zero background. In generation k
    // no nonzero row can lie outside [top-k,bottom+k]. Missing g=1 output must
    // still be compared to the independently supplied odd predecessor.
    for(int y=0;y<48;++y) {
        const auto r=_mm512_slli_epi64(_mm512_loadu_si512(previous+y*8),8);
        if(y+8>=top-1 && y+8<=bottom+1)odd[y+8]=r;
        else diff[y]=r;
    }
    for(int k=1;k<=8;++k) {
        auto* src=(k&1)?even:odd;auto* dst=(k&1)?odd:even;
        const int lo=(top-k)>k?(top-k):k;
        const int hi=(bottom+k)<(63-k)?(bottom+k):(63-k);
        if(lo>hi)continue;
        Or48Row n=or48_row(src[lo-1]),c=or48_row(src[lo]);
        for(int y=lo;y<=hi;++y) {
            const auto s=or48_row(src[y+1]);const auto x=or48_step(n,c,s);
            if(y>=8 && y<56) diff[y-8]=_mm512_ternarylogic_epi64(diff[y-8],x,dst[y],0xf6);
            dst[y]=x;n=c;c=s;
        }
    }
    __m512i D[3]{},V[3]{},pc{};
    for(int y=0;y<48;++y) {
        const auto a=_mm512_and_si512(_mm512_srli_epi64(odd[y+8],8),mask);
        const auto b=_mm512_and_si512(_mm512_srli_epi64(even[y+8],8),mask);
        _mm512_storeu_si512(out.v7+y*8,a);_mm512_storeu_si512(out.v8+y*8,b);
        const auto d=_mm512_and_si512(_mm512_srli_epi64(diff[y],8),mask);
        const int z=y<8?0:y<40?1:2;
        D[z]=_mm512_or_si512(D[z],d);V[z]=_mm512_ternarylogic_epi64(V[z],a,b,0xfe);
        pc=_mm512_add_epi64(pc,or48_pop(b));
    }
    _mm512_storeu_si512(out.diff_all,_mm512_ternarylogic_epi64(D[0],D[1],D[2],0xfe));
    _mm512_storeu_si512(out.diff_n,D[0]);_mm512_storeu_si512(out.diff_s,D[2]);
    _mm512_storeu_si512(out.v8_all,_mm512_ternarylogic_epi64(V[0],V[1],V[2],0xfe));
    _mm512_storeu_si512(out.v8_n,V[0]);_mm512_storeu_si512(out.v8_s,V[2]);
    alignas(64) uint64_t p[8];_mm512_store_si512(p,pc);
    for(int j=0;j<count;++j){out.new_pop[j]=uint32_t(p[j]);if(!has_previous[j])out.diff_all[j]|=1;}
}
#undef GOLX_OR48
#endif
} // namespace golx::detail
