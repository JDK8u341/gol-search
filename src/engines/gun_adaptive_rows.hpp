#pragma once
#include "golx/core/bit_sim.hpp"
#include "../rules/isotropic.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
#if (defined(__GNUC__)||defined(__clang__)) && (defined(__x86_64__)||defined(__i386__))
#include "center_orbit_tile48.hpp"
#endif
namespace golx::detail {
// Unbounded semantics. The one-word slab is valid only while the entire live
// support and its one-step dilation stay inside; otherwise reconstruct the
// exact current unbounded world before taking the next step. Signed origins
// are never discarded. There is no stationary-wall boundary condition.
class AdaptiveGunRows {
    static constexpr int N=136;
    alignas(64) uint64_t rows[2][N+8];
    SparseTileGrid sparse;
    bool allowed=false,thin=false,stable=false;unsigned backend=0;
    int lo[2]{},hi[2]{},buf=0,age=0;
    int64_t ox=0,oy=0;
    uint64_t occ=0,pop=0;
    static inline uint64_t f(uint64_t n,uint64_t c,uint64_t s) {
        const uint64_t p=n^s,sum=p^c,hi=(n&s)|(p&c),l=sum<<1,r=sum>>1,h1=hi<<1,h2=hi>>1;
        const uint64_t b0=l^sum^r,ma=(l&r)|((l^r)&sum),mb=h1^hi^h2,mc=(h1&h2)|((h1^h2)&hi);
        const uint64_t life=(b0&~mc&(mb^ma))|(~b0&c&((~mc&mb&ma)|(mc&~(mb|ma))));
        const uint64_t e=c>>1,w=c<<1,ne=n>>1,nw=n<<1,ep=p>>1,wp=p<<1,h=e^w,cross=n^e;
        const uint64_t i2=cross&~(p|h|nw|ne|ep|wp),q4=p&h&ep&wp&(ne^nw)&~(nw^cross);
        return life^(c&(i2|q4));
    }
    struct Sum {uint64_t occupied,changed,population;};
    static inline Sum plain(const uint64_t* src,uint64_t* dst,int a,int b) {
        uint64_t o=0,d=0,k=0;
        for(int j=a;j<=b;++j){auto v=f(src[j-1],src[j],src[j+1]);o|=v;d|=v^dst[j];dst[j]=v;}
        for(int j=a;j<=b;++j)k+=std::popcount(dst[j]);
        return {o,d,k};
    }
#if (defined(__GNUC__)||defined(__clang__)) && (defined(__x86_64__)||defined(__i386__))
    // One word across x, independent consecutive y rows vectorize together.
    __attribute__((target("avx2,popcnt"))) static Sum avx(const uint64_t* __restrict__ src,uint64_t* __restrict__ dst,int a,int b) {
        uint64_t o=0,d=0,k=0;
        for(int j=a;j<=b;++j){auto v=f(src[j-1],src[j],src[j+1]);o|=v;d|=v^dst[j];dst[j]=v;}
        for(int j=a;j<=b;++j)k+=std::popcount(dst[j]);
        return {o,d,k};
    }
    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl"))) static Sum avx512(const uint64_t* __restrict__ src,uint64_t* __restrict__ dst,int a,int b) {
        __m512i occ=_mm512_setzero_si512(),diff=occ,pops=occ;
        // Eight adjacent y rows across the same complete word. src has eight
        // permanently zero guard rows so the final overlapping load is valid;
        // masked stores never alter old state outside the true output range.
        for(int y=a;y<=b;y+=8){
            const unsigned n=std::min(8,b-y+1);
            const __mmask8 mask=__mmask8((1u<<n)-1);
            const auto north=or48_row(_mm512_loadu_si512(src+y-1));
            const auto center=or48_row(_mm512_loadu_si512(src+y));
            const auto south=or48_row(_mm512_loadu_si512(src+y+1));
            const auto v=_mm512_maskz_mov_epi64(mask,or48_step(north,center,south));
            const auto old=_mm512_maskz_loadu_epi64(mask,dst+y);
            occ=_mm512_or_si512(occ,v);diff=_mm512_or_si512(diff,_mm512_xor_si512(old,v));
            pops=_mm512_add_epi64(pops,or48_pop(v));_mm512_mask_storeu_epi64(dst+y,mask,v);
        }
        return {uint64_t(_mm512_reduce_or_epi64(occ)),uint64_t(_mm512_reduce_or_epi64(diff)),uint64_t(_mm512_reduce_add_epi64(pops))};
    }

#endif
    void expand() {
        sparse.clear();
        for(int j=lo[buf];j<=hi[buf];++j)for(uint64_t v=rows[buf][j];v;v&=v-1)
            sparse.set_cell(ox+std::countr_zero(v),oy+j,true);
        thin=false;
    }
public:
    static bool enabled(const CompiledRule& cr) {
        const auto* t=cr.orbit_table();
        if(!t||!t->life_patch||t->two_i.birth!=0||t->four_q.birth!=0||
           t->two_i.flip!=-1||t->four_q.flip!=-1)return false;
        const char* e=std::getenv("GOLX_GUN_ADAPTIVE_ROWS");
        return e&&e[0]=='1'&&e[1]=='\0';
    }
    explicit AdaptiveGunRows(const CompiledRule* cr):sparse(cr) {
        allowed=enabled(*cr);
#if (defined(__GNUC__)||defined(__clang__)) && (defined(__x86_64__)||defined(__i386__))
        const auto& f=cr->cpu();
        if(f.avx512f&&f.avx512bw&&f.avx512dq&&f.avx512vl)backend=2;
        else if(f.avx2&&__builtin_cpu_supports("popcnt"))backend=1;
#endif
    }
    bool packed()const{return thin;}
    const SparseTileGrid& native()const{return sparse;}
    void clear(){sparse.clear();thin=false;}
    void load_pattern(const Pattern2D& p,int64_t dx=0,int64_t dy=0){
        thin=false;sparse.clear();
        if(!allowed||p.cells.empty()||p.width<1||p.height<1||p.width>62||p.height>N-4){sparse.load_pattern(p,dx,dy);return;}
        const int px=(64-p.width)/2,py=(N-p.height)/2;
        std::memset(rows,0,sizeof(rows));ox=dx-px;oy=dy-py;buf=0;age=0;stable=false;occ=pop=0;
        lo[0]=lo[1]=N;hi[0]=hi[1]=-1;
        for(auto[x,y]:p.cells){
            if(unsigned(x)>=unsigned(p.width)||unsigned(y)>=unsigned(p.height)){sparse.load_pattern(p,dx,dy);return;}
            int j=py+y;auto b=uint64_t{1}<<(px+x);if(!(rows[0][j]&b)){rows[0][j]|=b;++pop;}
            occ|=b;lo[0]=std::min(lo[0],j);hi[0]=std::max(hi[0],j);
        }
        thin=true;
    }
    uint64_t population()const{return thin?pop:sparse.population();}
    size_t active_tile_count()const{return thin?size_t(!stable&&pop):sparse.active_tile_count();}
    bool get_cell(int64_t x,int64_t y)const{
        if(!thin)return sparse.get_cell(x,y);
        const uint64_t ix=uint64_t(x-ox),iy=uint64_t(y-oy);
        return ix<64&&iy<N&&((rows[buf][iy]>>ix)&1u);
    }
    uint32_t row32(int32_t tx,int32_t ty,unsigned row)const {
        if(!thin){int i=sparse.find_tile_index(tx,ty);return i<0?0:sparse.tiles()[size_t(i)].phase_rows[sparse.generation()&1u][row];}
        const int64_t x=int64_t(tx)*32-ox,y=int64_t(ty)*32+row-oy;
        if(uint64_t(y)>=N||x<=-32||x>=64)return 0;
        const uint64_t v=rows[buf][y];return uint32_t(x<0?v<<(-x):v>>x);
    }
    uint64_t window64(int64_t x,int64_t y)const {
        if(thin){
            const int64_t xx=x-ox, yy=y-oy;
            if(uint64_t(yy)>=N||xx<=-64||xx>=64)return 0;
            uint64_t v=rows[buf][yy];return xx<0?v<<(-xx):v>>xx;
        }
        const int32_t tx=int32_t(x>>5),ty=int32_t(y>>5);const unsigned ry=unsigned(y)&31,shift=unsigned(x)&31;
        const uint64_t a=uint64_t(row32(tx,ty,ry))|(uint64_t(row32(tx+1,ty,ry))<<32);
        return shift ? ((a>>shift)|(uint64_t(row32(tx+2,ty,ry))<<(64-shift))) : a;
    }
    bool bounding_box(int64_t& x0,int64_t& y0,int64_t& x1,int64_t& y1)const {
        if(!thin)return sparse.bounding_box(x0,y0,x1,y1);
        if(!occ)return false;
        x0=ox+std::countr_zero(occ);x1=ox+63-std::countl_zero(occ);y0=oy+lo[buf];y1=oy+hi[buf];return true;
    }
    Pattern2D to_pattern(int64_t* x=nullptr,int64_t* y=nullptr)const {
        if(!thin)return sparse.to_pattern(x,y);
        Pattern2D p;int64_t x0=0,x1=0,y0=0,y1=0;
        if(bounding_box(x0,y0,x1,y1)){
            p.width=int(x1-x0+1);p.height=int(y1-y0+1);p.cells.reserve(pop);
            for(int j=lo[buf];j<=hi[buf];++j)for(auto v=rows[buf][j];v;v&=v-1)
                p.cells.emplace_back(int(ox+std::countr_zero(v)-x0),int(oy+j-y0));
        }if(x)*x=x0;if(y)*y=y0;return p;
    }
    void step(int generations=1){
        for(int t=0;t<generations;++t){
            if(!thin){sparse.step(generations-t);return;}
            if(!pop){stable=true;return;}
            if(lo[buf]<2||hi[buf]>N-3||(occ&0x8000000000000001ull)){expand();sparse.step(generations-t);return;}
            const int q=buf^1,a=lo[buf]-1,b=hi[buf]+1;
            bool out=lo[q]<a||hi[q]>b;
            if(out){
                for(int k=lo[q];k<a&&k<=hi[q];++k)rows[q][k]=0;
                for(int k=std::max(b+1,lo[q]);k<=hi[q];++k)rows[q][k]=0;
            }
            Sum z;
#if (defined(__GNUC__)||defined(__clang__)) && (defined(__x86_64__)||defined(__i386__))
            if(backend==2)z=avx512(rows[buf],rows[q],a,b);else if(backend==1)z=avx(rows[buf],rows[q],a,b);else
#endif
            z=plain(rows[buf],rows[q],a,b);
            stable=age>0&&!out&&!z.changed;occ=z.occupied;pop=z.population;++age;buf=q;lo[q]=a;hi[q]=b;
            while(lo[q]<=b&&!rows[q][lo[q]])++lo[q];
            while(hi[q]>=lo[q]&&!rows[q][hi[q]])--hi[q];
        }
    }
};
// Union of transition changes on exactly the radius-two observations of the
// initial cells. Compact width guarantees the complete footprint fits one
// native word; evolution may still hand off to the true unbounded world.
struct AdaptiveActivityRect {
    std::vector<uint64_t> delta;
    bool prepare(AdaptiveGunRows& g,const Pattern2D& p,int period) {
        delta.clear();if(!g.packed()||p.width>60)return false;
        const size_t n=size_t(p.height)+4;
        std::vector<uint64_t> last(n),seed(n);delta.resize(n,0);
        for(size_t j=0;j<n;++j)last[j]=seed[j]=g.window64(-2,int64_t(j)-2);
        for(int t=0;t<period;++t) {
            g.step();
            for(size_t j=0;j<n;++j){const uint64_t v=g.window64(-2,int64_t(j)-2);
                delta[j]|=last[j]^v;last[j]=v;}
        }
        for(size_t j=0;j<n;++j){uint64_t v=0;
            for(size_t k=(j>2?j-2:0);k<n&&k<=j+2;++k)v|=seed[k];
            delta[j]&=v|(v<<1)|(v>>1)|(v<<2)|(v>>2);
        }
        return true;
    }
    bool touches(int64_t x,int64_t y)const {
        if(x < -4 || x>=64 || y < -4 || y>=int64_t(delta.size()))return false;
        const unsigned lo=unsigned(std::max<int64_t>(0,x)),hi=unsigned(std::min<int64_t>(63,x+4));
        uint64_t v=0;
        for(int64_t j=std::max<int64_t>(0,y);j<=y+4&&j<int64_t(delta.size());++j)v|=delta[size_t(j)];
        return (v&(~uint64_t(0)<<lo)&(~uint64_t(0)>>(63-hi)))!=0;
    }
};

}
