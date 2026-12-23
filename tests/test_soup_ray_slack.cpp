#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include "../src/cuda/soup_ray_slack.hpp"
struct Track{int x0,y0,dx,dy,w,h,period,gen_peeled;};
bool contains(int x,int y,Track t,int g) {
    const int s=(g-t.gen_peeled)/t.period;
    const int x0=t.x0+s*t.dx,y0=t.y0+s*t.dy,x1=x0+t.w-1,y1=y0+t.h-1;
    const bool xb=t.dx>0 ? x>x0-10 : x<x1+10;
    const bool yb=t.dy>0 ? y>y0-10 : y<y1+10;
    return t.dx==0 ? yb : (t.dy==0 ? xb : (xb&&yb));
}
int main(){
    std::mt19937 rng(388208); unsigned certified=0;
    for(int i=0;i<20000;++i){
        std::array<bool,256> row{};int lo=256,hi=-1;
        int y=rng()%256;
        Track p{int(rng()%280)-12,int(rng()%280)-12,int(rng()%5)-2,int(rng()%5)-2,
                1+int(rng()%6),1+int(rng()%6),2+int(rng()%6),int(rng()%1000)};
        int g=p.gen_peeled+int(rng()%256);
        for(int j=0;j<1+int(rng()%20);++j){int x=rng()%256;row[x]=true;lo=std::min(lo,x);hi=std::max(hi,x);}
        bool literal=false; for(int x=lo;x<=hi;++x)if(row[x])literal |= contains(x,y,p,g);
        using namespace golx::cuda::detail;
        int gap=peeled_ray_row_gap(y,lo,hi,p,g);
        if((gap<=0)!=literal) return 1;
        int h=safe_four_checks(gap);
        if(h>0){
            ++certified;
            // The worst possible descendant of any original cell at d
            // is within its Chebyshev square. The worst corner is monotone
            // in the track's directions (also valid for a clipped board).
            for(int d=1;d<=4*h;++d)for(int x=lo;x<=hi;++x)if(row[x]) {
                int xx=x+(p.dx>0?d:-d),yy=y+(p.dy>0?d:-d);
                if(contains(xx,yy,p,g+d))return 2;
            }
        }
    }
    std::printf("20000 literal quadrant comparisons; %u forward light-cone certificates\n",certified);
}
