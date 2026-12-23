#include "../src/engines/packed_soup_components.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

namespace {
struct Object {
    int x, y, w, h;
    std::vector<std::pair<int,int>> cells;
    bool operator==(const Object&) const = default;
};

template <int Words>
bool fixture(std::mt19937& rand, int n) {
    constexpr int width = Words * 64;
    const int min_y = n == 0 ? 0 : rand() % 51;
    const int height = n == 0 ? width : std::min(width - min_y, 25 + int(rand() % 160));
    const int max_y = min_y + height - 1;
    std::vector<uint64_t> rows(height * Words);
    std::vector<uint8_t> pixels(width * height), seen(width * height);
    auto add = [&](int x, int y) {
        if (x < 0 || x >= width || y < min_y || y > max_y) return;
        pixels[(y-min_y)*width+x]=1;
        rows[(y-min_y)*Words + x/64] |= uint64_t(1) << (x%64);
    };
    for (int i=0;i<(n%7)*300;++i) add(rand()%width,min_y+rand()%height);
    for (int x=0;x<width;x+=2) { add(x,min_y+3); add(x+1,min_y+5); }
    for (int x=48;x<width;x+=48) { add(x-1,min_y+9); add(x+1,min_y+11); }
    for (int x=64;x<width;x+=64) { add(x-1,min_y+17); add(x+1,min_y+19); }
    for (int i=0;i<30;++i) { add(62+2*i,min_y+15+2*i); add(100+3*i,min_y+20+3*i); }
    add(0,min_y); add(width-1,max_y);

    std::vector<Object> got, want;
    golx::detail::PackedSoupComponents extractor;
    extractor.for_each<Words>(rows.data(),min_y,max_y,[&](int x,int y,int w,int h,uint64_t bb,const golx::Pattern2D* p){
        Object o{x,y,w,h,{}};
        if (p) {
            if (p->width!=w || p->height!=h || (w<=8&&h<=8)) { o.x=-1; }
            o.cells=p->cells;
        } else {
            if (w>8||h>8) { o.x=-1; }
            while(bb) {int k=std::countr_zero(bb); o.cells.emplace_back(k%8,k/8); bb&=bb-1;}
        }
        got.push_back(std::move(o));
    });
    // Naive independent reference with the former tile/row/column seed order.
    std::vector<int> queue;
    for(int ty=min_y/48;ty<=max_y/48;ty++)for(int tx=0;tx*48<width;tx++){
        for(int y=std::max(min_y,ty*48);y<=std::min(max_y,ty*48+47);y++)for(int x=tx*48;x<std::min(width,tx*48+48);x++){
            int a=(y-min_y)*width+x;
            if(!pixels[a]||seen[a])continue;
            queue.assign(1,a);seen[a]=1;
            int x0=x,x1=x,y0=y,y1=y;
            for(size_t j=0;j<queue.size();j++){int q=queue[j], u=q%width,v=q/width+min_y;
                x0=std::min(x0,u);x1=std::max(x1,u);y0=std::min(y0,v);y1=std::max(y1,v);
                for(int dy=-2;dy<=2;dy++)for(int dx=-2;dx<=2;dx++){int xx=u+dx,yy=v+dy;
                    if(xx<0||xx>=width||yy<min_y||yy>max_y)continue;int b=(yy-min_y)*width+xx;
                    if(pixels[b]&&!seen[b]){seen[b]=1;queue.push_back(b);}
                }
            }
            std::sort(queue.begin(),queue.end());Object o{x0,y0,x1-x0+1,y1-y0+1,{}};
            for(int b:queue)o.cells.emplace_back(b%width-x0,b/width+min_y-y0);
            want.push_back(std::move(o));
        }
    }
    return got==want;
}
}  // namespace
int main() {
    std::mt19937 rng(0x32534f55u);
    for (int i=0;i<100;++i) if (!fixture<4>(rng,i)||!fixture<8>(rng,i)) {
        std::fprintf(stderr, "packed radius-two extraction differs from reference at fixture %d\n",i);
        return 1;
    }
}
