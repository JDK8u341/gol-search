// Device-vs-portable state-machine oracle; no throughput numbers and no special
// benchmark selection. Compile with nvcc -std=c++17 -arch=sm_75 -O3.
#include "resident_wave.cu"
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>
using R=r24::State<r24::cap>;
int main(){
    constexpr int n=81;
    auto init=std::make_unique<R[]>(n);auto gpu=std::make_unique<R[]>(n);
    auto ref=std::make_unique<R[]>(n);auto scratch=std::make_unique<r24::Update[]>(r24::cap);
    std::mt19937 rng(513452);
    for(int k=0;k<n;++k){R&g=init[k];int ox=(k%7)-3,oy=(k%9)-4;
        for(int j=0;j<2+k%9;++j){int tx=ox+int(rng()%5)-2,ty=oy+int(rng()%5)-2;
            int id=g.get(tx,ty);auto&a=g.t[id];if(a.pop)continue;
            uint16_t p=0;
            for(int y=0;y<24;++y){unsigned bits=0;
               for(int x=0;x<24;++x){if((rng()%101)<unsigned(k%4==0?3:k%4==1?10:k%4==2?26:47))bits|=1u<<(x+4);}
               a.row[y+4]=bits;a.prev[y]=k%4==1?bits:0;
               a.rim|=r24::rim(bits,y+4);p+=__builtin_popcount(bits);a.prev_nz|=bool(a.prev[y]);}
            g.set_pop(id,p);g.mark(id,false);
        }
        const int first=g.na;for(int j=0;j<first;++j){int id=g.active[j];int x=g.t[id].x,y=g.t[id].y;
            for(int d=0;d<8;++d)if(g.t[id].rim&(1u<<d))g.mark(g.get(x+r24::dx(d),y+r24::dy(d)),false);}
    }
    R*d=nullptr;r24::Work*w=nullptr;int*nd=nullptr;
    auto ck=[&](cudaError_t e,const char*s){if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",s,cudaGetErrorString(e));std::exit(2);}};
    ck(cudaMalloc(&d,n*sizeof(R)),"states");ck(cudaMalloc(&w,n*sizeof(*w)),"scratch");ck(cudaMalloc(&nd,n*sizeof(*nd)),"results");
    int cases=0;
    for(int steps:{1,2,7,17,42}) {std::memcpy(ref.get(),init.get(),n*sizeof(R));ck(cudaMemcpy(d,init.get(),n*sizeof(R),cudaMemcpyHostToDevice),"upload");
        r24::r24_test_advance<<<n,128>>>(d,w,n,steps,nd);ck(cudaGetLastError(),"launch");ck(cudaMemcpy(gpu.get(),d,n*sizeof(R),cudaMemcpyDeviceToHost),"readback");int done[n];ck(cudaMemcpy(done,nd,sizeof(done),cudaMemcpyDeviceToHost),"rounds");
        for(int k=0;k<n;++k){auto& a=ref[k];auto& b=gpu[k];int j=0;for(;j<steps&&a.na&&a.live;++j){if(!r24::cpu_wave(a,scratch.get()))break;}
            auto fail=[&](int t,const char*s){std::fprintf(stderr,"resident divergence case=%d steps=%d tid=%d %s\n",k,steps,t,s);std::exit(3);};
            if(a.overflow!=b.overflow) fail(-1,"capacity");if(a.overflow)continue;
            if(j!=done[k]||a.nt!=b.nt||a.na!=b.na||a.live!=b.live||a.last_odd!=b.last_odd||a.last_b4!=b.last_b4)fail(-1,"counters/phase");
            if(std::memcmp(a.active,b.active,a.na*sizeof(a.active[0])))fail(-1,"queue");
            for(int t=0;t<a.nt;++t){auto&u=a.t[t];auto&v=b.t[t];
                if(u.x!=v.x||u.y!=v.y||u.pop!=v.pop||u.nz!=v.nz||u.dirty!=v.dirty||u.rim!=v.rim||u.active!=v.active||u.queued!=v.queued||u.prev_nz!=v.prev_nz) fail(t,"metadata");
                if(std::memcmp(u.nbr,v.nbr,sizeof(u.nbr)))fail(t,"neighbors");if(std::memcmp(u.row,v.row,sizeof(u.row)))fail(t,"cur/halo");if(std::memcmp(u.prev,v.prev,sizeof(u.prev)))fail(t,"prev");}
            ++cases;
        }
    }
    // Explicitly exercise both capacity guards. A real caller must keep its
    // last committed host checkpoint and replay natively; GPU partial work is
    // never a new authoritative state after a rejected wave.
    for(int kind=0;kind<2;++kind) {
        auto over=std::make_unique<R>();
        int m=kind?r24::cap:r24::workcap+1;
        for(int i=0;i<m;++i) {
            const int id=over->get(8*i,0);auto& t=over->t[id];t.row[10]=1u<<8;t.dirty=0;
            over->set_pop(id,1);if(!kind)over->mark(id,false);
        }
        if(kind){auto&t=over->t[m-1];t.rim=1;t.dirty=1;over->mark(m-1,false);}
        ck(cudaMemcpy(d,over.get(),sizeof(R),cudaMemcpyHostToDevice),"guard upload");
        r24::r24_test_advance<<<1,128>>>(d,w,1,2,nd);ck(cudaGetLastError(),"guard launch");
        R* out=gpu.get();int steps=-1;ck(cudaMemcpy(out,d,sizeof(R),cudaMemcpyDeviceToHost),"guard result");
        ck(cudaMemcpy(&steps,nd,sizeof(int),cudaMemcpyDeviceToHost),"guard step");
        if(!out->overflow||steps!=0){std::fprintf(stderr,"missed capacity kind %d\n",kind);return 5;}
    }
    ck(cudaFree(d),"free states");ck(cudaFree(w),"free scratch");ck(cudaFree(nd),"free results");std::printf("%d exact sparse-resident traces (1/2/7/17/42 four-step waves, ordered metadata and both planes)\n",cases);
    return cases==405?0:4;
}
