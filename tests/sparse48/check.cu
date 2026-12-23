// Unscored first-native-gate differential for the real SM75 persistent kernel.
// Build/run with scripts/check-sparse48.sh. No device is required to build it.
#include <cuda_runtime.h>
#include "golx/cuda/soup_cuda.hpp"
#include "gpu_kernels_common.cuh"
#include "golx/rules/rule_ir.hpp"
#include "reference.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
namespace golx::cuda { namespace {
struct BatchCounters{unsigned n_a_items,n_b_items,n_b2_items,n_sparse48;};
#include "soup_sparse48.cuh"
__global__ void check_kernel(int w,GpuSoupCompactHeader h,const uint64_t*p,int upper,GpuSparse48Snapshot*o){
 __shared__ sparse48::Shared s;sparse48::evolve(s,w,h,p,upper,o);
}
}
static void ck(cudaError_t x){if(x!=cudaSuccess){std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(x));std::exit(1);}}
int test(){
 int ndev=0;if(cudaGetDeviceCount(&ndev)!=cudaSuccess||ndev==0){std::puts("SKIP: no CUDA device");return 77;}
 std::mt19937 rng(18200741);auto rule=parse_rule("B3/S2-i34q");unsigned total=0,accept=0,cross=0,crop=0,forces=0,high=0,atlimit=0,seams=0,refusals=0;
 uint64_t*d=nullptr;GpuSparse48Snapshot*o=nullptr;ck(cudaMalloc(&d,8*256*sizeof(uint64_t)));ck(cudaMalloc(&o,sizeof(GpuSparse48Snapshot)));
 for(int i=0;i<195;i++){
  int w=1<<(i%3),width=64*w,gen=i%5==0?74:(i%5==1?96:(i%5==2?496:(i%5==3?502:600)));
  int limit=i%13==0?gen+16:25000;advref::Set c,prev;
  auto put=[&](advref::Set&a,int x,int y){if(unsigned(x)<unsigned(width)&&unsigned(y)<unsigned(width))a.insert(advref::key(x,y));};
  int cx=(i/3)%5==0?2:(i/3)%5==1?15:(i/3)%5==2?31:(i/3)%5==3?47:width-5;
  int cy=(i/4)%4==0?2:(i/4)%4==1?16:(i/4)%4==2?48:width-7;
  if(i<2){gen=96;limit=25000;cx=47;cy=47;for(int yy=0;yy<2;yy++)for(int xx=0;xx<2;xx++)put(c,cx+xx,cy+yy);prev=c;if(i)prev.erase(advref::key(cx+1,cy+1));}
  else if(i==4){cx=width-3;cy=width-3;for(int yy=0;yy<3;yy++)for(int xx=0;xx<3;xx++)if((0x1e2>>(3*yy+xx))&1)put(c,cx+xx,cy+yy);prev=c;}
  else if(i==6||i==9){cx=15;cy=47;gen=430;limit=i==9?446:25000;
     for(int y=0;y<2;y++)put(c,cx,cy+y);for(int y=0;y<5;y++)put(c,cx+1,cy+y);
     auto q=c;bool early=false;for(int t=1;t<=160;t++){prev=q;q=advref::step(q,rule);if(t<160&&q==c)early=true;}if(early||q!=c){std::fprintf(stderr,"bad independently verified period-160 fixture\n");return 6;}++high;
  }
  else if(i<4){for(int y=0;y<2;y++)for(int x=0;x<2;x++)put(c,cx+x,cy+y);for(int x=0;x<3;x++)put(c,cx+x+7,cy);if(i&1)c.erase(advref::key(cx+1,cy+1));prev=c;}
  else if(i%4==0){for(int y=0;y<3;y++)for(int x=0;x<3;x++)if((0x1e2>>(3*y+x))&1)put(c,cx+x,cy+y);prev=c;}
  else {for(int u=0;u<3+(i%33);u++)put(c,cx+int(rng()%11)-5,cy+int(rng()%11)-5);prev=c;
    if(i%7)prev=advref::step(c,rule);if(i%8==0)for(int y=0;y<2;y++)for(int x=0;x<2;x++){put(c,width/2+x,cy+y);put(prev,width/2+x,cy+y);}}
  // Initial packets are finite and may be y-cropped, as native D2H packets are.
  std::vector<uint64_t> raw(2*w*width);int low=width,hi=-1;
  for(int phase=0;phase<2;phase++)for(auto q:phase?prev:c){int x=int(advref::X(q))-16384,y=int(advref::Y(q))-16384;
    if(x<0||y<0||x>=width||y>=width)continue;low=std::min(low,y);hi=std::max(hi,y);raw[(phase*width+y)*w+x/64]|=1ull<<(x%64);}
  if(hi<low)continue;std::vector<uint64_t> packet;advref::Set ec,ep;
  for(int z=0;z<2;z++)for(int y=low;y<=hi;y++)for(int b=0;b<w;b++){auto v=raw[(z*width+y)*w+b];packet.push_back(v);while(v){int x=__builtin_ctzll(v);v&=v-1;(z?ep:ec).insert(advref::key(b*64+x,y));}}
  auto expect=advref::future(ec,ep,gen,limit,rule);GpuSoupCompactHeader h{};h.min_y=low;h.max_y=hi;h.gen=gen;GpuSparse48Snapshot got{};
  ck(cudaMemcpy(d,packet.data(),packet.size()*8,cudaMemcpyHostToDevice));check_kernel<<<1,256>>>(w,h,d,limit,o);ck(cudaGetLastError());ck(cudaMemcpy(&got,o,sizeof got,cudaMemcpyDeviceToHost));++total;
  if(i<2){if(got.at!=(i?112:104)||got.kind!=1){std::fprintf(stderr,"same endpoint but wrong first gate\n");return 7;}++seams;}
  if(i==6&&got.kind<3)return 7;if(i==9&&got.kind!=2)return 7;
  if(!got.kind)continue;accept++;forces+=got.kind>=3;atlimit+=got.kind==2;crop+=hi-low+1<width;
  if(got.n>got.capacity)return 4;
  std::vector<unsigned> actual(got.cell,got.cell+got.n);std::sort(actual.begin(),actual.end());
  for(auto q:actual)if(int(advref::X(q))-16384<0||int(advref::Y(q))-16384<0||int(advref::X(q))-16384>=width||int(advref::Y(q))-16384>=width){++cross;break;}
  if(got.n>got.capacity||got.at!=expect.at||got.kind!=expect.kind||actual!=expect.cell){std::fprintf(stderr,"FAIL case=%d got=(%d,%u,%u) expected=(%d,%u,%zu)\n",i,got.at,got.kind,got.n,expect.at,expect.kind,expect.cell.size());return 4;}
 }
 // Outstanding peeled edits, insufficient quanta and exhausted sparse storage must
 // all leave kind=0. An old candidate's successful result must not leak through.
 for(int k=0;k<3;k++){GpuSoupCompactHeader h{};h.gen=500;h.min_y=0;h.max_y=255;h.peeled_cnt=k==0;
   std::vector<uint64_t> all(2*256*4,~uint64_t(0));ck(cudaMemcpy(d,all.data(),all.size()*8,cudaMemcpyHostToDevice));
   check_kernel<<<1,256>>>(4,h,d,k==1?504:25000,o);ck(cudaGetLastError());GpuSparse48Snapshot z{};ck(cudaMemcpy(&z,o,sizeof z,cudaMemcpyDeviceToHost));if(z.kind)return 8;++refusals;}
 std::printf("SPARSE48_EDGE_QA seam_histories=%u p160=%u elapsed=%u guard_refusals=%u\n",seams,high,atlimit,refusals);
 cudaFree(d);cudaFree(o);std::printf("SPARSE48_GATE_QA %u/%u native-first events, %u cropped, %u outside original board, %u check gates; exact generation, reason, current cells and per-cell native 48-tile activity\n",accept,total,crop,cross,forces);
 return accept>=145&&crop>=100&&forces>=10&&cross>0&&atlimit>0&&high==2&&seams==2&&refusals==3?0:5;
}
}
int main(){return golx::cuda::test();}
