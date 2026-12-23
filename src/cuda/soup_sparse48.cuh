// Unbounded-coordinate, capacity-bounded Sparse48 continuation of existing raw
// promotion packets. A 16x16 output tile depends only on its eight-cell halo
// over an eight-generation native quantum. One independent warp evolves that
// exact 32x32 window, holding one complete row per lane. The original packet
// remains immutable on any overflow, unsupported edit or inconclusive result.
namespace sparse48 {
constexpr unsigned cap=256,mask=cap-1, full=0xffffffffu;
constexpr int threads=256, maxjobs=512;
struct Shared {
  unsigned keys[cap], used[cap], wanted[cap], changed[cap], list[cap];
  unsigned plane[2][cap][16]; // low half is even, high half preceding odd
  int bad, n, pop, any_diff, done, offset, hg[32];
};
__device__ __forceinline__ int f3(int x){return x>=0?x/3:-((-x+2)/3);}
__device__ __forceinline__ unsigned key(int x,int y){return unsigned(x+32768)|(unsigned(y+32768)<<16);}
__device__ __forceinline__ int xof(unsigned k){return int(k&65535)-32768;}
__device__ __forceinline__ int yof(unsigned k){return int(k>>16)-32768;}
__device__ __forceinline__ unsigned base_slot(int x,int y){unsigned v=unsigned(x)*0x9e3779b1u^unsigned(y)*0x85ebca77u;return (v^(v>>16))&mask;}
template<bool Add> __device__ int locate(Shared& s,int x,int y){
  const unsigned k=key(x,y); const unsigned base=base_slot(x,y);
  for(unsigned d=0;d<cap;d++){unsigned j=(base+d)&mask;
    unsigned v=Add?atomicCAS(s.keys+j,0u,k):s.keys[j];
    if(v==k || (Add&&v==0))return j;if(v==0)return -1;
  }
  if(Add)atomicExch(&s.bad,1);return -1;
}
__device__ __forceinline__ bool periodic(const int*hist,int n){
 if(n>=4&&hist[(n-1)&31]==hist[(n-2)&31]&&hist[(n-1)&31]==hist[(n-3)&31]&&hist[(n-1)&31]==hist[(n-4)&31])return true;
 if(n>=14)for(int p=2;p<=8;p++){bool ok=true;for(int k=1;k<=6;k++)ok&=hist[(n-k)&31]==hist[(n-k-p)&31];if(ok)return true;}
 if(n>=21){bool ok=true;for(int k=1;k<=6;k++)ok&=hist[(n-k)&31]==hist[(n-k-15)&31];return ok;}return false;
}
__device__ __forceinline__ unsigned plane_row(Shared& s,int ping,int k,int y){return k>=0?s.plane[ping][k][y&15]&65535u:0u;}
__device__ __forceinline__ unsigned dirbits(unsigned d,int sx,int sy){
 if(!d)return 0;bool w=sx==0&&(d&255u),e=sx==2&&(d&65280u);bool n=sy<8,so=sy>=40;
 return 256u|unsigned(n&&w)|(unsigned(n)<<1)|(unsigned(n&&e)<<2)|(unsigned(w)<<3)|(unsigned(e)<<4)|(unsigned(so&&w)<<5)|(unsigned(so)<<6)|(unsigned(so&&e)<<7);
}
__device__ __forceinline__ bool active_native(Shared&s,int tx,int ty){
 const int nx=f3(tx),ny=f3(ty);
 // Only cells in nonempty destination tiles are queried. Original Tile48
 // marks these on *any* neighbor rim difference, regardless of rim population.
 for(int i=0;i<int(cap);i++)if(s.changed[i]){
   unsigned k=s.keys[i];int dx=nx-f3(xof(k)),dy=ny-f3(yof(k));
   if(dx<-1||dx>1||dy<-1||dy>1)continue;
   if(dx==0&&dy==0)return true;
   int bb=(dy+1)*3+dx+1;if(bb>4)--bb;if(s.changed[i]&(1u<<bb))return true;
 }
 return false;
}
__device__ void evolve(Shared& s,int w,const golx::cuda::GpuSoupCompactHeader&h,const uint64_t*src,int limit,golx::cuda::GpuSparse48Snapshot*o){
 const unsigned tid=threadIdx.x,lane=tid&31,warp=tid>>5;
 const int y0=h.min_y,nr=h.max_y-y0+1,g0=h.gen;
 if(!tid){s.bad=0;s.done=0;o->kind=0;}s.keys[tid]=s.used[tid]=s.wanted[tid]=s.changed[tid]=0;
 for(int r=0;r<16;r++){s.plane[0][tid][r]=0;s.plane[1][tid][r]=0;}
 __syncthreads();
 if(nr<=0||g0<2||g0>limit-8||h.peeled_cnt)return;
 // Input origin matches native load_64x64/128x128/256x256, including absolute
 // Tile48 seams. Header rows can be cropped; never shift y0 to the origin.
 for(int a=tid;a<nr*w*4;a+=threads){int t=a%(w*4),y=y0+a/(w*4),j=(y-y0)*w+t/4,sh=16*(t&3);
   unsigned v=(unsigned(src[j]>>sh)&65535u)|(unsigned(src[j+nr*w]>>sh)<<16);
   if(v){int k=locate<true>(s,t,y/16);if(k>=0){s.plane[0][k][y&15]=v;atomicOr(s.used+k,1u);}}}
 __syncthreads(); if(s.bad)return;
 int ping=0,at=g0,nstep=0;
 const int first=g0<512?512:((g0+128)&~127),soft=max(512,g0+48);
 while(at<=limit-8 && nstep<128){
   if(!tid){s.n=0;s.pop=0;s.any_diff=0;}
   s.wanted[tid]=0;s.changed[tid]=0; __syncthreads();
   if(s.used[tid]){unsigned k=s.keys[tid];int x=xof(k),y=yof(k);
     for(int yy=-1;yy<=1;yy++)for(int xx=-1;xx<=1;xx++){
       int i=locate<true>(s,x+xx,y+yy);if(i>=0)atomicOr(s.wanted+i,1u);
     }}
   __syncthreads(); if(s.bad)return;
   if(s.wanted[tid]){int i=atomicAdd(&s.n,1);s.list[i]=tid;}
   __syncthreads();
   for(int k=warp;k<s.n;k+=threads/32){const int i=s.list[k];unsigned name=s.keys[i];const int x=xof(name),y=yof(name);
     // Only nine hash lookups per tile; share the result among its 32 rows.
     int nb=-1;if(lane<9)nb=locate<false>(s,x+int(lane%3)-1,y+int(lane/3)-1);
     const int j=(lane<8?0:lane<24?1:2)*3,ry=(int(lane)+8)&15;
     int l=__shfl_sync(full,nb,j),m=__shfl_sync(full,nb,j+1),r=__shfl_sync(full,nb,j+2);
     unsigned a=(plane_row(s,ping,l,ry)>>8)|(plane_row(s,ping,m,ry)<<8)|(plane_row(s,ping,r,ry)<<24);
     unsigned base=(a>>8)&65535u,old=s.plane[ping][i][ry]>>16,dd=0,last=0;
     #pragma unroll
     for(int hgen=1;hgen<=8;hgen++){
       unsigned n=__shfl_up_sync(full,a,1),b=__shfl_down_sync(full,a,1),z;
       if(lane==0)n=0;if(lane==31)b=0;detail::center_orbit_columns<1>(&n,&a,&b,&z,1u);
       a=z;unsigned center=(a>>8)&65535u;dd|=center^(hgen&1?old:base);if(hgen==7)last=center;
     }
     unsigned p=(a>>8)&65535u,physical=unsigned(lane-8)<16u;
     unsigned cu=physical?p:0,any=physical?(p|last):0;
     unsigned d=physical?dirbits(dd,x-f3(x)*3,(y-f3(y)*3)*16+ry):0;
     if(physical)s.plane[ping^1][i][ry]=p|(last<<16);
     int pop=__popc(cu);
     #pragma unroll
     for(int j=16;j;j>>=1){d|=__shfl_xor_sync(full,d,j);any|=__shfl_xor_sync(full,any,j);pop+=__shfl_xor_sync(full,pop,j);}
     if(!lane){s.changed[i]=d;s.used[i]=!!any;if(d)atomicOr(&s.any_diff,1);if(pop)atomicAdd(&s.pop,pop);}
   }
   __syncthreads(); ping^=1;at+=8;++nstep;
   if(!tid){s.hg[(nstep-1)&31]=s.pop;
     s.done=!s.any_diff||!s.pop?1:(at>=limit?2:(at>=first?4:(at>=soft&&periodic(s.hg,nstep)?3:0)));
     s.offset=0;
   }
   __syncthreads();if(!s.done)continue;
   if(s.pop>int(golx::cuda::GpuSparse48Snapshot::capacity))return;
   unsigned out=0;int tx=0,ty=0;bool active=false;
   if(s.used[tid]){unsigned k=s.keys[tid];tx=xof(k);ty=yof(k);
     if(tx<=-1024||tx>=1023||ty<=-1024||ty>=1023)atomicExch(&s.bad,1);
     active=active_native(s,tx,ty);
     for(int r=0;r<16;r++)out+=__popc(s.plane[ping][tid][r]&65535u);
   }
   __syncthreads();if(s.bad)return;
   if(out){unsigned off=atomicAdd(&s.offset,out);
     for(int y=0;y<16;y++){unsigned r=s.plane[ping][tid][y]&65535u;while(r){int x=__ffs(r)-1;r&=r-1;
       o->cell[off++]=unsigned(tx*16+x+16384)|(unsigned(ty*16+y+16384)<<15)|(unsigned(active)<<30);
     }}}
   __syncthreads();if(!tid&&s.offset==s.pop){o->n=s.pop;o->at=at;o->kind=s.done;}return;
 }
}
// A short gather prevents admitting an entire thread block per common terminal.
// Saturation leaves the original unchecked headers available to the native path.
__global__ void gather(BatchCounters*c,const GpuSoupCompactHeader*a,const GpuSoupCompactHeader*b,
 const GpuSoupCompactHeader*d,unsigned*jobs,unsigned capjobs){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x; unsigned total=c->n_a_items+c->n_b_items+c->n_b2_items;
 for(;i<total;i+=gridDim.x*blockDim.x){const unsigned g=i<c->n_a_items?0u:i<c->n_a_items+c->n_b_items?1u:2u;
 unsigned j=g==0?i:g==1?i-c->n_a_items:i-c->n_a_items-c->n_b_items;const auto&h=(g==0?a:g==1?b:d)[j];
 unsigned flags=g==0?GPU_SOUP_PROMOTE_CPU_64:g==1?GPU_SOUP_PROMOTE_CPU_128:GPU_SOUP_PROMOTE_CPU_256;
 if(!(h.flags&flags)||(h.flags&GPU_SOUP_PERIODIC_GT2)||h.peeled_cnt||h.max_y<h.min_y)continue;
 unsigned ix=atomicAdd(&c->n_sparse48,1u);if(ix<capjobs)jobs[ix]=(g<<29)|j;
 }}
__global__ __launch_bounds__(threads) void run(GpuSoupCompactHeader*a,GpuSoupCompactHeader*b,GpuSoupCompactHeader*d,
 const uint64_t*ap,const uint64_t*bp,const uint64_t*dp,unsigned*jobs,const unsigned*count,unsigned capjobs,
 int limit,GpuSparse48Snapshot*o){
 __shared__ Shared s;const unsigned tid=threadIdx.x;
 const unsigned n=min(*count,capjobs);
 for(unsigned j=blockIdx.x;j<n;j+=gridDim.x){
   unsigned k=jobs[j],g=k>>29,ix=k&0x1fffffffu;auto&h=(g==0?a:g==1?b:d)[ix];
   const int w=1<<g;const uint64_t*p=(g==0?ap:g==1?bp:dp)+size_t(h.payload_off)*w;
   evolve(s,w,h,p,limit,o+j); __syncthreads();
   if(!tid&&o[j].kind){h.flags|=GPU_SOUP_SPARSE48_SNAPSHOT;h.peeled_off=j;}
   __syncthreads();
 }}
} // namespace sparse48
