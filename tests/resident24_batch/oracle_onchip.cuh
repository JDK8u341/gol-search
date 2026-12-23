#pragma once
#include "resident_wave.cuh"
#include "onchip24.cuh"
// Used only with the independent native/synthetic diagnostic harnesses. Stops
// only at empty/capacity, so control does not gate a synthetic multiwave case.
namespace r24 {
struct OracleExec {Control c;Track tracks[track_cap];int ntracks;};
struct OraclePause {int rounds;Gate why;bool post;};
extern "C" __global__ void r24_test_advance(State<cap>*states,Work*,int n,int bound,int*done){
    int i=blockIdx.x;if(i>=n)return;
    __shared__ OracleExec ex;__shared__ OraclePause stop;
    if(!threadIdx.x){ex.c=Control{};ex.c.limit=ex.c.check=ex.c.force=INT_MAX;ex.ntracks=0;}
    __syncthreads();onchip_span(states[i],ex,bound,&stop);
    if(!threadIdx.x)done[i]=stop.rounds;
}
}
