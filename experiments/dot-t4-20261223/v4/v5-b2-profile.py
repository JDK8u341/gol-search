"""UNSCORED B2 B3/S23 word-mask spectrum and CTA-clock diagnostic only.
python /path/gol-v5-b2-profile.py DISPOSABLE_V4B_TREE
Run one unchanged full G1, preserving the original flags, except GOLX_B2_DIAG=1
to print the counter record. Data: real B2 pairs, not post-B2 handoff snapshots.
The standalone diagnostic may perturb execution; never benchmark this binary.
"""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'src/cuda/soup_cuda.cu';s=p.read_text()
assert '#include <cstdio>' not in s or 'GOLX_B2_DIAG' not in s
s='#include <cstdio>\n'+s
a=s.index('template <GpuRuleTier Tier>\n__global__ __launch_bounds__(256, 3) void stage_b2_256_kernel')
b=s.index('// Stage B3-GPU:',a);front,body,tail=s[:a],s[a:b],s[b:]
front+='__device__ unsigned long long v5_b2_counters[24];\n'
def put(anchor,value,n=1):
 global body
 assert body.count(anchor)==n,(anchor[:64],body.count(anchor));body=body.replace(anchor,value)
put('if (total_b2 == 0u) return;', '''if (total_b2 == 0u) return;
    // Only lane zero writes its warp's histogram; independent bins avoid per-pair atomics.
    __shared__ unsigned v5_hist[8][16]; __shared__ unsigned long long v5_t[8];
    unsigned long long v5_mark=0,v5_start=0;
    if constexpr(Tier==GpuRuleTier::B3S23Fast){
        if(tid<128)v5_hist[tid>>4][tid&15]=0;if(tid<8)v5_t[tid]=0;__syncthreads();
        if(!tid)v5_start=clock64();
    }''')
put('const uint32_t evolve = steps_since_peel == 0 ? 255u : awake_cols;', '''const uint32_t evolve = steps_since_peel == 0 ? 255u : awake_cols;
            if constexpr(Tier==GpuRuleTier::B3S23Fast){
                if(lane==0){unsigned pc=__popc(evolve);v5_hist[warp_id][pc]++;
                    if(pc==2)v5_hist[warp_id][(evolve&(evolve>>1))?9:10]++;
                    if(steps_since_peel==0)v5_hist[warp_id][11]++;
                }
                if(!tid){v5_mark=clock64();v5_t[7]++;}
            }''')
key='const int fslot = (steps_in_b2 >> 1) & 1;'
put(key,'''if constexpr(Tier==GpuRuleTier::B3S23Fast)if(!tid){auto now=clock64();v5_t[0]+=now-v5_mark;v5_mark=now;}
            '''+key)
key='uint32_t warp_bits = 0u;'
put(key,'''if constexpr(Tier==GpuRuleTier::B3S23Fast){unsigned changed=__ballot_sync(0xffffffffu,diff2!=0u);
                if(!lane&&evolve){v5_hist[warp_id][12]+=__popc(changed);
                    v5_hist[warp_id][13]+=32;v5_hist[warp_id][14]+=(changed==0);
                    v5_hist[warp_id][15]++;}}
            '''+key)
key='if (border_256 || p2_eq || empty_256) {'
put(key,'''if constexpr(Tier==GpuRuleTier::B3S23Fast)if(!tid){auto now=clock64();v5_t[1]+=now-v5_mark;v5_mark=now;}
            '''+key)
key='// Deterministic Multi-Ship Sound Rim Peeling every 8 gens'
put(key,'''if constexpr(Tier==GpuRuleTier::B3S23Fast)if(!tid){auto now=clock64();v5_t[2]+=now-v5_mark;v5_mark=now;}
            '''+key)
key='// If periodic cycle detected, seek the minimum-population phase over one period'
put(key,'''if constexpr(Tier==GpuRuleTier::B3S23Fast)if(!tid){auto now=clock64();v5_t[3]+=now-v5_mark;v5_mark=now;}
            '''+key)
key='        }\n\n        // Verify peeled ship rays if loop ended via limit_gen'
put(key,'''            if constexpr(Tier==GpuRuleTier::B3S23Fast)if(!tid){auto now=clock64();v5_t[4]+=now-v5_mark;}
'''+key)
key='        if (b2_idx >= total_b2) break;'
put(key,key+'''\n        if constexpr(Tier==GpuRuleTier::B3S23Fast)if(!tid)++v5_t[5];''')
i=body.rindex('\n}\n');body=body[:i]+'''
    if constexpr(Tier==GpuRuleTier::B3S23Fast){
        if(!tid)v5_t[6]=clock64()-v5_start;__syncthreads();
        if(tid<16){unsigned long long sum=0;for(int w=0;w<8;++w)sum+=v5_hist[w][tid];atomicAdd(v5_b2_counters+tid,sum);}
        if(tid<8)atomicAdd(v5_b2_counters+16+tid,v5_t[tid]);
    }
'''+body[i:]
s=front+body+tail
a=s.index('bool eval_soups_pipeline_view_cuda(');b=s.index('    const uint32_t default_batch =',a)
s=s[:b]+'''    struct V5DumpB2 {
        ~V5DumpB2(){if(!std::getenv("GOLX_B2_DIAG"))return;unsigned long long z[24]{};
            auto er=cudaMemcpyFromSymbol(z,v5_b2_counters,sizeof(z));
            if(er!=cudaSuccess){std::fprintf(stderr,"GOLX_B2_DIAG ERROR: %s\\n",cudaGetErrorString(er));return;}
            std::fprintf(stderr,"GOLX_B2_DIAG warp_pairs_by_word_pop=:");
            for(int i=0;i<9;++i)std::fprintf(stderr,"%s%llu",i?",":"",z[i]);
            std::fprintf(stderr," adjacent2=%llu split2=%llu forced_warps=%llu changed_active_rows=%llu active_rows=%llu allquiet_active_warp=%llu active_warps=%llu cta_ticks_eval=%llu wakeflags=%llu ray=%llu peel=%llu period=%llu soups=%llu total_ticks=%llu pairs=%llu\\n",
                z[9],z[10],z[11],z[12],z[13],z[14],z[15],z[16],z[17],z[18],z[19],z[20],z[21],z[22],z[23]);}
    } v5_dump_b2;
'''+s[b:]
p.write_text(s)
