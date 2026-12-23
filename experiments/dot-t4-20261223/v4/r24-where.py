"""Unscored clock sampling: count cycles only on CTA thread 0; do not mix with speed timings.
Run once on the V3 tree on the T4, as a disposable build, on a full G1 or true 38 replay.
GOLX_R24_CLOCKS=1 emits aggregated ticks/group; normal scored build must be rebuilt without this script.
"""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'src/cuda/resident24'
f=p/'onchip24.cuh';s=f.read_text()
def rep(a,b):
 global s
 assert s.count(a)==1,a[:60];s=s.replace(a,b)
rep('struct Onchip {','__device__ unsigned long long v4_clock_totals[10];\nstruct Onchip {\n    unsigned long long ticks[10];')
rep('if(!tid){s.nn=s.ne=0;', 'unsigned long long tm=0;if(!tid){tm=clock64();s.nn=s.ne=0;')
rep('if(s.na>workcap)s.overflow=true;}', 'if(s.na>workcap)s.overflow=true;s.ticks[0]+=clock64()-tm;tm=clock64();}')
rep('if(!tid)for(int j=0;j<s.na;++j)if(s.eligible[j])s.ev[s.ne++]=s.q[s.side][j];','if(!tid){s.ticks[1]+=clock64()-tm;tm=clock64();for(int j=0;j<s.na;++j)if(s.eligible[j])s.ev[s.ne++]=s.q[s.side][j];s.ticks[2]+=clock64()-tm;tm=clock64();}')
rep('if(!tid){u8 f=0;for(int j=0;', 'if(!tid){s.ticks[3]+=clock64()-tm;tm=clock64();u8 f=0;for(int j=0;')
rep('s.na=s.nn;s.side^=1;}', 's.ticks[8]+=s.ne;s.ticks[9]+=s.nt;s.na=s.nn;s.side^=1;s.ticks[4]+=clock64()-tm;}')
rep('if(!tid){s.nt=g.nt;', 'unsigned long long all=0,ct=0;if(!tid){all=clock64();for(int j=0;j<10;++j)s.ticks[j]=0;s.nt=g.nt;')
rep('if(!tid){if(s.overflow)s.why', 'if(!tid){ct=clock64();if(s.overflow)s.why')
rep('s.why=pre(readview(s,g.t),s.c);}}', 's.why=pre(readview(s,g.t),s.c);}s.ticks[5]+=clock64()-ct;}')
rep('if(!tid){out->rounds=s.rounds;', 'if(!tid){s.ticks[6]=clock64()-all;s.ticks[7]=s.rounds;for(int j=0;j<10;++j)atomicAdd(&v4_clock_totals[j],s.ticks[j]);out->rounds=s.rounds;')
f.write_text(s)
f=p/'pool24.cu';s=f.read_text()
rep('~Pool(){if(stats&&calls)', '''~Pool(){if(std::getenv("GOLX_R24_CLOCKS")&&calls){unsigned long long a[10]{};if(cudaMemcpyFromSymbol(a,v4_clock_totals,sizeof(a))==cudaSuccess){
      std::fprintf(stderr,"R24_CLOCKS cumulative across callers: wake=%llu halo=%llu select=%llu eval=%llu commit=%llu control=%llu span=%llu waves=%llu tiles=%llu nt=%llu\\n",a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9]);}}if(stats&&calls)''')
f.write_text(s)
