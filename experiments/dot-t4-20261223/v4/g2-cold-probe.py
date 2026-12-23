"""Unscored Colab T4-only diagnostic for the CUDA startup floor. No timing or source
changes to the benchmark; each row starts a new process and creates its own context.
Usage: python gol-v4-g2-cold-probe.py DIAGNOSTIC_DIR
"""
from pathlib import Path
import json, os, random, shutil, statistics, subprocess, sys, time
out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=True)
gpu=subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
if not any('T4' in q for q in gpu.splitlines()): raise SystemExit(f'Tesla T4 required; found {gpu!r}')
src=out/'cold.cu';exe=out/'cold'
src.write_text(r'''
#include <cuda_runtime.h>
#include <cuda.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
typedef std::chrono::steady_clock Clock;
__global__ void setval(unsigned *a){*a=42;}
#define DRIVER(f) do{CUresult e=(f); if(e!=CUDA_SUCCESS){std::fprintf(stderr,"driver %d %s\n",(int)e,#f);return 2;}}while(0)
#define RUNTIME(f) do{cudaError_t e=(f);if(e!=cudaSuccess){std::fprintf(stderr,"runtime %s %s\n",cudaGetErrorString(e),#f);return 2;}}while(0)
int main(int argc,char **argv){
  bool split=argc>1&&std::strcmp(argv[1],"driver")==0;
  double marks[12];const char*labels[12];int nm=0;
  auto last=Clock::now();auto stamp=[&](const char*label){auto now=Clock::now();labels[nm]=label;marks[nm++]=std::chrono::duration<double,std::milli>(now-last).count();last=now;};
  CUcontext ctx;CUdevice dev=0;
  if(split){
    DRIVER(cuInit(0));stamp("cuInit");DRIVER(cuDeviceGet(&dev,0));stamp("cuDeviceGet");
    DRIVER(cuDevicePrimaryCtxRetain(&ctx,dev));stamp("cuDevicePrimaryCtxRetain");
    DRIVER(cuCtxSetCurrent(ctx));stamp("cuCtxSetCurrent");
  }
  int n=0;RUNTIME(cudaGetDeviceCount(&n));stamp("cudaGetDeviceCount");if(!n)return 3;
  unsigned *a=nullptr;RUNTIME(cudaMalloc(&a,sizeof(unsigned)));stamp("cudaMalloc");
  setval<<<1,1>>>(a);RUNTIME(cudaGetLastError());stamp("firstLaunch");
  RUNTIME(cudaDeviceSynchronize());stamp("firstSync");
  unsigned v=0;RUNTIME(cudaMemcpy(&v,a,sizeof(v),cudaMemcpyDeviceToHost));stamp("resultCopy");
  if(v!=42)return 3;RUNTIME(cudaFree(a));
  if(split)DRIVER(cuDevicePrimaryCtxRelease(dev));
  for(int i=0;i<nm;++i)std::printf("%s %.9f\n",labels[i],marks[i]);
  return 0;
}
''')
nvcc=shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'
subprocess.run([nvcc,'-O3','-arch=sm_75',src,'-lcuda','-o',exe],check=True)
env0=dict(os.environ)
names=['CUDA_FORCE_PRELOAD_LIBRARIES','CUDA_MODULE_LOADING','CUDA_MODULE_DATA_LOADING','CUDA_DEVICE_MAX_CONNECTIONS']
print('actual inherited', {k:env0.get(k,'<unset>') for k in names},flush=True)
# Use explicit common connection count for two active streams. No system setting is
# changed; these process-local variations only diagnose initialization, not targets.
configs={'inherited':{},'explicit-lazy2':{'CUDA_FORCE_PRELOAD_LIBRARIES':'0','CUDA_MODULE_LOADING':'LAZY','CUDA_MODULE_DATA_LOADING':'LAZY','CUDA_DEVICE_MAX_CONNECTIONS':'2'}}
raw=[]
for r in range(5):
 order=[(mode,env) for mode in ('runtime','driver') for env in configs];random.Random(401+r).shuffle(order)
 for mode,k in order:
  t=time.perf_counter();v=subprocess.run([exe,mode],capture_output=True,text=True,check=True,env=env0|configs[k]);wall=(time.perf_counter()-t)*1000
  marks={a:float(b) for a,b in [line.split() for line in v.stdout.splitlines()]};marks['throughFirstSync']=sum(ms for key,ms in marks.items() if key!='resultCopy');raw.append({'round':r,'mode':mode,'config':k,'process_wall_ms':wall,'stage_ms':marks})
summary={}
for mode in ('runtime','driver'):
 for conf in configs:
  runs=[q['stage_ms'] for q in raw if q['mode']==mode and q['config']==conf]
  summary[mode+'/'+conf]={k:round(statistics.median(q[k] for q in runs),4) for k in runs[0]}
for k,v in summary.items():print(k,json.dumps(v,sort_keys=True),flush=True)
(out/'cold-split.json').write_text(json.dumps({'device':gpu,'inherited':{k:env0.get(k) for k in names},'sequential_fresh_process_raw':raw,'summary_median_ms':summary},indent=2))
