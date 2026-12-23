"""Unscored only. Relink the already qualified d48f1c actual AVX/device observer
with a fixed legal native-spare cadence. Does not modify any release code, input,
GPU kernel, quota or scoring binary. Requires existing same-runtime objects.
python fixed_schedule.py MIXED_DIR PROBE_DIR JOINT JOINT_BUILD OUTPUT --device NVCC
MX_Q1/MX_Q2/MX_QTAIL: actual queued, independent native pump quanta to attempt
on first/second/remaining ASSISTED calls; default 3 each; all other ordinary
accepted or failed groups use the same physical kernel, wire format and wrapper.
"""
from pathlib import Path
import sys,subprocess,re,shlex,shutil
M,P,C,B,O=map(lambda x:Path(x).resolve(),sys.argv[1:6]);O.mkdir(parents=True,exist_ok=True)
p=M/'faults.cpp';s=p.read_text();q='return with_fault(a,n,r24_real_pool_assist(p,a,n,bound,fn,cookie));';assert s.count(q)==1
s=s.replace(q,'''static thread_local unsigned seq=0;++seq;
    const char* k=(seq==1?"MX_Q1":seq==2?"MX_Q2":"MX_QTAIL");
    const char* v=std::getenv(k); const int budget=v?std::atoi(v):3;
    if(budget<0||budget>16384)std::abort();int used=0;
    if(fn)for(int j=0;j<budget;j++){if(!fn(cookie))break;++used;}
    std::fprintf(stderr,"MXQ_ASSIST seq=%u requested=%d served=%d real_gpu_jobs=%d\\n",seq,budget,used,n);
    return with_fault(a,n,r24_real_pool_call(p,a,n,bound));''')
(O/'fixed-faults.cpp').write_text(s)
x=(B/'CMakeFiles/golx_lib.dir/flags.make').read_text();cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+k+r' = ?(.*)$',x,re.M))else [] for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
l=[x for x in shlex.split((B/'CMakeFiles/golx.dir/link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
subprocess.run([l[0],'-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(C/'include'),'-I'+str(C/'src/cuda/resident24'),*cfg,'-ffunction-sections','-fdata-sections','-c',str(O/'fixed-faults.cpp'),'-o',str(O/'faults.o')],cwd=B,check=True)
i=next(i for i,v in enumerate(l) if 'src/cli/main.cpp.o' in v);l[i:i+1]=list(map(str,(M/'load.o',P/'probe.o',M/'provider.o',M/'pfx.o',M/'pool.o',O/'faults.o')));l[l.index('-o')+1]=str(O/'forced')
nv=sys.argv[sys.argv.index('--device')+1];kit=Path(shutil.which(nv)or nv).resolve().parent.parent
l+=['-Wl,--gc-sections']+['-L'+str(t)for t in (kit/'lib64',kit/'lib',kit/'targets/x86_64-linux/lib')if t.is_dir()]+['-lcudart','-ldl','-pthread']
subprocess.run(l,cwd=B,check=True);print('MXQ: deterministic host ownership cadence + original real device and current observer linked; diagnostics only.')
