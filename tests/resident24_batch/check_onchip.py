"""Run the original independent CUDA vs native AVX and 405 synthetic+2 cap tests on this revised GPU compute path.
Usage: python check_onchip.py CANDIDATE_TREE NATIVE_REF_TREE DIR_WITH_ORIGINAL_RESIDENT24_ORACLE OUT handoff.gz [nvcc] [--compile-only]
Original oracle tests live in tests/resident24 of the diagnostic patch gol-soup-resident24-oracle.patch.
Native_REF_TREE should own a prior regular build or build-cpu. No real checkout is modified.
"""
from pathlib import Path
import shutil,sys,subprocess
cand=Path(sys.argv[1]).resolve();tree=Path(sys.argv[2]).resolve();parent=Path(sys.argv[3]).resolve();out=Path(sys.argv[4]).resolve()
out.mkdir(exist_ok=True,parents=True);src=out/'src';src.mkdir(exist_ok=True);nvcc=sys.argv[6] if len(sys.argv)>6 else 'nvcc';compile_only='--compile-only' in sys.argv[7:]
for f in ('check_actual_gpu.py','replay.cpp'):shutil.copyfile(parent/f,src/f)
for f in ('device_wave_compare.cu','test_resident.cu'):
    txt=(parent/f).read_text();assert '#include "resident_wave.cu"' in txt;(src/f).write_text(txt.replace('#include "resident_wave.cu"','#include "oracle_onchip.cuh"'))
for f in ('state24.hpp','resident_wave.cuh','control24.hpp','order24.hpp','onchip24.cuh'):
    shutil.copyfile(cand/'src/cuda/resident24'/f,src/f)
oracle=Path(__file__).with_name('oracle_onchip.cuh').read_text()
if '--planes' in sys.argv or '--order' in sys.argv:
    oracle=oracle.replace('Work*,int n','Work*w,int n').replace('onchip_span(states[i],ex,bound,&stop);','onchip_span<true>(states[i],ex,bound,&stop,w+i);')
    if '--order' in sys.argv:oracle=oracle.replace('onchip_span<true>', 'onchip_span<true,true>')
if '--wake' in sys.argv:
    if 'w+i);' in oracle:oracle=oracle.replace('w+i);','w+i,true);')
    else:oracle=oracle.replace('Work*,int n','Work*w,int n').replace('onchip_span(states[i],ex,bound,&stop);','onchip_span(states[i],ex,bound,&stop,w+i,true);')
(src/'oracle_onchip.cuh').write_text(oracle)
kit=Path(shutil.which(nvcc) or nvcc).resolve().parent.parent; ld=['-L'+str(x) for x in (kit/'lib64',kit/'lib',kit/'targets/x86_64-linux/lib') if x.exists()]
exe=out/'synthetic';subprocess.run([nvcc,*ld,'-O3','-std=c++17','-arch=sm_75',src/'test_resident.cu','-o',exe],check=True)
if not compile_only:subprocess.run([exe],check=True)
subprocess.run([sys.executable,src/'check_actual_gpu.py',tree,out/'real',sys.argv[5],nvcc]+(['--compile-only'] if compile_only else []),check=True)
