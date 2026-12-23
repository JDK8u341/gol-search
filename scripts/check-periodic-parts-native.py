#!/usr/bin/env python3
"""Check the real worker's two interning orders and both bulk/sample census paths."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('build',type=Path,help='CPU-only CMake tree containing libgolx_lib.a')
p.add_argument('--cxx',default=os.getenv('CXX','c++'));a=p.parse_args()
r=Path(__file__).resolve().parents[1];lib=a.build.resolve()/'libgolx_lib.a'
if not lib.is_file():p.error('build the CPU-only golx_lib target first')
with TemporaryDirectory() as tmp:
    t=Path(tmp);src=t/'check.cpp';exe=t/'check'
    # Count the real termination invocation; query no private byte buffers.
    # This disposable test TU is not the release or timed executable.
    worker=(r/'src/engines/soup_engine.cpp').read_text()
    label='    void finish_stage_b_grid24(FastSparseGrid24& g, bool already_extracted = false) {'
    assert worker.count(label)==1
    worker=worker.replace(label,label+' ++p3_test_finishes; p3_test_generation=g.total_gen(); p3_test_peeled=int(g.peeled_gliders.size());')
    src.write_text('static thread_local int p3_test_finishes=0,p3_test_generation=-1,p3_test_peeled=-1;\n'+worker+'\n#include "'+str(r/'tests/periodic-parts/native_worker.inc')+'"\n')
    subprocess.run([a.cxx,'-std=c++20','-O1','-pthread','-I'+str(r/'include'),'-I'+str(r/'src/engines'),str(src),str(lib),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
