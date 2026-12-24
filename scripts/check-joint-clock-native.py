#!/usr/bin/env python3
"""Generate public unseen G1 states, checking both genuine width routes against independent per-soup maps.

Usage: python3 scripts/check-joint-clock-native.py /path/to/cpu-build
Patches only a temporary test translation unit; nothing is added to the measured executable.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('build',type=Path)
p.add_argument('--cxx',default=os.getenv('CXX','c++'))
a=p.parse_args()
r=Path(__file__).resolve().parents[1]; lib=a.build.resolve()/'libgolx_lib.a'
if not lib.is_file():p.error('CPU-only golx_lib build missing')
# These hashes bind the full independently evolved and classified public
# per-soup maps, not the repository's historical, phase-dependent outputs.
truth={94684:'1e1e80884c5cbb87e3223b916158523c6e5420913fa459a9f089faca4e06470d',
       78710:'c849aaa9d1b9b8a4003317d6e0e221fa5e5b20e113c67337404e6974cbbcfd7a'}
with TemporaryDirectory() as td:
    t=Path(td);src=t/'check.cpp';exe=t/'check'
    code=(r/'src/engines/soup_engine.cpp').read_text()
    tag='    void finish_stage_b_grid24(FastSparseGrid24& g, bool already_extracted = false) {'
    if code.count(tag)!=1:raise RuntimeError('native finish locator changed')
    code=code.replace(tag,tag+' ++clock_finished;clock_at=g.total_gen();clock_peeled=int(g.peeled_gliders.size());')
    src.write_text('#include <set>\n#include <map>\nstatic thread_local int clock_finished,clock_at,clock_peeled;\n'
        +code+'\n#include "'+str(r/'tests/joint-clock/native_routes.inc')+'"\n')
    subprocess.run([a.cxx,'-O1','-std=c++20','-pthread','-I'+str(r/'include'),'-I'+str(r/'src/engines'),
                    str(src),str(lib),'-o',str(exe)],check=True)
    out=subprocess.run([str(exe)],capture_output=True,text=True,check=True)
    seen=set()
    for line in out.stdout.splitlines():
        fields=line.split()
        if len(fields)<7 or fields[0]!='R' or (len(fields)-7)%2:raise RuntimeError('native route record invalid')
        sid,width,g,stop,peeled,total=map(int,fields[1:7]); key=(sid,width)
        h={k:int(v)for k,v in zip(fields[7::2],fields[8::2])}
        if key in seen or sid not in truth or sum(h.values())!=total:raise RuntimeError('invalid source totals')
        digest=hashlib.sha256(json.dumps(h,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if digest!=truth[sid]:raise RuntimeError('full native per-soup census differs from independent literal digest')
        seen.add(key);print('CLOCK_NATIVE',sid,width,g,stop,'peeled',peeled,'objects',total,'full_per_soup',digest)
    if seen!={(s,n)for s in truth for n in (128,256)}:raise RuntimeError('native route did not execute')
