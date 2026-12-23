#!/usr/bin/env python3
"""Run the native ash/ray cache gate against a literal unbounded Life witness."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("build",type=Path,help="CMake CPU-only build directory containing libgolx_lib.a")
p.add_argument("--cxx",default=os.getenv("CXX","c++"))
p.add_argument("--procedural", action="store_true",help="also regenerate and verify the real 71162 soup, without captures")
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
lib=a.build.resolve()/"libgolx_lib.a"
if not lib.is_file():
    p.error("first build the project's CPU-only golx_lib target")
with TemporaryDirectory() as td:
    tmp=Path(td); wrapper=tmp/"native.cpp"; exe=tmp/"native"
    engine=root/"src/engines/soup_engine.cpp"; check=root/"tests/ash-motion/native-envelope.inc"
    wrapper.write_text(f'#include "{engine.as_posix()}"\n#include "{check.as_posix()}"\n')
    subprocess.run([a.cxx,"-std=c++20","-O1","-pthread",f"-I{root/'include'}",
                    str(wrapper),str(lib),"-o",str(exe)],check=True)
    subprocess.run([str(exe)] + (["procedural"] if a.procedural else []),check=True)
