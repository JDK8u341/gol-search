"""Build independent 8-generation cone comparison with the repository's original compiled rule implementation."""
from pathlib import Path
import os,re,shlex,subprocess,sys
tr=Path(__file__).resolve().parents[2];b=Path(sys.argv[1]).resolve();exe=Path(sys.argv[2]).resolve()
cfg=(b/'CMakeFiles/golx_lib.dir/flags.make').read_text()
flags=sum((shlex.split(m[1]) if (m:=re.search('^'+k+r' = ?(.*)$',cfg,re.M)) else [] for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
flags=['-I'+str(tr/'include'),*flags]
l=[x for x in shlex.split((b/'CMakeFiles/golx.dir/link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
ix=next(i for i,x in enumerate(l) if 'src/cli/main.cpp.o' in x)
l[ix:ix+1]=[*flags,str(tr/'tests/orbit48/check.cpp')];l[l.index('-o')+1]=str(exe)
subprocess.run(l,cwd=b,check=True)
e=dict(os.environ);e.pop('GOLX_EXPERIMENTAL_OR48',None);subprocess.run([exe],env=e,check=True)
