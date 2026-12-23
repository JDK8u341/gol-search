from pathlib import Path
import sys,subprocess,os,bisect,struct,collections,re,time,shutil
work=Path('/content/golx_t4_benchmark');logs=work/'reports'; root=Path(__file__).resolve().parent
sys.path.insert(0,str(work/'repo'/'scripts'))
from compare_revisions import cases
def run(cmd, **kwargs): return subprocess.run(list(map(str,cmd)),check=True,**kwargs)
def store(cmd,name,env=None):
    with (logs/name).open('w') as f:
        r=run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
def symbol_table(binary):
    syms=[]
    for l in subprocess.check_output(['nm','-SnC',binary],text=True).splitlines():
        m=re.match(r'([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+[tTwW]\s+(.+)',l)
        if m:syms.append((int(m[1],16),int(m[2],16),m[3]))
    syms.sort()
    return syms
def native_host_profile():
    sample=root/'pcsample.so'
    run(['gcc','-O2','-shared','-fPIC',root/'profile_cpu.c','-o',sample,'-ldl'])
    exe=work/'initial'/'build'/'golx'; syms=symbol_table(exe); addresses=[s[0] for s in syms]
    for name,cmd in cases(False,logs):
        stamp=name.split('_',1)[0]; raw=logs/(stamp+'-host.pcs')
        env=dict(os.environ,GOLX_SAMPLE_PATH=str(raw),LD_PRELOAD=str(sample))
        store([exe,*cmd,'--backend','gpu','--threads','2','--json',logs/(stamp+'-host.json')],stamp+'-host.log',env=env)
        samples=[p[0] for p in struct.iter_unpack('Q',raw.read_bytes())]
        where=collections.Counter()
        for p in samples:
            i=bisect.bisect_right(addresses,p)-1
            where[syms[i][2] if i>=0 and p<syms[i][0]+syms[i][1] else '[outside main binary]']+=1
        out='\n'.join(f'{n}/{len(samples)} {s}' for s,n in where.most_common(40))+'\n'
        (logs/(stamp+'-host.txt')).write_text(out)
        print(stamp,' HOST', '\n'.join(line[:230] for line in out.splitlines()[:6]),flush=True)
def candidate_build():
    cand=work/'candidate'; base=work/'initial'; binbase=work/'initial_reference'/'build'
    binbase.mkdir(exist_ok=True,parents=True)
    if not (binbase/'golx').is_file(): shutil.copy2(base/'build'/'golx',binbase/'golx')
    assert subprocess.check_output(['git','-C',str(base),'rev-parse','--short','HEAD'],text=True).strip()=='e031d0f'
    # Preserve baseline binary; use the original build dir incrementally, exposing candidate through a symlink.
    for patch in [root/n for n in ['gol-soup-v3.patch','gol-gun-v1.patch','gol-gun-host-v1.patch']]:
        run(['git','-C',base,'apply','--check',patch]);run(['git','-C',base,'apply',patch]); print('APPLIED',patch.name,flush=True)
    store(['cmake','--build',base/'build','--target','golx','-j2'],'candidate-build.log')
    if not cand.exists(): cand.symlink_to(base,target_is_directory=True)
    print('CANDIDATE BUILT',flush=True)
def trials():
    exe=work/'initial'/'scripts'/'compare_revisions.py'
    cmd=[sys.executable,'-u',exe,'--before',work/'old'/'build'/'golx','--after',work/'candidate'/'build'/'golx','--backend','gpu','--threads','2','--warmup','0','--trials','1','--report',logs/'v3-screen.json']
    with (logs/'v3-screen.log').open('w') as f:
        p=subprocess.Popen(list(map(str,cmd)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for l in p.stdout:f.write(l);f.flush();print(l,end='',flush=True)
        if p.wait():raise RuntimeError('compare failed')
if __name__=='__main__':
    native_host_profile();candidate_build();trials()

