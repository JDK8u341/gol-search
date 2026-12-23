"""Verify rolling admission independently of GPU performance.
Build g-batch with check_batch.py TREE BUILD OUT HANDOFF --mock first.
Usage: python check_refill.py OUT/g-batch HANDOFF.gz OUT
Input 0 is the untouched capture; up to three extra labelled copies get fresh
IDs solely for slot-recycling stress. Their native baseline is recomputed.
"""
import gzip, hashlib, os, pathlib, re, struct, subprocess, sys
exe,src,out=map(pathlib.Path,sys.argv[1:4])
raw=src.read_bytes()
if raw[:2]==b'\x1f\x8b': raw=gzip.decompress(raw)
assert raw[:8]==b'GLB2CA01'
p=8;records=[];ids=set()
while p<len(raw):
    ident,gen,lo,hi,ships,rows=struct.unpack_from('<6i',raw,p)
    end=p+24+ships*28+rows*64
    assert end<=len(raw) and ident not in ids
    ids.add(ident);records.append((ident,raw[p+4:end]));p=end
labels={i+j for i in ids for j in range(4)}
assert len(labels)==4*len(records) and max(labels)<100000
out.mkdir(exist_ok=True,parents=True)
def run(f,level,view,threads,fail):
    env=dict(os.environ,GOLX_ORACLE_ALL_SAMPLES='1',GOLX_GPU_RESIDENT24=str(level),
             GOLX_ORACLE_VIEW_RECORDS=str(view),GOLX_GPU_RESIDENT24_ASSIST='1',
             GOLX_GPU_RESIDENT24_REFILL='1',GOLX_RESIDENT_STATS='1',GOLX_MOCK_BATCH_FAIL=str(fail))
    env.pop('GOLX_MOCK_TILE_LIMIT',None)
    if fail=='cap':env['GOLX_MOCK_TILE_LIMIT']='50'
    r=subprocess.run([str(exe.resolve()),str(f),str(threads)],env=env,capture_output=True,check=True)
    return hashlib.sha256(r.stdout).hexdigest(),r.stderr.decode()
for copies in [1,4]:
    data=raw[:8]+b''.join(struct.pack('<i',i+j)+rec for j in range(copies) for i,rec in records)
    f=out/f'refill-{copies}.bin';f.write_bytes(data)
    ref,_=run(f,0,13,1,0)
    for view,workers,level,fail in [(3,1,16,0),(7,2,16,0),(5,1,8,3),(11,2,16,'cap')]:
        value,stats=run(f,level,view,workers,fail)
        assert value==ref,(copies,view,workers,level,fail,ref,value)
        reuse=sum(map(int,re.findall('reused_slots=(\\d+)',stats)))
        # A deliberately tiny record set can all finish within an early group.
        if copies==4 and fail==0: assert reuse>0,stats
        print(f'records={copies*len(records)} view={view} workers={workers} slots={level} fault={fail} reused={reuse} exact={value}',flush=True)
