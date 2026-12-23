#!/usr/bin/env python3
"""Independent, unscored stationary shared-clock correction oracle. Python 3.10+, stdlib only.
Default prior level p3-corrected: check ONLY anchored P<=64 natural clocks,
preserving every top-level P3, P2, xs and moving label. Previously certified
P3/static treatment applies only to a NEW P3 child of a clock decomposition.
For explicitly older priors use --prior-level before-p3: top-level P3 too.
All decisions come from independently evolving live-coordinate sets using the
supplied rule; no production object-library, dispatch fast path, or source hints.
Read two local native --json records; never contact another service, modify input,
or print records, APGs, indices, seed names, or coordinate sets. Project EVERY
prior histogram key and EVERY per-index histogram; only timings are ignored.
--maps-only explicitly selects two already-stripped records (census, sample_censuses).
JSON pointer selects a record inside an optional wrapper (RFC6901, no autodetection).
A --lut file is a canonical list of 512 0/1 values (center=bit8, NW=7,SE=0),
a JSON object with only 'lut', or a plain 512-character binary string.
Synthetic --self-test uses generated boards only, no embedded seed or raw capture.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

ABC = '0123456789abcdefghijklmnopqrstuvwxyz'
B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
# Hensel's isotropic square-neighborhood orbit letter lookup, row-major 9 bits;
# same public notation table as the project's independent Python reference.
SQUARE = (
    '_ceaccaieaeaknja_ceaccaieaeaknjaekejanaairerririekejanaairerriri'
    'ccknncqnaijaqnwaccknncqnaijaqnwakykkqyqjrtjnzrqakykkqyqjrtjnzrqa'
    'ekirkyrtejerkkjnekirkyrtejerkkjnekejjkrnejecjyccekejjkrnejecjycc'
    'anriqyzraariqjqaanriqyzraariqjqajkjywkqkrnccqkncjkjywkqkrnccqknc'
    'cnkqccnnkqkqyykjcnkqccnnkqkqyykjaqjwinaarzjqtrnaaqjwinaarzjqtrna'
    'ccyyccyennkjyekeccyyccyennkjyekenykknejeirykrikenykknejeirykrike'
    'aqrznyirjwjqkkykaqrznyirjwjqkkykaqrqajiarqcnnkccaqrqajiarqcnnkcc'
    'intrneriaanajekeintrneriaanajekeajnkaeaeiaccaec_ajnkaeaeiaccaec_'
)
LETTERS = ('_', 'ce','ceaikn','ceaiknjqry','ceaiknjqrytwz','ceaiknjqry','ceaikn','ce','_')
BITS = ((1,1),(0,1),(-1,1),(1,0),(-1,0),(1,-1),(0,-1),(-1,-1),(0,0))

class Invalid(Exception): pass
def need(cond, tag):
    if not cond: raise Invalid(tag)
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def transform(x,y,o):
    if o & 4: x,y=y,x
    return (-x if o&1 else x, -y if o&2 else y)
def permute(i,o):
    return sum(1<<BITS.index(transform(x,y,o)) for bit,(x,y) in enumerate(BITS) if i & (1<<bit))
PERMS = tuple(tuple(permute(i,o) for i in range(512))for o in range(8))
def rule_lut(rule):
    s=rule.strip().replace(' ','')
    s={'life':'B3/S23','conway':'B3/S23','tlife':'B3/S2-i34q','highlife':'B36/S23'}.get(s.lower(),s)
    if s[:3].upper()=='MAP':
        enc=s[3:];need(len(enc)==86 and all(c in B64 for c in enc),'rule_map')
        bits=[(B64.index(c)>>j)&1 for c in enc for j in (5,4,3,2,1,0)]
        def row(i): return ((i&240)<<1)|((i>>8)<<4)|(i&15)
        return tuple(bits[row(i)]for i in range(512))
    if re.fullmatch(r'(?:0[xX])?[0-9a-fA-F]{128}',s):
        return tuple((v>>i)&1 for v in map(lambda c:int(c,16),s[-128:])for i in (3,2,1,0))
    s=s.lower();m=re.fullmatch(r'b([0-8a-z-]*)/?s([0-8a-z-]*)',s)
    if not m:
        m0=re.fullmatch(r's([0-8a-z-]*)/?b([0-8a-z-]*)',s) or re.fullmatch(r'([0-8a-z-]*)/([0-8a-z-]*)',s)
        need(m0,'rule_syntax'); halves=(m0.group(2),m0.group(1))
    else: halves=m.groups()
    def half(txt):
        ans={};pos=0
        for mat in re.finditer(r'([0-8])(-?)([a-z]*)',txt):
            need(mat.start()==pos,'rule_half');pos=mat.end();n=int(mat.group(1));near=set(LETTERS[n]);chars=set(mat.group(3).replace('v','r'))
            need(n not in ans and chars<=near and not(mat.group(2) and not chars),'rule_letters')
            ans[n]=near-chars if mat.group(2) else(chars or near)
        need(pos==len(txt),'rule_tail');return ans
    b,h=map(half,halves)
    return tuple(int(SQUARE[((i&240)<<1)|((i>>8)<<4)|(i&15)] in (h if i&256 else b).get((i&255).bit_count(),())) for i in range(512))
def read_lut(p):
    raw=Path(p).read_text().strip()
    if len(raw)==512 and set(raw)<={'0','1'}: return tuple(map(int,raw))
    a=json.loads(raw,object_pairs_hook=pairs_no_duplicates)
    if isinstance(a,dict): need(set(a)=={'lut'},'lut_keys');a=a['lut']
    need(isinstance(a,list) and len(a)==512 and all(type(x) in (int,bool) and x in (0,1) for x in a),'lut_shape')
    return tuple(map(int,a))
def norm(s):
    mx=min(x for x,y in s);my=min(y for x,y in s)
    return frozenset((x-mx,y-my) for x,y in s)
def decode(code):
    """Bound before evolving anything; invalid or out-of-scope spellings are opaque."""
    if len(code)>512: return None
    m=re.fullmatch(r'(xp3|xs[1-9][0-9]{0,2})_([0-9a-z]+)',code)
    if not m:return None
    name,body=m.groups();p=3 if name=='xp3'else 1;pts=set();x=y=0;i=0
    while i<len(body):
        c=body[i];i+=1
        if c=='z':
            x=0;y+=5
            if y>=60:return None
        elif c in 'wxy':
            if c=='y':
                if i==len(body):return None
                x+=4+ABC.index(body[i]);i+=1
            else:x+=2+(c=='x')
            if x>=60:return None
        else:
            v=ABC.index(c)
            if v>=32 or x>=60:return None
            for j in range(5):
                if v>>j&1:
                    if y+j>=60:return None
                    pts.add((x,y+j))
            x+=1
    if not pts or len(pts)>512 or (p==1 and len(pts)!=int(name[2:])):return None
    return frozenset(pts),p
def spell(points):
    v=norm(points);w=max(x for x,y in v)+1;h=max(y for x,y in v)+1
    rows=[[0]*w for _ in range((h+4)//5)]
    for x,y in v:rows[y//5][x]|=1<<(y%5)
    text=[]
    for row in rows:
        q=0;out=[]
        for val in row:
            if not val:q+=1;continue
            while q>39:out.append('yz');q-=39
            out.append(('','0','w','x')[q] if q<4 else 'y'+ABC[q-4]);q=0;out.append(ABC[val])
        text.append(''.join(out))
    return 'z'.join(text)
def islands(s):
    remaining=set(s);res=[]
    while remaining:
        a=remaining.pop();island={a};todo=[a]
        while todo:
            x,y=todo.pop()
            for dy in range(-2,3):
                for dx in range(-2,3):
                    q=x+dx,y+dy
                    if q in remaining:remaining.remove(q);island.add(q);todo.append(q)
        res.append(frozenset(island))
    return res

class Oracle:
    def __init__(self,lut):
        self.lut=tuple(lut);self.syms=[i for i,q in enumerate(PERMS)if all(lut[j]==lut[q[j]] for j in range(512))]
        self.cached={};self.enc={};self.counts=collections.Counter()
    def step(self,s):
        masks={}
        for x,y in s:
            for i,(dx,dy) in enumerate(BITS):
                point=(x-dx,y-dy);masks[point]=masks.get(point,0)|(1<<i)
        return frozenset(k for k,v in masks.items() if self.lut[v])
    def name(self,s,p):
        start=norm(s);key=start,p
        if key in self.enc:return self.enc[key]
        q=start;seq=[]
        for t in range(1,p+1):
            seq.extend(spell(frozenset(transform(x,y,op) for x,y in q)) for op in self.syms)
            q=self.step(q)
            if q==start:
                n=('xs'+str(len(q)) if t==1 else 'xp'+str(t))+'_'+min(seq,key=lambda z:(len(z),z))
                self.enc[key]=n;return n
            if not q:break
        raise Invalid('child_nonclosing')
    def verify(self,orb,t,parts):
        start=tuple(parts);cur=start
        for j in range(len(orb)+1):
            target=orb[(t+j)%len(orb)]
            if not all(cur) or sum(map(len,cur))!=len(target) or frozenset.union(*cur)!=target:return False
            if j!=len(orb):cur=tuple(self.step(a) for a in cur)
        return cur==start
    def choices(self,code):
        data=decode(code)
        if self.lut[0] or data is None:return []
        start,p=data;q=start;orb=[];parts_by_time=[]
        ox=(64-max(x for x,y in start)-1)//2;oy=(64-max(y for x,y in start)-1)//2
        for t in range(p):
            if not q or len(q)>512 or q in orb or any(not(0<x+ox<63 and 0<y+oy<63)for x,y in q):return []
            orb.append(q);pieces=islands(q)
            if 2<=len(pieces)<=32:parts_by_time.append((t,pieces))
            q=self.step(q)
        if q!=start or not parts_by_time:return []
        # Enumerate all <=99 proposed physical partitions across all three phases,
        # not merely the first successful child naming in the implementation.
        good=set()
        for t,pieces in parts_by_time:
            proposals=[pieces]
            if len(pieces)>2:proposals += [[a,orb[t]-a] for a in pieces]
            for candidate in proposals:
                if self.verify(orb,t,candidate):
                    if self.name(start,p)!=code:return []
                    names=tuple(sorted(self.name(z,p)for z in candidate))
                    need(code not in names,'nonproper_cut');good.add(names)
        return sorted(good)
    def leaves(self,code):
        if code in self.cached:return self.cached[code]
        opts=self.choices(code);out=None
        for op in opts:
            new=tuple(sorted(q for branch in op for q in self.leaves(branch)))
            if out is not None and new!=out:raise Invalid('ambiguous_certified_leaves')
            out=new
        out=out or (code,);self.cached[code]=out;return out
    def project_name(self,code):
        if not code.startswith('xp3_'):return(code,)
        ff=self.leaves(code)
        if len(ff)>1 and sum(c.startswith('xp3_') for c in ff)==1 and all(c.startswith(('xp3_','xs')) for c in ff):return ff
        return(code,)
    def project(self,h):
        out=collections.Counter()
        for c,n in h.items():
            for atom in self.project_name(c):out[atom]+=n
        return dict(out)

# Independent finite certificate using unbounded sparse sets; no fast C++ prefilter, tile kernels or elapsed-time decisions.
import math
class ClockOracle(Oracle):
    def __init__(self,lut,verify_all_starts=True,prior_level="p3-corrected"):
        super().__init__(lut);self.prior_level=prior_level;self.verify_all_starts=verify_all_starts;self.directs={};self.leafmap={};self.counters=collections.Counter()
    @staticmethod
    def period(code):
        m=re.fullmatch(r'xp([1-9][0-9]{0,2})_([a-z0-9]+)',code)
        return int(m.group(1)) if m else(1 if code.startswith('xs') else 0)
    @staticmethod
    def allowed(p):
        # Distinct proper period divisors can have lcm=p precisely if the prime
        # factorization has at least two different primes; use direct divisors instead.
        return 2<=p<=64 and math.lcm(*(k for k in range(1,p) if p%k==0))==p
    def track(self,orb,phases,t):
        p=len(orb);initial=phases[t];now=initial;mins=[0]*len(now);anchor=None
        for step in range(p+1):
            it=(t+step)%p;world=orb[it]
            if not all(now) or len(world)!=sum(map(len,now)) or frozenset.union(*now)!=world:return None
            # Each entire mask, not its label, must be a raw island when separated.
            if len(phases[it])>1 and frozenset(now)!=frozenset(phases[it]):return None
            if it==0:anchor=frozenset(now)
            if step:
                for i in range(len(now)):
                    if not mins[i] and now[i]==initial[i]:mins[i]=step
            if step!=p:now=tuple(self.step(a)for a in now)
        if now!=initial or any(d<=0 or d>=p or p%d for d in mins) or math.lcm(*mins)!=p:return None
        if sum(d>1 for d in mins)<2:return None
        children=tuple(sorted(self.name(a,d)for a,d in zip(initial,mins)))
        if any(self.period(self.name(a,d))!=d for a,d in zip(initial,mins)):return None
        return children,anchor
    def _direct(self,code):
        p=self.period(code)
        if not self.allowed(p) or self.lut[0] or len(code)>512:return ()
        # Decode only the body and use the parent period independently; 60-side
        # bounds, 512 live cells and boundary checks stay conservative throughout.
        eq=decode('xp3_'+code.split('_',1)[1])
        if eq is None:return ()
        start=eq[0];ox=(64-max(x for x,y in start)-1)//2;oy=(64-max(y for x,y in start)-1)//2
        orb=[];phases=[];s=start
        for j in range(p):
            if not s or len(s)>512 or s in orb or any(not (0<x+ox<63 and 0<y+oy<63)for x,y in s):return ()
            orb.append(s);q=tuple(islands(s))
            if len(q)>32:return ()
            phases.append(q);s=self.step(s)
        if s!=start:return ()
        counts=list(map(len,phases));sep=[t for t,n in enumerate(counts) if n>1]
        self.counters['bounded_full_orbits']+=1;self.counters['literal_orbit_ticks']+=p
        if min(counts)!=1 or not sep:return ()
        self.counters['alternating_joined_separated']+=1
        # A candidate accepted from any separating phase must be recoverable from
        # EVERY separating phase by positional identity, modulo component ordering.
        t=max(sep,key=lambda i:counts[i]);proof=self.track(orb,phases,t)
        if self.verify_all_starts:
            hs=[self.track(orb,phases,i)for i in sep]
            need(all(u==proof for u in hs),'clock_phase_coloring_disagrees')
            self.counters['candidate_starts_tested']+=len(hs)
        if not proof:return ()
        if self.name(start,p)!=code:return ()
        self.counters['positive_parent']+=1;self.counters['admitted_raw_phases']+=p
        return proof[0]
    def direct(self,code):
        if code not in self.directs:self.directs[code]=self._direct(code)
        return self.directs[code]
    def project_child(self,code):
        if code in self.leafmap:return self.leafmap[code]
        if not self.allowed(self.period(code)):
            # Preserve ordinary P2, static, moving etc. The separate V13 certificate
            # remains active solely on natural/derived P3 canonical identifiers.
            ret=super().project_name(code)
        else:
            cut=self.direct(code);ret=tuple(sorted(a for z in cut for a in self.project_child(z))) if cut else(code,)
        self.leafmap[code]=ret;return ret

    def project_name(self,code):
        if self.allowed(self.period(code)):return self.project_child(code)
        if self.prior_level=='before-p3':return super().project_name(code)
        return (code,)

TIMING={'elapsed_sec','soups_per_sec'}
MAPKEYS={'census','sample_censuses'}
NATIVE=MAPKEYS|{'type','rule','sym','seed','soups','max_gen','stage_a_stabilized','stage_b_promoted','sample_indices','total_objects'}
def pairs_no_duplicates(items):
    d={}
    for k,v in items:
        need(k not in d,'duplicate_json_member');d[k]=v
    return d
def read_record(file,pointer):
    item=json.loads(Path(file).read_text(),object_pairs_hook=pairs_no_duplicates)
    if pointer:
        need(pointer.startswith('/'),'json_pointer')
        for key in pointer[1:].split('/'):
            key=key.replace('~1','/').replace('~0','~')
            if isinstance(item,dict):need(key in item,'json_pointer_missing');item=item[key]
            elif isinstance(item,list):need(re.fullmatch(r'0|[1-9][0-9]*',key) and int(key)<len(item),'json_pointer_index');item=item[int(key)]
            else:raise Invalid('json_pointer_scalar')
    need(isinstance(item,dict),'record_type');return item
def good_hist(h):
    return isinstance(h,dict) and all(isinstance(c,str) and c and type(n) is int and n>0 for c,n in h.items())
def valid(rec,thin):
    need(isinstance(rec,dict),'record_type')
    if thin:need(set(rec)==MAPKEYS,'thin_shape')
    else:
        need(NATIVE<=set(rec),'missing_native_field')
        need(rec['type']=='census' and type(rec['soups'])is int and rec['soups']>=0,'native_header')
    h=rec['census'];s=rec['sample_censuses']
    need(good_hist(h) and isinstance(s,dict) and all(re.fullmatch(r'0|[1-9][0-9]*',i)and good_hist(v) for i,v in s.items()),'counts')
    if not thin:
        ix=rec['sample_indices'];need(type(rec['total_objects'])is int and rec['total_objects']==sum(h.values()),'total_objects')
        need(isinstance(ix,list) and all(type(i)is int and 0<=i<rec['soups'] for i in ix) and len(ix)==len(s)and {str(i)for i in ix}==set(s),'sample_index_set')
        if len(ix)==rec['soups']:
            z=collections.Counter()
            for v in s.values():z.update(v)
            need(dict(z)==h,'aggregate_vs_all_samples')
    return h,s
def run(before,after,lut,thin,prior_level="p3-corrected"):
    old,bs=valid(before,thin);new,nn=valid(after,thin)
    need((before.keys()-TIMING)==(after.keys()-TIMING),'different_metadata_keys')
    for field in before.keys()-TIMING-MAPKEYS-{'total_objects'}:
        need(json.dumps(before[field],sort_keys=True,separators=(',',':'))==json.dumps(after[field],sort_keys=True,separators=(',',':')),'different_metadata')
    if not thin:
        need(tuple(lut)==rule_lut(before['rule'])==rule_lut(after['rule']),'wrong_rule')
    need(bs.keys()==nn.keys(),'different_sample_ids')
    oracle=ClockOracle(lut,prior_level=prior_level);projected=oracle.project(old)
    results={i:oracle.project(v) for i,v in bs.items()}
    whole=projected==new;errors=sum(results[i]!=nn[i] for i in bs);changed=sum(results[i]!=bs[i]for i in bs)
    z={'ok':whole and errors==0,'soup_samples':len(bs),'different_indexed_outputs':errors,'whole_equal':whole,
       'prior_objects':sum(old.values()),'projected_objects':sum(projected.values()),'current_objects':sum(new.values()),
       'prior_labels':len(old),'projected_labels':len(projected),'current_labels':len(new),
       'changed_prior_labels':sum(oracle.project_name(c)!=(c,)for c in old),'changed_prior_samples':changed,
       'projection_hist_sha256':digest(projected),'projection_indexed_sha256':digest(results),
       'actual_hist_sha256':digest(new),'actual_indexed_sha256':digest(nn)}
    z['certificate_counters']=dict(oracle.counters)
    return z
def selftest():
    life=rule_lut('B3/S23');need(sum(life)==140 and len(Oracle(life).syms)==8,'life_table')
    oo=Oracle(life);arms=(2,3,4,8,9,10);rows=(0,5,7,12)
    actor=frozenset((x,y)for x in arms for y in rows)|frozenset((y,x)for x in arms for y in rows)
    found=None
    for dy in range(-5,16):
        for dx in range(-5,16):
            still=frozenset((dx+i,dy+j)for i,j in ((0,0),(0,1),(1,0),(1,1)))
            if still&actor:continue
            a=actor;v=a|still;parts=[];ok=True
            for j in range(3):
                parts.append(len(islands(v)));a=oo.step(a);v=oo.step(v)
                ok=ok and v==a|still and not(a&still)
            if ok and min(parts)==1 and max(parts)==2:
                found=(actor|still,still);break
        if found:break
    need(found,'synthetic_positive')
    join,still=found;c=oo.name(join,3);a=oo.name(actor,3);b=oo.name(still,1)
    need(oo.project_name(c)==tuple(sorted((a,b))) and oo.project_name(a)==(a,), 'positive_projection')
    meta={'type':'census','rule':'B3/S23','sym':'C1','seed':'synthetic','soups':2,'max_gen':90,'stage_a_stabilized':1,'stage_b_promoted':1,'sample_indices':[0,1]}
    prior=dict(meta,total_objects=2,census={c:1,b:1},sample_censuses={'0':{c:1},'1':{b:1}})
    after=dict(meta,total_objects=3,census={a:1,b:2},sample_censuses={'0':{a:1,b:1},'1':{b:1}})
    need(run(prior,after,life,False,'before-p3')['ok'],'exact_change')
    idem=run(after,after,life,False);need(idem['ok'] and idem['changed_prior_samples']==0,'already_separated')
    swapped=dict(after,sample_censuses={'0':after['sample_censuses']['1'],'1':after['sample_censuses']['0']})
    r=run(prior,swapped,life,False,'before-p3');need(r['whole_equal']and r['different_indexed_outputs']==2 and not r['ok'],'index_swap')
    # Real compiler-independent C1-only symmetry: change a single unused neighborhood
    # while preserving the three-phase actor/whole and still in every D8 orientation.
    used=set()
    for code in (join,actor,still):
        for op in range(8):
            s=frozenset(transform(x,y,op)for x,y in code)
            for t in range(3):
                masks={}
                for x,y in s:
                    for i,(vx,vy)in enumerate(BITS):key=x-vx,y-vy;masks[key]=masks.get(key,0)|(1<<i)
                used.update(masks.values());s=oo.step(s)
    corr=None
    for i in range(1,512):
        if i in used:continue
        l=list(life);l[i]^=1
        if len(Oracle(l).syms)==1:corr=Oracle(l);break
    need(corr,'identity_rule')
    for op in range(8):
        co=lambda s:corr.name(frozenset(transform(x,y,op)for x,y in s),3)
        need(corr.project_name(co(join))==tuple(sorted((co(actor),co(still)))),'identity_orientations')
    check=ClockOracle(life)
    # A previously corrected prior containing an intentionally opaque P3 is not
    # rewritten at its top level. The same P3 freshly emitted by a certified
    # clock is normalized in the child context. Two different prior stages can't
    # accidentally count an earlier correction a second time.
    need(check.project_name(c)==(c,) and check.project_child(c)==tuple(sorted((a,b))) and
         run(prior,prior,life,False)['ok'] and not run(prior,after,life,False)['ok'],'prior_scope')
    def line(x,y):return frozenset((x+i,y)for i in range(3))
    def mixed(c2):
        actors=(actor,line(-5,1),line(-5,c2));start=actors;w=frozenset.union(*actors);w0=w
        geom=[];hist=[];phases=[]
        for t in range(7):
            need(frozenset.union(*actors)==w and sum(map(len,actors))==len(w),'generated_joint_union')
            if t<6:geom.append(len(islands(w)));hist.append(w);phases.append(actors)
            if t not in (0,6):need(w!=w0,'minimal_six')
            if t<6:actors=tuple(check.step(x)for x in actors);w=check.step(w)
        need(w0==w and actors==start,'all_cyclic_closures')
        return w0,tuple(geom),tuple(hist)
    good,sizes,q=mixed(7);bad,parts,_=mixed(5)
    need(sizes==(3,3,3,3,1,3) and parts==(3,2,3,2,1,2),'partial_geometry')
    k=check.name(good,6);invalid=check.name(bad,6);x2=check.name(line(0,0),2)
    wanted=tuple(sorted((a,x2,x2)))
    for i,w in enumerate(q):
        for orientation in range(8):
            board=frozenset(transform(x,y,orientation)for x,y in w)
            key=check.name(board,6)
            need(key==k and check.project_name(key)==wanted,'every_shared_start_and_orientation')
    need(check.project_name(invalid)==(invalid,),'three_actor_partial_group_not_an_independent_ledger')
    # Synthetic interacting P6: whole and both independent actors recur exactly
    # at 6 (primitive 2 and 3 in isolation, and disjoint), yet independent
    # subworlds miss an intermediate interaction. A closure-only test gives
    # the wrong result even when component count is two each time it separates.
    ref=ClockOracle(rule_lut('B2e3-jnq8/S2-k34cijrty'))
    bitmap=('...##.....','....#.##..','...#..#...','...##.##..','.....#....',
            '..........','##......##','##.####.##','...#..#...','...####...',
            '..........','...##.....','...##.....')
    init=frozenset((x,y)for y,row in enumerate(bitmap)for x,ch in enumerate(row)if ch=='#') | line(0,-2)
    separately=tuple(islands(init));fr=separately;whole=init;periods=[0]*len(fr);errs=[];sizes=[]
    for tick in range(7):
        need(sum(map(len,fr))==len(frozenset.union(*fr)),'synthetic_coupled_disjoint')
        errs.append(len(whole ^ frozenset.union(*fr)));sizes.append(len(islands(whole)))
        if tick:
            need((whole==init)==(tick==6),'synthetic_coupled_whole_primitive')
            for i,f in enumerate(fr):
                if not periods[i] and f==separately[i]:periods[i]=tick
        if tick<6:fr=tuple(ref.step(x)for x in fr);whole=ref.step(whole)
    need(fr==separately and sorted(periods)==[2,3] and errs==[0,0,1,0,0,1,0] and
         sizes==[2,1,1,2,1,1,2],'synthetic_coupled_witness')
    opaque=ref.name(init,6);need(ref.project_name(opaque)==(opaque,),'interacting_six_not_separable')

    need(all(check.project_name(z)==(z,)for z in ('xp6_7','xp4_7','xp64_7','xp66_7',
        'xp6_'+'yz'*21+'7','xp6_'+'1'*513,'xp6_00'+k.split('_')[1],b,x2,'xq6_7')),
        'label_claim_noncanonical_or_geometry_bound')
    b0=ClockOracle(rule_lut('B0/S'));need(b0.project_name(k)==(k,),'nonquiescent_background')
    rows0={'0':{k:1},'1':{b:1}};r0=dict(meta,total_objects=2,census={k:1,b:1},sample_censuses=rows0)
    rows1={'0':{a:1,x2:2},'1':{b:1}};r1=dict(meta,total_objects=4,census={a:1,x2:2,b:1},sample_censuses=rows1)
    alt=dict(r1,sample_censuses={'0':rows1['1'],'1':rows1['0']})
    rep=run(r0,alt,life,False)
    need(run(r0,r1,life,False)['ok'] and run(r1,r1,life,False)['ok'] and
         rep['whole_equal'] and rep['different_indexed_outputs']==2 and not rep['ok'],'clock_vs_prior_swap')
    need(not run(r0,r0,life,False)['ok'],'uncorrected_whole_clock_must_fail')
    return {'ok':True,'shared_positive_factors':3,'canonical_phases_orientations':48,
            'refused_partial_three_actor':1,'partial_union_failed_ticks':2,'prior_scope_negative':1,'bound_guards':11,
            'selftest_identity_orientations':8,'selftest_rejected_swapped_samples':2}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true')
    p.add_argument('--prior');p.add_argument('--current');p.add_argument('--prior-path',default='');p.add_argument('--current-path',default='')
    p.add_argument('--prior-level',choices=('p3-corrected','before-p3'),default='p3-corrected')
    r=p.add_mutually_exclusive_group();r.add_argument('--rule');r.add_argument('--lut');p.add_argument('--maps-only',action='store_true')
    a=p.parse_args()
    if a.self_test:z=selftest()
    else:
        need(a.prior and a.current,'arguments')
        b=read_record(a.prior,a.prior_path);c=read_record(a.current,a.current_path)
        picked=read_lut(a.lut) if a.lut else rule_lut(a.rule if a.rule is not None else b.get('rule',''))
        z=run(b,c,picked,a.maps_only,a.prior_level)
    print(json.dumps(z,sort_keys=True,separators=(',',':')));return 0 if z['ok'] else 1
if __name__=='__main__':
    try: sys.exit(main())
    except Invalid as e:print(json.dumps({'ok':False,'check':str(e)}));sys.exit(2)
    except (OSError,ValueError,TypeError,KeyError,IndexError,RecursionError):print('{"ok":false,"check":"invalid_file_or_record"}');sys.exit(2)
