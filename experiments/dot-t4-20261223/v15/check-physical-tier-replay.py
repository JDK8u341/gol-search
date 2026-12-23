#!/usr/bin/env python3
"""Read-only diagnostic of genuine sampled B128/B256 CUDA export → V14/V15 host.
No production source, GPU object, timing, tensor, seed, or raw record is modified.
Unscored. Needs Linux CUDA SM75 native builds, Python >=3.10, C++20. Keep --work
private on the same VM; source-only checker contains NO captured boards.
Exactly 4 deterministic native producer calls, never retries all-soup lotteries.
Native first-finishes, phase, peels, component-check ledger, full per-ID map and
both complete physical boundary planes (independent literal test) must match.
Usage: prepare/all/run --v14-source DIR --v14-build BUILD --v15-source ...
 --v15-build BUILD --work PRIVATE_DIR [--cuda-libdir DIR] [--old-json ORIGINAL
 --unseen-json UNSEEN] ; run/all require both prior real fully-indexed V14 maps.
"""
from __future__ import annotations
import argparse,collections,concurrent.futures,hashlib,json,os,re,shutil,struct,subprocess
from pathlib import Path

BODY='#include <fstream>\n#include <filesystem>\n#include <iostream>\n#include <map>\nnamespace qa15 {\nusing namespace golx;\nusing H=cuda::GpuSoupCompactHeader;using Ship=cuda::GpuExportedShip;using View=cuda::GpuSoupChunkView;\nstatic_assert(sizeof(H)==32 && sizeof(Ship)==12 && sizeof(uint64_t)==8);\nvoid need(bool ok,const char* note){if(!ok)throw std::runtime_error(note);}\nstd::string prefix(unsigned idx){need(idx==46417 || idx==94684 || idx==78710,"unexpected public index");return idx==46417?"gpubench_b3s23_":"gpubench_b3s23_v12_all_indices_unseen_";}\ntemplate<class T>void put(std::ostream&f,const T&x){f.write(reinterpret_cast<const char*>(&x),sizeof(x));}\ntemplate<class T>void get(std::istream&f,T&x){f.read(reinterpret_cast<char*>(&x),sizeof(x));}\nint expected_gen(unsigned idx,int width){if(idx==46417)return width==128?368:624;if(idx==94684)return width==128?540:796;return width==128?398:730;}\nstruct Record {uint32_t width=0,idx=0;uint64_t base=0;H hdr{};std::vector<uint64_t> words;std::vector<Ship> tracks;};\nsize_t words_for(const H&h,int width){need(width==128 || width==256,"unexpected width");need(h.min_y>=0 && h.min_y<=h.max_y&&h.max_y<width,"invalid compressed row range");return 2*size_t(h.max_y-h.min_y+1)*size_t(width/64);}\nunsigned flag_for(int width){return width==128?cuda::GPU_SOUP_PROMOTE_CPU_128:cuda::GPU_SOUP_PROMOTE_CPU_256;}\nvoid verify(const Record&b){\n const auto&h=b.hdr;need(h.flags==flag_for(b.width)&&h.gen==expected_gen(b.idx,b.width),"wrong natural boundary");\n need(b.base<=100000 && h.local_idx<1024 && b.base+h.local_idx==b.idx,"header source identity");\n need(h.peeled_cnt==b.tracks.size()&&b.words.size()==words_for(h,b.width),"payload shape");\n need(h.payload_off<=1024u*2u*b.width && h.peeled_off+h.peeled_cnt<=8192u,"buffer offset outside captured batch");\n // All three original 100k cases are fully sampled. The physical source header\n // reports its track list; the two native kernels disable GPU peeling on sample.\n need(h.peeled_cnt==0 && b.tracks.empty(),"sampled producer exported unexpected tracks");\n}\nvoid write_record(const std::string&file,const Record&r){\n verify(r);std::ofstream f(file,std::ios::binary|std::ios::trunc);f.exceptions(std::ios::badbit|std::ios::failbit);\n f.write("GTIER015",8);put(f,r.width);put(f,r.idx);put(f,r.base);uint64_t nw=r.words.size(),ns=r.tracks.size();put(f,nw);put(f,ns);\n put(f,r.hdr);f.write((const char*)r.words.data(),std::streamsize(nw*8));if(ns)f.write((const char*)r.tracks.data(),std::streamsize(ns*sizeof(Ship)));f.close();\n}\nRecord read_record(const std::string&file){\n need(std::filesystem::file_size(file)<=140000,"unexpected record size");std::ifstream f(file,std::ios::binary);f.exceptions(std::ios::badbit|std::ios::failbit);\n char mag[8];f.read(mag,8);need(std::memcmp(mag,"GTIER015",8)==0,"bad capture magic");Record s;uint64_t nw,ns;\n get(f,s.width);get(f,s.idx);get(f,s.base);get(f,nw);get(f,ns);get(f,s.hdr);need(nw==words_for(s.hdr,s.width)&&ns<=8,"capture lengths");\n s.words.resize(nw);s.tracks.resize(ns);f.read((char*)s.words.data(),std::streamsize(nw*8));if(ns)f.read((char*)s.tracks.data(),std::streamsize(ns*sizeof(Ship)));\n need(std::filesystem::file_size(file)==8+8+24+sizeof(H)+nw*8+ns*sizeof(Ship),"capture trailing data");verify(s);return s;\n}\nvoid capture(const std::string&out,bool unseen,int width){\n need(cuda::is_cuda_available(),"no real CUDA device; cannot qualify route");auto spec=parse_rule("B3/S23");CompiledRule cr(spec);\n SoupConfig cfg;cfg.soups=100000;cfg.sample_count=100000;cfg.threads=1;cfg.use_gpu=true;cfg.max_gen=25000;cfg.seed=prefix(unseen?94684:46417);\n WorkerContext probe(cfg,spec,cr,cr.cpu(),100000);need(probe.use_tile24,"requires genuine native Tile24 owner");\n auto plan=cuda::build_gpu_rule_plan(cr);need(plan.tier==cuda::GpuRuleTier::B3S23Fast,"wrong rule tier");\n std::string ash[cuda::GpuAshStripPlan::kNumShapes];auto ap=cuda::build_gpu_ash_strip_plan(spec,cr,ash);\n std::vector<std::string> sc;auto ships=cuda::build_gpu_ship_peel_table(cr,&sc);\n cuda::GpuSoupBatchConfig b;b.total_soups=100000;b.seed_prefix=cfg.seed;b.symmetry="C1";b.use_hashsoup=true;b.eff_stage_a_max=256;\n b.max_gen=25000;b.stage_b_max_delta=8192;b.sample_count=100000;b.ash_strip=ap;b.ship_table=ships.num_entries?&ships:nullptr;\n b.allow_stage_b_odd_phase=probe.use_tile24;b.native_sparse48_checkpoints=true;\n // Deterministic diagnostic admission: B128 does not enqueue B256; B256 admits\n // EVERY input (num seeds per batch<=physical cap) then does not enqueue B512.\n // The original unchanged CUDA kernels produce their normal compact headers,\n // both physical cropped planes, track offsets and flag bits. No GPU code edited.\n b.batch_size=1024;b.enable_stage_b2_256=(width==256);b.enable_stage_b3_512=false;b.enable_producer_prefix=false;\n std::vector<unsigned> ids=unseen?std::vector<unsigned>{78710,94684}:std::vector<unsigned>{46417};\n std::map<unsigned,unsigned> seen;uint64_t next=0,views=0;\n auto cb=[&](const View&v){\n  need(v.base_soup_idx==next && v.base_soup_idx<100000,"original contiguous GPU chunk bases");next+=b.batch_size;++views;\n  auto scan=[&](int tier,const H*hh,uint32_t n,const uint64_t* src){\n   for(uint32_t i=0;i<n;++i){const auto&h=hh[i];uint64_t id=v.base_soup_idx+h.local_idx;\n    if(std::find(ids.begin(),ids.end(),id)==ids.end())continue;\n    need(++seen[id]==1 && tier==width && src,"duplicate / different actual source tier");\n    need(h.peeled_off<=v.n_peeled_ships && h.peeled_cnt<=v.n_peeled_ships-h.peeled_off,"actual source track offsets");\n    Record rec;rec.width=width;rec.idx=unsigned(id);rec.base=v.base_soup_idx;rec.hdr=h;\n    const size_t count=words_for(h,width);const uint64_t* raw=src+size_t(h.payload_off)*(width/64u);rec.words.assign(raw,raw+count);\n    if(h.peeled_cnt){need(v.peeled_ships,"missing real track ledger");rec.tracks.assign(v.peeled_ships+h.peeled_off,v.peeled_ships+h.peeled_off+h.peeled_cnt);}\n    write_record(out+"/"+std::to_string(id)+"."+std::to_string(width)+".private.bin",rec);\n   }\n  };scan(64,v.a_headers,v.n_a_items,v.a_payload);scan(128,v.b_headers,v.n_b_items,v.b_payload);scan(256,v.b2_headers,v.n_b2_items,v.b2_payload);scan(512,v.b3_headers,v.n_b3_items,v.b3_payload);\n };\n need(cuda::eval_soups_pipeline_view_cuda(plan,b,cb),"real production CUDA pipeline refused");need(next>=100000&&views==98,"not original full scope");\n for(auto id:ids)need(seen[id]==1,"public index not genuinely exported");std::cout<<"CAPTURE "<<(unseen?1:0)<<" "<<width<<" "<<views<<" "<<ids.size()<<"\\n";\n}\nvoid replay(const std::string&file){\n auto s=read_record(file);auto h=s.hdr;const uint32_t stride=s.width/64;const size_t off=size_t(h.payload_off)*stride;\n std::vector<uint64_t>padded(off+s.words.size(),0xa35943b27d98e4f1ULL);std::copy(s.words.begin(),s.words.end(),padded.begin()+off);auto immutable=padded;\n std::vector<Ship>ledger(h.peeled_off+h.peeled_cnt);if(!s.tracks.empty())std::copy(s.tracks.begin(),s.tracks.end(),ledger.begin()+h.peeled_off);auto li=ledger;\n View v;v.base_soup_idx=s.base;v.n_peeled_ships=ledger.size();v.peeled_ships=ledger.empty()?nullptr:ledger.data();\n if(s.width==128){v.n_b_items=1;v.b_headers=&h;v.b_payload=padded.data();}else{v.n_b2_items=1;v.b2_headers=&h;v.b2_payload=padded.data();}\n auto spec=parse_rule("B3/S23");CompiledRule cr(spec);SoupConfig c;c.threads=1;c.soups=100000;c.sample_count=100000;c.max_gen=25000;c.use_gpu=true;c.seed=prefix(s.idx);\n WorkerContext w(c,spec,cr,cr.cpu(),100000);need(w.use_tile24,"true native Tile24 owner required");\n // Mirror original GPU-worker setup, including intern order for first worker.\n std::string ac[cuda::GpuAshStripPlan::kNumShapes];auto ap=cuda::build_gpu_ash_strip_plan(spec,cr,ac);\n std::vector<std::string> sc;cuda::build_gpu_ship_peel_table(cr,&sc);\n for(unsigned i=0;i<cuda::GpuAshStripPlan::kNumShapes;++i)if((ap.enable_mask&(1u<<i))&&!ac[i].empty())w.intern_code(ac[i]);\n for(auto&x:sc)if(!x.empty())w.intern_code(x);\n std::atomic<size_t> next(0);w.process_gpu_view(v,next,nullptr,true);\n need(w.stage_b_promoted==1 && !w.stage_b_grid24.in_use && std::memcmp(&h,&s.hdr,sizeof(H))==0 && padded==immutable,"native source mutation or route mismatch");\n if(!ledger.empty())need(!std::memcmp(ledger.data(),li.data(),ledger.size()*sizeof(Ship)),"raw source track ledger mutation");\n std::map<std::string,uint64_t> hist,sample;for(size_t j=0;j<w.id_counts.size();++j)if(w.id_counts[j])hist[w.id_to_code[j]]+=w.id_counts[j];\n for(auto&[id,n]:w.sample_local_counts[s.idx])sample[w.id_to_code[id]]+=n;need(hist==sample&&!sample.empty(),"whole/actual per-ID mismatch");\n for(size_t j=0;j<w.sample_local_counts.size();++j)if(j!=s.idx)need(w.sample_local_counts[j].empty(),"wrong original ordinal");\n std::cout<<"ROUTE "<<s.idx<<" "<<s.width<<" "<<s.hdr.flags<<" "<<s.hdr.gen<<" "<<s.hdr.min_y<<" "<<s.hdr.max_y<<" "<<s.hdr.peeled_cnt<<" "<<w.use_tile24<<" "<<w.use_avx512<<" "<<qa15_hits<<" "<<qa15_calls<<" ";\n#if QA15_ATLAS\n std::cout<<w.use_phase_atlas;\n#else\n std::cout<<0;\n#endif\n std::cout<<"\\n";for(auto&[key,n]:hist)std::cout<<"MAP "<<key<<" "<<n<<"\\n";\n}\n}\nint main(int ac,char**av){try{\n if(ac==5&&!std::strcmp(av[1],"capture"))qa15::capture(av[2],std::stoi(av[3])!=0,std::stoi(av[4]));\n else if(ac==3&&!std::strcmp(av[1],"replay"))qa15::replay(av[2]);else throw std::runtime_error("invalid observer arguments");\n return 0;}catch(const std::exception&e){std::cerr<<"TIER_WITNESS_FAIL "<<e.what()<<"\\n";return 2;}}\n'
ORIG={46417:(368,624,432,656,2,13,'33110e4f42b97603ed0ad157e15157ececb97f8a06f51c05cdb6559a1c8880bd'),
 94684:(540,796,572,828,3,24,'1e1e80884c5cbb87e3223b916158523c6e5420913fa459a9f089faca4e06470d'),
 78710:(398,730,2510,2506,8,83,'c849aaa9d1b9b8a4003317d6e0e221fa5e5b20e113c67337404e6974cbbcfd7a')}
def need(x,tag):
 if not x:raise RuntimeError(tag)
def sha(b):return hashlib.sha256(b).hexdigest()
def dj(x):return sha(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
def sub(s,p,q):
 need(s.count(p)==1,'missing/ambiguous native source seam');return s.replace(p,q)
def private_env():
 env=os.environ.copy()
 # Snapshot contains only an ordinary compact fallback, not an optional prefix.
 # Exercise its true native worker/phase path rather than a regenerated prefix.
 env['GOLX_GPU_RESIDENT24']='0';env['GOLX_GPU_PRODUCER_PREFIX']='0'
 return env
def certify_source(root):
 e=(root/'src/cuda/soup_cuda.cu').read_text()
 x=e[e.index('void stage_b_128_kernel('):e.index('void stage_b2_256_kernel(')]
 y=e[e.index('void stage_b2_256_kernel('):e.index('void stage_b3_512_kernel(')]
 for z,flag,expected in ((x,'enable_stage_b2',3),(y,'enable_stage_b3',2)):
  need(len(re.findall(r'\b'+flag+r'\b',z))==expected,'next-tier admission semantics changed')
  need('const bool can_peel = has_ships && !is_sample' in z and 'const bool enable_hash_period = !is_sample' in z,'sample eligibility changed')
  need('const bool is_sample = (base_soup_idx + static_cast<uint64_t>(soup_local_idx)) < sample_count;' in z,'global ordinal/sampling semantics changed')
  positions=[m.start()for m in re.finditer(r'\b'+flag+r'\b',z)]
  need(all(pos>z.index('const bool stabilized_clean') for pos in positions[1:]),'next tier condition before native evolution')
 need('const uint32_t alloc_b2 = std::min<uint32_t>(alloc_batch, 8192u);' in e,'B2 full admission proof changed')
 return sha(e.encode())
def build(root,build,out,atlas,args):
 src=(root/'src/engines/soup_engine.cpp').read_text();tag='    void finish_stage_b_grid24(FastSparseGrid24& g, bool already_extracted = false) {'
 src=sub(src,tag,tag+''' std::printf("F %llu %d %zu %d %u %zu %d\\n",(unsigned long long)g.soup_idx,g.total_gen(),g.peeled_gliders.size(),int(g.last_stab_odd),(unsigned)g.live_pop,g.active_tiles.size(),int(already_extracted));''')
 tag='if (check_fast_comps_stabilized(large_max_p, &g.peeled_gliders, tg, &peel_coll)) {'
 src=sub(src,tag,'''if ([&]{const bool proved=check_fast_comps_stabilized(large_max_p, &g.peeled_gliders, tg, &peel_coll);std::printf("E %llu %d %d %d %d %zu %d\\n",(unsigned long long)g.soup_idx,tg,large_max_p,int(proved),int(peel_coll),g.peeled_gliders.size(),int(g.last_stab_odd));return proved;}()) {''')
 if atlas:
  tag='const int k = detail::phase_atlas::lookup(pat);'
  src=sub(src,tag,'++qa15_calls;'+tag+' if(k>=0)++qa15_hits;')
 else:need('detail::phase_atlas::lookup(pat)' not in src,'wrong V14 reference')
 script=out.with_suffix('.private.cpp')
 script.write_text('#include <cstdio>\nstatic thread_local unsigned qa15_calls=0,qa15_hits=0;\n#define QA15_ATLAS '+str(int(atlas))+'\n'+src+'\n'+BODY)
 lib=build/'libgolx_lib.a';need(lib.is_file(),'release static archive absent')
 # The original CUDA objects are linked directly. There is no nvcc call, no
 # replacement device symbol, and the genuine CPU continuation dispatcher is
 # the native TU except the two trace expressions (and optional atlas counters).
 nv=shutil.which('nvcc');cache=(build/'CMakeCache.txt').read_text();m=re.search(r'^CMAKE_CUDA_COMPILER:[^=]+=([^\n]+)',cache,re.M)
 roots=[Path(x)for x in [os.environ.get('CUDA_HOME'),os.environ.get('CUDA_PATH'),'/usr/local/cuda']if x]
 if m:roots.insert(0,Path(m[1]).resolve().parent.parent)
 if nv:roots.insert(0,Path(nv).resolve().parent.parent)
 dirs=[args.cuda_libdir]if args.cuda_libdir else []
 for r in roots:dirs+=[r/'lib64',r/'lib',r/'targets/x86_64-linux/lib']
 dirs=[x for x in dirs if x and (x/'libcudart_static.a').is_file()];need(bool(dirs),'CUDA toolkit libraries not found')
 flags=[args.cxx,'-O1','-std=c++20','-pthread','-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(root/'include'),'-I'+str(root/'src/engines'),str(script),str(lib),'-L'+str(dirs[0]),'-lcudadevrt','-lcudart_static','-lrt','-ldl','-o',str(out)]
 subprocess.run(flags,check=True);return sha(out.read_bytes())
def seedprefix(i):return 'gpubench_b3s23_' if i==46417 else 'gpubench_b3s23_v12_all_indices_unseen_'
def literal(i):
 b=hashlib.sha256((seedprefix(i)+str(i)).encode()).digest()
 return {(x,y)for y in range(16)for x in range(16)if int.from_bytes(b[2*y:2*y+2],'big')>>(x)&1}
def advance(s):
 n=collections.Counter((x+a,y+b)for x,y in s for a in (-1,0,1)for b in (-1,0,1)if a or b)
 return {k for k,v in n.items()if v==3 or(v==2 and k in s)}
def fullplane(s,n):
 r=[0]*n;o=(n-16)//2
 for x,y in s:
  x+=o;y+=o;need(0<=x<n and 0<=y<n,'literal outside physical boundary');r[y]|=1<<x
 return b''.join(v.to_bytes(n//8,'little')for v in r)
def verify_capture(f,i,n,even,odd):
 b=f.read_bytes();need(b[:8]==b'GTIER015'and len(b)>=80,'physical capture envelope')
 width,idx,base,words,nt=struct.unpack_from('<IIQQQ',b,8);lim,hflags,g,lo,hi,off,poff,ntr=struct.unpack_from('<IIiiiIII',b,40)
 need((idx,width,g,hflags)==(i,n,ORIG[i][n==256],64 if n==128 else 1024)and base+lim==i and lim<1024 and 0<=lo<=hi<n,'physical header metadata')
 count=2*(hi-lo+1)*(n//64);need(words==count and nt==ntr==0 and len(b)==72+8*count+12*ntr,'packed payload/real track ledger')
 raw=b[72:72+8*count];split=4*count;tot=n*n//8
 actual=[]
 for k,s in zip((raw[:split],raw[split:]),(even,odd)):
  final=b'\0'*(lo*(n//8))+k+b'\0'*((n-hi-1)*(n//8))
  need(len(final)==tot and final==fullplane(s,n),'physical phase differs from independent unbounded original seed')
  actual.append(sha(final))
 if i==46417:need(hi-lo=={128:103,256:231}[n],'previous physically observed row-span mismatch')
 return {'idx':i,'width':n,'gen':g,'flags':hflags,'min_y':lo,'max_y':hi,'offset':off,'source_base':base,'source_local_idx':lim,
   'physical_words':words,'tracks':nt,'track_off':poff,'immutable_capture_sha':sha(b),'full_even_and_prev_sha':actual}
def pair(f,exe,flag,i,n,meta,real):
 inp=sha(f.read_bytes());en=private_env();en['GOLX_GPU_SOUP_PHASE_ATLAS']=str(flag)
 p=subprocess.run([str(exe),'replay',str(f)],capture_output=True,text=True,env=en)
 need(p.returncode==0,'true dispatcher rejected physical payload: '+p.stderr[-400:]);need(sha(f.read_bytes())==inp,'immutable input file modified')
 finish=[];ev=[];h={};summary=[]
 for line in p.stdout.splitlines():
  w=line.split()
  if not w:continue
  if w[0]=='F':finish.append(list(map(int,w[1:])))
  elif w[0]=='E':ev.append(list(map(int,w[1:])))
  elif w[0]=='MAP':need(len(w)==3 and w[1] not in h,'native census shape');h[w[1]]=int(w[2])
  elif w[0]=='ROUTE':summary.append(list(map(int,w[1:])))
  else:raise RuntimeError('unexpected native ledger')
 need(len(summary)==1 and len(summary[0])==12,'native route count');sid,tier,fl,g,lo,hi,tracks,tile,avx,hit,attempt,on=summary[0]
 need((sid,tier,fl,g,lo,hi,tracks)==(i,n,meta['flags'],meta['gen'],meta['min_y'],meta['max_y'],meta['tracks']) and tile==avx==1,'genuine BW/native Tile24 owner not selected')
 need(hit==attempt==on==0,'G1 incorrectly entered tLife-only atlas')
 end=ORIG[i][2+(n==256)]
 need(len(finish)==1 and finish[0][:3]==[i,end,ORIG[i][4]],'wrong first finish or peeled count')
 need(all(z[0]==i and g<=z[1]<=end for z in ev),'component event provenance/cadence')
 need(h==real and sum(h.values())==ORIG[i][5] and dj(h)==ORIG[i][6],'per-index census differs vs independent/true V14 map')
 return (ev,finish,h),{'first_finish':end,'terminal_peeled':finish[0][2],'last_odd':finish[0][3],'component_checks':len(ev),'event_ledger_sha':dj([ev,finish]),'objects':sum(h.values()),'per_idx_sha':dj(h),'atlas_activation':on,'atlas_attempts':attempt}
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('mode',choices=['prepare','run','all'])
 for key in ('v14-source','v14-build','v15-source','v15-build','work'):p.add_argument('--'+key,required=True,type=Path)
 p.add_argument('--old-json',type=Path);p.add_argument('--unseen-json',type=Path);p.add_argument('--cuda-libdir',type=Path);p.add_argument('--cxx',default=os.environ.get('CXX','c++'));a=p.parse_args()
 roots=[a.v14_source.resolve(),a.v15_source.resolve()];bs=[a.v14_build.resolve(),a.v15_build.resolve()];work=a.work.resolve();work.mkdir(parents=True,exist_ok=True);os.umask(0o077)
 dig=[certify_source(r)for r in roots];need(dig[0]==dig[1],'upstream CUDA sources differ')
 ex=[work/'w14',work/'w15'];seal=work/'prepared.json'
 if a.mode!='run':
  with concurrent.futures.ThreadPoolExecutor(2) as pool:jobs=[pool.submit(build,r,b,e,i,a) for i,(r,b,e) in enumerate(zip(roots,bs,ex))];ds=[j.result()for j in jobs]
  seal.write_text(json.dumps({'checker':sha(Path(__file__).read_bytes()),'cuda':dig[0],'native_elf':ds},sort_keys=True)+'\n');print('DETERMINISTIC_ROUTE_PREPARED CUDA_UNMODIFIED '+dig[0],flush=True)
 if a.mode=='prepare':return
 need(a.old_json and a.unseen_json,'two already verified physical fully indexed V14 JSONs required')
 orig=json.loads(a.old_json.read_text());un=json.loads(a.unseen_json.read_text())
 for rec,sid in ((orig,46417),(un,94684)):
  need(rec.get('rule')=='B3/S23' and rec.get('sym')=='C1' and rec.get('seed')==seedprefix(sid) and rec.get('soups')==100000 and rec.get('max_gen')==25000 and rec.get('sample_indices')==list(range(100000)) and len(rec['sample_censuses'])==100000,'wrong physical full input metadata')
 need(json.loads(seal.read_text())=={'checker':sha(Path(__file__).read_bytes()),'cuda':dig[0],'native_elf':[sha(z.read_bytes())for z in ex]},'prepared source/executables changed');cap=work/'same-vm-only';cap.mkdir(mode=0o700,exist_ok=False)
 ct=0
 for unseen in (0,1):
  for width in (128,256):
   ct+=1;v=subprocess.run([str(ex[0]),'capture',str(cap),str(unseen),str(width)],env=private_env(),capture_output=True,text=True)
   need(v.returncode==0,'dedicated CUDA capture failed (do not retry as natural): '+v.stderr[-350:])
   need(v.stdout.strip()==f'CAPTURE {unseen} {width} 98 {2 if unseen else 1}','capture scope/targets mismatch')
 rows=[]
 for idx,spec in ORIG.items():
  stops={spec[0]:128,spec[1]:256};cur=literal(idx);prev=None;physical=(orig if idx==46417 else un)['sample_censuses'][str(idx)]
  for g in range(spec[1]+1):
   if g in stops:
    n=stops[g];f=cap/f'{idx}.{n}.private.bin';m=verify_capture(f,idx,n,cur,prev)
    arms=[pair(f,e,setting,idx,n,m,physical)for e,setting in ((ex[0],0),(ex[1],0),(ex[1],1))]
    need(arms[0][0]==arms[1][0]==arms[2][0],'first event/phase ledger or APG multiplicity differs between V14,V15 off/on')
    rows.append({**m,**arms[0][1]});print('DETERMINISTIC_NATIVE_ROUTE '+json.dumps(rows[-1],sort_keys=True),flush=True)
   if g<spec[1]:prev,cur=cur,advance(cur)
 need(ct==4 and len(rows)==6,'four captures/six snapshots')
 report={'status':'PASS','unscored':True,'qualification':'forced next-tier admission, not natural capacity retry; native compact host fallback, no optional prefix or resident offload','producer_calls':ct,'shots':rows,'paired_releases':['V14','V15 off','V15 on'],'raw_never_transmitted':True,
  'cuda_src_sha':dig[0],'observer_elf_sha':[sha(z.read_bytes())for z in ex],'legacy_json_sha':[sha(a.old_json.read_bytes()),sha(a.unseen_json.read_bytes())]}
 (work/'route-numeric-only.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');print('DETERMINISTIC_TIER_QA_PASS captures=4 physical_snapshots=6 matched_native_runs=18 no_timing')
if __name__=='__main__':main()
