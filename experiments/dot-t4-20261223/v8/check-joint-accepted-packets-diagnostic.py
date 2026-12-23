"""Private, unscored diagnostic for resident24_mixed. Never edit or time production. Invoke inside unchanged T4 runtime. 
python packet_oracle.py MIXED_QA_DIR JOINT JOINT_BUILD DIE_DIR --device /path/to/nvcc
Reuses only already-built non-worker objects in the exact failed MIXED_QA_DIR. Rebuilds its observer with an actual native AVX per-accepted-packet comparison.
MX_WATCH_ID can select a local suspect id; '*' tests all, no seed IDs embedded in either path.
"""
import sys,subprocess,shlex,re,shutil
from pathlib import Path
M,C,B,O=map(lambda x:Path(x).resolve(),sys.argv[1:5]); O.mkdir(parents=True,exist_ok=True); mock='--mock' in sys.argv
def one(s,a,b):
 assert s.count(a)==1,(s.count(a),a[:120]);return s.replace(a,b)
src=(M/'combined_observer.cpp').read_text()
h=r"""
    // Test-only: post-transfer, pre-import. Actual authorized source j.g has
    // not been mutated by the in-flight group; native assistance targets only
    // the disjoint unsubmitted tail. Compare the complete accepted reply.
    void mx_packet(ResidentJob& j,const r24::BatchArg&a,bool peel) {
      const char*who=std::getenv("MX_WATCH_ID");
      if(!who||(*who!='*'&&std::strtoull(who,nullptr,10)!=j.g.soup_idx))return;
      if(a.why==r24::Gate::capacity){std::fprintf(stderr,"MXP_CAP at=%d\n",j.g.total_gen());return;}
      const auto id=j.g.soup_idx;const int input=j.g.total_gen();static thread_local unsigned ordinal=0; ++ordinal;
      auto die=[&](const char*why,int at,int lhs,int rhs){std::fprintf(stderr,"MXP_BAD cause=%s ordinal=%u source_at=%d at=%d lhs=%d rhs=%d reason=%d rounds=%d post=%d\n",why,ordinal,input,at,lhs,rhs,int(a.why),a.rounds,a.post);std::abort();};
      static thread_local std::unique_ptr<WorkerContext> ww;
      if(!ww)ww=std::make_unique<WorkerContext>(cfg,rule,compiled,cpu,0);auto&w=*ww;
      auto p=std::make_unique<ResidentJob>();p->g=j.g;auto&g=p->g;
      auto expose=[&](){if(g.tiles.size()>r24::C24||g.active_tiles.size()>r24::C24)die("AVX capacity exceeded while physical accepted",g.total_gen(),int(g.tiles.size()),int(g.active_tiles.size()));
          export_r24(*p);p->ctrl.limit=cfg.max_gen;p->ctrl.allow=cfg.allow_glider_peeling;p->ctrl.device_peel=peel;
      };expose();const int initial=int(p->tracks.size());int rounds=0; bool after=false;r24::Gate gate=r24::Gate::run;
      while(rounds<256){
        gate=r24::pre(*p->r,p->ctrl);if(gate!=r24::Gate::run)break;const int at=g.total_gen();
        if(w.use_avx512){if(w.cpu.avx512vpopcntdq)w.step4_grid24_avx512(g);else w.step4_grid24_avx512_bw(g);}else w.step4_grid24_avx2(g);
        g.active_tiles.swap(g.next_active_tiles);g.gen+=4;g.has_prev_odd=true;g.pop_hist[g.pop_count++&31]=g.live_pop;++rounds;
        expose();auto &c=p->ctrl;auto &r=*p->r;gate=r24::post(r,c,p->tracks.data(),int(p->tracks.size()));
        if(gate==r24::Gate::possible_peel&&peel&&c.at<c.force&&!(c.at>=c.check&&r24::periodic(c))){
            int upper=0;bool anchor=false;for(auto ix:g.active_tiles){const int pop=g.tiles[ix].pop;upper+=pop==5;anchor|=pop!=0&&pop!=5;}
            if(anchor&&int(p->tracks.size())+upper<=r24::T24){
                auto was=g.peeled_gliders.size();w.try_peel_gliders_24(g);
                if(g.peeled_gliders.size()>was){gate=r24::Gate::run;c.ray=0;c.peel=c.at+32;}
            }
        }
        g.next_ray_gen=c.ray;g.next_peel_gen=c.peel;expose();
        if(gate!=r24::Gate::run){after=true;break;}
        if(g.total_gen()!=at+4)die("invalid native step",at,int(g.total_gen()),at+4);
      }
      auto&r=*p->r;const auto&d=*j.r;int at=g.total_gen();
      if(a.rounds!=rounds||a.post!=after||a.why!=gate)die("earliest gate",at,int(gate),int(a.why));
      if(r.nt!=d.nt||r.na!=d.na||r.live!=d.live||r.last_b4!=d.last_b4||r.last_odd!=d.last_odd||r.overflow!=d.overflow)die("phase/pop/active",at,r.na,d.na);
      for(int i=0;i<r.na;++i)if(r.active[i]!=d.active[i])die("active order",at,i,r.na);
      for(int i=0;i<r.nt;++i){auto&x=r.t[i];auto&y=d.t[i];
          if(x.x!=y.x||x.y!=y.y||x.pop!=y.pop||x.nz!=y.nz||x.rim!=y.rim||x.dirty!=y.dirty||x.active!=y.active||x.queued!=y.queued||x.prev_nz!=y.prev_nz||memcmp(x.nbr,y.nbr,sizeof(x.nbr)))die("tile metadata",at,i,r.nt);
          if(memcmp(x.row,y.row,sizeof(x.row)))die("even plane/ghost",at,i,r.nt);
          if(memcmp(x.prev,y.prev,sizeof(x.prev)))die("odd predecessor",at,i,r.nt);}
      auto&x=p->ctrl;auto&y=j.ctrl;
      if(x.at!=y.at||x.count!=y.count||x.ray!=y.ray||x.peel!=y.peel||x.check!=y.check||x.force!=y.force||x.peel_enabled!=y.peel_enabled||x.allow!=y.allow||x.limit!=y.limit||x.device_peel!=y.device_peel||memcmp(x.hist,y.hist,sizeof(x.hist)))die("control/ring",at,x.ray,y.ray);
      if(initial!=a.ntracks||int(p->tracks.size())-initial!=a.added)die("native ledger count",at,int(p->tracks.size())-initial,a.added);
      for(int i=0;i<a.added;++i){auto&x=p->tracks[initial+i],&y=a.appended[i];if(x.x!=y.x||x.y!=y.y||x.dx!=y.dx||x.dy!=y.dy||x.at!=y.at||x.m9!=y.m9||x.m25!=y.m25)die("native even/odd track",at,i,a.added);}
      std::fprintf(stderr,"MXP_EXACT index=%llu from=%d at=%d waves=%d gate=%u post=%d odd=%d added=%d\n",(unsigned long long)id,input,at,rounds,unsigned(gate),int(after),int(r.last_odd),a.added);
    }
"""
def host_observer(z):
 pre = r"""
    // Read-only watch, never used by the comparison or release. Canonical
    // phase/ledger and cache files remain inside this one test runtime.
    mutable bool mxg_active=false;
    unsigned mxg_n=0;
    bool mxg_ret(unsigned site,bool result)const{
       if(mxg_active)std::fprintf(stderr,"MXC_RETURN site=%u yes=%d\n",site,int(result));
       return result;
    }
    bool mxg_check(FastSparseGrid24&g,int horizon,int at,bool*coll){
      const char* wid=std::getenv("MX_WATCH_ID");const char* dir=std::getenv("MX_TRACE_DIR");
      if(!wid||*wid=='*'||!dir||std::strtoull(wid,nullptr,10)!=g.soup_idx)
          return check_fast_comps_stabilized(horizon,&g.peeled_gliders,at,coll);
      ++mxg_n;char path[4096];auto op=[&](const char*what,const char*mode){if(std::snprintf(path,sizeof(path),"%s/%09d-%s",dir,at,what)>=int(sizeof(path)))std::abort();auto*f=std::fopen(path,mode);if(!f)std::abort();return f;};
      auto*f=op("states.bin","ab");auto wr=[&](const void*p,size_t n){if(n&&std::fwrite(p,1,n,f)!=n)std::abort();};
      auto u64=[&](auto v){auto x=static_cast<uint64_t>(v);wr(&x,sizeof x);};
      u64(0x5141475354415445ull);u64(g.start_gen);u64(g.gen);u64(g.total_gen());u64(g.has_prev_odd);u64(g.in_use);u64(g.peel_enabled);u64(g.last_b4);u64(g.last_stab_odd);u64(g.live_pop);
      u64(g.next_peel_gen);u64(g.next_ray_gen);u64(g.next_check_gen);u64(g.unconditional_next);u64(g.pop_count);for(int j=1;j<=std::min(g.pop_count,32);j++)u64(g.pop_hist[(g.pop_count-j)&31]);
      u64(g.active_tiles.size());for(auto i:g.active_tiles)u64(i);u64(g.tiles.size());for(auto&t:g.tiles){u64(t.tx);u64(t.ty);u64(t.pop);u64(t.nbr_nz_mask);u64(t.rim_wm);u64(t.dirty_mask);u64(t.active);u64(t.queued);u64(t.r1_nz);for(auto k:t.nbr)u64(k);wr(t.row,sizeof(t.row));wr(t.r1+4,24*sizeof(t.r1[0]));}
      u64(g.peeled_gliders.size());for(auto&t:g.peeled_gliders){u64(t.x0);u64(t.y0);u64(t.dx);u64(t.dy);u64(t.gen_peeled);u64(t.m9);u64(t.m25_r1);}
      if(std::fclose(f))std::abort();
      auto cache=[&](const char*what){auto*q=op(what,"a");size_t i=0;for(const auto&fc:fast_comps){auto*e=fc.is_8x8?bb_cache.find(fc.bb):nullptr;
         std::fprintf(q,"%zu %d %d %lld %lld %lld %lld %016llx %d %u %d %d %d %d %d %d",i++,int(fc.in_active_tile),int(fc.is_8x8),(long long)fc.min_x,(long long)fc.max_x,(long long)fc.min_y,(long long)fc.max_y,(unsigned long long)fc.bb,e?int(e->flags):-1,e?unsigned(e->period):0,e?e->dx:0,e?e->dy:0,e?int(e->env_l):0,e?int(e->env_r):0,e?int(e->env_t):0,e?int(e->env_b):0);
         if(e&&(e->flags&4)&&e->code_id<id_to_code.size())std::fprintf(q," %s",id_to_code[e->code_id].c_str());std::fputc(10,q);}if(std::fclose(q))std::abort();};
      cache("pre-cache.log");mxg_active=true;std::fprintf(stderr,"MXC_PRE at=%d maxp=%d odd=%d waves=%d tracks=%zu active=%zu components=%zu\n",at,horizon,int(g.last_stab_odd),g.pop_count,g.peeled_gliders.size(),g.active_tiles.size(),fast_comps.size());
      bool ret=check_fast_comps_stabilized(horizon,&g.peeled_gliders,at,coll);
      mxg_active=false;cache("post-cache.log");auto*qs=op("geometry.log","a");
      for(auto&v:stat_boxes_scratch)std::fprintf(qs,"S %lld %lld %lld %lld\n",(long long)v.x0,(long long)v.x1,(long long)v.y0,(long long)v.y1);
      for(auto&v:movers_scratch)std::fprintf(qs,"M %lld %lld %lld %lld %lld %lld %lld\n",(long long)v.x0,(long long)v.x1,(long long)v.y0,(long long)v.y1,(long long)v.p,(long long)v.dx,(long long)v.dy);
      if(std::fclose(qs))std::abort();std::fprintf(stderr,"MXC_VERDICT at=%d stable=%d peeled_collision=%d stat=%zu movers=%zu\n",at,int(ret),int(*coll),stat_boxes_scratch.size(),movers_scratch.size());return ret;
    }
"""
 a=z.index("    bool check_fast_comps_stabilized(");b=z.index("    void finish_stage_b_grid(",a);w=z[a:b];tags=[]
 def site(m):
  tags.append(m[1]);return 'return mxg_ret('+str(len(tags))+','+m[1]+');'
 w=re.sub(r'return (false|true);',site,w);assert len(tags)>=8
 z=z[:a]+pre+w+z[b:];q='if (check_fast_comps_stabilized(large_max_p, &g.peeled_gliders, tg, &peel_coll)) {';z=one(z,q,'if (mxg_check(g,large_max_p,tg,&peel_coll)) {')
 return z
src=host_observer(src)
src=one(src,'    struct R24Spare {',h+'    struct R24Spare {')
q='auto&j=r24jobs[a.slot];j.fresh=false;';src=one(src,q,q+'mx_packet(j,a,device_peel);')
(O/'probe.cpp').write_text(src)
flags=(B/'CMakeFiles/golx_lib.dir/flags.make').read_text();cfg=sum((shlex.split(m[1]) if(m:=re.search('^'+k+r' = ?(.*)$',flags,re.M))else [] for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')),[])
argv=[x for x in shlex.split((B/'CMakeFiles/golx.dir/link.txt').read_text()) if not x.startswith('-Wl,--dependency-file=')]
cc=[argv[0],'-DGOLX_HAS_CUDA=1','-DGOLX_HAS_RESIDENT24=1','-I'+str(C/'include'),'-I'+str(C/'src/engines'),'-I'+str(C/'src/cuda/resident24'),'-I'+str(C/'tests/resident24_forward'),*cfg,'-ffunction-sections','-fdata-sections','-c',str(O/'probe.cpp'),'-o',str(O/'probe.o')]
subprocess.run(cc,cwd=B,check=True);i=next(i for i,x in enumerate(argv) if 'src/cli/main.cpp.o' in x);objs=[M/'load.o',O/'probe.o',M/'provider.o',M/('expected.o' if mock else 'pfx.o'),M/'pool.o']+([] if mock else [M/'faults.o'])
argv[i:i+1]=list(map(str,objs));argv[argv.index('-o')+1]=str(O/'probe');argv+=['-Wl,--gc-sections']
if not mock:
 nv=sys.argv[sys.argv.index('--device')+1];kit=Path(shutil.which(nv) or nv).resolve().parent.parent;argv+=['-L'+str(p) for p in (kit/'lib64',kit/'lib',kit/'targets/x86_64-linux/lib') if p.is_dir()]+['-lcudart','-ldl','-pthread']
subprocess.run(argv,cwd=B,check=True)
# Build an ABI-matched unaffected pristine worker/loader with the same private terminal-watch surface.
if '--reference' in sys.argv:
 R=Path(sys.argv[sys.argv.index('--reference')+1]).resolve(); assert R!=C
 (O/'pristine.cpp').write_text(host_observer((M/'pristine_observer.cpp').read_text()))
 oldcc=[cc[0],'-I'+str(R/'include'),'-I'+str(R/'src/engines'),'-I'+str(R/'src/cuda/resident24'),*cc[1:]]
 oldcc[oldcc.index(str(O/'probe.cpp'))]=str(O/'pristine.cpp');oldcc[oldcc.index(str(O/'probe.o'))]=str(O/'pristine.o');subprocess.run(oldcc,cwd=B,check=True)
 oldcmd=list(argv);oldcmd[oldcmd.index(str(M/'load.o'))]=str(M/'oldload.o');oldcmd[oldcmd.index(str(O/'probe.o'))]=str(O/'pristine.o')
 oldcmd.remove(str(M/'provider.o'));oldcmd.remove(str(M/('expected.o' if mock else 'pfx.o')));oldcmd[oldcmd.index(str(O/'probe'))]=str(O/'probe-pristine')
 subprocess.run(oldcmd,cwd=B,check=True)
print('MXP: actual accepted-call AVX plus optional separate immutable native terminal trace linked. Private traces and inputs never leave this runtime. Diagnostic only.',flush=True)
