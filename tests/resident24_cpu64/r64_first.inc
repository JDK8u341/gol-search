// Only the isolated diagnostic includes this inside WorkerContext.
// At a real AVX first observer, save BOTH complete ordered sparse planes BEFORE
// the original first control action. Hardware observes the same preaction point.
struct R64Summary { unsigned long long n=0,waves=0,actual_dev=0,internal=0,exited=0,odd=0,types[8]{},tphase=0;
  ~R64Summary(){if(n){std::fprintf(stderr,"R64_FIRST native=%llu captured=%llu waves=%llu internal=%llu host_gates=%llu odd=%llu paired_tiles=%llu types=",n,actual_dev,waves,internal,exited,odd,tphase);
   for(unsigned i=1;i<8;i++)std::fprintf(stderr,"%s%llu",i==1?"":",",types[i]);std::fprintf(stderr,"\n");}}} qa64sum;
bool qa64_watching=false;int qa64_why=0;std::unique_ptr<ResidentJob> qa64_before;
void qa64_hit(FastSparseGrid24&g,int why){if(!qa64_watching||qa64_why)return;qa64_why=why;qa64_before->g=g;export_r24(*qa64_before);}
static void qa64_die(const char*e,uint64_t idx,int at){std::fprintf(stderr,"R64_FIRST_FAIL %s id=%llu at=%d\n",e,(unsigned long long)idx,at);std::abort();}
static bool qa64_state(const r24::BatchState&a,const r24::BatchState&b){
 if(a.nt!=b.nt||a.na!=b.na||a.live!=b.live||a.last_b4!=b.last_b4||a.last_odd!=b.last_odd||a.overflow!=b.overflow||std::memcmp(a.active,b.active,sizeof(r24::u16)*a.na))return false;
 for(int i=0;i<a.nt;++i){auto&x=a.t[i];auto&y=b.t[i];if(x.x!=y.x||x.y!=y.y||x.pop!=y.pop||x.nz!=y.nz||x.rim!=y.rim||x.dirty!=y.dirty||x.active!=y.active||x.queued!=y.queued||x.prev_nz!=y.prev_nz||std::memcmp(x.nbr,y.nbr,sizeof(x.nbr))||std::memcmp(x.row,y.row,sizeof(x.row))||std::memcmp(x.prev,y.prev,sizeof(x.prev)))return false;}return true;}
static bool qa64_control(const r24::Control&a,const r24::Control&b){return a.at==b.at&&a.count==b.count&&a.ray==b.ray&&a.peel==b.peel&&a.check==b.check&&a.force==b.force&&a.peel_enabled==b.peel_enabled&&!std::memcmp(a.hist,b.hist,sizeof(a.hist));}
static void qa64_joint(ResidentJob&a,ResidentJob&b,const char*why,uint64_t idx){
 export_r24(a);export_r24(b);if(!qa64_state(*a.r,*b.r)||!qa64_control(a.ctrl,b.ctrl)||a.g.in_use!=b.g.in_use||a.g.has_prev_odd!=b.g.has_prev_odd||a.g.soup_idx!=b.g.soup_idx||a.g.start_gen!=b.g.start_gen||a.tracks.size()!=b.tracks.size()||(!a.tracks.empty()&&std::memcmp(a.tracks.data(),b.tracks.data(),a.tracks.size()*sizeof(r24::Track))))qa64_die(why,idx,a.ctrl.at);
 for(unsigned i=0;i<a.g.tiles.size();++i)if(b.g.find_tile(a.g.tiles[i].tx,a.g.tiles[i].ty)!=int(i))qa64_die("slot directory",idx,a.ctrl.at);}
void qa64_first(const uint64_t*cur,const uint64_t*odd,int gen,uint64_t idx){
 if(!use_avx512)qa64_die("requires native AVX512 reference",idx,gen);
 if(!qa64_before)qa64_before=std::make_unique<ResidentJob>();std::unique_ptr<ResidentJob> av=std::make_unique<ResidentJob>(),dv=std::make_unique<ResidentJob>(),prev=std::make_unique<ResidentJob>();
 av->g.load_64x64(cur,odd,gen,idx);dv->g.load_64x64(cur,odd,gen,idx);qa64_joint(*av,*dv,"initial native64 loader",idx);
 qa64_watching=true;qa64_why=0;int waves=0;
 while(!qa64_why&&av->g.in_use){prev->g=av->g;run_stage_b_grid24_body<true>(av->g,false);++waves;if(waves>512)qa64_die("no armed observer",idx,gen);}
 qa64_watching=false;if(!qa64_why||!waves)qa64_die("missing native first observer",idx,gen);
 const int at=qa64_before->ctrl.at;if(at!=gen+4*waves)qa64_die("first native event not at completed four-gen wave",idx,at);
 if(!r24pool)r24pool.reset(r24_pool_new(8));if(!r24pool)qa64_die("no observation pool",idx,gen);
 if(!r64_arm(at))qa64_die("observation arm",idx,at);
 auto hop=[&](int k){export_r24(*dv);dv->ctrl.limit=cfg.max_gen;dv->ctrl.allow=cfg.allow_glider_peeling;dv->ctrl.device_peel=true;
     r24::BatchArg a{0,dv->fresh,dv->r.get(),&dv->ctrl,dv->tracks.data(),int(dv->tracks.size())};a.appended=dv->returned_tracks.data();
     if(!r24_pool_call(r24pool.get(),&a,1,k)||a.why==r24::Gate::capacity||a.rounds!=k)qa64_die("early/refused/missing device prefix",idx,dv->ctrl.at);
     dv->fresh=false;import_r24(*dv,a.rounds);for(int i=0;i<a.added;i++){const auto&t=dv->returned_tracks[i];dv->g.peeled_gliders.push_back({t.x,t.y,int8_t(t.dx),int8_t(t.dy),t.at,t.m9,t.m25});}
     if(a.why!=r24::Gate::run)run_stage_b_grid24_body<true>(dv->g,a.post);return a.why;};
 if(waves>1&&hop(waves-1)!=r24::Gate::run)qa64_die("prior hardware event before actual first",idx,at);
 qa64_joint(*prev,*dv,"both planes/ordered metadata immediately before first wave",idx);
 auto reached=hop(1);auto ev=std::make_unique<r24::BatchState>();r24::Control ctl{};
 if(r64_read(ev.get(),&ctl)!=1||!qa64_state(*qa64_before->r,*ev)||!qa64_control(qa64_before->ctrl,ctl)||ctl.limit!=cfg.max_gen||ctl.allow!=cfg.allow_glider_peeling||!ctl.device_peel)qa64_die("native preaction != real device preaction",idx,at);
 qa64_joint(*av,*dv,"both planes, tracks, clocks AFTER true first event",idx);
 ++qa64sum.n;++qa64sum.actual_dev;qa64sum.waves+=waves;qa64sum.odd+=ev->last_odd;qa64sum.tphase+=ev->nt;++qa64sum.types[qa64_why];if(reached==r24::Gate::run)++qa64sum.internal;else ++qa64sum.exited;
}
