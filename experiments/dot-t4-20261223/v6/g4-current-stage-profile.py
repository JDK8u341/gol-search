#!/usr/bin/env python3
"""Build an UNSCORED, source-pinned G4 stage sampler, using only one disposable host object.

Usage: python g4-current-stage-profile.py SOURCE BUILD EMPTY_DIAG_DIRECTORY [--emit-only]
SOURCE and BUILD must refer to the same already-built V6A or V6A+rule-fleet revision.
They are never modified. Use the resulting DIAG/golx-g4-stages with the unchanged actual
gun CLI arguments and flags. Compare its normalized output to its matching unmodified CLI.
Default: G4_STAGE, monotonic/process/caller-thread clocks in ns plus count (after timer).
Optional GOLX_G4_STAGE_DETAIL=1: inclusive calling-thread CPU sums, counts, maxima for
named verifier operations; nested times must NOT be added. Not for scored measurements.
No board, seed, identifier or result record is logged by this helper.
"""
import argparse
import hashlib
import pathlib
import re
import shlex
import subprocess

SRC_SHA = {
    '897d5f69f6419f49e38493712277c9a402a70b8799b79ab7fcdb6345d5bd417e': 'V6A',
    '89a201286385c3c0005111b50ff154b894629b614250789f7656161b54cad0ea': 'V6A+rule-fleet',
}

PRE = r'''
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <time.h>
namespace {
using NST=unsigned long long;
static NST probe_clock(clockid_t c) {
    timespec t{}; clock_gettime(c,&t);return NST(t.tv_sec)*1000000000ull+NST(t.tv_nsec);
}
struct G4InnerSample {
    std::atomic<NST> calls{},ns{},longest{};
};
enum G4PhaseId { g4_strict, g4_activity, g4_strip, g4_peel, g4_select, g4_probe, g4_advance, g4_phase_count };
static const char* g4_labels[]{"math_verify","radius2_activity","component_strip","bystander_peel","phase_select","period_probe","interval_flight"};
G4InnerSample g4_inner[g4_phase_count];
static bool g4_detail(){
    static const bool b=[](){const char*v=std::getenv("GOLX_G4_STAGE_DETAIL");return v&&v[0]=='1'&&!v[1];}();
    return b;
}
struct G4Scope {
    G4PhaseId id; NST start;
    explicit G4Scope(G4PhaseId i):id(i),start(g4_detail()?probe_clock(CLOCK_THREAD_CPUTIME_ID):0){}
    ~G4Scope(){if(!start)return;const NST dt=probe_clock(CLOCK_THREAD_CPUTIME_ID)-start;
        auto& s=g4_inner[id];s.calls.fetch_add(1,std::memory_order_relaxed);s.ns.fetch_add(dt,std::memory_order_relaxed);
        NST old=s.longest.load(std::memory_order_relaxed);
        while(old<dt&&!s.longest.compare_exchange_weak(old,dt,std::memory_order_relaxed)){}
    }
};
struct G4Stages {
    struct Point {const char* label; NST wall,process,thread,value;};
    std::array<Point,160> slots; std::atomic<unsigned> next{};
    void put(const char*label,NST v=0){
        unsigned i=next.fetch_add(1,std::memory_order_relaxed);if(i>=slots.size())return;
        slots[i]={label,probe_clock(CLOCK_MONOTONIC),probe_clock(CLOCK_PROCESS_CPUTIME_ID),probe_clock(CLOCK_THREAD_CPUTIME_ID),v};
    }
    void dump() {
        unsigned n=std::min<unsigned>(next.load(),slots.size());
        std::sort(slots.begin(),slots.begin()+n,[](const Point&a,const Point&b){return a.wall<b.wall;});
        for(unsigned i=0;i<n;++i){const auto& p=slots[i];
            std::fprintf(stderr,"G4_STAGE %s %llu %llu %llu %llu\n",p.label,p.wall,p.process,p.thread,p.value);}
        if(next.load()>slots.size())std::fprintf(stderr,"G4_STAGE_OVERFLOW %u\n",next.load());
        if(g4_detail())for(unsigned i=0;i<g4_phase_count;++i)std::fprintf(stderr,"G4_INCLUSIVE %s %llu %llu %llu\n",g4_labels[i],
            g4_inner[i].calls.load(),g4_inner[i].ns.load(),g4_inner[i].longest.load());
    }
};
struct G4StageExit {G4Stages& log;const char* label;NST v;~G4StageExit(){log.put(label,v);}};
}
'''

def replace(src,old,new):
    if src.count(old)!=1:
        raise ValueError(f'phase anchor must occur once: {old!r}; found {src.count(old)}')
    return src.replace(old,new)

def instrument(src):
    t='const auto t_start = std::chrono::steady_clock::now();'
    src=replace(src,t,t+'\n    G4Stages g4t;g4t.put("gun.begin");')
    for t,extra in [
        ('const bool try_gpu = (cfg.use_gpu && cuda::is_cuda_available());','g4t.put("gun.available",try_gpu);'),
        ('gpu_plan = cuda::build_gpu_rule_plan(compiled);','g4t.put("gun.rule_plan");'),
        ('gpu_ship_table = cuda::build_gpu_ship_peel_table(compiled);','g4t.put("gun.ship_plan");'),
        ('for (auto h : hits) inputs.push_back(load_rows(h,tmp));','g4t.put("gun.checkpoint.input_ready",inputs.size());'),
        ('accept_chunk_records(chunk_recs);','g4t.put("gun.accept.end",all_verified.size());')]:
        src=replace(src,t,t+'\n'+extra)
    t='gpu = screen_gpu(base + offset, n, hits);'
    src=replace(src,t,'g4t.put("gun.screen.begin",n);\n'+t+'\ng4t.put("gun.screen.end",hits.size());')
    t='if (pending.valid()) pending.get();'
    src=replace(src,t,'g4t.put("gun.checkpoint.end",checkpoints.size());\n'+t)
    t='const std::vector<cuda::CudaGunCheckpoint>& state) {'
    src=replace(src,t,t+'\n g4t.put("gun.verify.begin",hits.size());G4StageExit g4ve{g4t,"gun.verify.end",hits.size()};')
    t='const auto t_end = std::chrono::steady_clock::now();'
    src=replace(src,t,t+'\n g4t.put("gun.end",all_verified.size());g4t.dump();')
    for t,id_ in [
        ('bool require_k1_bbox_clearance, bool* strict_on_success=nullptr) {','strict'),
        ('Radius2Activity(const Pattern2D& p,const CompiledRule& compiled,int period) {','activity'),
        ('had_ships = false;\n        std::vector<MooreComponent> comps','strip'),
        ('auto peel_inert_bystanders = [&](Pattern2D& core_pat, int pg, PeelProof* proof) {','peel'),
        ('auto try_phase_adjust_and_verify = [&](Pattern2D cand_core, int pg, int settle_g) -> bool {','select'),
        ('auto run_probe = [&](auto& probe,const Pattern2D& core, int settle_gen, LaterCore* later) {','probe'),
        ('auto advance_flight=[&](int end,bool settling) {','advance'),
    ]:
        if id_=='strip': src=replace(src,t,'G4Scope g4d(g4_strip);\n        '+t)
        else: src=replace(src,t,t+'\n G4Scope g4d(g4_'+id_+');')
    return PRE+src

def build(src,builddir,out,emit_only):
    src,builddir,out=map(lambda p:pathlib.Path(p).resolve(),(src,builddir,out))
    if out in (src,builddir) or src in out.parents or builddir in out.parents:
        raise ValueError('diagnostic directory must be outside the source and original build')
    if out.exists() and any(out.iterdir()):raise ValueError('use an empty diagnostic directory')
    e=src/'src'/'engines'; original=(e/'gun_engine.cpp').read_bytes()
    digest=hashlib.sha256(original).hexdigest()
    if digest not in SRC_SHA:raise ValueError(f'unrecognized gun source SHA256 {digest}; no output created')
    text=instrument(original.decode())
    out.mkdir(parents=True,exist_ok=True);cpp=out/'g4-stages.cpp';cpp.write_text(text)
    print('pinned', SRC_SHA[digest], digest, 'one host source', cpp, flush=True)
    if emit_only:return
    # Use the original CMake Unix Makefiles flags and executable link dependencies.
    # For other generators, use --emit-only and the matching host compile/link rule.
    fm=builddir/'CMakeFiles/golx_lib.dir/flags.make';lp=builddir/'CMakeFiles/golx.dir/link.txt'
    flags=fm.read_text();link=shlex.split(lp.read_text())
    cfg=[]
    for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS'):
        match=re.search('^'+key+r' = ?(.*)$',flags,re.M)
        if match:cfg+=shlex.split(match[1])
    link=[w for w in link if not w.startswith('-Wl,--dependency-file=')]
    obj=out/'g4-stages.o';exe=out/'golx-g4-stages'
    subprocess.run([link[0],*cfg,'-I'+str(e),'-c',cpp,'-o',obj],cwd=builddir,check=True)
    at=link.index('-o');link[at:at]=[str(obj)];link[link.index('-o')+1]=str(exe)
    subprocess.run(link,cwd=builddir,check=True)
    print('UNSCORED sidecar:',exe,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('source','build','out'):a.add_argument(k)
    a.add_argument('--emit-only',action='store_true')
    z=a.parse_args();build(z.source,z.build,z.out,z.emit_only)
