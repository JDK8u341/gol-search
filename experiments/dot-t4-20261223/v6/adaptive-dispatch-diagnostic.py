#!/usr/bin/env python3
"""Unscored, source-pinned host diagnosis of the adaptive row gate. Run only in a disposable source copy."""
import hashlib,pathlib,sys
p=pathlib.Path(sys.argv[1])/'src/engines/gun_adaptive_rows.hpp'
if hashlib.sha256(p.read_bytes()).hexdigest()!='2f8a245aa23d49b6f2352668d4e9fd0b3506ca1921ae05921208528de9f4d5f2':
    raise SystemExit('unexpected/already-instrumented header; refusing to modify')
s=p.read_text()
def sub(a,b):
    global s
    if s.count(a)!=1:raise SystemExit('expected exactly one instrumentation anchor: '+a)
    s=s.replace(a,b)
sub('namespace golx::detail {','''#include <atomic>
#include <cstdio>
namespace golx::detail {
struct AdaptiveAudit {
 std::atomic<unsigned long long> gate{},eligible{},on{},ctor{},packed{},steps{},expand{};
 ~AdaptiveAudit(){std::fprintf(stderr,"ADAPT_AUDIT: gate=%llu eligible_and_getenv=%llu enabled=%llu ctor=%llu packed_loads=%llu packed_steps=%llu expansion=%llu\\n",gate.load(),eligible.load(),on.load(),ctor.load(),packed.load(),steps.load(),expand.load());}
};
inline AdaptiveAudit adaptive_audit;
''')
sub('const auto* t=cr.orbit_table();','''const auto* t=cr.orbit_table();
        if(adaptive_audit.gate.fetch_add(1,std::memory_order_relaxed)==0)
          std::fprintf(stderr,"ADAPT_LUT: tier=%d orbits=%d life_patch=%d two_i_birth=%d four_q_birth=%d two_i_flip=%d four_q_flip=%d\\n",
            int(cr.tier()),int(t!=nullptr),t?int(t->life_patch):-99,t?int(t->two_i.birth):-99,t?int(t->four_q.birth):-99,t?int(t->two_i.flip):-99,t?int(t->four_q.flip):-99);''')
sub('        const char* e=std::getenv("GOLX_GUN_ADAPTIVE_ROWS");','''        adaptive_audit.eligible.fetch_add(1,std::memory_order_relaxed);
        const char* e=std::getenv("GOLX_GUN_ADAPTIVE_ROWS");''')
sub("        return e&&e[0]=='1'&&e[1]=='\\0';","        const bool on=e&&e[0]=='1'&&e[1]=='\\0';if(on)adaptive_audit.on.fetch_add(1,std::memory_order_relaxed);return on;")
sub('        allowed=enabled(*cr);','        adaptive_audit.ctor.fetch_add(1,std::memory_order_relaxed);allowed=enabled(*cr);')
sub('        thin=true;','        adaptive_audit.packed.fetch_add(1,std::memory_order_relaxed);thin=true;')
sub('            Sum z;','            adaptive_audit.steps.fetch_add(1,std::memory_order_relaxed);Sum z;')
sub('    void expand() {','    void expand() {\n        adaptive_audit.expand.fetch_add(1,std::memory_order_relaxed);')
p.write_text(s)
print('APPLIED unscored host-only ADAPT diagnostic. Rebuild target golx in this copy. Use pristine binaries for ALL scored timing.')
