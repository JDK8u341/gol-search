// Test-only joint replay of 335 authentic CPU64 and 38 sampled original B256
// handoffs. Inputs are generated separately on the test machine; no raw export.
#include "golx/cuda/soup_cuda.hpp"
#include "golx/engines/soup_engine.hpp"
#ifndef MX_PRISTINE
#include "qa_provider.hpp"
#endif
#include <array>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
using namespace golx::cuda;
static void must(bool b,const char*m){if(!b)throw std::runtime_error(m);}
struct M {unsigned origin,gen,tracks;};
static std::map<unsigned,M> expected;
struct Input {std::vector<GpuSoupCompactHeader> h;std::vector<uint64_t> b;};
static Input A,B;static std::vector<GpuExportedShip> tr;
static void load(const char*pa,const char*pb){
 char magic[8];std::ifstream a(pa,std::ios::binary),b(pb,std::ios::binary);must(a.read(magic,8)&&!memcmp(magic,"R64RAW01",8),"CPU64 source");
 while(a.peek()!=std::char_traits<char>::eof()){uint32_t v[2];must(bool(a.read((char*)v,8)),"64 header");
  auto n=A.b.size();A.b.resize(n+128);must(bool(a.read((char*)(A.b.data()+n),1024)),"64 planes");GpuSoupCompactHeader h{};h.flags=GPU_SOUP_PROMOTE_CPU_64;h.local_idx=v[0];h.gen=v[1];h.min_y=0;h.max_y=63;h.payload_off=n;A.h.push_back(h);must(expected.emplace(v[0],M{64,v[1],0}).second,"64 duplicate");}
 must(b.read(magic,8)&&!memcmp(magic,"GLB2CA01",8),"B256 source");
 while(b.peek()!=std::char_traits<char>::eof()){int32_t v[6];must(bool(b.read((char*)v,24))&&v[0]>=0&&v[0]<100000&&v[4]>=0&&v[4]<96&&v[5]>0&&v[5]<=256&&v[5]==v[3]-v[2]+1,"B256 header");
  GpuSoupCompactHeader h{};h.flags=GPU_SOUP_PROMOTE_CPU_256;h.local_idx=v[0];h.gen=v[1];h.min_y=v[2];h.max_y=v[3];h.peeled_cnt=v[4];h.peeled_off=tr.size();h.payload_off=B.b.size()/4;
  auto n=B.b.size();B.b.resize(n+8*v[5]);must(bool(b.read((char*)(B.b.data()+n),64*v[5])),"B256 phases");
  for(int j=0;j<v[4];j++){int t[7];must(bool(b.read((char*)t,28)),"B256 track");tr.push_back({int16_t(t[0]),int16_t(t[1]),int8_t(t[2]),int8_t(t[3]),uint8_t(t[4]),uint8_t(t[5]),t[6]});}
  B.h.push_back(h);must(expected.emplace(v[0],M{256,unsigned(v[1]),unsigned(v[4])}).second,"duplicate between or within cohorts");}
 must(A.h.size()==335&&B.h.size()==38&&tr.size()==273,"wrong authentic inputs");
 auto cmp=[](const auto&a,const auto&b){return a.local_idx<b.local_idx;};std::sort(A.h.begin(),A.h.end(),cmp);std::sort(B.h.begin(),B.h.end(),cmp);
}
static std::mutex mu;static std::set<unsigned> prior_prefix_jobs;static std::map<unsigned,unsigned> loaded,prefix_read;
static std::map<std::pair<void*,int>,unsigned> slots;
static unsigned recycle64to256=0,recycle256to64=0;
static std::atomic<unsigned long long> countv[2][8]{};
static std::array<std::atomic<unsigned>,100000> id_waves{};
extern "C" void mx_admit(void* worker,int slot,unsigned id,unsigned origin,int gen,size_t tracks,bool fresh){
 std::lock_guard<std::mutex>lk(mu);const auto m=expected.at(id);
 must(origin==m.origin&&gen==int(m.gen)&&tracks==m.tracks,"incorrect source identity, generation or initial track ledger");must(++loaded[id]==1,"double admission or direct replay of entire soup");
 if(slot>=0){must(fresh,"slot freshness");auto&past=slots[{worker,slot}];recycle64to256+=past==64&&origin==256;recycle256to64+=past==256&&origin==64;past=origin;}
}
extern "C" void mx_work(unsigned origin,int col,int n){must((origin==64||origin==256)&&col>=0&&col<8&&n>=0,"unknown or wrong work source");countv[origin==256][col]+=n;}
// Exact byte snapshots, including original header, both payload planes and immutable trajectory records.
template<class V>std::vector<unsigned char> snap(const V&v){std::vector<unsigned char>z(sizeof(typename V::value_type)*v.size());if(!z.empty())memcpy(z.data(),v.data(),z.size());return z;}
template<class V>bool same(const V&v,const std::vector<unsigned char>&z){return z.size()==sizeof(typename V::value_type)*v.size()&&(z.empty()||!memcmp(z.data(),v.data(),z.size()));}
struct Chunk {unsigned base=0;std::vector<GpuSoupCompactHeader>a,b;};
#ifndef MX_PRISTINE
struct Wrap {void* src;const Chunk*q;};
static bool read_tagged(void*p,unsigned i,const GpuSoupCompactHeader& h,GpuProducedPrefix&z){auto&w=*(Wrap*)p;const auto&q=*w.q;
 must(i<q.b.size()&&&h==q.b.data()+i&&h.flags==GPU_SOUP_PROMOTE_CPU_256&&z.view_count==q.b.size(),"CPU64/foreign header -> producer packet");
 unsigned id=q.base+h.local_idx;const auto m=expected.at(id);must(m.origin==256&&m.gen==unsigned(h.gen)&&m.tracks==h.peeled_cnt,"wrong producer epoch");
 {std::lock_guard<std::mutex>lk(mu);must(++prefix_read[id]==1,"duplicate prefix read");}return fqa::read(w.src,i,h,z);}
#endif
namespace golx::cuda {
bool is_cuda_available(){return true;}
bool eval_soups_stage_a_cuda_baseline(const std::array<uint8_t,512>&,const std::vector<SoupSeed>&,int,std::vector<CudaSoupOutcome>&){return false;}
bool screen_ash_periods_cuda(const GpuRulePlan&,int,const std::vector<const Pattern2D*>&,std::vector<uint8_t>&){return false;}
bool eval_soups_pipeline_view_cuda(const GpuRulePlan&,const GpuSoupBatchConfig&cfg,const GpuSoupViewCallback&cb,const GpuSoupHostSeedFn&){
 const std::string sched=std::getenv("MX_SCHEDULE");std::vector<Chunk> batches;
 if(sched=="bins"){batches.resize(7);for(unsigned k=0;k<7;k++)batches[k].base=16384*k;
  auto add=[&](const Input&t,bool small){for(auto h:t.h){auto&q=batches.at(h.local_idx/16384);h.local_idx-=q.base;(small?q.a:q.b).push_back(h);}};add(A,true);add(B,false);
 }else if(sched=="stress"){size_t ai=0,bi=0;while(ai<A.h.size()||bi<B.h.size()){const size_t qidx=batches.size();batches.emplace_back();auto&q=batches.back();size_t an=qidx?17:3,bn=qidx?3:8;
  for(size_t i=0;i<an&&ai<A.h.size();i++)q.a.push_back(A.h[ai++]);for(size_t i=0;i<bn&&bi<B.h.size();i++)q.b.push_back(B.h[bi++]);
  if(qidx%2)std::reverse(q.a.begin(),q.a.end());else std::reverse(q.b.begin(),q.b.end());
 }}else{must(sched=="full","schedule");batches.resize(1);batches[0].a=A.h;batches[0].b=B.h;}
 const auto ac=snap(A.b),bc=snap(B.b),at=snap(A.h),bt=snap(B.h),st=snap(tr);unsigned both=0;for(auto&q:batches){const auto av=snap(q.a),bv=snap(q.b);GpuSoupChunkView v{};v.base_soup_idx=q.base;v.n_a_items=q.a.size();v.a_headers=q.a.data();v.a_payload=A.b.data();v.n_b2_items=q.b.size();v.b2_headers=q.b.data();v.b2_payload=B.b.data();v.n_peeled_ships=tr.size();v.peeled_ships=tr.data();both+=!!v.n_a_items&&!!v.n_b2_items;
#ifndef MX_PRISTINE
 void*p=nullptr;Wrap w{};if(cfg.enable_producer_prefix&&v.n_b2_items){p=fqa::make(q.b.data(),q.b.size(),B.b.data(),B.b.size()/4,tr.data(),tr.size(),cfg.max_gen,cfg.prefix_allow,cfg.prefix_peel,1024,std::getenv("MX_FAULT"));w={p,&q};v.prefix_context=&w;v.read_prefix=read_tagged;}
#endif
 cb(v);must(same(q.a,av)&&same(q.b,bv)&&same(A.b,ac)&&same(B.b,bc)&&same(tr,st),"callback invalidated immutable host inputs");
#ifndef MX_PRISTINE
 if(p){must(fqa::immutable(p),"acquired provider mutated original source");fqa::release(p);}
#endif
 }must(same(A.h,at)&&same(B.h,bt),"original header sources changed");must(both>0,"no actual mixed-origin views");std::fprintf(stderr,"MX_VIEWS total=%zu mixed=%u originals_immutable=1\n",batches.size(),both);return true;
}}
int main(int argc,char**av){using namespace golx;if(argc!=4)return 2;load(av[1],av[2]);auto rule=parse_rule("B3/S23");CompiledRule compiled(rule);SoupConfig cfg;cfg.threads=std::atoi(av[3]);cfg.soups=100000;cfg.max_gen=25000;cfg.seed="gpubench_b3s23_";cfg.use_gpu=true;cfg.sample_count=!strcmp(std::getenv("MX_SAMPLE"),"all")?100000:100;
 auto r=run_soup_search(cfg,rule,compiled);
 std::fprintf(stderr,"MX_ORDERED_ID_WAVES");for(const auto&[id,m]:expected)std::fprintf(stderr," %u",id_waves[id].load());std::fprintf(stderr,"\n");
 std::cout<<"summary "<<r.soups_completed<<" "<<r.stage_a_stabilized<<" "<<r.stage_b_promoted<<" "<<r.total_objects<<"\n";
 for(auto&[code,n]:r.census)std::cout<<"c "<<code<<" "<<n<<"\n";for(auto&[id,counts]:r.sample_censuses)for(auto&[code,n]:counts)std::cout<<"s "<<id<<" "<<code<<" "<<n<<"\n";
#ifndef MX_PRISTINE
 must(loaded.size()==expected.size(),"not every original was loaded exactly once");
 std::fprintf(stderr,"MX_BIND original=%zu reads=%zu slots=%zu reuse64to256=%u reuse256to64=%u\n",loaded.size(),prefix_read.size(),slots.size(),recycle64to256,recycle256to64);
 for(int i=0;i<2;i++){auto&v=countv[i];std::fprintf(stderr,"MX_WAVES origin=%d host=%llu device=%llu prefix=%llu accepts=%llu capacity=%llu lost=%llu prefix_jobs=%llu submitted=%llu\n",i?256:64,v[0].load(),v[1].load(),v[2].load(),v[3].load(),v[4].load(),v[5].load(),v[6].load(),v[7].load());}
#endif
}
extern "C" void mx_work_id(unsigned long long id,int col,int n){if(col<=2){must(id<id_waves.size(),"foreign soup");id_waves[id]+=unsigned(n);}if(col==6){std::lock_guard<std::mutex>l(mu);must(prior_prefix_jobs.insert(unsigned(id)).second,"prefix committed twice");}mx_work(expected.at(unsigned(id)).origin,col,n);}

namespace{thread_local int ack_n=0,lose_a=0,lose_b=0,prior_b=0;}
extern "C" void mx_ack_loss(int n){must(ack_n==0&&n>0,"orphaned/missing acknowledged lost batch");ack_n=n;lose_a=lose_b=prior_b=0;}
extern "C" void mx_lost_member(unsigned long long id){must(ack_n>lose_a+lose_b,"failure without acquired transaction");std::lock_guard<std::mutex>l(mu);const auto origin=expected.at(unsigned(id)).origin;lose_a+=origin==64;lose_b+=origin==256;prior_b+=prior_prefix_jobs.count(unsigned(id))!=0;
 if(lose_a+lose_b==ack_n){std::fprintf(stderr,"MX_MIXLOST total=%d cpu64=%d cpu256=%d prior_prefix256=%d\n",ack_n,lose_a,lose_b,prior_b);ack_n=0;}}
