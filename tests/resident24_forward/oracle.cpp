#include "qa_provider.hpp"
#include "native_expected.hpp"
#include <fstream>
#include <cstring>
#include <vector>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <array>
#include <algorithm>
#include <map>
using namespace golx::cuda;using namespace r24;
using Plane=std::array<std::array<uint64_t,4>,256>;
struct Set{std::vector<GpuSoupCompactHeader> hdr;std::vector<uint64_t> rows;std::vector<GpuExportedShip>ship;
 void add(int idx,int gen,int lo,int hi,const uint64_t*p,const std::vector<GpuExportedShip>&s){
  GpuSoupCompactHeader h{};h.local_idx=idx;h.gen=gen;h.flags=GPU_SOUP_PROMOTE_CPU_256;h.min_y=lo;h.max_y=hi;h.payload_off=rows.size()/4;h.peeled_off=ship.size();h.peeled_cnt=s.size();
  if(hi>=lo)rows.insert(rows.end(),p,p+8ull*(hi-lo+1));ship.insert(ship.end(),s.begin(),s.end());hdr.push_back(h);}
 void load(const char*f){std::ifstream in(f,std::ios::binary);char m[8];if(!in.read(m,8)||memcmp(m,"GLB2CA01",8))throw std::runtime_error("capture file");
  for(int a[6];in.read((char*)a,24);){if(a[5]<1||a[5]>256||a[5]!=a[3]-a[2]+1||a[4]<0||a[4]>2048)throw std::runtime_error("bad record");
   std::vector<uint64_t>v(8ull*a[5]);in.read((char*)v.data(),v.size()*8);std::vector<GpuExportedShip>t;
   for(int j=0;j<a[4];j++){int t0[7];in.read((char*)t0,28);t.push_back({int16_t(t0[0]),int16_t(t0[1]),int8_t(t0[2]),int8_t(t0[3]),uint8_t(t0[4]),uint8_t(t0[5]),t0[6]});}if(!in)throw std::runtime_error("truncated");
   add(a[0],a[1],a[2],a[3],v.data(),t);}}
};
static void must(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
static void put(Plane&v,int x,int y){if(unsigned(x)<256&&unsigned(y)<256)v[y][x/64]|=uint64_t(1)<<(x&63);}
static bool at(const Plane&v,int x,int y){return unsigned(x)<256&&unsigned(y)<256&&((v[y][x/64]>>(x&63))&1);}
static Plane advance(const Plane&v){Plane o{};for(int y=0;y<256;y++)for(int x=0;x<256;x++){int c=0;for(int b=-1;b<=1;b++)for(int a=-1;a<=1;a++)if((a||b)&&at(v,x+a,y+b))++c;
 if(c==3||(c==2&&at(v,x,y)))put(o,x,y);}return o;}
static Set seams(){Set s;int id=100000;for(int x:{0,22,30,62,118,126,238,247})for(int y:{0,23,127,240})for(int drop:{0,1}){
 Plane before{};put(before,x,y);put(before,x+1,y);put(before,x,y+1);if(!drop)put(before,x+1,y+1);
 put(before,x+10,y+4);put(before,x+11,y+4);put(before,x+12,y+4);
 auto cur=advance(before);std::array<Plane,2> p{cur,before};s.add(id++,256,0,255,p[0][0].data(),{});}return s;}
static bool equal_tile(const Tile&a,const Tile&b){return a.x==b.x&&a.y==b.y&&a.pop==b.pop&&a.nz==b.nz&&a.dirty==b.dirty&&a.rim==b.rim&&a.active==b.active&&a.queued==b.queued&&a.prev_nz==b.prev_nz&&!memcmp(a.nbr,b.nbr,32)&&!memcmp(a.row,b.row,128)&&!memcmp(a.prev,b.prev,96);}
static void run(const char*name,Set&input,int bound,int maxgen,bool onlycpu,bool check_early=false,bool allow=false,bool peel=true){
 auto exp=std::make_unique<PrefixResult>();auto out=std::make_unique<BatchState>();void*provider=nullptr;int rounds=0,added=0,over=0,ended=0,odd=0,mask=0;std::map<int,int>why;
 if(!onlycpu)provider=fqa::make(input.hdr.data(),input.hdr.size(),input.rows.data(),input.rows.size()/4,input.ship.data(),input.ship.size(),maxgen,allow,peel,bound,"normal");
 for(unsigned i=0;i<input.hdr.size();i++){auto&h=input.hdr[i];std::vector<Track> tr;for(unsigned k=0;k<h.peeled_cnt;k++){auto&t=input.ship[h.peeled_off+k];tr.emplace_back(t.x0,t.y0,t.dx,t.dy,t.gen_peeled);}
  native_avx_prefix(h.local_idx,h.gen,h.min_y,h.max_y,(const unsigned long long*)(input.rows.data()+size_t(h.payload_off)*4),tr.data(),tr.size(),bound,maxgen,allow,peel,exp.get());
  rounds+=exp->nwaves;odd+=exp->s.last_odd;over+=exp->nwaves>256;added+=exp->ntracks-int(tr.size());ended+=exp->why!=int(Gate::run);mask|=1<<exp->why;
  if(onlycpu)continue;
  GpuProducedPrefix p{};p.view_count=input.hdr.size();must(fqa::read(provider,i,h,p),"missing admissible device prefix");
  const auto&z=*static_cast<const Wire*>(p.header);out->nt=0;Control ctrl{};std::array<Track,96> tail{};BatchArg a{};a.state=out.get();a.ctl=&ctrl;a.appended=tail.data();a.ntracks=tr.size();
  must(accept(a,z,p.words),"invalid full checkpoint");const auto&s=exp->s;
  must(z.slot==int(i)&&a.rounds==exp->nwaves&&a.why==Gate(exp->why)&&ctrl.at==exp->ctl.at&&ctrl.count==exp->ctl.count&&ctrl.ray==exp->ctl.ray&&ctrl.force==exp->ctl.force&&ctrl.peel==exp->ctl.peel&&ctrl.check==exp->ctl.check,"wrong first decision");
  must(ctrl.limit==exp->ctl.limit&&ctrl.allow==exp->ctl.allow&&ctrl.peel_enabled==exp->ctl.peel_enabled&&ctrl.device_peel==exp->ctl.device_peel,"control modes");
  must(a.post==exp->post,"pre/post ownership");
  for(int k=std::min(ctrl.count,32);k<32;k++)ctrl.hist[k]=k*918273+1234;
  must(!memcmp(ctrl.hist,exp->ctl.hist,sizeof ctrl.hist),"phase ring");must(exp->ntracks==int(tr.size())+a.added&&!memcmp(tail.data(),exp->tr+tr.size(),a.added*sizeof(Track)),"full trajectory");
  must(out->nt==s.nt&&out->na==s.na&&out->live==s.live&&out->last_b4==s.last_b4&&out->last_odd==s.last_odd&&!memcmp(out->active,s.active,2*s.na),"native ordered queue");
  for(int j=0;j<s.nt;j++)must(equal_tile(out->t[j],s.t[j]),"both phases / dirty ghosts / directory");
 }
 if(provider)fqa::release(provider);fprintf(stderr,"FORWARD_ORACLE %s cases=%zu waves=%d first_gates=%d beyond256=%d appended=%d last_odd=%d gate_mask=%d hardware=%d\n",name,input.hdr.size(),rounds,ended,over,added,odd,mask,!onlycpu);
 if(check_early)must(over&&added&&ended==int(input.hdr.size()),"missing genuinely autonomous first event/track/budget-cross");
}
int main(int argc,char**argv){if(argc<2)return 2;bool onlycpu=argc>2&&!strcmp(argv[2],"--cpu");Set original;original.load(argv[1]);auto toy=seams();
 for(int cap:{1,2,256,1024})run("compiled-real-B256",original,cap,25000,onlycpu,cap==1024);run("allow-glider-peeling",original,1024,25000,onlycpu,false,true,true);run("native-peel-handoff",original,1024,25000,onlycpu,false,false,false);run("seams",toy,16,2512,onlycpu);run("initial-tail",toy,16,258,onlycpu);run("after-wave-tail",toy,16,262,onlycpu);}
