// Independent scalar Moore-neighborhood CA; no optimized-board orbits in this oracle.
// c++ -O2 -std=c++20 -Iinclude tests/forest/oracle.cpp BUILD/libgolx_lib.a -o /tmp/forest-oracle
#include "../../src/engines/orbit_forest.hpp"
#include <set>
#include <map>
#include <random>
#include <stdexcept>
#include <iostream>

using namespace golx;
namespace forest=golx::detail::forest;
using P=std::pair<int,int>;
using Cells=std::set<P>;
static void ck(bool b,const char*why){if(!b)throw std::runtime_error(why);}
static Cells mask(uint64_t x,int dx=0,int dy=0){Cells c;for(int i=0;i<64;++i)if((x>>i)&1)c.emplace(dx+i%8,dy+i/8);return c;}
static Cells shift(const Cells&x,int dx,int dy){Cells r;for(auto[a,b]:x)r.emplace(a+dx,b+dy);return r;}
static Cells step(const RuleSpec& rule,const Cells& c){
 static constexpr int x[9]{1,0,-1,1,-1,1,0,-1,0},y[9]{1,1,1,0,0,-1,-1,-1,0};
 std::map<P,unsigned> h;for(auto [i,j]:c)for(int k=0;k<9;++k)h[{i-x[k],j-y[k]}]|=1u<<k;
 Cells r;for(auto [p,v]:h)if(rule.lut[v])r.insert(p);return r;
}
static int components(Cells c){int n=0;while(!c.empty()){std::vector<P> q{*c.begin()};c.erase(c.begin());++n;for(size_t i=0;i<q.size();++i)for(int dx=-2;dx<=2;++dx)for(int dy=-2;dy<=2;++dy){P p={q[i].first+dx,q[i].second+dy};if(c.erase(p))q.push_back(p);}}return n;}
static Cells united(Cells a,const Cells&b){a.insert(b.begin(),b.end());return a;}
static std::array<int,4> bounds(const Cells& c){int x=INT32_MAX,y=x,X=INT32_MIN,Y=X;for(auto[i,j]:c){x=std::min(x,i);y=std::min(y,j);X=std::max(X,i);Y=std::max(Y,j);}return{x,y,X,Y};}
static void verify(const CompiledRule& r,uint64_t m,const forest::Orbit&o){Cells a=mask(m);for(int t=0;t<=4*o.p;++t){auto s=o.box[t%o.p];int dx=t/o.p*o.dx,dy=t/o.p*o.dy;auto b=bounds(a);
 ck(b==std::array<int,4>{dx+s.x0,dy+s.y0,dx+s.x1,dy+s.y1},"wrong bounds/phase progression");ck(components(a)==1,"disconnected census phase");
 if(t%o.p==0)ck(a==shift(mask(m),dx,dy),"wrong displacement/period");a=step(r.spec(),a);}}
static uint64_t normalize(uint64_t a){auto c=mask(a);if(c.empty())return 0;auto b=bounds(c);uint64_t m=0;for(auto[x,y]:c)m|=1ull<<((x-b[0])+8*(y-b[1]));return m;}
int main(){
 std::mt19937_64 rng(40509);
 for(int i=0;i<8000;++i){auto a=rng()&rng();if((i%3)==0)a&=rng()&rng();ck(forest::connected2(a)==(components(mask(a))==1),"radius-two BFS mismatch");}
 const uint64_t block=0x0303,blink=7,ship=0x070402,back=0x010507; // back orientation checked below by verified displacement
 const CompiledRule life(parse_rule("B3/S23")),tlife(parse_rule("B3/S2-i34q"));
 ck(!forest::certify(life,0).p&&!forest::certify(life,1).p&&!forest::certify(life,0x8080000000000001ull).p,"bad motifs accepted");
 uint64_t ncert=0,npairs=0,ngens=0;
 for(const CompiledRule* r:{&life,&tlife}){
  std::vector<std::pair<uint64_t,forest::Orbit>> valid;
  for(auto a:{block,blink,ship,back, uint64_t(0x010207)}){auto o=forest::certify(*r,a);if(o.p){verify(*r,a,o);valid.emplace_back(a,o);}}
  for(int i=0;i<500;++i){uint64_t a=normalize((rng()&rng())&0x0f0f0f0full);auto o=forest::certify(*r,a);if(o.p){verify(*r,a,o);valid.emplace_back(a,o);}}
  ncert+=valid.size(); ck(valid.size()>=4,"insufficient valid motifs");
  for(int i=0;i<220;++i){auto [a,oa]=valid[rng()%valid.size()];auto [b,ob]=valid[rng()%valid.size()];int x=int(rng()%25)-12,y=int(rng()%25)-12;
    if(!forest::permanently_separate({0,0,oa},{x,y,ob}))continue;++npairs;
    auto A=mask(a),B=mask(b,x,y),AB=united(A,B);
    for(int t=0;t<48;++t){ck(AB==united(A,B)&&components(AB)==2,"false separation");A=step(r->spec(),A);B=step(r->spec(),B);AB=step(r->spec(),AB);++ngens;}
  }
 }
 auto os=forest::certify(life,ship),ok=forest::certify(life,block),ob=forest::certify(life,blink);
 ck(os.p==4&&os.dx==1&&os.dy==1&&ok.p==1&&ob.p==2,"known independent patterns");
 ck(!forest::permanently_separate({0,0,ok},{3,0,ok}),"touching radius two");
 ck(forest::permanently_separate({0,0,ok},{4,0,ok}),"strict gap three");
 ck(!forest::permanently_separate({0,0,os},{100,100,ok}),"future approach");
 ck(forest::permanently_separate({0,0,os},{-100,-100,ok}),"outgoing translation");
 ck(forest::permanently_separate({0,0,os},{20,20,os}),"parallel convoy");
 ck(!forest::permanently_separate({0,0,ob},{0,3,ob}),"future adjacent oscillator phase");
 std::cout<<"8000 BFS comparisons, "<<ncert<<" literal CA orbits, "<<npairs<<" certified random pairs, "<<ngens<<" exact full-union generations.\n";
}
