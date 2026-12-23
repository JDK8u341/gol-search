#include "../src/engines/soup_joint_clock.hpp"
#include "golx/common/hashsoup.hpp"

#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>

namespace {
using namespace golx;namespace j=soup_joint_clock;namespace a=soup_p3_companions;
using Cell=std::pair<int,int>;using Cells=std::set<Cell>;using Names=std::vector<std::string>;
void need(bool b,const char* what){if(!b)throw std::runtime_error(what);}
Cells tick(const Cells&w){std::map<Cell,int> counts;for(auto[x,y]:w)for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)if(dx||dy)++counts[{x+dx,y+dy}];Cells out;for(const auto&[xy,n]:counts)if(n==3||(n==2&&w.count(xy)))out.insert(xy);return out;}
Cells plus(Cells p,const Cells&q){p.insert(q.begin(),q.end());return p;}
Cells line(int x,int y){return {{x,y},{x+1,y},{x+2,y}};}
int n_islands(Cells p){
 int cnt=0;while(!p.empty()){++cnt;Cells q{*p.begin()};p.erase(p.begin());
 while(!q.empty()){auto[x,y]=*q.begin();q.erase(q.begin());for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx){
 auto it=p.find({x+dx,y+dy});if(it!=p.end()){q.insert(*it);p.erase(it);}}}}
 return cnt;
}
std::string name(const Cells&s,const CompiledRule& cr,int p){
 Pattern2D x;int x0=100000000,y0=x0;for(auto [i,j]:s){x0=std::min(x0,i);y0=std::min(y0,j);}
 for(auto[i,j]:s){x.cells.push_back({i-x0,j-y0});x.width=std::max(x.width,1+i-x0);x.height=std::max(x.height,1+j-y0);}
 return encode_apgcode(x,cr,p);
}
Cells read(const a::Board& b){auto p=a::pattern(b);return Cells(p.cells.begin(),p.cells.end());}
void synthetic(const CompiledRule&cr){
 Cells core;for(int i: {2,3,4,8,9,10})for(int k:{0,5,7,12}){core.emplace(i,k);core.emplace(k,i);}
 for(bool complex:{false,true}){
  Cells b=line(-5,1),c=line(-5,complex?5:7);
  std::vector<Cells> actors={core,b,c},start=actors;Cells initial=plus(plus(core,b),c),w=initial;
  std::vector<int> partition_sizes;auto key=name(w,cr,6);
  for(int t=0;t<6;++t){Cells joint;size_t pop=0;
   for(const auto& part:actors){joint=plus(joint,part);pop+=part.size();}
   need(joint==w&&joint.size()==pop,"synthetic three actors are pointwise independent");partition_sizes.push_back(n_islands(w));
   if(t)need(w!=initial,"synthetic full primitive period is 6");
   for(int rot=0;rot<8;++rot){Cells r;for(auto[x,y]:w){if(rot&4)std::swap(x,y);if(rot&1)x=-x;if(rot&2)y=-y;r.emplace(x+131,y-58);}
    auto encoded=name(r,cr,6);need(encoded==key,"all phases and allowed orientations share canonical input");
    auto pieces=j::split(encoded,j::candidate_period(encoded),cr);
    if(complex)need(pieces.empty(),"ambiguous partial raw extraction must remain opaque");
    else {Names expect={name(core,cr,3),name(b,cr,2),name(c,cr,2)};std::sort(expect.begin(),expect.end());need(pieces==expect,"two P2 and one P3 parts must remain separate");}
   }
   for(auto&part:actors)part=tick(part);w=tick(w);
  }
  need(actors==start&&w==initial,"synthetic whole and every actor close anchored at six");
  need(partition_sizes==(complex?std::vector<int>{3,2,3,2,1,2}:std::vector<int>{3,3,3,3,1,3}),"original extraction presentations span exactly the expected sets");
 }
 // A necessary cover is only a rejection test. P4 and P6 can occupy one
 // coordinate at different parities on a 12-cycle without both actors being
 // coprime. A filter based on single-cell primitive period would reject this.
 j::Parts traj(12);for(int t=0;t<12;++t)if(t%4==0||t%6==1)traj[t][14]|=1ULL<<13;
 need(j::proper_period_coverage(traj),"proper anchored periods may share a coordinate at disjoint times");
 traj[2][14]|=1ULL<<29;need(!j::proper_period_coverage(traj),"a singleton spacetime spike cannot be covered by a proper-period actor");
 for(const auto& k:{"xp2_7","xp3_7","xp4_7","xp5_7","xp8_7","xp9_7","xp16_7","xp25_7","xp64_7","xp66_7","xp06_7","xq6_7","xs6_7"})
  need(j::candidate_period(k)==0,"noncandidate and prime powers must retain old naming");
 need(j::candidate_period("xp6_7")==6&&j::candidate_period("xp12_7")==12&&j::candidate_period("xp30_7")==30,"eligible mixed-prime guard");
 need(j::split("xp6_7",6,cr).empty(),"nonprimitive / mislabeled P6 does not qualify");
 CompiledRule vacuum(parse_rule("B0/S"));need(j::split("xp6_7",6,vacuum).empty(),"nonquiescent vacuum must remain opaque");
 std::puts("JOINT_CLOCK_SYNTH two_P2_one_P3=48 ambiguous_partial_partition_refused=48 prime_power_exclusions=12 support_filter_collision_parity=exact");
}
// Positive endpoint and proper period tests alone are not sufficient. This
// genuine quiescent Hensel oscillator and both of its apparent actors close;
// one cell in intermediate phases interacts and disproves the purported cut.
Cells rule_tick(const Cells& now,const CompiledRule& cr) {
 static constexpr int dx[]={0,-1,0,1,-1,1,-1,0,1},dy[]={0,-1,-1,-1,0,0,1,1,1};
 Cells frontier,result;for(auto[x,y]:now)for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i)frontier.emplace(x+i,y+j);
 for(auto[x,y]:frontier){unsigned mask=0;for(int i=0;i<9;++i)mask=(mask<<1)|now.count({x+dx[i],y+dy[i]});if(cr.spec().lut[mask])result.emplace(x,y);}
 return result;
}
void intermediate_negative(){
 CompiledRule c(parse_rule("B2e3-jnq8/S2-k34cijrty"));
 const char* drawing[]={"...##.....","....#.##..","...#..#...","...##.##..",".....#....","..........","##......##","##.####.##","...#..#...","...####...","..........","...##.....","...##....."};
 Cells initial=line(0,-2);for(int y=0;y<13;++y)for(int x=0;x<10;++x)if(drawing[y][x]=='#')initial.emplace(x,y);
 Cells r=initial,u{*r.begin()},q=u;r.erase(r.begin());while(!q.empty()){auto[x,y]=*q.begin();q.erase(q.begin());
 for(int j=-2;j<=2;++j)for(int i=-2;i<=2;++i)if(r.erase({x+i,y+j})){u.emplace(x+i,y+j);q.emplace(x+i,y+j);}}
 Cells left=u,right=r,whole=initial;int pl=0,pr=0;std::vector<int> deltas,rim;
 auto label=name(initial,c,6);
 for(int t=0;t<=6;++t){
  auto z=plus(left,right);need(z.size()==left.size()+right.size(),"putative actors stay disjoint");int diff=0;
  for(auto xy:z)if(!whole.count(xy))++diff;for(auto xy:whole)if(!z.count(xy))++diff;
  deltas.push_back(diff);rim.push_back(n_islands(whole));
  if(t){if(!pl&&left==u)pl=t;if(!pr&&right==r)pr=t;need((whole==initial)==(t==6),"true coupled LCM6 return");}
  if(t<6){for(int rot=0;rot<8;++rot){Cells rr;for(auto[x,y]:whole){if(rot&4)std::swap(x,y);if(rot&1)x=-x;if(rot&2)y=-y;rr.emplace(x+132,y-71);}
     auto n=name(rr,c,6);need(n==label&&j::split(n,j::candidate_period(n),c).empty(),"every orientation of genuine coupled orbit must stay opaque");}
    whole=rule_tick(whole,c);left=rule_tick(left,c);right=rule_tick(right,c);}
 }
 need(left==u&&right==r&&std::min(pl,pr)==2&&std::max(pl,pr)==3,"both proper actors genuinely recur at LCM 6");
 need(rim==std::vector<int>{2,1,1,2,1,1,2}&&deltas==std::vector<int>{0,0,1,0,0,1,0},"intermediate one-cell interactions exclude deterministic split");
 std::puts("JOINT_CLOCK_INTERACTION correct_individual_returns=2,3 whole_return=6 middle_union_mismatch_ticks=2,5 phase_D8_refusals=48");
}

// Independently regenerate the two public holdout worlds. No captured board or
// answer table is used. Find, at the known settled local phase, the structure
// that actually changes from one extracted P6 to separate P2 and P3 codes.
void procedural(const CompiledRule&cr,unsigned idx,int phase,int expected_p2_pop){
 auto h=hashsoup("gpubench_b3s23_v12_all_indices_unseen_"+std::to_string(idx),"C1");Cells w;
 for(int y=0;y<h.height;++y)for(int x=0;x<h.width;++x)if(h.rows[y]&(uint64_t(1)<<x))w.emplace(x,y);
 for(int t=0;t<phase;++t)w=tick(w);
 Cells rem=w;int admitted=0;
 while(!rem.empty()){Cells comp{*rem.begin()},q=comp;rem.erase(rem.begin());
  while(!q.empty()){auto[x,y]=*q.begin();q.erase(q.begin());for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx){
   auto it=rem.find({x+dx,y+dy});if(it!=rem.end()){q.insert(*it);comp.insert(*it);rem.erase(it);}
  }}
  Cells z=comp;std::vector<Cells> real={z};for(int t=0;t<6;++t){z=tick(z);real.push_back(z);}
  if(z!=comp||real[1]==z||real[2]==z||real[3]==z)continue;
  auto key=name(comp,cr,6);auto factors=j::split(key,j::candidate_period(key),cr);if(factors.empty())continue;
  bool witness=false;for(int t=0;t<6;++t){if(n_islands(real[t])!=2)continue;Cells seed=real[t],fst{*seed.begin()},work=fst;seed.erase(seed.begin());
   while(!work.empty()){auto[x,y]=*work.begin();work.erase(work.begin());for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx){auto it=seed.find({x+dx,y+dy});if(it!=seed.end()){fst.insert(*it);work.insert(*it);seed.erase(it);}}}
   Cells aa=fst,bb=seed;int pa=0,pb=0;bool exact=true;for(int k=1;k<=6;++k){aa=tick(aa);bb=tick(bb);auto u=plus(aa,bb);exact &= u.size()==aa.size()+bb.size()&&u==real[(t+k)%6];if(!pa&&aa==fst)pa=k;if(!pb&&bb==seed)pb=k;}
   if(pa==3&&pb==2){std::swap(pa,pb);std::swap(fst,seed);}
   if(!exact||pa!=2||pb!=3||int(fst.size())!=expected_p2_pop)continue;
   Names expected={name(fst,cr,2),name(seed,cr,3)};std::sort(expected.begin(),expected.end());witness=factors==expected;break;
  }
  if(witness)++admitted;
 }
 need(admitted==1,"public held-out world must contain the distinct physically certified P2/P3 pair");
 std::printf("JOINT_CLOCK_PROCEDURAL ordinal=%u initial_join_generation=%d p2_population=%d strict_pointwise_minimal_2_3_closure=exact\n",idx,phase,expected_p2_pop);
}
}
int main(){try{CompiledRule cr(parse_rule("B3/S23"));synthetic(cr);intermediate_negative();procedural(cr,94684,552,3);procedural(cr,78710,2064,12);}catch(std::exception&e){std::fprintf(stderr,"JOINT_CLOCK_FAIL %s\n",e.what());return 1;}return 0;}
