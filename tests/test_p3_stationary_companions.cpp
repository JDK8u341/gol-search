#include "../src/engines/soup_p3_companions.hpp"
#include "golx/common/hashsoup.hpp"
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
using namespace golx;
namespace p = golx::soup_p3_companions;
namespace {
using Cell=std::pair<int,int>;using Cells=std::set<Cell>;using Histogram=std::map<std::string,int>;
void check(bool x,const char*what){if(!x)throw std::runtime_error(what);}
Cells literal(const Cells&c){
    std::map<Cell,int> n; for(auto[x,y]:c)for(int dx=-1;dx<=1;++dx)for(int dy=-1;dy<=1;++dy)if(dx||dy)++n[{x+dx,y+dy}];
    Cells out;for(auto&[q,k]:n)if(k==3||(k==2&&c.count(q)))out.insert(q);return out;
}
std::vector<Cells> components(Cells remaining){
    std::vector<Cells> out;
    while(!remaining.empty()){
        std::vector<Cell> q{*remaining.begin()};remaining.erase(remaining.begin());
        for(size_t i=0;i<q.size();++i){auto[x,y]=q[i];for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx)
            if(remaining.erase({x+dx,y+dy}))q.emplace_back(x+dx,y+dy);}
        out.emplace_back(q.begin(),q.end());
    }
    return out;
}
Pattern2D pos(const Cells&c){
    Pattern2D r;int lx=c.begin()->first,hx=lx,ly=c.begin()->second,hy=ly;
    for(auto[x,y]:c){lx=std::min(lx,x);hx=std::max(hx,x);ly=std::min(ly,y);hy=std::max(hy,y);}
    r.width=hx-lx+1;r.height=hy-ly+1;
    for(auto[x,y]:c)r.cells.emplace_back(x-lx,y-ly);return r;
}
Cells plus(Cells a,const Cells&b){a.insert(b.begin(),b.end());return a;}
Cells moved(const Cells&a,int dx,int dy){Cells b;for(auto[x,y]:a)b.emplace(x+dx,y+dy);return b;}
std::string code(const Cells&a,const CompiledRule&cr){return encode_apgcode(pos(a),cr,64);}
void count(const std::string&c,const CompiledRule&cr,Histogram&h){auto k=p::p3_with_still_companions(c,cr);if(k.empty())++h[c];else for(const auto&s:k)count(s,cr,h);}
void synthetic(const CompiledRule&cr) {
    Cells blink={{-1,0},{0,0},{1,0}}, block={{0,0},{1,0},{0,1},{1,1}};
    int valid=0;
    for(int dx=-5;dx<=5;++dx)for(int dy=-5;dy<=5;++dy){
        auto b=moved(block,dx,dy);auto joint=plus(blink,b);
        if(joint.size()!=7||literal(joint)!=plus(literal(blink),b)||literal(literal(joint))!=joint)continue;
        auto g0=components(joint).size(),g1=components(literal(joint)).size();
        if(g0==g1||std::max(g0,g1)!=2||std::min(g0,g1)!=1)continue;
        auto names=p::p3_with_still_companions(code(joint,cr),cr);
        check(names.empty(),"out-of-scope P2 convention unchanged even on known pseudo-oscillators");++valid;
    }
    check(valid>0,"structurally distinct P2 witnesses");
    // L-tromino and singleton, taken apart from a block: the L becomes the
    // full block and the singleton vanishes. Add a distant blinker. Disjoint
    // union is right at EACH tick of P2, but pieces do not return individually.
    p::Board a{},b{};a[20]=(3ULL<<20);a[21]=(1ULL<<20);b[21]=(1ULL<<21);a[31]=(7ULL<<30);
    p::Board full=a;full[21]|=b[21];p::Board next{};cr.step_64x64_scalar(full.data(),next.data());
    p::Board valid0=full,valid1=next;check(!p::verifies({valid0,valid1},0,a,b,cr),"disappearing constituent");
    check(p::split("xp15_4r4z4r4",cr).empty(),"coupled pentadecathlon must remain intact");
    check(p::split("xp15_sksy3vtvzvnvy3757",cr).empty(),"coupled period-15 pair, both children close but intervening union fails");
    check(p::split("xp15_uquy3vtvzfbfy3757",cr).empty(),"second joined period-15 counterexample");
    auto xs=p::split("xs11_33zy04a96",cr);
    check(xs==std::vector<std::string>{"xs4_33","xs7_2596"},"proper disconnected static remainder");
    check(p::p3_with_still_companions("xs11_33zy04a96",cr).empty(),"standalone static taxonomy unchanged");
    auto compare=[&](std::string parent, Histogram expected) {
        Histogram h;count(parent,cr,h);check(h==expected,"compound remainder leaf multiset");
        p::Board b{};int period=0;check(p::decode(parent,b,period),"decode real orbit");
        for(int t=0;t<period;++t) {
            Cells abs;for(int y=0;y<64;++y)for(auto row=b[y];row;row&=row-1)abs.emplace(std::countr_zero(row),y);
            for(int rot=0;rot<4;++rot) {
                for(int flip=0;flip<2;++flip) {
                    Cells geo;for(auto[x,y]:abs)geo.emplace(flip?-x:x,y);
                    Histogram z;for(const auto& island:components(geo)) count(code(island,cr),cr,z);
                    check(z==expected,"independent leaf multiset for every phase/orientation");
                }
                Cells turn;for(auto[x,y]:abs)turn.emplace(-y,x);abs=std::move(turn);
            }
            p::Board next{};cr.step_64x64_scalar(b.data(),next.data());b=next;
        }
    };
    const std::string pulsar="xp3_co9nas0san9oczgoldlo0oldlogz1047210127401";
    check(p::p3_with_still_companions(pulsar,cr).empty(),"a genuine single coupled pulsar is not replaced");
    p::Board core_board{};int p0=0;check(p::decode(pulsar,core_board,p0)&&p0==3,"P3 control decode");
    auto core_pat=p::pattern(core_board);Cells core(core_pat.cells.begin(),core_pat.cells.end());
    auto two_plus_block=plus(plus(core,moved(core,20,0)),moved(block,-8,0));
    check(literal(literal(literal(two_plus_block)))==two_plus_block,"synthetic two-core exact P3");
    auto multi_code=code(two_plus_block,cr);
    check(p::split(multi_code,cr).size()>=3,"underlying independent multi-core certificate exists");
    check(p::p3_with_still_companions(multi_code,cr).empty(),"two independent P3s plus block deliberately retain identity");

    compare("xp3_co9nas0san9oczgoldlo0oldlogw33z1047210127401",{{pulsar,1},{"xs4_33",1}});
    compare("xp3_255208ogxgo8zx36ada707ada63zxc65rle0elr56cz4aa4011y111",{{pulsar,1},{"xs6_696",2}});
    check(p::p3_with_still_companions("xp2_0s01110cczcik8",cr).empty(),"known independent P2 compound retains legacy identity");
    check(p::p3_with_still_companions("xp3_co9nas0san9oczgoldlo0oldlogw33z1047210127401",
          CompiledRule(parse_rule("B0/S"))).empty(),"nonquiescent vacuum");
    check(p::p3_with_still_companions("xp3_7",cr).empty(),"reported P3 fails complete orbit");
    check(p::p3_with_still_companions("xp3_33",cr).empty(),"wrong nonminimal P3");
    check(p::split("xs4_33",cr).empty(),"elementary still life");
    check(p::split("xs3_33",cr).empty(),"incorrect static pop");
    check(p::split("xp2_7",cr).empty(),"simple blinker");
    check(p::split("xq4_153",cr).empty(),"moving object");
    check(p::split("xp2_1",cr).empty(),"transient singleton");
    check(p::split("xp4_7",cr).empty(),"nonminimal reported period");
    check(p::split("xp2_"+std::string(65,'v'),cr).empty(),"width safety");
    check(p::split("xp65_7",cr).empty(),"period safety");
    check(p::split("xp2_y",cr).empty(),"malformed gap");
    check(p::split("xp2_7",CompiledRule(parse_rule("B0/S"))).empty(),"nonquiescent vacuum");
    std::printf("PERIODIC_PARTS_SYNTH legacy_P2_phase_controls=%d P3_phase_D8_controls=48 closure_negative=1\n",valid);
}
// Independent unbounded literal Hensel/MAP interpreter. Physical neighbor
// order is the repository's public canonical ordering, not the native kernels.
Cells literal_rule(const Cells& now,const CompiledRule& cr){
    static constexpr int ox[9]={0,-1,0,1,-1,1,-1,0,1},oy[9]={0,-1,-1,-1,0,0,1,1,1};
    Cells frontier;
    for(auto[x,y]:now)for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)frontier.emplace(x+dx,y+dy);
    Cells out;
    for(auto[x,y]:frontier){unsigned m=0;for(int k=0;k<9;++k)m=(m<<1)|unsigned(now.count({x+ox[k],y+oy[k]}));
        if(cr.spec().lut[m])out.emplace(x,y);}
    return out;
}
void coupled_p3(){
    CompiledRule cr(parse_rule("B2e3-jnq8/S2-k34cijrty"));
    const std::string joined="xp3_xdbgeaz660skks066zx66",actor="xp3_3r8o0oozor23",still="xs12_3q9r4";
    p::Board b{};int per=0;check(p::decode(joined,b,per)&&per==3,"genuine narrow coupled decode");
    auto pt=p::pattern(b);Cells start(pt.cells.begin(),pt.cells.end()),w=start;
    int exact_witness=0;std::set<int> pops;
    for(int phase=0;phase<3;++phase){
        pops.insert(int(w.size()));auto v=components(w);
        if(v.size()==2){
            auto keys=std::vector<std::string>{code(v[0],cr),code(v[1],cr)};std::sort(keys.begin(),keys.end());
            if(keys==std::vector<std::string>{actor,still}){
                auto a=v[0],c=v[1],full=w;std::vector<int> delta;
                for(int t=0;t<3;++t){
                    a=literal_rule(a,cr);c=literal_rule(c,cr);full=literal_rule(full,cr);
                    auto u=plus(a,c);int diff=0;
                    for(auto q:u)if(!full.count(q))++diff;
                    for(auto q:full)if(!u.count(q))++diff;
                    delta.push_back(diff);
                }
                if(a==v[0]&&c==v[1]&&full==w&&delta==std::vector<int>{0,1,0})++exact_witness;
            }
        }
        auto rotated=w;
        for(int rot=0;rot<4;++rot){
            for(int fl=0;fl<2;++fl){
                Cells geo;for(auto[x,y]:rotated)geo.emplace((fl?-x:x)+257,y-123);
                check(code(geo,cr)==joined && p::p3_with_still_companions(code(geo,cr),cr).empty(),
                    "true coupled P3, independent endpoints alone must NOT split it");
            }
            Cells turn;for(auto[x,y]:rotated)turn.emplace(-y,x);rotated=std::move(turn);
        }
        w=literal_rule(w,cr);
    }
    check(w==start&&pops==std::set<int>{34,35,36}&&exact_witness>0,"one intermediate cell disproves the putative P3 split");
    std::puts("P3_INTERACTION_CONTROL endpoint_closed=3 middle_union_xor=1 phase_D8_checks=24 retained_parent=1");
}
void procedural(const CompiledRule&cr) {
    // Public G1 generator, not a captured or embedded board.
    const auto seed=hashsoup("gpubench_b3s23_46417","C1");Cells w;
    for(int y=0;y<seed.height;++y)for(int x=0;x<seed.width;++x)if((seed.rows[y]>>x)&1)w.emplace(x,y);
    Histogram reference;std::set<int> totals;
    for(int t=0;t<=422;++t){
        if(t>=416){Histogram actual;auto parts=components(w);totals.insert(int(parts.size()));
            for(const auto& c:parts)count(code(c,cr),cr,actual);
            int n=0;for(const auto&[s,k]:actual)n+=k;
            check(n==13 && actual["xs4_33"]==5,"literal procedural independent census");
            if(reference.empty())reference=actual;else check(reference==actual,"phase-invariant per-code census");}
        if(t<422)w=literal(w);
    }
    check(totals==std::set<int>{12,13},"actual alternating raw group sizes");
    std::puts("PERIODIC_PARTS_PROCEDURAL original_per_phase=12,13 independent=13 checked_phases=7");
}
}
int main(){try{CompiledRule cr(parse_rule("B3/S23"));synthetic(cr);coupled_p3();procedural(cr);}
catch(const std::exception&e){std::fprintf(stderr,"PERIODIC_PARTS_ERROR %s\n",e.what());return 1;}return 0;}
