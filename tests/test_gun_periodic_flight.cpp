#include "../src/engines/gun_flight.hpp"
#include <cstdlib>
#include <cstdio>
#include <random>
using namespace golx;
using namespace golx::detail;
static void ck(bool ok){if(!ok)std::abort();}
int main(){
    auto spec=parse_rule("B3/S23");CompiledRule rule(spec);std::mt19937_64 rng(716132);
    FlightCache cache;
    const char* forms[]={"**/**","***",".*/..*/***","**./*.*/.*.","***..../....***/..**...","*","**","*.*.*.*/.*.*.*./*.*.*.*"};
    size_t accepted=0,states=0,declined=0;
    for(int i=0;i<2200;i++) {
        SparseTileGrid a(&rule),b(&rule);
        for(int j=0;j<1+i%9;j++){
            auto form=forms[rng()%std::size(forms)];
            if(i%5<2)form=forms[rng()%3];
            int ox=int(rng()%(i%7==0?8u:70u))-35,oy=int(rng()%(i%7==0?8u:70u))-35;
            int x=0,y=0,orient=int(rng()%8);
            for(char v:std::string_view(form)){if(v=='/'){x=0;++y;continue;}
              if(v=='*'){int p=x,q=y;if(orient&1)std::swap(p,q);if(orient&2)p=-p;if(orient&4)q=-q;a.set_cell(ox+p,oy+q,true);}++x;}
        }
        a.step(rng()%4);
        FlightPlan plan;plan.load(extract_moore_components(a),cache);
        const int n=1+rng()%106;
        if(!plan.prove(n)){++declined;continue;}
        ++accepted;
        for(int k=1;k<=n;k++){a.step();ck(plan.population(k)==a.population());++states;}
        plan.store(b,n);int64_t x,y,u,v;
        auto p=a.to_pattern(&x,&y),q=b.to_pattern(&u,&v);ck(x==u&&y==v&&p.cells==q.cells);
    }
    ck(accepted>250&&declined>50);std::printf("flight: %zu certificates, %zu source trajectories, %zu conservative declines, positions exact\n",accepted,states,declined);
}
