#include "../src/engines/gun_flight.hpp"
#include <cstdlib>
#include <cstdio>
#include <random>
using namespace golx;using namespace golx::detail;
static void ck(bool ok){if(!ok)std::abort();}
int main(){auto spec=parse_rule("B3/S23");CompiledRule rule(spec);std::mt19937_64 rng(116132);FlightCache cache;
const char* forms[]={"**/**","***",".*/..*/***","**./*.*/.*.","***..../....***/..**...","*","**","*.*.*.*/.*.*.*./*.*.*.*"};
size_t ticks=0,partial=0,full=0;
for(int i=0;i<1900;i++){SparseTileGrid a(&rule),b(&rule);int k=2+rng()%8;
for(int j=0;j<k;j++){
 const char* f=forms[(j? rng()%8 : 2)];
 int ox=int(rng()%(i%5==0?15u:150u))-75,oy=int(rng()%(i%5==0?15u:150u))-75;
 int x=0,y=0,o=int(rng()%8);
 for(char c:std::string_view(f)){if(c=='/'){x=0;y++;continue;}if(c=='*'){int xx=x,yy=y;if(o&1)std::swap(xx,yy);if(o&2)xx=-xx;if(o&4)yy=-yy;a.set_cell(ox+xx,oy+yy,1);b.set_cell(ox+xx,oy+yy,1);}x++;}
}
int phase=rng()%4;a.step(phase);b.step(phase);
FlightPlan fp;fp.load(extract_moore_components(b),cache);const int n=8+rng()%120;
int done=0;ck(fp.advance_mixed(b,n,[&](uint64_t p){a.step();++done;ck(p==a.population());return true;}));
ticks+=done;if(done&&done<n)partial++;if(done==n)full++;
int64_t ax=0,ay=0,bx=0,by=0;auto A=a.to_pattern(&ax,&ay),B=b.to_pattern(&bx,&by);ck(A.cells==B.cells&&ax==bx&&ay==by);
for(int j=done;j<n;j++){a.step();b.step();ck(a.population()==b.population());}
A=a.to_pattern(&ax,&ay);B=b.to_pattern(&bx,&by);ck(A.cells==B.cells&&ax==bx&&ay==by);
}
ck(ticks>10000&&partial>5&&full>100);std::printf("mixed: %zu analytic/native tick observations, %zu early fallbacks, %zu complete intervals, 1900 source + terminal boards exact\n",ticks,partial,full);
}
