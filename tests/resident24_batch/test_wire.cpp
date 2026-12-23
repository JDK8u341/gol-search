#include "wire24.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
int main(){using namespace r24;std::mt19937 rng(8337);Tile z{};for(int j=0;j<tw;++j)assert(word(&z,j)==default_word(j));
  int n=0;u32 out[80];for(int i=0;i<20000;++i){Tile a{},b{};for(int j=0;j<tw;++j){if(rng()%4==0)setword(&a,j,rng());if(i%19==0||rng()%7==0)setword(&b,j,rng());else setword(&b,j,word(&a,j));}
   bool prior=(rng()&1);Tile x=prior?a:Tile{};auto m=different(b,prior?&a:nullptr);int sz=len(m);emit(out,b,m);assert(apply(x,out,sz));assert(!memcmp(&x,&b,sizeof x));++n;}
  std::printf("%d arbitrary exact-word differential roundtrips and verified default representation\n",n);}
