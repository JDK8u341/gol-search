#pragma once
#include <algorithm>
#include <array>
#include <unordered_set>
#include <unordered_map>
#include <vector>
#include <stdexcept>
#include <bit>
#include <cmath>
#include <set>
using namespace golx;
namespace advref{
using Set=std::unordered_set<unsigned>;
static unsigned key(int x,int y){return unsigned(x+16384)|(unsigned(y+16384)<<15);}
static unsigned X(unsigned k){return k&32767u;}static unsigned Y(unsigned k){return (k>>15)&32767u;}
static int floorq(int x,int d){return x>=0?x/d:-((-x+d-1)/d);}
struct Snap {unsigned kind=0;int at=0;std::vector<unsigned> cell;};
static Set step(const Set& c,const RuleSpec&r){std::unordered_map<unsigned,unsigned> lut;lut.reserve(c.size()*6);for(auto k:c)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){unsigned d=k+dy*32768+dx;lut[d]|=1u<<((dy+1)*3+dx+1);}Set s;for(auto [k,a]:lut)if(r.lut[(a&15)|((a>>1)&240)|((a&16)<<4)])s.insert(k);return s;}
static bool per(const int*h,int n){if(n>=4&&h[(n-1)&31]==h[(n-2)&31]&&h[(n-1)&31]==h[(n-3)&31]&&h[(n-1)&31]==h[(n-4)&31])return true;
 if(n>=14)for(int p=2;p<=8;p++){bool yes=true;for(int j=1;j<=6;j++)yes&=h[(n-j)&31]==h[(n-p-j)&31];if(yes)return true;}if(n>=21){bool yes=true;for(int j=1;j<=6;j++)yes&=h[(n-j)&31]==h[(n-15-j)&31];return yes;}return false;}
static Snap future(Set c,Set p,int at,int limit,const RuleSpec&r){int n=0,h[32],soft=std::max(512,at+48),force=at<512?512:((at+128)&~127);Snap o;
 while(at+8<=limit&&n<128){std::set<unsigned> act;Set e=c,old=p;
   auto witness=[&](unsigned q){int x=int(X(q))-16384,y=int(Y(q))-16384,tx=floorq(x,48),ty=floorq(y,48);x-=tx*48;y-=ty*48;int wx=x<8?-1:x>=40?1:0,wy=y<8?-1:y>=40?1:0;act.insert(key(tx,ty));if(wx)act.insert(key(tx+wx,ty));if(wy)act.insert(key(tx,ty+wy));if(wx&&wy)act.insert(key(tx+wx,ty+wy));};
   for(int j=1;j<=8;j++){auto z=step(c,r);const auto&ref=j&1?old:e;
     for(auto a:z)if(!ref.count(a))witness(a);for(auto a:ref)if(!z.count(a))witness(a);p=std::move(c);c=std::move(z);
   }at+=8;h[n++&31]=c.size();int k=act.empty()||c.empty()?1:at==limit?2:at>=force?4:at>=soft&&per(h,n)?3:0;
   if(k){o.kind=k;o.at=at;for(auto q:c){int tx=floorq(int(X(q))-16384,48),ty=floorq(int(Y(q))-16384,48);o.cell.push_back(q|(unsigned(act.count(key(tx,ty)))<<30));}std::sort(o.cell.begin(),o.cell.end());return o;}
 }return o;
}
}
