#pragma once
#include "wire24.hpp"
struct PrefixResult {r24::Control ctl;bool post=false;int ntracks=0,nwaves=0,why=0; r24::Track tr[96];r24::State<384> s;};
extern "C" int native_avx_prefix(int idx,int gen,int y0,int y1,const unsigned long long* rows,const r24::Track* tracks,int ntracks,int maxwaves,int maxgen,bool allow,bool peel,PrefixResult*);
