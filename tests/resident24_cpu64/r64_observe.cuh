// Source-injected only in the first-event device oracle. Plain V5 onchip mode,
// one dedicated soup per oracle dispatch; the real post/peel code is unchanged.
__device__ int r64_at_device, r64_hits_device;
__device__ __align__(16) unsigned char r64_saved_state[sizeof(State<cap>)];
__device__ __align__(16) unsigned char r64_saved_ctrl[sizeof(Control)];
template<class V> __device__ void r64_observe(Onchip&s,Tile*data,const V&cv){
 if(r64_at_device<=0||s.c.at!=r64_at_device)return; auto&o=*reinterpret_cast<State<cap>*>(r64_saved_state);
 o.nt=s.nt;o.na=s.na;o.ne=o.nn=0;o.live=s.live;o.last_b4=s.last_b4;o.last_odd=s.last_odd;o.overflow=s.overflow;
 for(int i=0;i<s.na;++i)o.active[i]=s.q[s.side][i];for(int i=0;i<s.nt;++i){const auto&m=s.meta[i];auto&t=o.t[i];auto v=cv.t[i];t.x=m.x;t.y=m.y;t.pop=m.pop;t.nz=m.nz;t.rim=m.rim;t.dirty=m.dirty;t.active=m.active;t.queued=m.queued;t.prev_nz=m.prev_nz;
   for(int j=0;j<8;++j)t.nbr[j]=m.n[j];for(int j=0;j<32;++j)t.row[j]=v.row[j];for(int j=0;j<24;++j)t.prev[j]=v.prev[j];}
 *reinterpret_cast<Control*>(r64_saved_ctrl)=s.c;++r64_hits_device;
}
