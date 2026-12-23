// Direct native owner integration test only: procedural inputs regenerated from the
// public generator, not a captured CUDA buffer. Two legitimate tier cutoffs per soup.
namespace golx {
using ClockCells=std::set<std::pair<int,int>>;
ClockCells clock_next(const ClockCells& w) {
    std::map<std::pair<int,int>,int> n;
    for(auto [x,y]:w)for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)if(dx||dy)++n[{x+dx,y+dy}];
    ClockCells q;for(auto&[p,c]:n)if(c==3||(c==2&&w.contains(p)))q.insert(p);return q;
}
bool clock_routes(unsigned ix,const std::array<int,2>& start,const std::array<int,2>& finish,int peeled,int objects) {
    const std::string prefix="gpubench_b3s23_v12_all_indices_unseen_";
    auto s=hashsoup(prefix+std::to_string(ix),"C1");ClockCells even,odd;
    for(int y=0;y<s.height;++y)for(int x=0;x<s.width;++x)if((s.rows[y]>>x)&1)even.emplace(x,y);
    odd=even;auto rule=parse_rule("B3/S23");CompiledRule cr(rule);
    auto rows=[](const ClockCells& w,int n){
        std::vector<uint64_t> out(n*n/64);
        for(auto[x,y]:w){x+=(n-16)/2;y+=(n-16)/2;
            if(x<0||x>=n||y<0||y>=n)throw std::logic_error("regenerated handoff outside finite frame");
            out[y*(n/64)+x/64]|=1ULL<<(x%64);}
        return out;
    };
    using H=std::map<std::string,uint64_t>;H prior_result;
    for(int g=0;g<=start[1];++g){
        for(int j=0;j<2;++j)if(g==start[j]){
            int n=j?256:128;auto e=rows(even,n),o=rows(odd,n);
            SoupConfig cfg;cfg.threads=1;cfg.soups=100000;cfg.max_gen=25000;cfg.sample_count=100000;cfg.seed=prefix;
            WorkerContext w(cfg,rule,cr,cr.cpu(),100000);auto& grid=w.stage_b_grid24;
            if(n==128)grid.load_128x128(e.data(),o.data(),g,ix);
            else grid.load_256x256(e.data(),o.data(),0,n-1,g,ix);
            clock_finished=0;clock_peeled=-1;clock_at=-1;
            w.run_stage_b_grid24();H total,sample;unsigned count=0;
            for(size_t i=0;i<w.id_counts.size();++i)if(w.id_counts[i]){total[w.id_to_code[i]]+=w.id_counts[i];count+=w.id_counts[i];}
            for(auto[id,nr]:w.sample_local_counts[ix])sample[w.id_to_code[id]]+=nr;
            if(grid.in_use || clock_finished!=1 || clock_at!=finish[j] || clock_peeled!=peeled
                    || count!=unsigned(objects) || total!=sample || (j && total!=prior_result))return false;
            prior_result=total;
            std::printf("R %u %d %d %d %d %u",ix,n,g,clock_at,clock_peeled,count);
            for(auto&[k,v]:total)std::printf(" %s %llu",k.c_str(),(unsigned long long)v);std::puts("");
        }
        if(g<start[1]){odd=even;even=clock_next(even);}
    }
    return true;
}
}
int main(){
    return golx::clock_routes(94684,{540,796},{572,828},3,24)
        && golx::clock_routes(78710,{398,730},{2510,2506},8,83) ? 0:1;
}
