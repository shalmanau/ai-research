#include <algorithm>
#include <array>
#include <cstdint>

// Feasibility queries for uncertainty in w and v. Decision threshold m/5.
namespace {
struct Arc { int from,to,weight; };
struct System {
    int n,m,k,scale,count;
    std::array<Arc, 12*32> arcs{};
    int s(int i) const{return i;}
    int e(int i) const{return n+std::max(i,0);}
    void add(int v,int u,int bound){
        arcs[count++]={u,v,bound}; // x[v] <= x[u] + bound
    }
    void range(int v,int u,int value,int delta){
        add(v,u,scale*std::min(m,value+delta));
        add(u,v,-scale*std::max(0,value-delta));
    }
    void init(const int16_t* row,int radius) {
        count=0;
        for(int i=0;i<n;++i) {
            range(s(i),e(i),row[i],radius);
            if(i==0)continue;
            range(s(i-1),e(i),row[n+i-1],radius);
            add(s(i-1),s(i),0);
            add(e(i-1),e(i),0);
        }
    }
    bool feasible(int upper_risk,int lower_risk) {
        int begin=count;
        for(int i=0;i<n;++i)add(s(i),e(i-k),upper_risk);
        add(e(0),s(n-1),-lower_risk);
        std::array<int,64> dist{};
        bool changed;
        for(int t=0;t<2*n;++t) {
            changed=false;
            for(int j=0;j<count;++j) {
                const auto& edge=arcs[j];
                if(dist[edge.to]>dist[edge.from]+edge.weight) {
                    dist[edge.to]=dist[edge.from]+edge.weight;
                    changed=true;
                }
            }
            if(!changed){count=begin;return true;}
        }
        count=begin;
        return false;
    }
    int classify(const int16_t* row,int radius) {
        init(row,radius);
        int cutoff=scale*m/5;
        bool low=feasible(cutoff-1,0);
        bool high=feasible(scale*m,cutoff);
        return (low || high)?int(high)-int(low):2;
    }
};
}

extern "C" int robust_decisions(const int16_t* rows,int count,int m,int h,int k,
                                 int max_radius,int8_t* result) {
    if(!rows || !result || m<1 || m>1000 || h<1 || h>32 || k<1 || k>h || max_radius<0)return -1;
    System graph{};
    int n=graph.n=h-k+1;
    graph.m=m;graph.k=k;graph.scale=5*(n+1);
    for(int i=0;i<count;++i)for(int radius=0;radius<=max_radius;++radius) {
        int code=graph.classify(rows+i*(2*n-1),radius);
        if(code==2)return i+1;
        result[i*(max_radius+1)+radius]=static_cast<int8_t>(code);
    }
    return 0;
}
