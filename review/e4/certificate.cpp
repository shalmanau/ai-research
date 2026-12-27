#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <vector>

// Difference constraints on the cumulative numbers of starts and ends of
// one-runs in a non-hitting subflow. No external solver is needed.
namespace {
struct Difference {
    int from,to,fixed,multiple;
};
struct Oracle {
    int h,k,m,unit;
    std::vector<Difference> arcs;
    Oracle(int h,int k,int m):h(h),k(k),m(m),unit(h+1) {
        arcs.reserve(9*h);
    }
    int start(int t) const {return (t<0)?0:t+1;}
    int end(int t) const {return (t<0)?0:t+1+h;}
    void diff(int left,int right,int value,int multiple=0) {
        arcs.push_back({right,left,unit*value,multiple});
    }
    // Require 0 <= x_left - x_right + eta * mass <= capacity.
    void box(int left,int right,int capacity,int eta=0) {
        diff(left,right,capacity,-eta);
        diff(right,left,0,eta);
    }
    void construct(const int16_t* row) {
        arcs.clear();
        for(int t=0;t<h;++t) {
            int p=row[t],prev=t>0?row[t-1]:0,q=t>0?row[h+t-1]:0;
            box(start(t),start(t-1),p-q);
            box(end(t),end(t-1),prev-q);
            box(start(t-1),end(t),q);
            box(end(t-1),start(t),m-p-prev+q,1);
            if(t>=k-1)diff(start(t-k+1),end(t),0);
        }
    }
    bool feasible(int scaled_mass) const {
        std::array<int,65> value{};
        for(int iter=0;iter<=2*h;++iter) {
            bool changed=false;
            for(const auto& edge:arcs) {
                int limit=value[edge.from]+edge.fixed+edge.multiple*scaled_mass;
                if(value[edge.to]>limit) {
                    changed=true;
                    value[edge.to]=limit;
                }
            }
            if(!changed)return true;
        }
        return false;
    }
    // If the gap could be fractional, return a failure for explicit review.
    int solve() const {
        int upper=m+1, lower=0;
        while(upper-lower>1) {
            int mid=(upper+lower)/2;
            if(feasible(mid*unit))lower=mid;
            else upper=mid;
        }
        if(!feasible(lower*unit))return -1;
        if(lower<m && feasible(lower*unit+1))return -2;
        return m-lower;
    }
};
}

extern "C" int certify_lower(const int16_t* signatures, int count, int m, int h, int k, int* out) {
    if(!signatures || !out || m<1 || m>1000 || h<1 || h>32 || k<1 || k>h)return -1;
    Oracle oracle(h,k,m);
    for(int i=0;i<count;++i) {
        oracle.construct(signatures+i*(2*h-1));
        out[i]=oracle.solve();
    }
    return 0;
}
