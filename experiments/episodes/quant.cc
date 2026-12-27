// Optimal release on a finite grid. See quantization.md and quant_protocol.md.
// All objectives use integer units of 1 / (m * R). Call via quant.py.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using VI = std::vector<int>;
using std::max;
using std::min;
using i64 = int64_t;
struct Edge { int from, to, upper; };

struct Table {
    int n, k, m, R;
    VI z;
    std::vector<Edge> base, edges;
    int a(int i) const { return i < 0 ? 0 : 2*i+1; }
    int b(int i) const { return i < 0 ? 0 : min(2*n-1, 2*i+2); }

    Table(int n_, int k_, int source, int grid, const int* counts)
        : n(n_), k(k_), m(source), R(grid), z(2*n, 0) {
        base.reserve(4*n);
        for (int i=0; i<n; ++i) {
            int w=counts[i], v=(i==n-1 ? 0 : counts[n+i]);
            if (w<0 || v < 0 || w>m || v>m) throw std::invalid_argument("counts");
            z[a(i)] = z[b(i-1)] + w;
            z[b(i)] = z[a(i)] - v;
            // z[to] <= z[from] + upper.
            base.push_back({a(i),a(i-1),0});
            base.push_back({b(i),b(i-1),0});
            base.push_back({a(i),b(i),0});
            base.push_back({b(i-k-1),a(i),R});
        }
        for (const auto& e:base)
            if (z[e.to]-z[e.from] > (e.upper==0 ? 0 : m))
                throw std::invalid_argument("infeasible source");
        edges.reserve(n*(n+1)+7*n);
    }

    VI encode(const VI& p) const {
        VI out(2*n-1);
        for (int i=0;i<n;++i) {
            out[i]=p[a(i)]-p[b(i-1)];
            if (i<n-1) out[n+i]=p[a(i)]-p[b(i)];
        }
        return out;
    }

    VI shift(int phase) const {
        VI p(2*n);
        for (int i=0;i<2*n;++i) p[i]=int((i64(R)*z[i]+phase)/m);
        return p;
    }

    VI phases() const {
        VI s;
        s.reserve(2*n);
        for (int x:z) s.push_back((m-int(i64(x)*R%m))%m);
        std::sort(s.begin(),s.end());
        s.erase(std::unique(s.begin(),s.end()),s.end());
        return s;
    }

    VI gap() const {
        // The next rounding discontinuity after phase u is at u+gap.
        auto s=phases();
        s.push_back(m);
        int phase=0, size=0;
        for (size_t i=0;i+1<s.size();++i) if (s[i+1]-s[i]>size) {
            phase=s[i]; size=s[i+1]-s[i];
        }
        return shift(phase);
    }

    i64 error(const VI& p, i64 cutoff) const {
        i64 worst=0;
        for (int i=0;i<n;++i) {
            for (int j=-1;j<=i;++j) {
                i64 target=i64(R)*min(m,z[a(i)]-z[b(j)]);
                i64 actual=i64(m)*min(R,p[a(i)]-p[b(j)]);
                worst=max(worst,std::abs(target-actual));
                if (worst>=cutoff) return worst;
            }
        }
        return worst;
    }

    VI best_shift(bool constrained=false) const {
        VI best;
        i64 cutoff=m+1;
        for (int u:phases()) {
            auto out=shift(u);
            if (constrained && !accepts(out)) continue;
            i64 cost=error(out,cutoff);
            if (cost<cutoff) { cutoff=cost; best=out; }
            if (cutoff==0) break;
        }
        return best;
    }

    // mode 0 = entries only, 1 = entries + all endpoints, 2 = endpoints only.
    bool feasible(i64 residual, int mode, VI& p) {
        edges=base;
        for (int i=0;i<n;++i) {
            int first=(mode==0 ? i-1 : -1);
            int last=(mode==2 ? i-1 : i);
            for (int j=first;j<=last;++j) {
                if (j==i && i==n-1) continue;
                i64 target=i64(R)*min(m,z[a(i)]-z[b(j)]);
                int lo=int((target-residual+m-1)/m);
                if (lo>0) edges.push_back({a(i),b(j),-lo});
                // If the target band reaches R, clipping makes the upper bound vacuous.
                // For w and v, an upper bound R also follows from the load bound.
                if (target+residual < i64(R)*m)
                    edges.push_back({b(j),a(i),int((target+residual)/m)});
            }
        }
        p.assign(2*n,std::numeric_limits<int>::max()/2);
        p[0]=0;
        for (int iter=0;iter<2*n;++iter) {
            bool stable=true;
            for (const Edge& e:edges) if (p[e.to]>p[e.from]+e.upper) {
                p[e.to]=p[e.from]+e.upper;
                if (p[0]<0) return false;
                stable=false;
            }
            if (stable) return true;
        }
        return false;
    }

    VI optimal(int mode) {
        int left=-1, right=m-1;
        VI p;
        while (right>left+1) {
            int mid=(left+right)/2;
            if (feasible(mid,mode,p)) right=mid;
            else left=mid;
        }
        if (!feasible(right,mode,p)) throw std::logic_error("failed shared-shift bound");
        return p;
    }
    // Preserve every possible-alert comparison using two inequalities per end.
    void require_decisions(int src_T, int out_T) {
        int f=-1;
        for (int i=0;i<n;++i) {
            while (f<i && z[a(i)]-z[b(f)]>=src_T) ++f;
            if (f>=0) base.push_back({a(i),b(f-1),-out_T});
            if (f<i) base.push_back({b(f),a(i),out_T-1});
        }
    }

    bool accepts(const VI& p) const {
        for (const Edge& e:base) if (p[e.to]-p[e.from]>e.upper) return false;
        return true;
    }

    VI threshold_optimal() {
        VI p;
        i64 left=-1, right=m-1;
        // The extra threshold constraints may be infeasible, or they may
        // require errors > one output bin. Test feasibility ignoring fidelity.
        i64 full=i64(R)*m;
        if (!feasible(full,1,p)) return {};
        while (right<full && !feasible(right,1,p)) {
            left=right;
            right=min(full, 2*right+1);
        }
        while (right>left+1) {
            i64 mid=(left+right)/2;
            if (feasible(mid,1,p)) right=mid;
            else left=mid;
        }
        if (!feasible(right,1,p)) throw std::logic_error("nonmonotone feasibility");
        return p;
    }

};
}  // namespace

extern "C" int release_panel(const int* counts, int rows, int n, int k, int m, int R,
                              int method, int* output) {
    if (rows<0 || n<1 || n>4096 || k<1 || k>100000 || m<1 || m>100000 ||
        R<1 || R>100000 || i64(n)*max(m,R)>500000000) return -1;
    try {
        for (int i=0;i<rows;++i) {
            Table t(n,k,m,R,counts);
            VI p;
            switch (method) {
                case 0:p=t.shift(m/2);break;
                case 1:p=t.gap();break;
                case 2:p=t.optimal(0);break;
                case 3:p=t.optimal(1);break;
                case 4:p=t.best_shift();break;
                case 5:p=t.optimal(2);break;
                default:return -3;
            }
            auto q=t.encode(p);
            std::copy(q.begin(),q.end(),output);
            counts+=2*n-1;
            output+=2*n-1;
        }
    } catch (const std::invalid_argument&) {
        return -2;
    } catch (...) {
        return -4;
    }
    return 0;
}

extern "C" int threshold_panel(const int* counts, int rows, int n, int k, int m, int R,
                              int src_T, int out_T, int method, int* output) {
    if (rows<0 || n<1 || n>4096 || k<1 || k>100000 || m<1 || m>100000 ||
        R<1 || R>100000 || i64(n)*max(m,R)>500000000 ||
        src_T<1 || src_T>m || out_T<1 || out_T>R) return -1;
    try {
        for (int i=0;i<rows;++i) {
            Table t(n,k,m,R,counts);
            t.require_decisions(src_T,out_T);
            VI p;
            switch (method) {
                case 0:p=t.threshold_optimal();break;
                case 1:p=t.best_shift(true);break;
                default:return -3;
            }
            if (p.empty()) {
                std::fill(output,output+2*n-1,-1);
            } else {
                if (!t.accepts(p)) throw std::logic_error("violated constraints");
                auto q=t.encode(p);
                std::copy(q.begin(),q.end(),output);
            }
            counts+=2*n-1;
            output+=2*n-1;
        }
    } catch (const std::invalid_argument&) {
        return -2;
    } catch (...) {
        return -4;
    }
    return 0;
}

