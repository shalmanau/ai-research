#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// Input y is member-major, with one byte per binary trajectory step.
// No external data or code is linked into this solver.
namespace {
constexpr int HMAX=32;
constexpr int MAXMEM=63;
constexpr int V=2*(HMAX+1)+2;
struct Edge { int target, reverse, remaining; };

struct Network {
    std::array<std::vector<Edge>, V> graph;
    std::array<int,V> depth, cursor;
    void add(int u,int v,int mass) {
        if (mass<=0) return;
        int a=graph[u].size(), b=graph[v].size();
        graph[u].push_back({v,b,mass});
        graph[v].push_back({u,a,0});
    }
    bool layers(int s,int t) {
        std::fill(depth.begin(),depth.end(),-1);
        std::array<int,V> queue;
        int finish=1;
        queue[0]=s;
        depth[s]=0;
        for(int p=0;p<finish;++p) {
            int u=queue[p];
            for(const auto& edge:graph[u]) if(edge.remaining>0 && depth[edge.target]<0) {
                depth[edge.target]=depth[u]+1;
                queue[finish++]=edge.target;
            }
        }
        return depth[t]>=0;
    }
    int advance(int u,int t,int available) {
        if(u==t)return available;
        for(int& i=cursor[u];i<static_cast<int>(graph[u].size());++i) {
            Edge& e=graph[u][i];
            if(e.remaining<=0 || depth[e.target]!=depth[u]+1)continue;
            int sent=advance(e.target,t,std::min(available,e.remaining));
            if(sent>0) {
                e.remaining-=sent;
                graph[e.target][e.reverse].remaining+=sent;
                return sent;
            }
        }
        return 0;
    }
    int value(int s,int t) {
        int total=0;
        while(layers(s,t)) {
            std::fill(cursor.begin(),cursor.end(),0);
            while(int x=advance(s,t,MAXMEM))total+=x;
        }
        return total;
    }
};

inline int pop(uint64_t a) { return __builtin_popcountll(a); }

struct RunData {
    // All intervals in this file are half-open [i,j).
    int maximal[2][HMAX+1][HMAX+1]{};
    int contiguous[2][HMAX+1][HMAX+1]{};
    int ensemble=0;
    int m,h,k;
    int init(const uint8_t* y,int members,int horizon,int span) {
        m=members; h=horizon; k=span;
        uint64_t bit[HMAX]{};
        for(int r=0;r<m;++r) {
            bool hit=false;
            const auto* path=y+r*h;
            for(int i=0;i<h;++i) {
                if(path[i]>1)return 1;
                bit[i]|=uint64_t(path[i])<<r;
            }
            int start=0;
            while(start<h) {
                int end=start+1;
                while(end<h && path[end]==path[start])++end;
                ++maximal[path[start]][start][end];
                if(path[start]==1 && end-start>=k)hit=true;
                start=end;
            }
            ensemble+=hit;
        }
        for(int i=0;i<h;++i) {
            uint64_t ones=(uint64_t(1)<<m)-1;
            uint64_t zeros=ones;
            for(int j=i+1;j<=h;++j) {
                ones&=bit[j-1]; zeros&=~bit[j-1];
                contiguous[1][i][j]=pop(ones);
                contiguous[0][i][j]=pop(zeros);
            }
        }
        for(int b=0;b<=1;++b)for(int i=0;i<h;++i)for(int j=i+1;j<=h;++j) {
            auto& q=contiguous[b];
            int recovered=q[i][j]-(i>0?q[i-1][j]:0)-(j<h?q[i][j+1]:0)
                          +(i>0 && j<h?q[i-1][j+1]:0);
            if(recovered!=maximal[b][i][j])return 2;
        }
        return 0;
    }
    int solve_b(int* out) const {
        int n=h-k+1,L=std::min(n,k+1);
        auto& q=contiguous[1];
        int lower=0;
        for(int i=0;i+L<=n;++i) {
            int mass=q[i][i+k];
            for(int j=i+1;j<i+L;++j)mass+=q[j][j+k]-q[j-1][j+k];
            lower=std::max(lower,mass);
        }
        int upper=q[0][k];
        for(int i=1;i<n;++i)upper+=q[i][i+k]-q[i-1][i+k];
        upper=std::min(m,upper);
        out[0]=lower;out[1]=upper;
        // Independent, integral endpoint witnesses preserving the complete
        // multiset of qualifying maximal one-runs, including all lengths.
        for(int maximize=0;maximize<=1;++maximize) {
            int available[MAXMEM]{};
            uint64_t assigned[MAXMEM]{};
            int touched=0;
            for(int i=0;i<h;++i)for(int j=i+k;j<=h;++j) {
                for(int r=0;r<maximal[1][i][j];++r) {
                    int lane=(maximize && touched<m)?touched:0;
                    while(lane<m && available[lane]>i)++lane;
                    if(lane>=m)return 3;
                    touched=std::max(touched,lane+1);
                    available[lane]=j+1;
                    assigned[lane]|=((uint64_t(1)<<(j-i))-1)<<i;
                }
            }
            if(touched!=out[maximize])return 4;
            int reconstructed[HMAX+1][HMAX+1]{};
            for(int r=0;r<touched;++r) {
                int i=0;
                while(i<h) {
                    if(((assigned[r]>>i)&1)==0){ ++i; continue; }
                    int j=i+1;
                    while(j<h && ((assigned[r]>>j)&1)!=0)++j;
                    if(j-i<k)return 5;
                    ++reconstructed[i][j];
                    i=j;
                }
            }
            for(int i=0;i<h;++i)for(int j=i+k;j<=h;++j)
                if(reconstructed[i][j]!=maximal[1][i][j])return 6;
        }
        return 0;
    }
    int solve_c(bool success) const {
        // Ordinary flow extends along the alternating maximal-run graph.
        // On the success pass, paths terminate at their first hitting edge.
        Network flow;
        int source=2*h+2,sink=source+1;
        for(int b=0;b<=1;++b) {
            flow.add(source,b,contiguous[b][0][1]);
            if(!success)flow.add(2*h+b,sink,m);
            for(int i=0;i<h;++i)for(int j=i+1;j<=h;++j) {
                int mass=maximal[b][i][j];
                if(mass==0)continue;
                int u=2*i+b,target=2*j+(1-b);
                if(b==1 && j-i>=k) {
                    if(success)flow.add(u,sink,mass);
                } else flow.add(u,target,mass);
            }
        }
        int optimum=flow.value(source,sink);
        return success?optimum:m-optimum;
    }
};
}

extern "C" int run_bounds(const uint8_t* rows, int count, int m, int h, int k, int* out) {
    if(!rows || !out || m<1 || m>MAXMEM || h<1 || h>HMAX || k<1 || k>h)return -1;
    for(int i=0;i<count;++i) {
        RunData data;
        int err=data.init(rows+i*m*h,m,h,k);
        if(err)return 100*(i+1)+err;
        int* result=out+5*i;
        result[0]=data.ensemble;
        err=data.solve_b(result+1);
        if(err)return 100*(i+1)+err;
        result[3]=data.solve_c(false);
        result[4]=data.solve_c(true);
        if(!(0<=result[1] && result[1]<=result[3] && result[3]<=result[0] &&
             result[0]<=result[4] && result[4]<=result[2] && result[2]<=m))
            return 100*(i+1)+7;
    }
    return 0;
}
