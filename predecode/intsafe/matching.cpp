// An unweighted general-graph matching for safe adjacent U8*S8 products.
// The graph is implicit in a row-major forbidden matrix. A maximal greedy
// matching warm-starts Edmonds' alternating forest with odd-cycle contraction.
#include <cstdint>
#include <vector>
#include <queue>
#include <algorithm>
#include <numeric>
#include <cassert>
using namespace std;
namespace {
struct Matching {
    int n;
    vector<unsigned char> forbid;
    vector<int> mate,parent,base,path;
    vector<unsigned char> active,contract,seen;
    explicit Matching(int n_) : n(n_),forbid(n*n,0),mate(n,-1),parent(n),base(n),path(n),
        active(n),contract(n),seen(n) {
        for(int i=0;i<n;++i)forbid[i*n+i]=1;
    }
    void add(const int8_t* w,int cols){
        // For each component every forbidden pair has a member with |w|>=65.
        // Mark only same-sign pairs of total absolute magnitude >=129.
        vector<int> pos(n),neg(n),weights(n);
        for(int j=0;j<cols;++j){
            int p=0,m=0;
            for(int i=0;i<n;++i){
                int z=int(w[i*cols+j]);weights[i]=z<0?-z:z;
                if(z>0)pos[p++]=i;
                else if(z<0)neg[m++]=i;
            }
            auto group=[&](const vector<int>&ind,int q){
                for(int u=0;u<q;++u){
                    int a=ind[u];if(weights[a]<65)continue;
                    int l=128-weights[a];
                    for(int v=0;v<q;++v){
                        int b=ind[v];
                        if(weights[b]>l)forbid[a*n+b]=forbid[b*n+a]=1;
                    }
                }
            };
            group(pos,p);group(neg,m);
        }
    }
    int common(int a,int b){
        fill(seen.begin(),seen.end(),0);
        for(;;){
            a=base[a];seen[a]=1;
            if(mate[a]<0)break;
            a=parent[mate[a]];
        }
        for(;;){
            b=base[b];if(seen[b])return b;
            b=parent[mate[b]];
        }
    }
    void mark(int a,int ancestor,int side){
        while(base[a]!=ancestor){
            assert(mate[a]>=0);
            contract[base[a]]=contract[base[mate[a]]]=1;
            parent[a]=side;side=mate[a];a=parent[side];
        }
    }
    bool extend(int root){
        iota(base.begin(),base.end(),0);
        fill(active.begin(),active.end(),0);
        fill(parent.begin(),parent.end(),-1);
        int start=0,end=1;
        active[root]=1;path[0]=root;
        while(start<end){
            int a=path[start++];
            auto row=&forbid[a*n];
            for(int b=0;b<n;++b){
                if(row[b]||base[a]==base[b]||mate[a]==b)continue;
                if(b==root||(mate[b]>=0&&parent[mate[b]]>=0)){
                    int c=common(a,b);
                    fill(contract.begin(),contract.end(),0);
                    mark(a,c,b);mark(b,c,a);
                    for(int k=0;k<n;++k)if(contract[base[k]]){
                        base[k]=c;
                        if(!active[k]){active[k]=1;path[end++]=k;}
                    }
                }else if(parent[b]<0){
                    parent[b]=a;
                    if(mate[b]<0){
                        int j=b;
                        while(j!=-1){
                            int prev=parent[j];
                            int next=prev<0?-1:mate[prev];
                            mate[j]=prev;
                            if(prev>=0)mate[prev]=j;
                            j=next;
                        }
                        return true;
                    }
                    int k=mate[b];
                    if(!active[k]){active[k]=1;path[end++]=k;}
                }
            }
        }
        return false;
    }
    void solve(){
        vector<int> degree(n);
        for(int i=0;i<n;i++)
            degree[i]=count(forbid.begin()+n*i,forbid.begin()+n*(i+1),0);
        vector<int> order(n);iota(order.begin(),order.end(),0);
        stable_sort(order.begin(),order.end(),[&](int a,int b){return degree[a]<degree[b];});
        for(int a:order)if(mate[a]<0&&degree[a]>0){
            for(int b:order)if(mate[b]<0&&!forbid[a*n+b]){
                mate[a]=b;mate[b]=a;break;
            }
        }
        int unmatched=0;
        for(int a:order)if(mate[a]<0&&degree[a]>0)++unmatched;
        for(int a:order){
            if(unmatched<2)break;
            if(mate[a]<0&&degree[a]>0&&extend(a))unmatched-=2;
        }
    }
    int result(int* out){
        int u=0;
        for(int i=0;i<n;++i){
            if(mate[i]<0)++u;
            else assert(i!=mate[i]&&mate[mate[i]]==i&&!forbid[i*n+mate[i]]);
            out[i]=mate[i];
        }
        return u;
    }
};
}
extern "C" int safe_matching(const int8_t* w,int n,int cols,int* out,int64_t* stats){
    if(n<=0||n>16384||cols<=0||int64_t(n)*cols>INT32_MAX)return -1;
    Matching m(n);m.add(w,cols);
    stats[0]=count(m.forbid.begin(),m.forbid.end(),0)/2;stats[1]=0;
    for(int i=0;i<n;++i)if(count(m.forbid.begin()+n*i,m.forbid.begin()+n*(i+1),0)==0)stats[1]++;
    m.solve();return m.result(out);
}
extern "C" int test_matching(const unsigned char* forbidden,int n,int* out){
    if(n<=0||n>16384)return -1;
    Matching m(n);copy_n(forbidden,n*n,m.forbid.begin());
    m.solve();return m.result(out);
}
