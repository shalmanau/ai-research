// Online residual union vs an independent shortest-path oracle, no target-aware proposal selection.
#include "rows.hpp"
using namespace by;
struct Trie{
    static constexpr int CAP=280;
    int parent[CAP+1],token[CAP+1],d[CAP+1];
    int n=0,depth=0;
    Trie(){d[0]=0;}
    int child(int p,int t)const{
        for(int i=p+1;i<=n;++i)if(parent[i]==p&&token[i]==t)return i;
        return -1;
    }
    void add(const Line&a,int start=0,int limit=CAP){
        int p=0;
        for(int j=start;j<a.n;++j){
            int k=child(p,a.a[j]);
            if(k<0){
                if(n>=limit)return;
                assert(n<CAP);
                k=++n;parent[k]=p;token[k]=a.a[j];d[k]=d[p]+1;
                depth=max(depth,d[k]);
            }
            p=k;
        }
    }
    int length(const int*y,int left,int limit=CAP)const{
        int u=0;
        for(int j=0;j<left;++j){
            u=child(u,y[j]);
            if(u<0||u>limit)return j+1;
        }
        return left;
    }
};
struct Policy{
    string name;
    vector<string> sources;
};
vector<Policy> choices{
    {"pair",{"deep","bank"}},
    {"extended",{"fused","deep"}},
    {"hybrid",{"always","bank"}},
    {"first",{"first"}},
    {"recent",{"recent"}},
    {"fused",{"fused"}},
    {"all",{"fused","deep","bank","first","recent","always"}}
};
using Pool=vector<vector<Line>>;
struct Score{
    int calls=0,nodes=0,base_nodes=0,max_width=0,depth=0,over=0,extra_starts=0,with_extra=0;
    vector<int> ends;
};
Pool materialize(const Policy&r,const vector<Row>&rows){
    Pool out(r.sources.size());
    for(unsigned a=0;a<r.sources.size();a++){
        out[a].reserve(rows.size());
        for(auto&z:rows)out[a].push_back(pick(z,r.sources[a]));
    }
    return out;
}
struct Oracle{
    int single=INT_MAX;
    vector<int> path,uncut;
};
Oracle optimum(int N,const int*y,const Pool&src){
    Oracle o;
    // The full observed answer is available only to this offline comparator.
    vector<int> p(N+1,N+1),q(N+1,N+1);
    p[0]=q[0]=0;
    for(int i=0;i<N;++i){
        for(auto&v:src){
            int k=min(N,i+1+v[i].hits(y+i,N-i));
            for(int j=i+1;j<=k;++j)p[j]=min(p[j],p[i]+1);
            q[k]=min(q[k],q[i]+1);
        }
    }
    for(int i=N-1;i>=1;--i)q[i]=min(q[i],q[i+1]);
    for(auto&v:src){
        int t=0;
        for(int i=0;i<N;t++){
            i=min(N,i+v[i].hits(y+i,N-i)+1);
        }
        o.single=min(o.single,t);
    }
    assert(p.back()<=q.back()&&q.back()<=o.single);
    o.path=move(p);o.uncut=move(q);return o;
}
enum Test{FRESH,CAPPED,EXACT};
Score online(int N,const int*y,const Pool&src,int w,int budget,Test method){
    Score s;int u=0;
    // Read y[j] only after token j has issued, apart from the one verification line.
    while(u<N){
        Trie t;
        for(auto&v:src)t.add(v[u]);
        int fresh=t.n;
        if(method!=FRESH){
            for(int k=1;k<=min(u,w-1);++k){
                for(auto&v:src){
                    const Line&r=v[u-k];
                    if(r.n>k&&equal(r.a,r.a+k,y+u-k))t.add(r,k);
                }
            }
        }
        assert(t.depth<=w&&t.n<=(int)src.size()*w*(w+1)/2);
        int limit=method==CAPPED?budget:t.n;
        int n=t.length(y+u,N-u,limit); // single verification
        u+=n;s.ends.push_back(u);
        s.calls++;s.nodes+=min(limit,t.n);s.base_nodes+=fresh;
        s.max_width=max(s.max_width,t.n);s.over+=t.n>budget;
        s.with_extra+=t.n>fresh;s.depth+=min(t.depth,limit);
    }
    return s;
}
int main(int argc,char**argv){
    if(argc!=4)throw runtime_error("BANK STREAM W");
    Bank bank;bank.build(argv[1]);int w=stoi(argv[3]);if(w<1||w>8)throw runtime_error("width");
    ifstream f(argv[2],ios::binary);if(!f)throw runtime_error("file");
    cout<<"task,id,width,tokens,pool,budget,single,uncut,oracle,fresh,capped,exact,raw_nodes,cap_nodes,exact_nodes,"
          "new_nodes,peak,over,extra_steps,depth,affected_prefix,max_gap,affected_cap,cap_gap\n";
    Sample s;int cnt=0;
    while(s.read(f)){
        auto rows=prepare(s,bank,w);
        const int *y=s.x.data()+s.p;int N=s.r;
        for(const auto&r:choices){
            auto src=materialize(r,rows);
            Oracle o=optimum(N,y,src);
            int budget=max(2,(int)src.size())*w;
            auto actual=online(N,y,src,w,budget,EXACT);
            auto plain=online(N,y,src,w,budget,FRESH);
            auto capped=online(N,y,src,w,budget,CAPPED);
            int d=0,j=0,k=0,hit=0,peak=0,hit2=0,peak2=0;
            for(int i=1;i<=N;i++){
                while(actual.ends[d]<i)++d;
                while(plain.ends[j]<i)++j;
                while(capped.ends[k]<i)++k;
                assert(d+1==o.path[i]&&d<=j&&d<=k);
                hit+=d<j;peak=max(peak,j-d);
                hit2+=d<k;peak2=max(peak2,k-d);
            }
            cout<<s.tag<<","<<hex<<s.id<<dec<<","<<w<<","<<N<<","<<r.name<<","<<budget<<","<<o.single
                <<","<<o.uncut.back()<<","<<o.path.back()<<","<<plain.calls<<","<<capped.calls<<","<<actual.calls
                <<","<<plain.nodes<<","<<capped.nodes<<","<<actual.nodes<<","<<actual.base_nodes
                <<","<<actual.max_width<<","<<actual.over<<","<<actual.with_extra<<","<<actual.depth
                <<","<<hit<<","<<peak<<","<<hit2<<","<<peak2<<"\n";
        }
        if(++cnt%250==0)cerr<<"progress "<<cnt<<" cpu "<<clock()/double(CLOCKS_PER_SEC)<<endl;
    }
}
