// Exact integer calculations for empirical interval probabilities.
// Capacities are member counts, so the two max-flow values use no rounding.
// Build with g++ -std=c++17 -O3 -shared -fPIC weather_flow.cc -o local/weather_flow.so
#include <algorithm>
#include <vector>
#include <cmath>
#include <stdexcept>
using namespace std;

struct Edge { int v, r, c; };
struct Flow {
    int n;
    vector<vector<Edge>> g;
    vector<int> level, ptr, que;
    explicit Flow(int n):n(n),g(n),level(n),ptr(n),que(n){}
    void add(int u,int v,int c) {
        if(c<0 || u<0 || u>=n || v<0 || v>=n || u==v)
            throw logic_error("incoherent flow");
        if(!c) return;
        g[u].push_back({v,int(g[v].size()),c});
        g[v].push_back({u,int(g[u].size())-1,0});
    }
    int push(int u,int k) {
        if(u==1) return k;
        for(int& i=ptr[u]; i<int(g[u].size()); ++i) {
            Edge& e=g[u][i];
            if(!e.c || level[e.v]!=level[u]+1) continue;
            int sent=push(e.v,min(k,e.c));
            if(sent) {e.c-=sent;g[e.v][e.r].c+=sent;return sent;}
        }
        return 0;
    }
    int value() {
        int f=0;
        for(;;) {
            fill(level.begin(),level.end(),-1);
            level[0]=0;que[0]=0;
            int size=1;
            for(int j=0;j<size;++j) {
                int u=que[j];
                for(auto& e:g[u]) if(e.c && level[e.v]==-1) {
                    level[e.v]=level[u]+1;que[size++]=e.v;
                }
            }
            if(level[1]==-1) return f;
            fill(ptr.begin(),ptr.end(),0);
            while(int x=push(0,1000000000)) f+=x;
        }
    }
};

// Values for both bits are returned on each paid request. The only other
// information available to the request policy is the free singleton vector.
struct Oracle {
    const int* q;
    int h,m,cost=0;
    vector<unsigned char> asked;
    bool prune;
    Oracle(const int* q,int h,int m,bool prune):
        q(q),h(h),m(m),asked(h*h),prune(prune){}
    int single(int b,int i) const {return q[b*h*h+i*h+i];}
    int read(int b,int i,int j) {
        if(i<0 || j>=h) return 0;
        if(prune) {
            for(int t=i;t<=j;++t) if(single(b,t)==0) return 0;
            while(i<j && single(b,i)==m) ++i;
            while(i<j && single(b,j)==m) --j;
        }
        if(i==j) return single(b,i);
        if(i>j) throw logic_error("bad range");
        if(!asked[i*h+j]) {asked[i*h+j]=1;++cost;}
        return q[b*h*h+i*h+j];
    }
    int run(int b,int i,int j) {
        return read(b,i,j)-read(b,i-1,j)-read(b,i,j+1)+read(b,i-1,j+1);
    }
};

// Direct OR-Quant on the full run DAG. No use of the reduced formula.
pair<int,int> full(Oracle& q,int k) {
    int h=q.h;
    Flow safe(2*h+2),hit(2*h+2);
    for(int b:{0,1}) for(int i=0;i<h;++i) {
        int u=i==0?0:2+2*i+b;
        for(int j=i;j<h;++j) {
            int w=q.run(b,i,j);
            if(!w) continue;
            int v=j==h-1?1:2+2*(j+1)+(1-b);
            if(b && j-i+1>=k) hit.add(u,1,w);
            else {safe.add(u,v,w); if(v!=1)hit.add(u,v,w);}
        }
    }
    return {q.m-safe.value(),hit.value()};
}

// Age-capped binary state graph for moment sets through K >= k.
pair<int,int> capped(Oracle& q,int k,int K) {
    int h=q.h,cap=K-1;
    auto node=[cap](int t,int b,int r){return 2+(2*t+b)*cap+r-1;};
    Flow safe(2+2*h*cap),hit(2+2*h*cap);
    auto edge=[&](int u,int v,int w,bool mark){
        if(mark) hit.add(u,1,w);
        else {safe.add(u,v,w); if(v!=1)hit.add(u,v,w);}
    };
    for(int b:{0,1}) edge(0,node(0,b,1),q.single(b,0),false);
    for(int t=0;t<h;++t) for(int b:{0,1}) for(int r=1;r<=min(t+1,cap);++r) {
        int i=t+1-r, u=node(t,b,r);
        auto mass=[&](int j){return q.read(b,i,j)-(r<cap?q.read(b,i-1,j):0);};
        int w=mass(t);
        if(!w)continue;
        if(t==h-1){edge(u,1,w,false);continue;}
        int stay=mass(t+1);
        edge(u,node(t+1,b,min(cap,r+1)),stay,b && r>=k-1);
        edge(u,node(t+1,1-b,1),w-stay,false);
    }
    return {q.m-safe.value(),hit.value()};
}

// Separate computation from unmarked arcs linking successive hits. This is
// the formulation derived in the blind E3 audit. E and L adapt to the data.
struct Summary {
    int lo,hi,cost,first,window,clique,packing,expected,action,basic,extra;
};
Summary panel(Oracle& q,int k,bool adapt) {
    int n=q.h,m=q.m;
    vector<int> starts(n+1),ends(n+1);
    int E=n,L=-1,expected=0,window=0;
    for(int i=0;i+k<=n;++i) {
        int now=q.read(1,i,i+k-1);
        starts[i]=now-q.read(1,i-1,i+k-1);
        ends[i+k]=now-q.read(1,i,i+k);
        expected+=starts[i]; window=max(window,now);
        if(ends[i+k]>0)E=min(E,i+k);
        if(starts[i]>0)L=max(L,i);
    }
    int clique=0,packing=0,disjoint=0,active=0;
    for(int i=0;i<n;++i) {
        disjoint+=starts[i]-(i>k?starts[i-k-1]:0);
        active+=starts[i]-(i?ends[i-1]:0);
        clique=max(clique,disjoint);
        packing=max(packing,active);
    }
    int first=q.cost;
    if(!adapt) {E=k;L=n-k;}
    int low=packing,high=min(m,expected);
    if(E<L && (!adapt || low<high)) {
        auto id=[E](int b,int t){return 2+2*(t-E-b)+b;};
        int size=2+2*(L-E);
        Flow link(size),escape(size);
        int supply=0;
        for(int b:{0,1}) for(int i=E+b;i<L+b;++i) {
            int u=id(b,i);
            if(!b) {
                link.add(0,u,ends[i]);
                escape.add(0,u,ends[i]);
                supply+=ends[i];
            } else link.add(u,1,starts[i]);
            int mass=q.single(1,i-1+b)-q.read(1,i-1,i);
            int rem=mass-(b?starts[i]:0);
            for(int j=i;j<L-b && (!b || j+1-i<k);++j) {
                int w=q.run(b,i,j);
                int v=id(1-b,j+1);
                link.add(u,v,w);
                escape.add(u,v,w);
                rem-=w;
            }
            escape.add(u,1,rem);
        }
        low=expected-link.value();
        high=expected-supply+escape.value();
    }
    if(low<packing || packing<clique || low>high || high>m || high>expected)
        throw logic_error("inconsistent endpoints");
    int action=(packing*5>=m || expected*5<m)?first:q.cost;
    int basic=(window*5>=m || expected*5<m)?first:q.cost;
    return {low,high,q.cost,first,window,clique,packing,expected,action,basic,int(q.cost>first)};
}

extern "C" int compute(int n,int h,int m,int k,const int* q,int* out) {
    if(h<2 || h>512 || k<2 || k>h || m<1 || m>100000) return -1;
    for(int r=0;r<n;++r) {
        try {
            Oracle raw(q,h,m,false);
            auto exact=full(raw,k);
            auto ck=capped(raw,k,k);
            auto ck1=capped(raw,k,min(h,k+1));
            if(raw.cost!=h*(h-1)/2) throw logic_error("not all masks read");
            *out++=exact.first; *out++=exact.second;
            *out++=ck.first; *out++=ck.second;
            *out++=ck1.first; *out++=ck1.second;
            for(bool adaptive:{false,true}) for(bool prune:{false,true}) {
                Oracle local(q,h,m,prune);
                auto s=panel(local,k,adaptive);
                if(s.lo!=exact.first || s.hi!=exact.second)
                    throw logic_error("wrong reduced answer");
                *out++=s.cost;
                if(adaptive && prune) {
                    *out++=s.first; *out++=s.window; *out++=s.clique;
                    *out++=s.packing; *out++=s.expected;
                    *out++=s.action; *out++=s.basic; *out++=s.extra;
                }
            }
        } catch(const exception&) { return r+1; }
        q+=2*h*h;
    }
    return 0;
}

