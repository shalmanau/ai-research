// Compare nested proposals. The taller chain retains the ENTIRE shorter chain at EVERY position.
#include "rows.hpp"
using namespace by;
struct Count{int calls=0,nodes=0,worst=0,interventions=0,earliest=-1,forced=0;};
Line clip(Line a,int w){a.n=min(a.n,w);return a;}
Count trial(const vector<Line>&a,const int*y,int N,int small,int large,vector<int>&base,bool guard){
    Count r;
    int credit=0;bool idle=true;
    Line rest;
    for(int u=0;u<N;){
        if(idle){rest=clip(a[u],small);idle=false;}
        const Line old=clip(a[u],small);
        Line p=clip(a[u],large);
        assert(p.begins(old));
        if(credit==0&&!p.begins(rest)){
            ++r.interventions;
            if(guard){p=rest;++r.forced;}
        }
        int n=min(N-u,1+p.hits(y+u,N-u));
        ++r.calls;r.nodes+=p.n;
        --credit;
        for(int i=0;i<n;++i,++u){
            if(idle){rest=clip(a[u],small);idle=false;}
            if(rest.n&&rest.a[0]==y[u]&&u+1<N)rest.consume();
            else {idle=true;++credit;}
            if(small==large)base[u]=r.calls;
            else if(r.calls-base[u]>r.worst){
                r.worst=r.calls-base[u];r.earliest=u+1;
            }
        }
        if(guard)assert(credit>=0&&r.worst==0);
    }
    assert(r.calls+credit==base.back());
    return r;
}
int main(int argc,char**argv){
    if(argc!=3)throw runtime_error("BANK STREAM");
    Bank bank;bank.build(argv[1]);
    ifstream f(argv[2],ios::binary);if(!f)throw runtime_error("file");
    cout<<"task,id,tokens,source,short,long,ref,nodes,raw,raw_nodes,raw_peak,witness,unsafe,safe,safe_nodes,safe_peak,repairs\n";
    Sample s;int cnt=0;
    while(s.read(f)){
        auto rows=prepare(s,bank,8);
        const int *y=s.x.data()+s.p;int N=s.r;
        for(string name:{"deep","fused","recent","first","always","bank"}){
            vector<Line>a;a.reserve(N);
            for(auto&row:rows)a.push_back(pick(row,name));
            for(auto [b,w]:vector<pair<int,int>>{{1,2},{2,4},{3,4},{4,5},{4,8}}){
                vector<int>base(N);
                auto r=trial(a,y,N,b,b,base,true),raw=trial(a,y,N,b,w,base,false),v=trial(a,y,N,b,w,base,true);
                cout<<s.tag<<","<<hex<<s.id<<dec<<","<<N<<","<<name<<","<<b<<","<<w<<","<<r.calls<<","<<r.nodes
                    <<","<<raw.calls<<","<<raw.nodes<<","<<raw.worst<<","<<raw.earliest<<","<<raw.interventions
                    <<","<<v.calls<<","<<v.nodes<<","<<v.worst<<","<<v.forced<<"\n";
            }
        }
        if(++cnt%250==0)cerr<<"progress "<<cnt<<" cpu "<<clock()/double(CLOCKS_PER_SEC)<<endl;
    }
}
