// Reference-replay experiment with fixed verifying width, independent of annotation correctness.
#include "draft.hpp"
using namespace by;
struct Row{
    U key_;
    int match;
    Line early,recent,deep,repeat,bank,always,fused,shorter;
};
vector<Row> prepare(const Sample &s,const Bank&bank,int width){
    vector<Row> a(s.r);
    History H(s.x.data());
    for(unsigned i=0;i<s.p;i++)H.feed(i);
    for(int u=0;u<int(s.r);u++){
        int t=s.p+u;
        Pick p=H.find(t);
        U k=key(s.x.data(),t);
        auto &v=a[u];
        v.key_=k;v.match=p.length;
        v.early=H.copy(p.first,t,width);v.recent=H.copy(p.recent,t,width);
        v.deep=H.copy(p.deep,t,width);v.repeat=H.copy(p.deep,t,width,true);
        v.bank=bank.extend(k,{},width);v.always=bank.extend(k,v.deep,width);
        v.shorter=bank.extend(k,{},width,5);
        auto info=bank.next(k);
        bool use=p.length>=3||info.token<0||(p.length==2&&info.confidence()<.64)
                 ||(p.length==1&&info.confidence()<.20);
        v.fused=use?v.always:v.bank;
        H.feed(t);
    }
    return a;
}
struct Metric{
    int calls=0,nodes=0,forced=0,bare=0,maxgap=0,worst_interval=0;
    int under=0,maxdef=0,full=0;
    vector<int> ends;
};
const Line& pick(const Row&r,const string& name){
    if(name=="fused")return r.fused;
    if(name=="always")return r.always;
    if(name=="recent")return r.recent;
    if(name=="first")return r.early;
    if(name=="deep")return r.deep;
    if(name=="repeat")return r.repeat;
    if(name=="bank")return r.bank;
    if(name=="shorter")return r.shorter;
    throw runtime_error("proposal");
}
struct Recipe{
    string name,alt;
    int initial,cap;
    string mode;
    string base="deep";
};
const vector<Recipe> recipes{
    {"first","first",0,0,"raw"},{"recent","recent",0,0,"raw"},{"deep","deep",0,0,"raw"},
    {"repeat","repeat",0,0,"raw"},{"bank","bank",0,0,"raw"},{"always","always",0,0,"raw"},
    {"shorter","shorter",0,0,"raw"},{"fused","fused",0,0,"raw"},
    {"naive","fused",1,1,"naive"},{"static","fused",1,1,"plain"},
    {"safe","fused",1,1,"guard"},{"zero","fused",0,0,"guard"},
    {"plus","fused",1,999999,"guard"},{"reinvest","fused",0,999999,"guard"},
    {"safe_bank","bank",1,1,"guard"},{"zero_bank","bank",0,0,"guard"},
    {"safe_recent","fused",1,1,"guard","recent"},
    {"fused_base","deep",1,1,"guard","fused"},
    {"poison","bad",0,0,"raw"},{"bad_naive","bad",1,1,"naive"},
    {"bad_safe","bad",1,1,"guard"},{"bad_stale","bad",1,1,"reset"},
    {"leader","leader",1,1,"raw"},{"safe_leader","leader",1,1,"guard"},
};

Metric replay(const Sample &s,const vector<Row> &a,const Bank&bank,const Recipe &r,int width,const vector<int>& reference){
    const int *y=s.x.data()+s.p;int N=s.r;
    int u=0,credit=r.initial,paid=0,lowest=0,hist=0;
    Line tail;bool fresh=true;
    Metric z;z.ends.reserve(N);
    bool restricted=(r.mode=="guard"||r.mode=="plain");
    array<int,3> rewards{0,0,0};
    while(u<N){
        // No accesses to y[u:] until the verification line below.
        if(fresh){tail=pick(a[u],r.base);fresh=false;}
        Line p;
        if(r.alt=="bad"){
            // A sentinel proposal outside these streams' observed alphabet.
            // Separate from the in-vocabulary stress test.
            for(int j=0;j<width;j++)p.add(262142);
        }else if(r.alt=="leader"){
            // Score previous positions only once W future tokens have already been committed.
            while(hist+width<=u){
                auto&q=a[hist];
                rewards[0]+=q.deep.hits(y+hist,width);
                rewards[1]+=q.bank.hits(y+hist,width);
                rewards[2]+=q.fused.hits(y+hist,width);
                ++hist;
            }
            int j=max_element(rewards.begin(),rewards.end())-rewards.begin();
            p=j==0?a[u].deep:(j==1?a[u].bank:a[u].fused);
        }else p=pick(a[u],r.alt);
        if((r.mode=="naive"||r.mode=="reset")&&credit<=0)p=pick(a[u],r.base);
        if(restricted&&credit<=0&&!p.begins(tail)){
            p=tail;
            if(r.mode=="guard"&&r.alt!="bad")p=bank.extend(a[u].key_,p,width);
            z.forced++;
        }
        if(restricted&&credit==0&&!p.begins(tail))throw runtime_error("locked path missing");
        assert(p.n<=width);
        int start=u;
        int n=min(N-u,p.hits(y+u,N-u)+1); // exactly one greedy verifier call
        z.calls++;z.nodes+=p.n;z.bare+=!p.n;z.full+=p.n==width;
        int done=0;
        for(int i=0;i<n;i++){
            int t=u++;
            if(fresh){tail=pick(a[t],r.base);fresh=false;}
            if(u==N||tail.n==0||tail.a[0]!=y[t]){done++;fresh=true;}
            else tail.consume();
            if(!reference.empty()){
                int v=z.calls-reference[t];
                z.maxgap=max(v,z.maxgap);z.worst_interval=max(z.worst_interval,v-lowest);
                lowest=min(lowest,v);
            }
        }
        if(r.mode=="naive")credit-=int(n==1);
        else if(r.mode!="raw")credit=min(r.cap,credit+done-1);
        paid+=done;z.ends.push_back(u);
        z.maxdef=max(z.maxdef,z.calls-paid);z.under+=credit<0;
        if(restricted&&(credit<0||z.calls-paid>r.initial||z.maxgap>r.initial
              ||z.worst_interval>r.cap+1))throw runtime_error("contract");
        if(start>=u)throw runtime_error("empty call");
    }
    if(!reference.empty()&&paid!=reference.back())throw runtime_error("reference count mismatch");
    return z;
}

vector<int> original(const Sample &s,const vector<Row> &a,const string& name){
    vector<int> ref(s.r);
    int round=0;
    for(int u=0;u<int(s.r);){
        auto&b=pick(a[u],name);
        ++round;
        int n=min(int(s.r)-u,b.hits(s.x.data()+s.p+u,s.r-u)+1);
        for(int i=0;i<n;++i)ref[u++]=round;
    }
    return ref;
}
int main(int argc,char**argv){
    if(argc!=4)throw runtime_error("BANK.bin STREAMS.bin width");
    Bank bank;bank.build(argv[1]);
    int w=stoi(argv[3]);if(w<1||w>MAXD)throw runtime_error("draft width");
    ifstream f(argv[2],ios::binary);if(!f)throw runtime_error("file");
    cout<<"task,id,prompt,tokens,width,policy,base,ref,calls,nodes,forced,bare,full,prefix_excess,interval_excess,boundary_excess\n";
    Sample s;int cnt=0;long long nt=0;
    while(s.read(f)){
        auto a=prepare(s,bank,w);
        map<string,vector<int>> refs;
        for(auto&name:{"deep","fused","recent"})refs[name]=original(s,a,name);
        for(auto&r:recipes){
            auto&ref=refs.at(r.base);
            auto z=replay(s,a,bank,r,w,ref);
            cout<<s.tag<<","<<hex<<s.id<<dec<<","<<s.p<<","<<s.r<<","<<w<<","<<r.name<<","<<r.base<<","
                <<ref.back()<<","<<z.calls<<","<<z.nodes<<","<<z.forced<<","<<z.bare<<","<<z.full<<","
                <<z.maxgap<<","<<z.worst_interval<<","<<z.maxdef<<"\n";
        }
        ++cnt;nt+=s.r;
        if(cnt%250==0)cerr<<"progress "<<cnt<<" tokens "<<nt<<" cpu "<<clock()/double(CLOCKS_PER_SEC)<<endl;
    }
    cerr<<"complete "<<cnt<<" tokens "<<nt<<" cpu "<<clock()/double(CLOCKS_PER_SEC)<<endl;
}
