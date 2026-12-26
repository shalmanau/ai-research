// Online chain controller for calls, positions and affine tariffs. Costs are whole integers.
// Prefix references are reconstructed independently and checked at every emitted token.
#include "rows.hpp"
using namespace by;
using ll=long long;
constexpr int NA=5;
const int tariff[NA]={0,1,4,16,64};
struct Bill{
    ll calls=0,positions=0;
    ll price(int a)const{return a*calls+positions;}
    Bill operator-(const Bill&m)const{return {calls-m.calls,positions-m.positions};}
    Bill operator+(const Bill&m)const{return {calls+m.calls,positions+m.positions};}
    bool operator==(const Bill&m)const{return calls==m.calls&&positions==m.positions;}
};
struct Rule{
    string name;int kind;int a;Bill extra;
    bool permits(const Bill& owed)const{
        auto q=owed-extra;
        if(kind==0)return true;
        if(kind==1)return q.calls<=0;
        if(kind==2)return q.positions<=0&&q.calls<=0;
        return q.price(a)<=0;
    }
};
vector<Bill> independently(const Sample&s,const vector<Row>& rows){
    vector<Bill> b(s.r);Bill now;
    for(int i=0,N=s.r;i<N;){
        Line t=rows[i].deep;now=now+Bill{1,t.n+1};
        int m=min(N-i,1+t.hits(s.x.data()+s.p+i,N-i));
        while(m-->0)b[i++]=now;
    }
    return b;
}
struct Record{
    Bill paid;int blocked=0,trimmed=0,reset=0;
    ll peak_c=0,peak_p=0,peak[NA]={};
};
Record run(const Sample&s,const Bank&bank,const vector<Row>& rows,const vector<Bill>& base,const Rule& rule,int w){
    const int *y=s.x.data()+s.p;
    Record r;
    Bill begun;
    Line rest;bool idle=true;
    for(int u=0,N=s.r;u<N;){
        auto open=[&]{
            if(idle){
                rest=rows[u].deep;idle=false;
                begun=begun+Bill{1,1+rest.n};
            }
        };
        open();
        auto fits=[&](const Line&p){
            int d=p.hits(rest.a,rest.n);
            Bill later=d<rest.n?Bill{1,rest.n-d}:Bill{};
            return rule.permits(r.paid+Bill{1,p.n+1}+later-begun);
        };
        Line proposal=rule.name=="always"?rows[u].always:rows[u].fused;
        if(!fits(proposal)){
            r.blocked++;
            // Prefer a shorter variant of the desired prefix as long as it adds useful predictions.
            Line q=proposal;
            while(q.n&&!fits(q))--q.n;
            bool can=q.n>0&&fits(q);
            if(can&&!rest.begins(q)){
                proposal=q;r.trimmed++;
            }else{
                proposal=bank.extend(rows[u].key_,rest,w);
                while(proposal.n>rest.n&&!fits(proposal))--proposal.n;
                r.reset++;
            }
        }
        assert(fits(proposal));
        r.paid=r.paid+Bill{1,proposal.n+1};
        int n=min(N-u,1+proposal.hits(y+u,N-u));
        while(n-->0){
            open();assert(begun==base[u]);
            Bill diff=r.paid-begun;assert(rule.permits(diff));
            r.peak_c=max(r.peak_c,diff.calls);r.peak_p=max(r.peak_p,diff.positions);
            for(int j=0;j<NA;j++)r.peak[j]=max(r.peak[j],diff.price(tariff[j]));
            if(!rest.n||y[u]!=rest.a[0])idle=true;
            else rest.consume();
            ++u;
        }
    }
    return r;
}
int main(int argc,char**argv){
    if(argc!=4)throw runtime_error("BANK STREAM W");
    Bank bank;bank.build(argv[1]);int w=stoi(argv[3]);if(w<1||w>MAXD)throw runtime_error("width");
    ifstream f(argv[2],ios::binary);if(!f)throw runtime_error("file");
    vector<Rule> methods{{"fused",0,-1,{0,0}},{"always",0,-1,{0,0}},{"calls",1,-1,{0,0}},
                          {"axes_zero",2,-1,{0,0}},{"axes_nodes",2,-1,{0,w}},{"axes_one",2,-1,{1,w+1}}};
    for(auto a:tariff){
        auto key="units"+to_string(a)+"_";
        methods.push_back({key+"zero",3,a,{0,0}});methods.push_back({key+"nodes",3,a,{0,w}});
        methods.push_back({key+"one",3,a,{1,w+1}});
    }
    cout<<"task,id,width,tokens,policy,rate,extra_calls,extra_pos,ref,ref_pos,calls,pos,blocked,shortened,reverted,peak_calls,peak_pos";
    for(auto a:tariff)cout<<",peak_"<<a;
    cout<<"\n";
    Sample s;int cnt=0;
    while(s.read(f)){
        auto rows=prepare(s,bank,w);
        auto base=independently(s,rows);
        for(auto rule:methods){
            auto r=run(s,bank,rows,base,rule,w);
            if((rule.kind==2||rule.a>0)&&rule.extra==Bill{})assert(r.paid==base.back());
            cout<<s.tag<<","<<hex<<s.id<<dec<<","<<w<<","<<s.r<<","<<rule.name<<","<<rule.a<<","
                <<rule.extra.calls<<","<<rule.extra.positions<<","<<base.back().calls<<","<<base.back().positions<<","
                <<r.paid.calls<<","<<r.paid.positions<<","<<r.blocked<<","<<r.trimmed<<","<<r.reset<<","<<r.peak_c<<","<<r.peak_p;
            for(auto p:r.peak)cout<<","<<p;
            cout<<"\n";
        }
        if(++cnt%250==0)cerr<<"progress "<<cnt<<" cpu "<<clock()/double(CLOCKS_PER_SEC)<<endl;
    }
}
