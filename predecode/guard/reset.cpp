// Is restarting at the current position equivalent to paying the pending reference round?
#include "rows.hpp"
using namespace by;
struct Meter{int calls=0,gap=0,clipped=0,wrong=0;};
Meter replay(const vector<Row>&rows,const int*y,int W,const string&base,const string&policy,
             const vector<int>&ref,bool repair){
    Meter a;const int N=ref.size();
    int credit=1;
    Line rest;bool idle=true;
    for(int u=0;u<N;){
        if(idle){rest=pick(rows[u],base);idle=false;}
        Line p;
        if(credit<=0){
            p=pick(rows[u],base);
            if(!p.begins(rest)){
                a.wrong++;
                if(repair)p=rest;
            }
        }else if(policy=="zeroID"){for(int i=0;i<W;++i)p.add(0);}
        else if(policy=="stopID"){for(int i=0;i<W;++i)p.add(151643);}
        else p=pick(rows[u],policy);
        const int n=min(N-u,p.hits(y+u,N-u)+1);
        ++a.calls;--credit;
        for(int i=0;i<n;++i,++u){
            if(idle){rest=pick(rows[u],base);idle=false;}
            if(u+1==N||!rest.n||rest.a[0]!=y[u]){++credit;idle=true;}
            else rest.consume();
            a.gap=max(a.gap,a.calls-ref[u]);
        }
        credit=min(credit,1);
        if(credit<0)++a.clipped;
        if(repair)assert(credit>=0&&a.gap<=1);
    }
    return a;
}
void stress(const Sample&s,vector<Row>&rows,const string&base,int W){
    const int *y=s.x.data()+s.p;int N=s.r;
    auto ref=original(s,rows,base);
    vector<int> after(N+1),peak(N+1,INT_MIN/2),nxt(N);
    // after(j) counts calls from a cold restart at j to the end.
    // peak(j) is max over t>j of calls(j,t)-calls(0,t), both starting fresh.
    for(int j=N-1;j>=0;--j){
        auto &q=pick(rows[j],base);
        int k=min(N,j+q.hits(y+j,N-j)+1);
        nxt[j]=k;after[j]=1+after[k];peak[j]=1+max(-ref[j],peak[k]);
    }
    assert(after[0]==ref.back());
    int runs=0,bad=0,reversals=0,mis=0,seen=0,maxloss=0,worst=0,pos=-1,cut=-1;
    for(int u=0;u<N;u=nxt[u]){
        auto rest=pick(rows[u],base);
        for(int j=u+1;j<nxt[u];++j){
            // Deliberately shorten one proposal by truncating it. All previous rounds are unchanged.
            // No such future-informed choice is counted as a real policy or an average-case result.
            rest.consume();
            int loss=ref[u]+after[j]-ref.back(),gap=ref[u]+peak[j];
            ++runs;
            bad+=loss>1;reversals+=gap>1;
            bool compatible=pick(rows[j],base).begins(rest);
            mis+=!compatible;seen+=nxt[j]<nxt[u];
            if(compatible)assert(nxt[j]>=nxt[u]); // Later restarts can still be harmful.
            if(gap>worst){worst=gap;pos=u;cut=j-u;}
            maxloss=max(maxloss,loss);
        }
    }
    for(string policy:{"zeroID","stopID",(base=="fused"?"deep":"fused")}){
        auto plain=replay(rows,y,W,base,policy,ref,false),covered=replay(rows,y,W,base,policy,ref,true);
        cout<<s.tag<<","<<hex<<s.id<<dec<<","<<W<<","<<base<<","<<N<<","<<ref.back()<<","<<runs<<","<<mis<<","
            <<seen<<","<<bad<<","<<reversals<<","<<maxloss<<","<<worst<<","<<pos<<","<<cut<<","
            <<policy<<","<<plain.calls<<","<<plain.gap<<","<<plain.wrong<<","<<plain.clipped<<","
            <<covered.calls<<","<<covered.gap<<","<<covered.wrong<<'\n';
    }
}
int main(int argc,char**argv){
    if(argc!=4)throw runtime_error("BANK STREAM W");
    Bank bank;bank.build(argv[1]);int w=stoi(argv[3]);if(w<1||w>MAXD)throw runtime_error("width");
    ifstream f(argv[2],ios::binary);if(!f)throw runtime_error("file");
    cout<<"task,id,width,base,tokens,ref,cuts,changed,earlier,fail_end,fail_prefix,end_max,prefix_max,pos,cut,"
          "alt,reset,reset_max,reset_mismatch,under,guarded,guard_max,guard_mismatch\n";
    Sample s;int cnt=0;
    while(s.read(f)){
        auto rows=prepare(s,bank,w);
        for(string name:{"deep","fused","recent","first","always","bank"})stress(s,rows,name,w);
        // Where the cap affects matches, repeat without any cap.
        History h(s.x.data());for(unsigned i=0;i<s.p;i++)h.feed(i);
        for(unsigned j=0;j<s.r;++j){
            if(rows[j].match==64){
                int t=s.p+j;
                rows[j].deep=h.copy(h.find(t,4,t).deep,t,w);
            }
            h.feed(s.p+j);
        }
        stress(s,rows,"deep_all",w);
        if(++cnt%250==0)cerr<<"progress "<<cnt<<" cpu "<<clock()/double(CLOCKS_PER_SEC)<<endl;
    }
}
