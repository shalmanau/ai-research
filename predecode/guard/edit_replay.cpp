// Standalone deterministic, prefix-only replay. Raw target tokens only reach feed after forecasting.
#include "draft.hpp"
#include "edit_core.hpp"
using namespace std;
namespace cq {
using by::Sample;
struct NW {
    const edit::Source*s;
    vector<int>d,t;
    int best=0;
    NW(const edit::Source&x):s(&x),d(x.n+1),t(d){iota(d.begin(),d.end(),0);}
    int predict(){return best<s->n?s->x[best]:-1;}
    void feed(int y){
        t[0]=d[0]+1;best=0;
        for(int j=1;j<=s->n;j++){
            t[j]=min(d[j-1]+(s->x[j-1]!=y),1+min(d[j],t[j-1]));
            if(t[j]<=t[best])best=j;
        }
        d.swap(t);
    }
};
constexpr int NPOL=7;
enum Names{early2,early8,early,last,only,nearby,copy,align,strict,soft};
vector<string>names={"first2","first8","first","last","source","near","cursor","nw","strict","sum0","max1","sum2","sum3","sum4","sum5","max6"};
struct Pred{
    // One-step forecasts are recursively re-evaluated. A fixed proposal just follows its origin.
    vector<int>word,avail;
    int limit;
    Pred(int n,int bound):word(n,-1),avail(n,0),limit(bound){}
    void set(int t,int a,int h=0){word[t]=a;avail[t]=h;}
};
struct Vote{
    int len=0,index=-1;
    void choose(int score,int j,int rule,int center=0){
        if(!score)return;
        if(score>len||(score==len&&(rule==1?j>index:rule==2?abs(j-center)<abs(index-center):j<index))){
            len=score;index=j;
        }
    }
};
void lookup(const Sample&r,vector<Pred>&series){
    const vector<int>&x=r.x;int p=r.p,n=r.r;
    unordered_map<int,vector<int>>pos;
    for(int j=0;j<p;j++)pos[x[j]].push_back(j);
    for(int i=0;i<n;i++){
        const int stop=p+i;
        Vote q[6];
        if(!i){for(int j=0;j<6;j++)series[j].set(i,0,p);}
        else{
            for(int j:pos[x[stop-1]]){
                if(j>=stop-1)break;
                int d=1;
                while(d<=j&&x[j-d]==x[stop-1-d])++d;
                q[early2].choose(min(d,2),j,0);
                q[early8].choose(min(d,8),j,0);
                q[early].choose(d,j,0);
                q[last].choose(d,j,1);
                if(j<p-1){
                    q[only].choose(min(d,i),j,0);
                    q[nearby].choose(min(d,i),j,2,i-1);
                }
            }
            for(int k=0;k<6;k++){
                if(q[k].index<0)continue;
                int z=q[k].index+1;
                series[k].set(i,z,(k>=only?p:stop)-z);
            }
        }
        if(i<p)series[copy].set(i,i,p-i);
        pos[x[stop]].push_back(stop);
    }
}
// W arms in parallel share the *one-token forecast* computed on each prefix.
// Until the first mismatch their hypothetical prefix is exactly the actual prefix.
struct Outcome{
    int calls=0,proposed=0,hit=0,peak=0,shorts=0;
};
Outcome replay(const Sample&r,const Pred&z,int k,int w){
    int i=0,n=r.r,p=r.p;
    Outcome a;
    while(i<n){
        int b=min(w,n-i-1);
        if(k<align)b=min(b,z.avail[i]);
        int j=0;
        if(k<align){
            for(;j<b;++j){
                assert(z.word[i]+j<p+i);
                if(r.x[z.word[i]+j]!=r.x[p+i+j])break;
            }
        }else{
            for(;j<b;++j){
                if(z.word[i+j]<0){b=j;break;}
                if(z.word[i+j]!=r.x[p+i+j])break;
            }
        }
        ++a.calls;a.proposed+=b;a.hit+=j;a.peak=max(a.peak,b);a.shorts+=b<w;
        i+=j+1;
    }
    assert(a.calls+a.hit==n);
    return a;
}
void evaluate(Sample&r,bool dev,ostream&f,int picked){
    int n=r.r,p=r.p;
    edit::Source x(r.x.data(),p);
    edit::Exact e(x);NW nw(x);
    vector<edit::Soft>z;
    for(int i=0;i<NPOL;i++)if(dev||picked==i)z.emplace_back(x,i);
    int modes=soft+int(z.size());
    vector<Pred>out(modes,Pred(n,p));
    lookup(r,out);
    vector<int>errors(modes);
    int maxslack=0;
    for(int i=0;i<n;i++){
        out[align].set(i,nw.predict());
        out[strict].set(i,e.predict());
        for(size_t a=0;a<z.size();a++)out[soft+a].set(i,z[a].predict());
        const int y=r.x[p+i];
        for(int a=align;a<modes;a++)errors[a]+=out[a].word[i]!=y;
        nw.feed(y);e.feed(y);for(auto&t:z)t.feed(y);
        // Full distance to any input prefix, computed separately by uncompressed Levenshtein DP.
        if(e.lo!=nw.d[nw.best]||errors[strict]*100>529*e.lo)throw logic_error("prefix certificate");
        maxslack=max(maxslack,100*errors[strict]-529*e.lo);
    }
    for(int k=0;k<modes;k++){
        if(k<align){
            for(int i=0;i<n;i++)errors[k]+=out[k].avail[i]<=0||r.x[out[k].word[i]]!=r.x[p+i];
        }
        int mode=k>=soft&&!dev?soft+picked:k;
        f<<r.id<<','<<names[mode]<<','<<n<<','<<e.lo<<','<<errors[k]<<','<<maxslack;
        for(int w:{8,16,32}){
            auto a=replay(r,out[k],k,w);
            if(k>=align)assert(a.calls<=(n+w*errors[k]+w)/(w+1));
            f<<','<<a.calls;
        }
        f<<'\n';
    }
}
} // namespace cq
int main(int argc,char**argv){
    if(argc!=4)return 2;
    ifstream in(argv[1],ios::binary);
    ofstream out(argv[2]);
    assert(in&&out);
    int picked=stoi(argv[3]);
    assert(picked>=-1&&picked<cq::NPOL);
    out<<"id,method,n,d,errors,violation,c8,c16,c32\n";
    int n=0;long long t=0;
    by::Sample r;
    while(r.read(in)){
        cq::evaluate(r,picked<0,out,picked);
        t+=r.r;++n;
        if(n%1000==0)cerr<<"sequences "<<n<<" tokens "<<t<<" CPU "<<double(clock())/CLOCKS_PER_SEC<<"\n";
    }
    if(!in.eof())return 3;
    cerr<<argv[1]<<" sequences "<<n<<" tokens "<<t<<" CPU "<<double(clock())/CLOCKS_PER_SEC<<"\n";
}
