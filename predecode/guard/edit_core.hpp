// A copy channel without teacher access. The only observed token enters feed().
// All tie-breaking and votes depend on the visible prefix and the supplied source.
#pragma once
#include <vector>
#include <map>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <cassert>
namespace edit {
using std::vector;
using std::min;
using std::max;
struct Source{
    int n;
    vector<int>x,ids,vocab;
    explicit Source(const int* p,int len):n(len),x(p,p+len),ids(n),vocab(x){
        if(len<=0||len>200000)throw std::invalid_argument("source size");
        std::sort(vocab.begin(),vocab.end());
        vocab.erase(std::unique(vocab.begin(),vocab.end()),vocab.end());
        if(vocab.front()<0)throw std::invalid_argument("negative token");
        for(int i=0;i<n;i++)ids[i]=int(std::lower_bound(vocab.begin(),vocab.end(),x[i])-vocab.begin());
    }
};
constexpr int inf=100000000;
// Integer cost d[j]. Cursor mass is 13^(-d[j]). Duplicates keep the largest weight.
// Store *all* states. Drop only tiny votes at readout, with explicit rounding slack.
struct Exact{
    const Source* s;
    vector<int>d,t;
    vector<uint64_t>vote,power;
    int h=0,lo=0;
    explicit Exact(const Source&x):s(&x),d(x.n+1,inf),t(d),vote(x.vocab.size(),0),power{1}{
        d[0]=0;
        while(power.back()<uint64_t(x.n+1)*100000ull){
            power.push_back(power.back()*13);
            h++;
        }
        assert(power.back()<std::numeric_limits<uint64_t>::max()/uint64_t(x.n+1));
    }
    int predict(){
        uint64_t best=0;int pred=-1;
        std::fill(vote.begin(),vote.end(),0);
        for(int j=0;j<s->n;j++){
            int u=h-(d[j]-lo);
            if(u<0)continue;
            int k=s->ids[j];
            uint64_t z=(vote[k]+=power[u]);
            if(z>best||(z==best&&s->x[j]<pred)){best=z;pred=s->x[j];}
        }
        return pred;
    }
    void feed(int y){
        int n=s->n;
        std::fill(t.begin(),t.end(),inf);
        t[n]=min(inf,d[n]+1);
        int next=n;
        lo=t[n];
        for(int j=n-1;j>=0;j--){
            if(s->x[j]==y){
                next=j;
                t[j+1]=min(t[j+1],d[j]);
                lo=min(lo,d[j]);
            }else if(d[j]<inf){
                // Insert y, substitute y, or skip to the nearest y and copy it.
                t[j]=min(t[j],d[j]+1);
                t[j+1]=min(t[j+1],d[j]+1);
                if(next<n)t[next+1]=min(t[next+1],d[j]+next-j);
                lo=min(lo,d[j]+1);
            }
        }
        d.swap(t);
    }
};
struct Weights {
    double insert,sub,skip,decay,global,reset;
    int combine; // 0 additive, 1 Viterbi
};
inline Weights choice(int id){
    switch(id){
        case 0:return {.080,.080,.090,.26,.025,.020,0};
        case 1:return {.080,.080,.090,.26,.025,.020,1};
        case 2:return {.180,.065,.060,.45,.030,.020,0};
        case 3:return {.065,.165,.075,.36,.030,.020,0};
        case 4:return {.065,.090,.070,.40,.150,.100,0};
        case 5:return {.100,.130,.090,.40,.000,.000,0};
        case 6:return {.125,.086,.055,.55,.050,.015,1};
        default:throw std::invalid_argument("unknown setting");
    }
}
struct Soft{
    const Source*s;Weights a;
    vector<double>d,t,vote;
    explicit Soft(const Source&src,int mode=0):s(&src),a(choice(mode)),d(src.n+1,0),t(d),vote(src.vocab.size(),0){d[0]=1;}
    int predict(){
        std::fill(vote.begin(),vote.end(),0.);
        double best=0;int pred=-1;
        for(int j=0;j<s->n;j++){
            if(!d[j])continue;
            double v=(vote[s->ids[j]]+=d[j]);
            if(v>best||(v==best&&s->x[j]<pred)){best=v;pred=s->x[j];}
        }
        return pred;
    }
    void feed(int y){
        int n=s->n;
        auto add=[&](double&z,double v){if(a.combine)z=max(z,v);else z+=v;};
        std::fill(t.begin(),t.end(),0.);
        int count=0;double err=d[n];
        for(int j=0;j<n;j++){
            if(s->x[j]==y)++count;
            else err+=d[j];
        }
        double every=count?err*a.reset/count:0;
        double run=0.,pref=0.;
        double init=(1-a.decay)*a.skip;
        for(int j=0;j<n;j++){
            double mass=d[j];
            if(s->x[j]==y){
                add(t[j+1],mass);
                add(t[j+1],run);
                add(t[j+1],pref);
                add(t[j+1],every);
                run*=a.decay;
            }else{
                add(t[j],a.insert*mass);
                add(t[j+1],a.sub*mass);
                run*=a.decay;
                add(run,init*mass);
                if(count)add(pref,mass*(a.global/count));
            }
        }
        add(t[n],a.insert*d[n]);
        double b=*std::max_element(t.begin(),t.end());
        if(!(b>0&&std::isfinite(b)))throw std::runtime_error("invalid mass");
        double r=1./b;
        for(double&v:t){v*=r;if(v<1.e-220)v=0;}
        d.swap(t);
    }
};
}
