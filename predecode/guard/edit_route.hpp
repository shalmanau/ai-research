// Online continuation proposals. The static lexicon is fit on entirely separate tasks.
// For every mode, the only way to observe a true token is via feed().
#pragma once
#include "edit_core.hpp"
#include <unordered_map>
#include <string>
#include <array>
namespace edit {
using U=uint64_t;
struct Note{int symbol=-1,best=0,total=0,length=0;};
struct Gram{
    std::array<int,4>prev={{-1,-1,-1,-1}};
    bool operator==(const Gram&o)const{return prev==o.prev;}
};
struct Code{
    size_t operator()(const Gram&g)const{
        U h=73873281;
        for(int z:g.prev)h=(h^(z+1))*0x9e3779b97f4a7c15ull+(h>>24);
        return size_t(h^(h>>33));
    }
};
struct Book{
    std::unordered_map<Gram,Note,Code>table;
    struct Seen{Gram key; int v;bool operator==(const Seen&k)const{return key==k.key&&v==k.v;}};
    struct Hash{size_t operator()(const Seen&a)const{return (Code()(a.key)^((a.v+1)*0x9e3779b97f4a7c15ull));}};
    std::unordered_map<Seen,int,Hash>tmp;
    long long texts=0,steps=0;
    void train(const int*y,int n){
        texts++;steps+=n;
        for(int i=1;i<n;i++){
            Gram g{};
            for(int j=0;j<4&&j<i;++j){
                g.prev[j]=y[i-j-1];
                auto& row=table[g];
                auto q=++tmp[Seen{g,y[i]}];
                if(q>row.best||(q==row.best&&y[i]<row.symbol)){
                    row.best=q;row.symbol=y[i];
                }
                row.length=j+1;row.total++;
            }
        }
    }
    void freeze(){tmp.clear();tmp.rehash(0);}
    Note lookup(const vector<int>&y)const{
        int i=int(y.size());Gram g{};Note best{};
        for(int d=1;d<=4&&d<=i;++d){
            g.prev[d-1]=y[i-d];
            auto f=table.find(g);
            if(f==table.end())break;
            if(d==1||f->second.total>=2)best=f->second;
        }
        return best;
    }
};
struct Match {
    int len=0,loc=-1,symbol=-1,all=0;
    bool later;
    explicit Match(bool recent=false):later(recent){}
    void add(const vector<int>&x,int i,int d){
        if(!d)return;
        if(d>len){len=d;loc=i;symbol=x[i+1];all=1;}
        else if(d==len){all++;if(later){loc=i;symbol=x[i+1];}}
    }
};
struct Features {
    Match src{false},local{true};
    Note gram;
    int soft=-1,strict=-1,assign=-1,obs=0;
    double certainty=0;
    bool start=false;
};
struct Trace {
    const Source*s;
    const Book*b;
    vector<int>y;
    Exact e;
    Soft h;
    std::unordered_map<int,std::pair<int,int>>changes;
    Trace(const Source&src,const Book*bank=nullptr):s(&src),b(bank),e(src),h(src,4){}
    // Only the advisory decision needs the loop over matches, at most 64 earlier symbols.
    void matches(const vector<int>&a,Match&match)const{
        int j=int(y.size())-1;
        if(j<0)return;
        for(int i=0;i+1<int(a.size());i++)if(a[i]==y[j]){
            int d=1;
            while(d<64&&d<=i&&d<=j&&a[i-d]==y[j-d])d++;
            match.add(a,i,d);
        }
    }
    Features assess(){
        Features g;
        g.start=y.empty();
        matches(s->x,g.src);matches(y,g.local);
        if(b)g.gram=b->lookup(y);
        g.soft=h.predict();g.strict=e.predict();
        double total=0,best=0;
        for(double u:h.d)total+=u;
        for(double v:h.vote)best=max(best,v);
        if(best>0&&total>0)g.certainty=best/total;
        if(g.src.symbol>=0){
            auto it=changes.find(g.src.symbol);
            if(it!=changes.end()){
                g.assign=it->second.first;g.obs=it->second.second;
            }
        }
        return g;
    }
    void feed(int t,const Features&g){
        if(g.src.symbol>=0&&g.src.len>=3){
            auto&v=changes[g.src.symbol];
            if(t==g.src.symbol){if(v.second>0)v.second--;}
            else if(t==v.first){v.second++;}
            else if(v.second<=1){v={t,1};}
            else v.second--;
        }
        e.feed(t);h.feed(t);y.push_back(t);
    }
    // A conservative, integer-only proof of Phi <= (0.6154)^(shorts+1).
    bool credit(int shorts)const{
        if(5*e.lo<shorts+1)return false;
        U upper=0;
        for(auto c:e.d){
            int k=e.h-(c-e.lo);
            upper+=k>=0?e.power[k]:1;
        }
        U scale=e.power.back();
        int k=0;
        while(scale<upper){
            // Exact floor of 8*scale/5 without overflowing.
            scale=scale+(scale/5)*3+(scale%5)*3/5;
            ++k;
        }
        return shorts+1<=5*e.lo-k;
    }
};
inline int head(const Source&s,const Features&f,int mode){
    if(mode==-1)return f.strict;
    if(f.start)return s.x[0];
    const Match&m=f.local.len>=f.src.len?f.local:f.src;
    const Note&g=f.gram;
    const bool edit=(mode>=3&&mode!=6),learn=(mode>=4&&mode!=6);
    int d=m.len;
    if(mode==0)return m.symbol;
    if(mode==1)return g.symbol;
    if(learn&&f.obs>=(mode==4?2:1)&&f.assign>=0&&f.local.len<3&&f.src.len>=2&&f.src.len<14)
        return f.assign;
    if((edit||mode==6)&&d<5&&f.soft>=0){
        if(f.certainty>=.89&&d<4)return f.soft;
        if(f.certainty>=.68&&d<2)return f.soft;
        if(d==0&&f.certainty>=.28)return f.soft;
    }
    if(mode==6)return m.symbol;
    if(g.symbol>=0){
        // Prefer a long in-request match. A retained 4-gram can repair weak starts.
        if(!d)return g.symbol;
        if(g.length>d&&d<=2&&g.best>=2&&5*g.best>=g.total)return g.symbol;
        if(d<=2&&g.length>=d&&g.best>=4&&4*g.best>=3*g.total)return g.symbol;
        if(mode==7&&d==1&&g.best>=3&&3*g.best>=g.total)return g.symbol;
    }
    return m.symbol;
}
}
