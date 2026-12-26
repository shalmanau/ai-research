// Training-free single-chain proposals. All online histories are past-only.
#pragma once
#include <bits/stdc++.h>
using namespace std;
namespace by {
using U=uint64_t;
struct Sample{
    unsigned tag,p,r;
    U id;
    vector<int> x;
    bool read(istream& f) {
        if(!f.read((char*)&tag,4))return false;
        f.read((char*)&p,4);f.read((char*)&r,4);f.read((char*)&id,8);
        if(!f||tag>5||!p||!r||p+r>200000)throw runtime_error("invalid cache header");
        x.resize(p+r);f.read((char*)x.data(),(p+r)*4);
        if(!f||*min_element(x.begin(),x.end())<0||*max_element(x.begin(),x.end())>=262143)
            throw runtime_error("input token range exceeded");
        return true;
    }
};
constexpr int MAXD=16;
struct Line{
    int a[MAXD]={};
    int n=0;
    void add(int v){assert(n<MAXD);a[n++]=v;}
    bool begins(Line const& b)const{
        return n>=b.n&&equal(b.a,b.a+b.n,a);
    }
    void consume(){assert(n);--n;memmove(a,a+1,n*sizeof(int));}
    int hits(const int* p,int left)const{
        int u=0;
        while(u<n&&u<left&&p[u]==a[u])++u;
        return u;
    }
};
constexpr int bits=18;
constexpr U mask=(1ULL<<bits)-1;
inline U push(U k,int token) {return ((k<<bits)+token+1)&((1ULL<<(3*bits))-1);}
inline U key(const int* x,int n) {
    U u=0;for(int j=max(0,n-3);j<n;++j)u=push(u,x[j]);return u;
}
struct Info{
    int32_t token;
    uint32_t hits,total;
    double confidence()const{return double(hits)/(total+1.25);}
};
struct Pair{
    U key;
    int32_t token;
    bool operator<(Pair const& b)const{return key==b.key?token<b.token:key<b.key;}
};
struct Bank{
    unordered_map<U,Info> table;
    void build(const string& path,int min_count=2) {
        // Sort by at most 3-token context, count the most common following token.
        // Generated ids only. No prompts contribute as completion labels.
        for(int order=1;order<=3;order++){
            ifstream f(path,ios::binary);if(!f)throw runtime_error("bank file");
            vector<Pair> all;all.reserve(9000000);
            Sample s;
            U valid=(U(1)<<(bits*order))-1;
            while(s.read(f)){
                U u=0;
                for(int i=0;i<int(s.x.size());i++){
                    if(i>=int(s.p)&&i>=order)all.push_back({u&valid,s.x[i]});
                    u=push(u,s.x[i]);
                }
            }
            sort(all.begin(),all.end());
            for(int i=0,end=int(all.size());i<end;){
                int j=i,tok=-1,top=0;
                while(j<end&&all[j].key==all[i].key){
                    int q=j++;
                    while(j<end&&all[j].key==all[i].key&&all[j].token==all[q].token)j++;
                    if(j-q>top){top=j-q;tok=all[q].token;}
                }
                if(j-i>=min_count)table[all[i].key]={tok,(unsigned)top,(unsigned)(j-i)};
                i=j;
            }
            cerr<<"order "<<order<<" rows "<<all.size()<<" total contexts "<<table.size()<<endl;
        }
    }
    Info next(U q,int mincount=2) const {
        for(int n=3;n>=1;n--){
            auto it=table.find(q&((1ULL<<(bits*n))-1));
            if(it!=table.end()&&int(it->second.total)>=mincount)return it->second;
        }
        return {-1,0,0};
    }
    Line extend(U q,Line a,int d,int n=2)const{
        for(int i=0;i<a.n;i++)q=push(q,a.a[i]);
        while(a.n<d){
            auto info=next(q,n);
            if(info.token<0)break;
            a.add(info.token);q=push(q,info.token);
        }
        return a;
    }
};
struct Pick{
    int recent=-1,first=-1,deep=-1;
    int length=0,capped=0;
};
struct History{
    // Previous occurrence list, constructed online. No future suffix array.
    vector<int> prev;
    unordered_map<int,int> last;
    const int* words;
    explicit History(const int* p):words(p){}
    void feed(int t){
        assert(t==int(prev.size()));
        int x=words[t];auto a=last.emplace(x,-1);
        prev.push_back(a.first->second);a.first->second=t;
    }
    Pick find(int t,int bound=4,int longest=64)const{
        assert(t>0&&t<=int(prev.size()));
        Pick b;
        for(int j=prev[t-1];j>=0;j=prev[j]){
            int k=1;
            while(k<longest&&j>=k&&words[t-1-k]==words[j-k])++k;
            if(k>b.length){b.length=k;b.deep=j+1;}
            int q=min(bound,k);
            if(q>b.capped){b.capped=q;b.recent=j+1;b.first=j+1;}
            else if(q==b.capped)b.first=j+1;
        }
        return b;
    }
    Line copy(int start,int t,int d,bool periodic=false)const{
        Line a;
        if(start<0)return a;
        assert(start<t);
        for(int j=start;a.n<d&&(j<t||periodic);j++){
            a.add(words[start+(j-start)%(t-start)]);
        }
        return a;
    }
};
} // by
