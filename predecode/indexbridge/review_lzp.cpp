// LZP top votes computed only from the public history. Inputs are inert token IDs.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <vector>

using V=std::vector<int>;
using Ballot=std::array<int,3>;
const int stop_marker=262143;

template <class I> bool read(std::istream &in,I &v) {
    return bool(in.read(reinterpret_cast<char*>(&v),sizeof(v)));
}

std::vector<Ballot> predict(const V &raw,int p,int n,bool sep,bool audit) {
    V a(raw);
    if(sep) a.insert(a.begin()+p,stop_marker);
    const int base=p+int(sep);
    std::unordered_map<int,V> seen;
    std::vector<Ballot> out;
    V following;
    static V count(stop_marker+1);
    int phrase=0;
    for(int t=0;t<int(a.size());++t) {
        if(t>=base) {
            const int i=t-base;
            const int fallback=i<p?raw[i]:a[t-1];
            int top=0,smallest=fallback,last=fallback;
            for(int j:following) {
                assert(j>=0 && j<t);
                const int c=a[j], value=++count[c];
                if(value>top) {top=value;smallest=c;last=c;}
                else if(value==top) {smallest=std::min(smallest,c);last=c;}
            }
            const int cursor=count[fallback]==top?fallback:last;
            out.push_back({smallest,last,cursor});
            for(int j:following) count[a[j]]=0;
            if(audit) {
                int begin=0;
                V oracle;
                while(begin<t) {
                    int span=1;
                    oracle.clear();
                    for(int size=1;begin+size<=t;++size) {
                        V next;
                        for(int j=0;j<begin;++j)
                            if(std::equal(a.begin()+j,a.begin()+j+size,a.begin()+begin))
                                next.push_back(j+size);
                        if(next.empty())break;
                        span=size;
                        oracle=std::move(next);
                    }
                    if(begin+span==t) {
                        assert(span==phrase);
                        assert(following==oracle);
                    }
                    begin+=span;
                }
                std::cout<<" "<<smallest<<" "<<last<<" "<<cursor;
            }
        }
        // Only here is a[t] revealed.
        int valid=0;
        for(int j:following) if(a[j]==a[t]) following[valid++]=j+1;
        following.resize(valid);
        if(valid) ++phrase;
        else {following=seen[a[t]];phrase=1;}
        seen[a[t]].push_back(t+1);
    }
    assert(int(out.size())==n);
    return out;
}

void replay(std::uint64_t id,const V &r,int p,int n,bool audit) {
    std::cout<<id;
    for(bool sep:{false,true}) {
        auto fore=predict(r,p,n,sep,audit);
        if(audit)continue;
        for(int k=0;k<3;++k) {
            int errors=0;
            for(int i=0;i<n;++i) errors+=fore[i][k]!=r[p+i];
            std::cout<<" "<<errors;
            for(int w:{8,16,32}) {
                int start=0,calls=0;
                while(start<n) {
                    int j=start;
                    while(j+1<n && j<start+w && fore[j][k]==r[p+j]) ++j;
                    start=j+1;
                    ++calls;
                }
                assert(calls<=(n+w*errors+w)/(w+1));
                std::cout<<" "<<calls;
            }
        }
    }
    std::cout<<"\n";
}


int main(int argc,char **argv) {
    if(argc!=2) return 2;
    const bool audit=std::string(argv[1])=="check";
    std::ifstream file;
    if(!audit)file.open(argv[1],std::ios::binary);
    std::istream &in=audit?std::cin:file;
    if(!in) return 3;
    std::uint32_t ds,p,n;
    std::uint64_t id;
    while(read(in,ds)) {
        if(!read(in,p)||!read(in,n)||!read(in,id)||ds>1||!p||!n||p>200000||n>200000) return 4;
        V r(p+n);
        if(!in.read(reinterpret_cast<char*>(r.data()),r.size()*sizeof(r[0]))) return 5;
        for(int token:r) if(token<0||token>=stop_marker)return 6;
        replay(id,r,p,n,audit);
    }
    return in.eof()?0:7;
}
