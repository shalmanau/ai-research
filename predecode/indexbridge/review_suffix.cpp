// Independent suffix-match replay. Input is a checksummed CQ binary file.
// The program never compiles or interprets any of its content.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <vector>

using Tokens = std::vector<std::uint32_t>;
constexpr int M = 6;
using Vec = std::array<int, M>;

template <typename I> bool read(std::istream &in,I &v) {
    return bool(in.read(reinterpret_cast<char*>(&v),sizeof(v)));
}

std::vector<Vec> origins(const Tokens &raw, int p, int n) {
    const int m=p+n;
    // At time i, previous[j] is the match length for raw[:j+1] and raw[:p+i].
    // Stale timestamps contribute zero. Descending order preserves the prior row.
    std::vector<int> previous(m), stamp(m,-1);
    std::unordered_map<uint32_t,std::vector<int>> pos;
    for(int j=0;j<p;++j) {
        pos[raw[j]].push_back(j);
        int d=0;
        while(d<=j && raw[j-d]==raw[p-1-d]) ++d;
        previous[j]=d;
        stamp[j]=0;
    }
    std::vector<Vec> out(n);
    out[0].fill(0);
    for(int i=1;i<n;++i) {
        const int stop=p+i;
        Vec score{};
        out[i].fill(-1);
        auto &indices=pos[raw[stop-1]];
        // At this point raw[stop-1] has already been accepted.
        if(i>1) indices.push_back(stop-1);
        else indices.push_back(p);
        for(auto it=indices.rbegin();it!=indices.rend();++it) {
            int j=*it;
            if(j==stop-1) continue;
            const int d=1+(j>0 && stamp[j-1]==i-1 ? previous[j-1]:0);
            stamp[j]=i;
            previous[j]=d;
            Vec len{std::min(d,2),std::min(d,8),d,d,std::min(d,i),std::min(d,i)};
            for(int k=0;k<M;++k) {
                if(k>=4 && j>=p-1) continue;
                int &which=out[i][k];
                bool take=len[k]>score[k];
                if(len[k]==score[k]) {
                    if(k==3) take=j+1>which;
                    else if(k==5) take=std::abs(j+1-i)<=std::abs(which-i);
                    else take=j+1<which;
                }
                if(take) {score[k]=len[k];which=j+1;}
            }
        }
    }
    return out;
}

void replay(std::uint64_t id,const Tokens &r,int p,int n) {
    const auto &where=origins(r,p,n);
    std::cout<<id;
    for(int k=0;k<M;++k) {
        int errors=0;
        for(int i=0;i<n;++i) {
            int origin=where[i][k];
            errors+=origin<0 || r[origin]!=r[p+i];
        }
        std::cout<<" "<<errors;
        for(int w:{8,16,32}) for(bool rec:{false,true}) {
            int start=0,calls=0;
            while(start<n) {
                int j=start;
                while(j+1<n && j<start+w) {
                    const int at=rec ? j:start;
                    const int src=where[at][k];
                    const int stop=k<4 ? p+at:p;
                    if(src<0 || src+j-at>=stop || r[src+j-at]!=r[p+j]) break;
                    ++j;
                }
                start=j+1;
                ++calls;
            }
            if(rec) assert(calls<=(n+w*errors+w)/(w+1));
            std::cout<<" "<<calls;
        }
    }
    std::cout<<"\n";
}

int main(int argc,char **argv) {
    if(argc!=2) return 2;
    std::ifstream in(argv[1],std::ios::binary);
    if(!in) return 3;
    std::uint32_t ds,p,n;
    std::uint64_t id;
    while(read(in,ds)) {
        if(!read(in,p)||!read(in,n)||!read(in,id)||ds>1||!p||!n||p>200000||n>200000) return 4;
        Tokens r(p+n);
        if(!in.read(reinterpret_cast<char*>(r.data()),r.size()*sizeof(r[0]))) return 5;
        replay(id,r,p,n);
    }
    return in.eof()?0:6;
}
