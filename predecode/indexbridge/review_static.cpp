// Independent sparse reference for a saturated pair correction. No architecture-specific intrinsics.
#include <cstdint>
#include <vector>
#include <algorithm>
struct EventPair { int a,b,w,v; };
extern "C" int audit_peak(int k,int n,int rows,const int8_t* w,const uint8_t* x,int32_t* peak){
    if(k<2||k>8192||k%2||n<1||n>65536||rows<1)return -1;
    int bad=0;
    for(int col=0;col<n;++col){
        std::vector<EventPair> pairs;
        for(int i=0;i<k;i+=2){
            int a=w[col+n*i],b=w[col+n*(i+1)];
            if(a+b>128||a+b< -128)pairs.push_back({i,i+1,a,b});
        }
        bad+=int(pairs.size());
        int best=0;
        for(int r=0;r<rows;++r){
            const auto* row=x+k*r;
            int value=0;
            for(const auto& p:pairs){
                int y=p.w*row[p.a]+p.v*row[p.b];
                value+=std::max(-32768,std::min(32767,y))-y;
            }
            best=std::max(value,best);
        }
        peak[col]=best;
    }
    return bad;
}
