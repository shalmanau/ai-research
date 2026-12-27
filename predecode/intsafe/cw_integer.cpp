// Manual error calculation, independent of the inference runtime's dot product.
#include <cstdint>
#include <algorithm>
#include <vector>
extern "C" int64_t excess(const uint8_t*x,const int8_t*w,int32_t*y,int m,int k,int n){
    if(k%2||k>16384||k<2||n<=0||n>65536||m<1||m>100000)return -1;
    struct Term{int j,a,b;};
    std::vector<std::vector<Term>> rows(k/2);
    for(int l=0;l<k;l+=2)
        for(int j=0;j<n;++j){
            int a=w[l*n+j],b=w[(l+1)*n+j];
            if(a+b>128||a+b< -128)rows[l/2].push_back({j,a,b});
        }
    int64_t total=0;
    for(int i=0;i<m;i++){
        auto r=y+int64_t(i)*n;
        auto p=x+int64_t(i)*k;
        for(int l=0;l<k;l+=2){
            int a=p[l],b=p[l+1];
            if(a+b<=256)continue;
            for(const auto&t:rows[l/2]){
                int v=a*t.a+b*t.b;
                int e=std::min(32767,std::max(-32768,v))-v;
                r[t.j]+=e;total+=e!=0;
            }
        }
    }
    return total;
}
