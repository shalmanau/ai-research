// Independent reference for full and pair-saturated products. No packed instructions required.
#include <cstdint>
#include <algorithm>
extern "C" int gold(const uint8_t*x,const int8_t*w,int32_t*y,int32_t*sat,int32_t*count,
                    const int32_t*order,int m,int k,int n,int z) {
    if(k<2||k>16384||k%2||m<1||m>1024||n<1||n>16384||z<0||z>255)return -1;
    for(int u=0;u<k;u++)if(order[u]<0||order[u]>=k)return -2;
    for(int r=0;r<m;r++){
        const uint8_t*in=x+r*k;
        int *a=y+r*n,*b=sat+r*n,*c=count+r*n;
        std::fill_n(a,n,0);std::fill_n(b,n,0);std::fill_n(c,n,0);
        for(int p=0;p<k;p+=2){
            int i=order[p],j=order[p+1];
            int xi=in[i],xj=in[j];
            const int8_t *u=w+i*n,*v=w+j*n;
            #pragma GCC ivdep
            for(int t=0;t<n;t++){
                int part=xi*u[t]+xj*v[t],off=z*(int(u[t])+v[t]);
                a[t]+=part-off;
                b[t]+=std::min(32767,std::max(-32768,part))-off;
                c[t]+=(part>=32768||part<=-32768);
            }
        }
    }
    return 0;
}
