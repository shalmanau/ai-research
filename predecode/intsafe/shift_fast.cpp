// Input shifts for pair-saturating U8 x S8, included from avx2.cpp.
// Keeps the conventional order of weights. The only dense work is one product
// on bytes whose adjacent sums never exceed 256. Optional two-pass control.
#include <vector>
namespace shift8 {
struct Fix {
    int pos; int sign; uint32_t word;
};
struct Row {
    int flip=0,base=0,start=0,end=0,price=0;
};
static inline int best(const uint8_t* src,int k,int& flip,int& price){
    int lo=255,hi=0,pmax=0,pmin=510,t=0;
    if(k>=32){
        const auto all=_mm256_set1_epi8(1);
        auto u=_mm256_set1_epi8(-1),v=_mm256_setzero_si256();
        auto small=_mm256_set1_epi16(510),large=_mm256_setzero_si256();
        for(;t+31<k;t+=32){
            auto a=_mm256_loadu_si256((const __m256i*)(src+t));
            auto p=_mm256_maddubs_epi16(a,all);
            u=_mm256_min_epu8(u,a);v=_mm256_max_epu8(v,a);
            small=_mm256_min_epi16(small,p);large=_mm256_max_epi16(large,p);
        }
        alignas(32) uint8_t b[32],c[32];alignas(32) int16_t d[16],e[16];
        _mm256_store_si256((__m256i*)b,u);_mm256_store_si256((__m256i*)c,v);
        _mm256_store_si256((__m256i*)d,small);_mm256_store_si256((__m256i*)e,large);
        for(int i=0;i<32;i++){lo=min(lo,int(b[i]));hi=max(hi,int(c[i]));}
        for(int i=0;i<16;i++){pmin=min(pmin,int(d[i]));pmax=max(pmax,int(e[i]));}
    }
    for(;t<k;t+=2){
        int a=src[t],b=src[t+1];
        lo=min(lo,min(a,b));hi=max(hi,max(a,b));pmax=max(pmax,a+b);pmin=min(pmin,a+b);
    }
    // Zero residual fast paths. Select the least successful shift in the first
    // orientation attaining price zero (same tie breaking as shift.py).
    flip=0;price=0;
    if(pmax<=256+2*lo)return max(0,(pmax-255)/2);
    if(pmin>=254-2*(255-hi)){flip=1;return max(0,(255-pmin)/2);}
    int change[256]={};
    for(t=0;t<k;t+=2){
        int a=src[t],b=src[t+1],s=a+b;
        if(a<127)change[a+1]++;
        if(a>128)change[128+256-a]++;
        if(b<127)change[b+1]++;
        if(b>128)change[128+256-b]++;
        if(s>256){change[0]++;change[(s-255)>>1]--;}
        if(s<254){change[128]++;change[128+((255-s)>>1)]--;}
    }
    int winner=0;price=k;
    for(int f:{0,128}){
        int v=0;
        for(int i=f;i<f+128;i++){v+=change[i];if(v<price){price=v;winner=i;}}
    }
    flip=winner>>7;
    return winner&127;
}
static inline Row prepare(const uint8_t* a,int k,int az,uint8_t* dst,std::vector<Fix>& fixes){
    Row row;
    int c=best(a,k,row.flip,row.price),mask=row.flip*255;
    row.base=(row.flip?255-c:c)-az;
    row.start=int(fixes.size());
    if(!row.price){
        int i=0;
        auto m=_mm256_set1_epi8(char(mask));auto b=_mm256_set1_epi8(char(c));
        for(;i+31<k;i+=32){
            auto p=_mm256_loadu_si256((const __m256i*)(a+i));
            auto z=_mm256_sub_epi8(_mm256_xor_si256(p,m),b);
            _mm256_storeu_si256((__m256i*)(dst+i),z);
        }
        for(;i<k;i++)dst[i]=uint8_t((a[i]^mask)-c);
    }else{
        auto fix=[&](int i,int r){
            if(!r)return;
            fixes.push_back({(i&~3)*16,r<0?-1:1,uint32_t(r<0?-r:r)<<(8*(i&3))});
        };
        for(int i=0;i<k;i+=2){
            int x=(a[i]^mask)-c,y=(a[i+1]^mask)-c;
            int b=max(0,y),d=min(256-b,max(0,x));
            fix(i,x-d);fix(i+1,y-b);
            dst[i]=uint8_t(d);dst[i+1]=uint8_t(b);
        }
    }
    row.end=int(fixes.size());
    return row;
}
extern "C" int shift_prepare(const uint8_t* a,int m,int k,uint8_t* d,int32_t* r,int32_t* offsets){
    if(m<1||k<2||k>16384||k%2)return 1;
    std::vector<Fix> fixes;
    for(int i=0;i<m;i++){
        fixes.clear();
        Row z=prepare(a+i*k,k,0,d+i*k,fixes);
        for(int t=0;t<k;t++)r[i*k+t]=(z.flip?255-a[i*k+t]:a[i*k+t])-(z.flip?255-z.base:z.base)-d[i*k+t];
        offsets[3*i]=z.flip;offsets[3*i+1]=z.flip?255-z.base:z.base;offsets[3*i+2]=z.price;
        if(z.end!=z.price)return 2;
    }
    return 0;
}
static inline __attribute__((always_inline)) void amend(int32_t* out,const int8_t* panel,const int32_t* sum,
                const Row& row,const Fix* fixes,int width,const int32_t* temp=nullptr){
    alignas(32) int32_t buf[16]={};
    if(width<16){memcpy(buf,out,4*width);}
    int32_t* q=width<16?buf:out;
    auto u=_mm256_loadu_si256((const __m256i*)q);
    auto v=_mm256_loadu_si256((const __m256i*)(q+8));
    if(temp){
        u=_mm256_add_epi32(u,_mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)temp),7));
        v=_mm256_add_epi32(v,_mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(temp+8)),7));
    }else{
        for(int t=row.start;t<row.end;t++){
            auto a=_mm256_set1_epi32(int(fixes[t].word));
            auto sign=_mm256_set1_epi16(short(fixes[t].sign));
            const int8_t* b=panel+fixes[t].pos;
            auto p=_mm256_maddubs_epi16(a,_mm256_loadu_si256((const __m256i*)b));
            auto z=_mm256_maddubs_epi16(a,_mm256_loadu_si256((const __m256i*)(b+32)));
            u=_mm256_add_epi32(u,_mm256_madd_epi16(p,sign));
            v=_mm256_add_epi32(v,_mm256_madd_epi16(z,sign));
        }
        if(row.flip){
            u=_mm256_sub_epi32(_mm256_setzero_si256(),u);
            v=_mm256_sub_epi32(_mm256_setzero_si256(),v);
        }
    }
    auto c=_mm256_set1_epi32(row.base);
    u=_mm256_add_epi32(u,_mm256_mullo_epi32(c,_mm256_loadu_si256((const __m256i*)sum)));
    v=_mm256_add_epi32(v,_mm256_mullo_epi32(c,_mm256_loadu_si256((const __m256i*)(sum+8))));
    _mm256_storeu_si256((__m256i*)q,u);_mm256_storeu_si256((__m256i*)(q+8),v);
    if(width<16)memcpy(out,buf,4*width);
}
template<int R,bool split>
static int run(const uint8_t* a,int m,int k,int n,int32_t* out,int step,
                  const int8_t* packed,const int32_t* sums,int az){
    if(k%4)return 4;
    alignas(32) int32_t zero[16]={};
    constexpr int group=R*12;
    int size=min(m+R,group);
    std::vector<uint8_t> d(size*k*(split?2:1));
    std::vector<Fix> fixes;
    Row row[group];
    if(!split)fixes.reserve(k);
    for(int base=0;base<m;base+=group){
        fixes.clear();
        int count=min(group,m-base);
        for(int i=0;i<count;i++){
            const uint8_t* src=a+(base+i)*k;
            if(split){
                row[i].base=-az;
                for(int l=0;l<k;l++){
                    d[i*k+l]=src[l]&127;d[(i+size)*k+l]=src[l]>>7;
                }
            }else{
                row[i]=prepare(src,k,az,d.data()+i*k,fixes);
                if(row[i].end-row[i].start!=row[i].price)return 5;
            }
        }
        for(int j=0;j<n;j+=step){
            int width=min(n-j,step);
            for(int i=0;i<count;i+=R){
                int rows=min(count-i,R);
                for(int q=j;q<j+width;q+=16){
                    const int8_t* panel=packed+q*k;
                    int32_t* ptr=out+(base+i)*n+q;
                    const int w=min(16,n-q);
                    micro<R>(d.data()+i*k,panel,k,rows,ptr,n,zero,w);
                    alignas(32) int32_t tmp[16*R];
                    if(split)micro<R>(d.data()+(size+i)*k,panel,k,rows,tmp,16,zero,16);
                    for(int r=0;r<rows;r++)amend(ptr+r*n,panel,sums+q,row[i+r],fixes.data(),w,split?tmp+16*r:nullptr);
                }
            }
        }
    }
    return 0;
}
}
