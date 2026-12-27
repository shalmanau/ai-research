// Static weight packing is offline. Gathering bytes, optional XOR, zero correction,
// exact int32 output and tails are included in every call. AVX2 only, no VNNI.
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <immintrin.h>
#include "pairflip.cpp"
using std::min;
using std::max;
static inline __m256i broadcast4(const uint8_t* src){
    int u;memcpy(&u,src,4);return _mm256_set1_epi32(u);
}
static inline __m256i dot(__m256i a,__m256i b,__m256i sum){
    __m256i pair=_mm256_maddubs_epi16(a,b);
    return _mm256_add_epi32(sum,_mm256_madd_epi16(pair,_mm256_set1_epi16(1)));
}
template<int R>
static inline __attribute__((always_inline)) void micro(const uint8_t* a,const int8_t* packed,int len,
                  int rows,int32_t* c,int stride,const int32_t* bias,int width){
    // Four K bytes broadcast into eight output lanes. Two panels per iteration.
    __m256i x[R],y[R];
    const __m256i core0=_mm256_loadu_si256((const __m256i*)bias);
    const __m256i core1=_mm256_loadu_si256((const __m256i*)(bias+8));
    #pragma GCC unroll 8
    for(int r=0;r<R;r++){x[r]=core0;y[r]=core1;}
    for(int t=0;t<len;t+=4){
        __m256i b0=_mm256_loadu_si256((const __m256i*)(packed+t*16));
        __m256i b1=_mm256_loadu_si256((const __m256i*)(packed+t*16+32));
        #pragma GCC unroll 8
        for(int r=0;r<R;r++){
            __m256i u=broadcast4(a+r*len+t);
            x[r]=dot(u,b0,x[r]);
            y[r]=dot(u,b1,y[r]);
        }
    }
    for(int r=0;r<rows;r++){
        if(width==16){
            _mm256_storeu_si256((__m256i*)(c+r*stride),x[r]);
            _mm256_storeu_si256((__m256i*)(c+r*stride+8),y[r]);
        }else{
            alignas(32) int32_t tmp[16];
            _mm256_store_si256((__m256i*)tmp,x[r]);_mm256_store_si256((__m256i*)(tmp+8),y[r]);
            memcpy(c+r*stride,tmp,width*4);
        }
    }
}
template<int R,bool flip,bool direct>
static void apply(const uint8_t* a,int m,int k,int n,int32_t* result,
       int step,const int* lengths,const int* indices,const uint8_t* mask,
       const int8_t* packed,const int32_t* correction,const int32_t* sums,int az,
       uint8_t* scratch,int32_t* bias){
    for(int j=0;j<n;j+=step){
        int width=min(n-j,step),cw=(width+15)&~15;
        int len=*lengths++;
        for(int q=0;q<cw;q++)bias[q]=correction[q]-az*sums[q];
        // scratch holds just R packed rows. Input bytes are gathered once per tile.
        for(int i=0;i<m;i+=R){
            int rows=min(m-i,R);
            const uint8_t* in=a+i*k;
            if(!direct){
                for(int r=0;r<rows;r++){
                    const uint8_t* p=in+r*k;
                    auto work=scratch+r*len;
                    for(int t=0;t<len;t++)work[t]=p[indices[t]];
                    if(flip){
                        int t=0;
                        for(;t+31<len;t+=32){
                            auto u=_mm256_loadu_si256((const __m256i*)(work+t));
                            auto v=_mm256_loadu_si256((const __m256i*)(mask+t));
                            _mm256_storeu_si256((__m256i*)(work+t),_mm256_xor_si256(u,v));
                        }
                        for(;t<len;t++)work[t]^=mask[t];
                    }
                }
                if(rows<R)memset(scratch+len*rows,0,(R-rows)*len);
                in=scratch;
            }else if(rows<R){
                memcpy(scratch,in,rows*len);
                memset(scratch+len*rows,0,(R-rows)*len);
                in=scratch;
            }
            for(int q=0;q<cw;q+=16){
                micro<R>(in,packed+q*len,len,rows,result+i*n+j+q,n,bias+q,min(width-q,16));
            }
        }
        mask+=len;indices+=len;
        packed+=cw*len;
        sums+=cw;correction+=cw;
    }
}
#include "shift_fast.cpp"
extern "C" int int8_gemm(const uint8_t* a,int m,int k,int n,int32_t* result,
       int step,const int* lengths,const int* indices,const uint8_t* mask,
       const int8_t* packed,const int32_t* correction,const int32_t* sums,int az,
       uint8_t* scratch,int32_t* bias,int mode,int r){
    if(m<1||k<1||n<1||step<16||step%16||k>16384||az<0||az>255)return 1;
    if(mode==3||mode==4){
        #define PROJECT(R) if(r==R){if(mode==3)return shift8::run<R,false>(a,m,k,n,result,step,packed,sums,az);return shift8::run<R,true>(a,m,k,n,result,step,packed,sums,az);}
        PROJECT(1) PROJECT(2) PROJECT(3) PROJECT(4) PROJECT(5)
        return 2;
    }
    #define CALL(R,F,D) apply<R,F,D>(a,m,k,n,result,step,lengths,indices,mask,packed,correction,sums,az,scratch,bias)
    #define CHOOSE(R) if(mode==0){CALL(R,false,true);}else if(mode==1){CALL(R,false,false);}else{CALL(R,true,false);}
    switch(r){
        case 1:{CHOOSE(1)}break;
        case 2:{CHOOSE(2)}break;
        case 3:{CHOOSE(3)}break;
        case 4:{CHOOSE(4)}break;
        case 5:{CHOOSE(5)}break;
        default:return 2;
    }
    return 0;
}
