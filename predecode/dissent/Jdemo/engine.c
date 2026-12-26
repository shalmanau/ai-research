/* Local WebAssembly operations for the E5 channel demo.
 * Build with ./Jdemo/compile.sh from the dissent directory.
 * All arrays except factorization and accumulator scratch are FP32.
 */
typedef float f4 __attribute__((vector_size(16)));
#define N 384
#define NN (N*N)
#define M 1536
#define BATCH 32
#define V 80
#define COUNT 2974
#define CAP 3500000
static float arena[CAP] __attribute__((aligned(16)));
static float tmp[NN] __attribute__((aligned(16))), Q[NN] __attribute__((aligned(16)));
static double L[NN], U[NN], diag[N], csum[N], rsum[N];
static double lu[N+1],lv[N+1],mv[N+1];
static int pred[N+1],hprev[N+1],used[N+1];
__attribute__((import_module("env"),import_name("exp"))) extern double native_exp(double);
__attribute__((export_name("storage"))) float *storage(void){ return arena; }
__attribute__((export_name("cap"))) int cap(void){ return CAP; }

/* Product, four rows by sixteen columns. A and B have conventional row-major
 * layouts, each row a multiple of 16 numbers. Every call respects the tile. */
#define UPD(t,r) do { \
 f4 a=(f4){pa[(r)*k],pa[(r)*k],pa[(r)*k],pa[(r)*k]}; \
 t##0+=a*b0;t##1+=a*b1;t##2+=a*b2;t##3+=a*b3; \
} while(0)
#define WR(t,r) do { \
 f4 *p=(f4*)(z+(i+(r))*n+j);p[0]=t##0;p[1]=t##1;p[2]=t##2;p[3]=t##3; \
} while(0)
static void mm(const float *restrict x,const float *restrict y,float *restrict z,int m,int k,int n){
 for(int i=0;i<m;i+=4)for(int j=0;j<n;j+=16){
  f4 h0={0},h1={0},h2={0},h3={0},g0={0},g1={0},g2={0},g3={0};
  f4 r0={0},r1={0},r2={0},r3={0},s0={0},s1={0},s2={0},s3={0};
  const float *pa=x+i*k,*pb=y+j;
  for(int q=0;q<k;q++,pa++,pb+=n){
   const f4 *p=(const f4 *)pb;
   f4 b0=p[0],b1=p[1],b2=p[2],b3=p[3];
   UPD(h,0);UPD(g,1);UPD(r,2);UPD(s,3);
  }
  WR(h,0);WR(g,1);WR(r,2);WR(s,3);
 }
}
__attribute__((export_name("regularize")))
void regularize(const float *a,float *b,double lam){
 for(int i=0;i<N;i++)for(int j=0;j<=i;j++){
  double q=(i==j?lam:0)+a[i*N+j];
  for(int k=0;k<j;k++)q-=L[i*N+k]*L[j*N+k];
  L[i*N+j]=(i==j)?__builtin_sqrt(q):q/L[j*N+j];
 }
 // U = inv(L), P = U^T U.
 for(int i=0;i<N;i++)for(int j=0;j<=i;j++){
  double q=(i==j);
  for(int k=j;k<i;k++)q-=L[i*N+k]*U[k*N+j];
  U[i*N+j]=q/L[i*N+i];
 }
 for(int i=0;i<N;i++){
  double q=0;
  for(int k=i;k<N;k++)q+=U[k*N+i]*U[k*N+i];
  diag[i]=__builtin_sqrt(1-lam*q);
  b[i*N+i]=1;
 }
 for(int i=0;i<N;i++)for(int j=0;j<i;j++){
  double q=0;
  for(int k=i;k<N;k++)q+=U[k*N+i]*U[k*N+j];
  b[i*N+j]=b[j*N+i]=(float)(-lam*q/diag[i]/diag[j]);
 }
}
static void center(float *v){
 for(int j=0;j<N;j++)csum[j]=0.;
 for(int i=0;i<N;i++)for(int j=0;j<N;j++)csum[j]+=v[i*N+j];
 for(int j=0;j<N;j++)csum[j]/=N;
 for(int i=0;i<N;i++){
  double s=0.;
  for(int j=0;j<N;j++){v[i*N+j]-=(float)csum[j];s+=v[i*N+j];}
  float avg=(float)(s/N);
  for(int j=0;j<N;j++)v[i*N+j]-=avg;
 }
}
static void scale(float *v){
 for(int j=0;j<N;j++)csum[j]=0.;
 for(int i=0;i<N;i++){
  double s=0.;
  for(int j=0;j<N;j++){double q=v[i*N+j];s+=q*q;csum[j]+=q*q;}
  rsum[i]=__builtin_sqrt(s/N);
 }
 for(int j=0;j<N;j++)csum[j]=__builtin_sqrt(csum[j]/N);
 for(int i=0;i<N;i++)for(int j=0;j<N;j++){
  double t=rsum[i]*csum[j];
  v[i*N+j]/=(float)__builtin_sqrt(t>1.e-12?t:1.e-12);
 }
}
__attribute__((export_name("sink")))
void sink(const float *v,float *out){
 for(int i=0;i<N;i++){
  float high=v[i*N];
  for(int j=1;j<N;j++){float x=v[i*N+j];if(x>high)high=x;}
  for(int j=0;j<N;j++){float x=v[i*N+j]-high;out[i*N+j]=(float)native_exp(x>-42?x:-42);}
 }
 for(int k=0;k<10;k++){
  for(int j=0;j<N;j++)csum[j]=0.;
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)csum[j]+=out[i*N+j];
  for(int j=0;j<N;j++)diag[j]=1./csum[j];
  for(int i=0;i<N;i++){
   double s=0.;
   for(int j=0;j<N;j++){out[i*N+j]*=(float)diag[j];s+=out[i*N+j];}
   float inv=(float)(1./s);
   for(int j=0;j<N;j++)out[i*N+j]*=inv;
  }
 }
}
__attribute__((export_name("step")))
void step(const float *A,const float *Bt,const float *seed,float *P,int i){
 mm(A,P,tmp,N,N,N);mm(tmp,Bt,Q,N,N,N);
 center(Q);scale(Q);
 float temp=i<4?2.f+.5f*i:4.f;
 for(int j=0;j<NN;j++)Q[j]=(Q[j]+.42f*seed[j])*temp;
 sink(Q,P);
}
__attribute__((export_name("assign")))
void assign(const float *P,float *map){
 for(int i=0;i<=N;i++){pred[i]=0;lu[i]=0;lv[i]=0;}
 for(int i=1;i<=N;i++){
  pred[0]=i;int j0=0;
  for(int j=0;j<=N;j++){used[j]=0;mv[j]=1.e40;}
  do{
   used[j0]=1;int i0=pred[j0],j1=0;double gap=1.e40;
   for(int j=1;j<=N;j++)if(!used[j]){
    double cur=-(double)P[(i0-1)*N+j-1]-lu[i0]-lv[j];
    if(cur<mv[j]){mv[j]=cur;hprev[j]=j0;}
    if(mv[j]<gap){gap=mv[j];j1=j;}
   }
   for(int j=0;j<=N;j++){
    if(used[j]){lu[pred[j]]+=gap;lv[j]-=gap;}else mv[j]-=gap;
   }
   j0=j1;
  }while(pred[j0]!=0);
  do{int j1=hprev[j0];pred[j0]=pred[j1];j0=j1;}while(j0);
 }
 for(int j=1;j<=N;j++)map[pred[j]-1]=(float)(j-1);
}
__attribute__((export_name("classify")))
void classify(const float *T,const float *Xt,const float *W,float *labels){
 for(int start=0;start<COUNT;start+=BATCH){
  mm(T+start*N,Xt,tmp,BATCH,N,M);
  for(int j=0;j<BATCH*M;j++){
   float q=(1.f+tmp[j])*.5f;q*=q;q*=q;q*=q;tmp[j]=q*q;
  }
  mm(tmp,W,Q,BATCH,M,V);
  for(int r=0;r<BATCH && start+r<COUNT;r++){
   int a=0,b=18;
   for(int j=1;j<18;j++)if(Q[r*V+j]>Q[r*V+a])a=j;
   for(int j=19;j<78;j++)if(Q[r*V+j]>Q[r*V+b])b=j;
   labels[start+r]=(float)a;labels[COUNT+start+r]=(float)(b-18);
  }
 }
}
