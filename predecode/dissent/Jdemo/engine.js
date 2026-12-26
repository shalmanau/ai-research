'use strict';
// Solver entry point. Jobs contain K,H, and an algorithm name.
// The random permutation and the held-out queries never arrive here.
const N=384,C=2974,NN=N*N;
const getbytes=s=>Uint8Array.from(atob(s),x=>x.charCodeAt(0));
let ef,mem;
function init(wasm) {
 ef=new WebAssembly.Instance(new WebAssembly.Module(getbytes(wasm)),{env:{exp:Math.exp}}).exports;
 mem=ef.storage();
}
function alloc(n){
 const p=mem; mem+=(n*4+15)&~15;
 if(mem-ef.storage()>4*ef.cap())throw Error('Недостаточно памяти для расчёта');
 return new Float32Array(ef.memory.buffer,p,n);
}
function size(x){return x.byteOffset}
function normalize(x,k){
 const y=new Float32Array(x.length);
 for(let i=0;i<x.length;i+=k){
  let s=0;for(let j=0;j<k;j++)s+=x[i+j]**2;
  s=1/Math.max(1e-7,Math.sqrt(s));for(let j=0;j<k;j++)y[i+j]=x[i+j]*s;
 }
 return y;
}
function unit(x){
 const y=new Float32Array(x.length),mean=new Float64Array(N);
 for(let p=0;p<NN;p+=N)for(let j=0;j<N;j++)mean[j]+=x[p+j]/N;
 let v=0;
 for(let p=0;p<NN;p+=N){
  let t=0;
  for(let j=0;j<N;j++)t+=(y[p+j]=x[p+j]-mean[j]);
  t/=N;
  for(let j=0;j<N;j++){y[p+j]-=t;v+=y[p+j]**2;}
 }
 const w=1/Math.max(1e-8,Math.sqrt(v/NN));
 for(let j=0;j<NN;j++)y[j]*=w;
 return y;
}
function standard(x){
 const g=new Float32Array(x);
 for(let j=0;j<N;j++)g[j*N+j]=0;
 const t=unit(g);
 for(let j=0;j<N;j++)t[j*N+j]=0;
 return normalize(t,N);
}
function empirical(x,d,normal){
 const y=new Float32Array(x.length),order=Array.from({length:N},(_,i)=>i);
 for(let j=0;j<d;j++){
  order.sort((a,b)=>x[a*d+j]-x[b*d+j]);
  for(let p=0;p<N;){
   let q=p+1;
   while(q<N&&x[order[p]*d+j]===x[order[q]*d+j])q++;
   const v=normal[p+q-1];
   for(let h=p;h<q;h++)y[order[h]*d+j]=v;
   p=q;
  }
 }
 return y;
}
function descriptor(h,normal){
 const x=new Float32Array(h);
 for(let i=0;i<N;i++)x[i*N+i]=0;
 const cols=[...new Set([0,1,2,4,8,...Array.from({length:15},(_,j)=>Math.floor((N-1)*j/14)),...[1,2,4,8].map(j=>N-1-j)])].sort((a,b)=>a-b);
 const d=cols.length+5,b=new Float32Array(N*d);
 for(let i=0;i<N;i++){
  const row=x.slice(i*N,i*N+N).sort();
  let j=i*d;
  for(const k of cols)b[j++]=row[k];
  let avg=0,ab=0,s=0,lo=0,hi=0;
  for(let k=0;k<N;k++){avg+=row[k];ab+=Math.abs(row[k]);s+=row[k]**2}
  avg/=N;
  for(let k=0;k<8;k++){lo+=row[k];hi+=row[N-1-k];}
  b[j++]=avg;b[j++]=Math.sqrt(Math.max(0,s/N-avg*avg));b[j++]=ab/N;
  b[j++]=lo/8;b[j++]=hi/8;
 }
 const D=empirical(b,d,normal),R=new Float32Array(N*d),W=new Float32Array(N*d);
 const v=standard(x);
 for(let i=0;i<N;i++){
  const cutoff=v.slice(i*N,i*N+N).map(Math.abs).sort()[N-8];
  for(let k=0;k<N;k++){
   const w=v[i*N+k];
   if(Math.abs(w)<cutoff)continue;
   for(let j=0;j<d;j++){R[i*d+j]+=w*D[k*d+j];W[i*d+j]+=Math.abs(w)*D[k*d+j];}
  }
 }
 return [D,empirical(R,d,normal),empirical(W,d,normal)];
}
function product(x,y,d){
 const v=new Float32Array(NN);
 for(let i=0;i<N;i++)for(let j=0;j<N;j++){
  let t=0;for(let k=0;k<d;k++)t+=x[i*d+k]*y[j*d+k];
  v[i*N+j]=t;
 }
 return v;
}
function prior(A,B,normal){
 const x=descriptor(A,normal),y=descriptor(B,normal),z=new Float32Array(NN);
 for(let m=0;m<3;m++){
  const d=x[m].length/N;
  const u=unit(product(x[m],y[m],d));
  const w=unit(product(normalize(x[m],d),normalize(y[m],d),d));
  const c=m===0?1:.25;
  for(let j=0;j<NN;j++)z[j]+=c*(u[j]+w[j]);
 }
 return unit(z);
}
function one(A,B,lambda,normal){
 const u=alloc(NN),v=alloc(NN);
 if(lambda>0){ef.regularize(size(A),size(u),lambda);ef.regularize(size(B),size(v),lambda);}
 else{u.set(A);v.set(B);}
 const s=prior(u,v,normal);
 u.set(standard(u));
 const tmp=standard(v);
 for(let i=0;i<N;i++)for(let j=0;j<N;j++)v[i*N+j]=tmp[j*N+i];
 return {u,v,s};
}
// Orthogonal inverse iteration on a shifted symmetric correlation. Computed on
// the supplied matrices only. The known permutation never reaches this worker.
function bottomVectors(K){
 const L=new Float64Array(NN),Lt=new Float64Array(NN);
 for(let i=0;i<N;i++)for(let j=0;j<=i;j++){
  const row=i*N,col=j*N;
  let v=K[row+j]+(i===j?1e-5:0);
  for(let k=0;k<j;k++)v-=L[row+k]*L[col+k];
  if(i===j&&!(v>0))throw Error('Не удалось разложить матрицу корреляций');
  L[row+j]=Lt[col+i]=i===j?Math.sqrt(v):v/L[col+j];
 }
 let prng=39192701;
 function noise(){
  prng^=prng<<13;prng^=prng>>>17;prng^=prng<<5;
  return (prng>>>0)/4294967296-.5;
 }
 const U=Array.from({length:3},()=>Float64Array.from({length:N},noise));
 const z=new Float64Array(N),values=new Float64Array(3);
 let residual=Infinity;
 for(let b=0;b<80;b++){
  for(let i=0;i<3;i++){
   const current=U[i];
   // Invert K+1e-5 I by two triangular solves.
   for(let j=0;j<N;j++){
    const r=N*j;
    let v=current[j];
    for(let k=0;k<j;k++)v-=L[r+k]*z[k];
    z[j]=v/L[r+j];
   }
   for(let j=N-1;j>=0;j--){
    const r=N*j;
    let v=z[j];
    for(let k=j+1;k<N;k++)v-=Lt[r+k]*current[k];
    current[j]=v/L[r+j];
   }
   for(let twice=0;twice<2;twice++)for(let a=0;a<i;a++){
    let t=0;
    for(let j=0;j<N;j++)t+=current[j]*U[a][j];
    for(let j=0;j<N;j++)current[j]-=t*U[a][j];
   }
   let norm=0;
   for(let j=0;j<N;j++)norm+=current[j]**2;
   norm=1/Math.sqrt(norm);
   for(let j=0;j<N;j++)current[j]*=norm;
  }
  if(b<9||(b+1)%5)continue;
  residual=0;
  for(let i=0;i<3;i++){
   let ev=0,distance=0;
   for(let j=0;j<N;j++){
    let v=0;
    for(let k=0;k<N;k++)v+=K[j*N+k]*U[i][k];
    z[j]=v;ev+=v*U[i][j];
   }
   values[i]=ev;
   for(let j=0;j<N;j++)distance+=(z[j]-ev*U[i][j])**2;
   residual=Math.max(residual,Math.sqrt(distance));
  }
  if(residual<1e-10)break;
 }
 if(!(residual<1e-8&&values[0]<values[1]&&values[1]<values[2]))throw Error('Не удалось разделить слабые направления');
 return {U,values,residual};
}
function swapEigenvalues(H,{U,values}){
 const w=values[2]-values[1],u=U[1],v=U[2];
 const a=new Float64Array(N),changed=new Float32Array(NN);
 for(let i=0;i<N;i++)a[i]=Math.sqrt(H[i*N+i]+w*(u[i]**2-v[i]**2));
 let err=0,norm=0;
 for(let i=0;i<N;i++)for(let j=0;j<N;j++){
  const ix=i*N+j;
  changed[ix]=(H[ix]+w*(u[i]*u[j]-v[i]*v[j]))/a[i]/a[j];
  err+=(changed[ix]-H[ix])**2;norm+=H[ix]**2;
 }
 return {changed,relative:Math.sqrt(err/norm)};
}
function spectralPenalty(a,b,method){
 function features({U}){
  const values=new Float64Array(N);
  let s=0,v=0;
  for(let i=0;i<N;i++){
   const u=U[0][i],w=U[1][i],y=U[2][i];
   const q=method==='weak2'?Math.hypot(u,w):method==='recover'?Math.hypot(u,w,y):Math.abs(w);
   values[i]=q;s+=q/N;
  }
  for(const q of values)v+=(q-s)**2/N;
  const std=Math.max(1.e-8,Math.sqrt(v));
  return Float32Array.from(values,q=>Math.max(-4,Math.min(4,(q-s)/std)));
 }
 const x=features(a),y=features(b),L=new Float32Array(NN);
 for(let i=0;i<N;i++)for(let j=0;j<N;j++)L[N*i+j]=-2*(x[i]-y[j])**2;
 return L;
}

function solve({K,H,choice,normal},notify){
 const A=alloc(NN),B=alloc(NN);A.set(K);B.set(H);
 const spectral=['weak2','second','exchange','recover'].includes(choice);
 const scales=choice==='coarse'?[0,2,.15]:[spectral?2:({raw:0,mid:2,fine:.15})[choice]];
 if(scales[0]===undefined)throw Error('Неизвестный режим');
 let L=null,relative=0,residual=0;
 if(spectral){
  const a=bottomVectors(A);
  let b=bottomVectors(B);
  residual=Math.max(a.residual,b.residual);
  if(choice==='exchange'||choice==='recover'){
   const variation=swapEigenvalues(B,b);
   B.set(variation.changed);relative=variation.relative;
   b=bottomVectors(B);
   residual=Math.max(residual,b.residual);
  }
  L=spectralPenalty(a,b,choice);
 }
 const data=scales.map(l=>one(A,B,l,normal));
 const seed=alloc(NN);seed.set(data[0].s);
 if(scales.length>1){
  for(let i=1;i<scales.length;i++)for(let j=0;j<NN;j++)seed[j]+=data[i].s[j];
  seed.set(unit(seed));
 }
 const P=alloc(NN),m=alloc(N);
 const modified=L?alloc(NN):seed;
 if(L)for(let k=0;k<NN;k++)modified[k]=seed[k]+L[k];
 ef.sink(size(modified),size(P));
 function event(i){
  ef.assign(size(P),size(m));
  const pi=Array.from(m);
  if(new Set(pi).size!==N||Math.min(...pi)!==0||Math.max(...pi)!==N-1)throw Error('Ошибка при назначении');
  notify({step:i,pi,relative,residual});
 }
 event(0);
 for(let i=0;i<20;i++){
  const at=scales.length===1?0:i<4?0:i<10?1:2;
  // The wasm update is (u + .42*seed)*temperature. Inject the same
  // fixed penalty every time after temperature scaling.
  if(L&&i<=4){
   const denom=.42*Math.min(4,2+i*.5);
   for(let k=0;k<NN;k++)modified[k]=seed[k]+L[k]/denom;
  }
  ef.step(size(data[at].u),size(data[at].v),size(modified),size(P),i);
  if([1,2,4,8,10,14,20].includes(i+1))event(i+1);
 }
}
// Independent offline evaluator. It receives vectors and trial maps only
// after the final solver message. It has no access to the matching worker.
function classify({Xt,W,T,maps},notify){
 const x=alloc(1536*N),w=alloc(1536*80),t=alloc(2976*N),out=alloc(2*C);
 x.set(Xt);w.set(W);
 for(const [name,pi] of Object.entries(maps)){
  for(let j=0;j<C;j++)for(let k=0;k<N;k++)t[j*N+k]=T[j*N+pi[k]];
  ef.classify(size(t),size(x),size(w),size(out));
  notify({name,y:Uint8Array.from(out)});
 }
}
if(typeof self!=='undefined'){
 self.onmessage=({data})=>{
  try{
   init(data.wasm);
   if(data.kind==='solve')solve(data,r=>postMessage(r));
   else classify(data,r=>postMessage(r));
   postMessage({done:true});
  }catch(e){postMessage({error:String(e.message||e)});}
 };
}else if(typeof module!=='undefined'){module.exports={init,solve,classify}}
