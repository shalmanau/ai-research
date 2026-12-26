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
function solve({K,H,choice,normal},notify){
 const A=alloc(NN),B=alloc(NN);A.set(K);B.set(H);
 const scales=choice==='coarse'?[0,2,.15]:[({raw:0,mid:2,fine:.15})[choice]];
 if(scales[0]===undefined)throw Error('Неизвестный режим');
 const data=scales.map(l=>one(A,B,l,normal));
 const seed=alloc(NN);seed.set(data[0].s);
 if(scales.length>1){
  for(let i=1;i<scales.length;i++)for(let j=0;j<NN;j++)seed[j]+=data[i].s[j];
  seed.set(unit(seed));
 }
 const P=alloc(NN),m=alloc(N);
 ef.sink(size(seed),size(P));
 function event(i){
  ef.assign(size(P),size(m));
  const pi=Array.from(m);
  if(new Set(pi).size!==N||Math.min(...pi)!==0||Math.max(...pi)!==N-1)throw Error('Ошибка при назначении');
  notify({step:i,pi});
 }
 event(0);
 for(let i=0;i<20;i++){
  const at=scales.length===1?0:i<4?0:i<10?1:2;
  ef.step(size(data[at].u),size(data[at].v),size(seed),size(P),i);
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
