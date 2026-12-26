'use strict';
// Saved token activations are FP32. The residual, final LayerNorm, pooling
// and RBF-like polynomial head are recomputed by the browser in double precision.
function compactFloats(s){
 const b=atob(s),buf=new Uint8Array(b.length);
 for(let i=0;i<b.length;i++)buf[i]=b.charCodeAt(i);
 return new Float32Array(buf.buffer);
}
function reduce2(x,base,coef){
 let t0=0,t1=0;
 for(let j=0;j<384;j++){
  t0+=x[base+j]*coef[2*j];t1+=x[base+j]*coef[2*j+1];
 }
 return [t0,t1];
}
function combine2(coef,j,h){return h[0]*coef[2*j]+h[1]*coef[2*j+1];}
function embedding(meta,item,mode){
 const R=compactFloats(item.R),F=compactFloats(item.F),x=new Float64Array(384),y=new Float64Array(384);
 const before=[],after=[];
 const n=R.length/384;
 if(n<=0||!Number.isInteger(n)||R.length!==F.length)throw Error('Повреждены токены');
 for(let i=0;i<n;i++){
  const start=i*384;
  const r=reduce2(R,start,meta.V),z=reduce2(F,start,meta.V),a=reduce2(R,start,meta.teacher.L);
  z[0]-=meta.bias[0];z[1]-=meta.bias[1];
  let mu=0,variance=0;
  for(let j=0;j<384;j++){
   let f=F[start+j];
   if(mode==='project')f=-combine2(meta.V,j,r);
   else if(mode==='skip')f=0;
   else if(mode==='teacher')f=combine2(meta.teacher.H,j,a)+meta.teacher.offset[j];
   else if(mode==='plane100')f-=combine2(meta.V,j,z);
   else if(mode==='orth0')f-=combine2(meta.U,j,z);
   y[j]=R[start+j]+f;
   mu+=y[j];
  }
  before.push(r);after.push(reduce2(y,0,meta.V));
  mu/=384;
  for(let j=0;j<384;j++)variance+=(y[j]-mu)**2;
  const sd=Math.sqrt(variance/384+1e-12);
  for(let j=0;j<384;j++)x[j]+=(y[j]-mu)/sd*meta.gamma[j]+meta.beta[j];
 }
 const norm=Math.sqrt(x.reduce((s,u)=>s+u*u,0));
 for(let j=0;j<384;j++)x[j]/=norm;
 function scatter(a){
  const u=a.reduce((s,v)=>s+v[0],0)/a.length,w=a.reduce((s,v)=>s+v[1],0)/a.length;
  return a.reduce((s,v)=>s+(v[0]-u)**2+(v[1]-w)**2,0);
 }
 return {vector:x,remaining:scatter(after)/scatter(before),tokens:n};
}
function predictIntent(X,W,x){
 if(X.length!==384*1536||W.length!==60*1536)throw Error('Повреждены параметры классификатора');
 const votes=new Float64Array(60);
 for(let i=0;i<1536;i++){
  let s=0;
  for(let j=0;j<384;j++)s+=x[j]*X[i*384+j];
  const value=(0.5+0.5*s)**16;
  for(let j=0;j<60;j++)votes[j]+=value*W[i*60+j];
 }
 return votes.indexOf(Math.max(...votes));
}
function directResult(meta,item,mode,X,W){
 const selected=embedding(meta,item,mode),x=selected.vector,ref=embedding(meta,item,'full').vector;
 const cosine=x.reduce((s,u,i)=>s+u*ref[i],0);
 return {x,cosine,remaining:selected.remaining,tokens:selected.tokens,guess:predictIntent(X,W,x),original:predictIntent(X,W,ref)};
}
function orderResult(x,p,q,X,W){
 const corrected=Float64Array.from(q,pos=>x[p[pos]]);
 return predictIntent(X,W,corrected);
}
if(typeof module!=='undefined')module.exports={compactFloats,directResult,orderResult};
