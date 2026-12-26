'use strict';
// This code runs only on the evaluator side of the offline demonstration.
// It never enters the Web Worker used to infer the order of the channels.
const TD=384;
function decodeStr(s){return Uint8Array.from(atob(s),x=>x.charCodeAt(0))}
function fullCorrelation(s){
 const buf=new Float32Array(decodeStr(s).buffer);
 const r=new Float32Array(TD*TD);
 let n=0;
 for(let i=0;i<TD;i++)for(let j=0;j<=i;j++)r[i*TD+j]=r[j*TD+i]=buf[n++];
 return r;
}
function permuteCorrelation(H,p){
 const Y=new Float32Array(TD*TD);
 for(let i=0;i<TD;i++)for(let j=0;j<TD;j++)Y[i*TD+j]=H[p[i]*TD+p[j]];
 return Y;
}
function newOrder(seed){
 const p=Array.from({length:TD},(_,i)=>i);
 if(!seed)throw Error('Номер опыта должен быть положительным');
 for(let i=TD-1;i>0;i--){
  seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;
  const j=(seed>>>0)%(i+1);
  [p[i],p[j]]=[p[j],p[i]];
 }
 return p;
}
function reorderedQueries(T,p){
 const r=new Float32Array(T.length);
 for(let a=0;a<r.length;a+=TD)for(let k=0;k<TD;k++)r[a+k]=T[a+p[k]];
 return r;
}
function predictTiny(T,X,W){
 const M=1536,V=78;
 if(T.length%TD!==0||X.length!==M*TD||W.length!==M*V)throw Error('Неожиданный размер модели');
 const out=[];
 for(let a=0;a<T.length;a+=TD){
  const logits=new Float64Array(V);
  for(let i=0;i<M;i++){
   let dot=0;
   for(let j=0;j<TD;j++)dot+=X[TD*i+j]*T[a+j];
   const q=((1+dot)/2)**16;
   for(let k=0;k<V;k++)logits[k]+=q*W[i*V+k];
  }
  let m=0,t=18;
  for(let k=1;k<18;k++)if(logits[k]>logits[m])m=k;
  for(let k=19;k<V;k++)if(logits[k]>logits[t])t=k;
  out.push([m,t-18]);
 }
 return out;
}
function countEqual(a,b){return a.reduce((n,x,i)=>n+(x[0]===b[i][0])+(x[1]===b[i][1]),0)}
function directionCos(a,b){return Math.min(1,Math.abs(a.reduce((s,x,i)=>s+x*b[i],0)))}
if(typeof module!=='undefined')module.exports={decodeStr,fullCorrelation,permuteCorrelation,newOrder,reorderedQueries,predictTiny,countEqual,directionCos};
