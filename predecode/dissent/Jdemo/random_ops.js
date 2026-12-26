'use strict';
// The evaluator reorders only the supplied binary16 values. It cannot
// silently re-encode or round an unquantized version of a target.
function bytesOf(s){return Uint8Array.from(atob(s),x=>x.charCodeAt(0))}
function positionOrder(seed){
 const p=Array.from({length:384},(_,i)=>i);
 if(!seed)throw Error('Номер опыта должен быть положительным');
 for(let i=383;i>0;i--){
  seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;
  const j=(seed>>>0)%(i+1);
  [p[i],p[j]]=[p[j],p[i]];
 }
 return p;
}
function scramble(raw,p){
 const buf=bytesOf(raw),out=new Uint8Array(buf.length);
 if(buf.length!==147840||p.length!==384)throw Error('Размер таблицы не совпал');
 let t=0;
 for(let i=0;i<384;i++)for(let j=0;j<=i;j++){
  const a=Math.max(p[i],p[j]),b=Math.min(p[i],p[j]),index=a*(a+1)+2*b;
  out[t++]=buf[index];out[t++]=buf[index+1];
 }
 return out;
}
function evaluateOrder(p,answer){
 const inv=[];p.forEach((v,i)=>{inv[v]=i;});
 const found=answer.pi.map((r,j)=>r===inv[j]);
 return {...answer,correct:inv,found,hits:found.filter(Boolean).length};
}
if(typeof module!=='undefined')module.exports={bytesOf,positionOrder,scramble,evaluateOrder};
