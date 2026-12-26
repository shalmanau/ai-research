'use strict';
function randomSigns(seed){
 let x=(seed^0x85ebca6b)||17;
 return Array.from({length:384},()=>{
  x^=x<<13;x^=x>>>17;x^=x<<5;
  return (x>>>0)<2147483648?-1:1;
 });
}
function applySigns(raw,s){
 const x=raw.slice();
 for(let i=0,t=1;i<384;i++)for(let j=0;j<=i;j++,t+=2)if(s[i]!==s[j])x[t]^=128;
 return x;
}
function compareSigns(pred,real){
 const right=pred.reduce((n,v,i)=>n+(v===real[i]),0);
 return Math.max(right,384-right);
}
if(typeof module!=='undefined')module.exports={randomSigns,applySigns,compareSigns};
