'use strict';
const fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('events.html','utf8');
const parts=[...source.matchAll(/<script id="([^"]+)">([\s\S]*?)<\/script>/g)];
const cells={};
for(const m of source.matchAll(/\bid="([^"]+)"/g))cells[m[1]]={};
cells.a.value=25;cells.d.value=65;
const ctx=vm.createContext({document:{getElementById(id){if(!cells[id])throw Error(id);return cells[id]}}});
if(parts.length!==2)throw Error('scripts');
for(const m of parts)vm.runInContext(m[2],ctx);
for(const button of ['near','wide','start'])cells[button].onclick();
const result=vm.runInContext(`
(()=>{
 let n=0,peak=0;
 for(let a=5;a<=45;a++)for(let d=1;d<=99;d++){
   const x=calculate(a/100,d/100);n++;
   if(a%10===5||d%10===0){
     preset(a,d);
     if(/NaN|undefined|Infinity/.test(el('drawing').innerHTML))throw Error('non-finite display');
   }
   if(x.events.length!==8)throw Error('event count');
   peak=Math.max(peak,x.gap);
 }
 if(Math.abs(peak-0.2475)>1.e-10)throw Error(peak);
 return {n,peak};
})()`,ctx);
cells.start.onclick();console.log(result,cells.gap.textContent,cells['events-count'].textContent);
