'use strict';
const fs=require('fs'),assert=require('assert'),hash=require('crypto');
const W=require('../data/random_worker.cjs'),O=require('./random_ops.js');
const obj=JSON.parse(fs.readFileSync('data/random.json','utf8')),a=obj.audit;
const sha=x=>hash.createHash('sha256').update(x).digest('hex');
const rows=[];
for(const [l,entry] of Object.entries(a)){
 for(const seed of [0,192837465]){
  const p=seed?O.positionOrder(seed):entry.perm;
  const right=O.scramble(obj.target[l].input,p);
  if(!seed)assert.strictEqual(sha(right),entry.sha);
  for(const [m,s] of Object.entries(obj.source)){
   if(seed && m!=='uniform12')continue;
   const left=O.bytesOf(s);
   const answer=W.solveWire({left,right,codec:'f16',mix:false,receiver:true,normal:obj.normal,wasm:obj.wasm});
   const result=O.evaluateOrder(p,answer);
   assert(result.residual<1e-9);
   if(m==='uniform12'&&l!=='tha')assert.strictEqual(result.hits,entry.hits[m]);
   rows.push({language:l,method:m,seed,residual:result.residual,hits:result.hits,python:entry.hits[m],accepted:result.accepted,pythonAccepted:entry.accepted[m]});
  }
 }
 console.log(l,rows.slice(-4).map(r=>[r.hits,r.python,r.accepted]));
}
assert.strictEqual(rows.length,80);
const different=rows.filter(r=>r.python!==r.hits||r.accepted!==r.pythonAccepted);
console.log('Different scores or consistency checks',different.length);
fs.writeFileSync('Jdemo/random_checks.json',JSON.stringify({different,rows},null,2));
