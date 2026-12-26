'use strict';
const fs=require('fs'),assert=require('assert'),hash=require('crypto');
const W=require('../data/compact_worker.cjs'),O=require('./random_ops.js'),A=require('./compact_ops.js');
const obj=JSON.parse(fs.readFileSync('data/compact_demo.json','utf8')),a=obj.audit;
const sha=x=>hash.createHash('sha256').update(x).digest('hex');
const rows=[],tests=[];
const refs=A.compactFloats(obj.X),head=A.compactFloats(obj.W);
for(const [m,entry] of Object.entries(a)){
 const direct=obj.queries.map(q=>A.directResult(obj,q,m,refs,head));
 for(let j=0;j<obj.queries.length;j++){
  const q=obj.queries[j],d=direct[j],r=q.audit[m];
  const known=A.compactFloats(r.embedding);
  const maxError=Math.max(...known.map((x,i)=>Math.abs(x-d.x[i])));
  assert(maxError<5e-6);
  assert.strictEqual(d.guess,r.answer);
  if(m==='project')assert(d.remaining<1e-12);
  if(m==='skip')assert(Math.abs(d.remaining-1)<1e-12);
  const mapped=A.orderResult(d.x,entry.perm,entry.order,refs,head);
  assert.strictEqual(mapped,r.mapped);
  tests.push({query:q.id,language:q.language,mode:m,maxError,cosine:d.cosine,remaining:d.remaining,answer:d.guess,expected:r.answer,mapped,expectedMapped:r.mapped});
 }
 for(const seed of [0,192837465]){
  const p=seed?O.positionOrder(seed):entry.perm;
  const right=O.scramble(obj.target[m],p);
  if(!seed)assert.strictEqual(sha(right),entry.sha);
  const left=O.bytesOf(obj.source);
  const result=O.evaluateOrder(p,W.solveWire({left,right,codec:'f16',mix:false,receiver:true,normal:obj.normal,wasm:obj.wasm}));
  assert(result.residual<1e-9);
  if(obj.metrics[m].hits===384)assert.strictEqual(result.hits,384);
  for(const d of direct)if(result.hits===384)assert.strictEqual(A.orderResult(d.x,p,result.pi,refs,head),d.guess);
  rows.push({mode:m,seed,residual:result.residual,hits:result.hits,python:obj.metrics[m].hits,accepted:result.accepted});
 }
 console.log(m,rows.slice(-2).map(r=>[r.hits,r.python,r.accepted]));
}
assert.strictEqual(rows.length,12);assert.strictEqual(tests.length,96);
console.log('Maximum numerical difference',Math.max(...tests.map(t=>t.maxError)));
fs.writeFileSync('Jdemo/compact_checks.json',JSON.stringify({rows,tests},null,2));
