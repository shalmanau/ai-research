'use strict';
// Run from dissent after make_transport_demo.py prepare source.
const fs=require('fs'),assert=require('assert'),hash=require('crypto');
const W=require('../data/transport_worker.cjs'),O=require('./transport_ops.js');
const obj=JSON.parse(fs.readFileSync('data/transport.json','utf8')),a=obj.audit;
const decode=s=>new Float32Array(O.decodeStr(s).buffer);
const K=O.fullCorrelation(obj.K),H=O.fullCorrelation(obj.H),X=decode(obj.X),T=decode(obj.T),weights=decode(obj.W);
const base=O.predictTiny(T,X,weights),results=[];
assert.deepStrictEqual(base,a.reference);
for(let x=0;x<65536;x++)if((x&31744)!==31744)assert.strictEqual(W.asHalf(W.fromHalf(x)),x);
const sha=x=>hash.createHash('sha256').update(x).digest('hex');
for(const seed of [0,192837465]){
 const p=seed?O.newOrder(seed):a.p;
 const Y=O.permuteCorrelation(H,p),Q=O.reorderedQueries(T,p);
 const damaged=O.predictTiny(Q,X,weights);
 let ref;
 for(const option of ['f32','f16','receiver','chol16','chol_mu8','joint_shuffle']){
  const mix=option==='joint_shuffle',receiver=option==='receiver',codec=mix?'f32':receiver?'f16':option;
  const {left,right,relative}=W.encodePair({K,H:Y,codec});
  const byteMatches=[left,right].map((x,i)=>sha(x)===a.hashes[codec][i]);
  assert.strictEqual(left.length,obj.pool[codec].bytes_per_matrix);
  assert.strictEqual(right.length,left.length);
  assert(byteMatches[0]);
  if(!seed)assert(byteMatches[1]);
  const ans=W.solveWire({left,right,codec,mix,receiver,normal:obj.normal,wasm:obj.wasm});
  assert(ans.residual<1e-8);
  const hits=ans.pi.reduce((n,k,i)=>n+(p[k]===i),0);
  const equal=!seed&&!mix?ans.pi.reduce((n,k,i)=>n+(a.maps[option][i]===k),0):null;
  if(!seed&&!mix)assert.strictEqual(ans.accepted,a.accepted[option]);
  if(!mix&&option!=='f16')assert.strictEqual(hits,384);
  if(option==='f16'||mix)assert(hits<25);
  if(codec==='f32'&&!mix)ref=ans.vectors;
  const restored=O.predictTiny(O.reorderedQueries(Q,ans.pi),X,weights);
  if(hits===384)assert.deepStrictEqual(restored,base);
  const r={seed:seed||'experiment',option,hits,accepted:ans.accepted,agreementWithPythonMap:equal,
           bytes:left.length,sourceBytesMatch:byteMatches[0],targetBytesMatch:seed?null:byteMatches[1],
           targetError:relative,cosines:ref.map((v,j)=>O.directionCos(v,ans.vectors[j])),
           originalDecisionsMatched:O.countEqual(restored,base),brokenDecisionsMatched:O.countEqual(damaged,base),decisions:2*base.length,residual:ans.residual};
  console.log(r);results.push(r);
 }
}
fs.writeFileSync('Jdemo/transport_checks.json',JSON.stringify(results,null,2)+'\n');
