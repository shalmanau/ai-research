'use strict';
const fs=require('node:fs'),path=require('node:path');
const assert=require('node:assert/strict');
const {LoopNet}=require('./engine.js');
const read=f=>fs.readFileSync(path.join(process.argv[2],f));
const meta=JSON.parse(read('model.json'));
const bytes=read('model.f32'),kernel=read('matrix.wasm');
const tests=JSON.parse(read('checks.json'));
const digest=require('node:crypto').createHash('sha256').update(bytes).digest('hex');
assert.equal(digest,meta.sha);
function diagnose(simd){
  const m=new LoopNet(meta,bytes,kernel,simd);
  assert.equal(!!m.gemm,simd);
  let errs=0,n=0,all=0,kinds=0,worst=0,radius=0,cached=0,loss=0,elapsed=0;
  let maxAt=0,used=0;
  for(const test of tests){
    const ids=m.codec.encode(test.text);
    assert.deepEqual(ids,test.ids);
    assert.equal(m.codec.decode(ids),test.decode);
    if(!test.k||(!simd&&kinds>=2))continue;
    const active=ids.slice(0,test.take);
    const start=performance.now();
    const res=m.session(test.k,test.hint).consume(active,{trace:true,loss:true});
    const dur=performance.now()-start;
    used+=active.length;elapsed+=dur;
    for(let i=0;i<res.logits.length;i++){
      const delta=Math.abs(res.logits[i]-test.logits[i]);
      assert(Number.isFinite(delta));worst=Math.max(worst,delta);n++;
    }
    const cut=Math.min(active.length-1,Math.floor(active.length/2)+1);
    if(cut>0){
      const ctx=m.session(test.k,test.hint);
      ctx.consume(active.slice(0,cut));
      const split=ctx.consume(active.slice(cut));
      const indiv=m.session(test.k,test.hint);
      indiv.consume(active.slice(0,-1));const seq=indiv.consume(active.slice(-1));
      for(let j=0;j<split.logits.length;j++){
        cached=Math.max(cached,Math.abs(res.logits[j]-split.logits[j]),Math.abs(res.logits[j]-seq.logits[j]));
      }
    }
    if(test.nll!==null)loss=Math.max(loss,Math.abs(test.nll-res.nll));
    test.choices.forEach((v,i)=>{
      errs+=Number(res.points[i].argmax!==v);
      radius=Math.max(radius,Math.abs(res.points[i].norm-test.rad[i])/test.rad[i]);
      all++;
    });
    kinds++;
    maxAt=Math.max(maxAt,dur);
  }
  console.log({simd,tokenization:tests.length,kinds,n,all,errs,worst,cached,radius,loss,elapsed,used,maxAt});
  assert(worst<.0004&&radius<.0001&&loss<.00005&&cached<.0003&&errs===0);
}
diagnose(true);diagnose(false);
