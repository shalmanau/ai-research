'use strict';
const fs=require('fs'),assert=require('assert');
const W=require('../data/polar_worker.cjs'),O=require('./random_ops.js'),A=require('./polar_ops.js');
const obj=JSON.parse(fs.readFileSync('data/polar_demo.json','utf8')),results=[];
for(const [lang,meta] of Object.entries(obj)){
 for(const seed of [0,192837465,58371]){
  const truth=seed?A.randomSigns(seed):meta.audit.truth;
  const raw=seed?O.scramble(meta.packet,O.positionOrder(seed)):O.bytesOf(meta.packet);
  const input=A.applySigns(raw,truth);
  assert.deepStrictEqual(input,A.applySigns(raw,truth.map(x=>-x)));
  const answer=W.solveSigns(input);
  assert(answer.residual<1e-9);
  const record={lang,seed,residual:answer.residual};
  for(const name of ['l1','first']){
   const inferred=answer[name],expected=meta.audit[name];
   assert.strictEqual(inferred[0],1);
   record[name]=A.compareSigns(inferred,truth);
   record['py_'+name]=A.compareSigns(expected,meta.audit.truth);
   if(lang!=='tha'){
    assert.strictEqual(record[name],record['py_'+name]);
    if(seed===0)assert.deepStrictEqual(inferred,expected);
   }
  }
  if(lang!=='tha')assert.strictEqual(record.l1,384);
  console.log(record);
  results.push(record);
 }
}
assert.strictEqual(results.length,12);
fs.writeFileSync('Jdemo/polar_checks.json',JSON.stringify({results},null,2));
