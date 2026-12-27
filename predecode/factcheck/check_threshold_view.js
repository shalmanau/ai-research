"use strict";
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const doc=fs.readFileSync(process.argv[2]||"threshold_view.html","utf8");
const fields={};
for(const m of doc.matchAll(/\bid="([^"]+)"/g)){
  assert.ok(!fields[m[1]]);
  fields[m[1]]={textContent:"",innerHTML:"",addEventListener:(name,f)=>fields[m[1]][name]=f};
}
fields.mode.value="fpr";
fields.target.value="2";
fields.price.value="5";
const script=doc.match(/<script>([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fields[k]}});
vm.runInContext(script,context,{timeout:5000});
const d=vm.runInContext("d",context);
const calc=vm.runInContext("calculate",context);
const modes=["u8","pair"];
assert.equal(d.f.length,1024);
assert.equal(d.h.length,1024);
assert.equal(d.i.length,296);
for(const policy of ["default","accuracy","fpr"]){
 const stats=calc(policy,2);
 for(let i=0;i<2;i++){
  const m=modes[i],r=stats[i],p=d.rules[m][policy],a=r.h,w=r.w;
  assert.equal(p.threshold,r.t);
  assert.equal(p.correct,r.f.correct);
  assert.equal(p.false_positive,r.f.fp);
  assert.equal(p.false_negative,r.f.fn);
  assert.equal([a.correct,a.fp,a.fn].join(","),d.fixed[m][policy].join(","));
  assert.equal([w.issued,w.correct,w.bad].join(","),d.wiki[m][policy].join(","));
 }
 fields.mode.value=policy;
 fields.mode.change();
 assert.equal(fields.target.disabled,policy!=="fpr");
}
for(let step=0;step<=30;step++){
 const target=step/2;
 const stats=calc("fpr",target);
 for(let i=0;i<2;i++){
  const rule=stats[i];
  const budget=Math.floor(495*target/100);
  assert.ok(rule.f.fp<=budget);
  const below=d.f.filter(r=>r[i+1]<rule.t);
  if(below.length){
   const next=Math.max(...below.map(r=>r[i+1]));
   assert.ok(d.f.filter(r=>!r[0]&&r[i+1]>=next).length>budget);
  }
  assert.equal(rule.w.issued,rule.w.bad+rule.w.correct+rule.w.wrong);
  assert.equal(rule.h.correct+rule.h.fp+rule.h.fn,1024);
 }
 fields.target.value=target;
 fields.target.input();
 for(const price of [1,2,5,11,21,24,25]){
  fields.price.value=price;
  fields.price.input();
  const losses=stats.map(v=>v.h.fn+price*v.h.fp);
  assert.ok(losses.every(x=>fields.loss.textContent.includes(String(x))));
  for(const name of ["thresholds","answers","wiki","loss","changes","explain","guide","chosen","ratio"]){
   const value=fields[name].textContent||fields[name].innerHTML;
   assert.ok(value.length>0&&!/NaN|undefined|Infinity/.test(value));
  }
 }
}
console.log("Verified F-derived thresholds, all H and I prespecified transfers, 31 FPR limits and 7 cost settings.");
