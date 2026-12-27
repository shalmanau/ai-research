"use strict";
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const doc=fs.readFileSync(process.argv[2]||"channel_view.html","utf8");
const fields={};
for(const m of doc.matchAll(/\bid="([^"]+)"/g)){
  assert.ok(!fields[m[1]]);
  fields[m[1]]={textContent:"",innerHTML:"",addEventListener:(name,f)=>fields[m[1]][name]=f};
}
Object.assign(fields.method,{value:"one"});
Object.assign(fields.policy,{value:"default"});
Object.assign(fields.filter,{value:"newyes"});
const script=doc.match(/<script>([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fields[k]}});
vm.runInContext(script,context,{timeout:5000});
const v=key=>vm.runInContext(key,context);
const d=v("d");
assert.equal(d.rows.length,1024);
assert.equal(Object.keys(d.maxima).length,2);
assert.deepEqual(Object.values(d.maxima).map(r=>r[0][0]),[573,1427]);
assert.ok(fields.peaks.innerHTML.includes("573")&&fields.peaks.innerHTML.includes("1427"));
let runs=0;
for(const method of d.methods.slice(1)){
 fields.method.value=method;
 fields.method.change();
 for(const policy of ["default","accuracy","fpr"]){
  fields.policy.value=policy;
  fields.policy.change();
  const s=v("state");
  const limited=["control","eight"].includes(method);
  assert.equal(fields.policy.disabled,limited);
  assert.equal(s.policy,limited?"default":policy);
  if(limited&&policy!=="default")continue;
  runs++;
  if(policy==="default"){
   assert.equal(d.fixed[method].join(","),[s.correct,s.fp,s.fn].join(","));
   assert.equal(d.fixed.u8.join(","),[s.base,s.basefp,s.basefn].join(","));
  }
  if(!limited){
   const row=d.transfer.find(r=>r.policy===policy&&r.mode===method);
   assert.equal(s.correct,+row.correct);
   assert.equal(s.fp,+row.false_positive);
   assert.equal(s.fn,+row.false_negative);
   assert.equal(s.new,+row.new_errors);
   assert.equal(s.newyes,+row.new_false_positive);
   assert.equal(s.fix,+row.fixed);
  }
  assert.equal(s.correct+s.fp+s.fn,1024);
  assert.equal(s.base+s.basefp+s.basefn,1024);
  assert.equal(s.base+s.fix-s.new,s.correct);
  const filters={newyes:s.newyes,newno:s.new-s.newyes,fix:s.fix,miss:s.miss,both:s.both,all:s.n};
  for(const [filter,n] of Object.entries(filters)){
   fields.filter.value=filter;
   fields.filter.change();
   assert.equal(v("shown.length"),n);
   assert.equal(fields.prev.disabled,true);
   assert.equal(fields.next.disabled,n<=1);
   assert.equal((fields.map.innerHTML.match(/<i /g)||[]).length,1024);
   assert.equal((fields.map.innerHTML.match(/ selected/g)||[]).length,Number(n>0));
   if(n>0)assert.ok(fields.detail.innerHTML.includes("QNLI "+v("shown[0].id")));
   fields.next.click();
   assert.equal(v("pos"),Number(n>1));
   fields.prev.click();
   assert.equal(v("pos"),0);
   if(n>1){
    v("pos=shown.length-1;show()");
    assert.equal(fields.next.disabled,true);
    assert.ok(fields.detail.innerHTML.includes("QNLI "+v("shown[pos].id")));
   }
   for(const name of ["guide","summary","impact","legend","count","detail","peaks"]){
    const val=fields[name].innerHTML+fields[name].textContent;
    assert.ok(val.length&&!/NaN|undefined|Infinity/.test(val));
   }
  }
 }
}
assert.equal(runs,8);
console.log("Verified K graph, projection, controls, 8 settings and 48 filter selections.");
