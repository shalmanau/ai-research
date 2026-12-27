const assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm");
const doc=fs.readFileSync(process.argv[2]||"multi_view.html","utf8");
const fields={};
for(const m of doc.matchAll(/\bid="([^"]+)"/g)){
  assert.ok(!fields[m[1]]);
  fields[m[1]]={textContent:"",innerHTML:"",addEventListener:(name,f)=>fields[m[1]][name]=f};
}
const variants=[...doc.split("<script>")[0].matchAll(/<option value="([^"]+)"/g)].map(m=>m[1]);
assert.deepEqual(variants,["s8","precision","u8","fp32"]);
fields.mode.value="s8";
const script=doc.match(/<script>([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fields[k]}});
vm.runInContext(script,context,{timeout:3000});
const models=vm.runInContext("data.models",context);
const rte=vm.runInContext("data.rte",context);
assert.ok(models.length>=1);
for(const k of variants){
 fields.mode.value=k;
 fields.mode.change();
 const pair=rte[k];
 assert.equal(fields.opposite.textContent,pair.disagree+" из 277");
 assert.equal(fields.bothWrong.textContent,pair.both_wrong+" из 277");
 assert.equal(fields.miniYes.textContent,pair.minilm_yes+" из 277");
 assert.equal(fields.debYes.textContent,pair.deberta_yes+" из 277");
 assert.ok(fields.rteNote.textContent.includes(pair.opposed_extremes+" случаях"));
 const table=fields.table.innerHTML;
 assert.equal((table.match(/class="row"/g)||[]).length,models.length);
 for(const m of models){
  assert.ok(table.includes(m.name));
  const style="width:"+(100*m.modes[k].changed/m.n)+"%";
  const values=[...table.matchAll(/width:([\d.e+-]+)%/g)].map(t=>Number(t[1]));
  assert.ok(values.some(x=>Math.abs(x-100*m.modes[k].changed/m.n)<1e-10),style);
  fields.subject.value=m.key;
  fields.subject.change();
  assert.equal(fields.alarm.textContent,m.probe.alert?"Есть сигнал":"Сигнала нет");
  assert.ok(fields.probe.textContent.includes(m.probe.flips+" из 32"));
  assert.ok(fields.quality.textContent.includes(m.modes.s8.correct+" → "+m.modes.precision.correct));
  for(const name of ["device","table","modeNote","gain","ci","quality","resolution","alarm","probe","other","cost"]){
   const t=fields[name].textContent||fields[name].innerHTML;
   assert.ok(t.length>0&&!/NaN|undefined|Infinity/.test(t));
  }
 }
}
console.log("Verified",models.length,"short runs across",variants.length,"execution settings.");
