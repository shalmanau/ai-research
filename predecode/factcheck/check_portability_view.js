const assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm");
const doc=fs.readFileSync(process.argv[2]||"portability_view.html","utf8");
const fields={};
for(const m of doc.matchAll(/\bid="([^"]+)"/g)){
  assert.ok(!fields[m[1]]);
  fields[m[1]]={textContent:"",innerHTML:"",addEventListener:(name,f)=>fields[m[1]][name]=f};
}
const variants=[...doc.matchAll(/<option value="([^"]+)"/g)].map(m=>m[1]);
assert.deepEqual(variants,["s8","precision","u8","fp32"]);
fields.variant.value=variants[0];
const script=doc.match(/<script>([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fields[k]}});
vm.runInContext(script,context,{timeout:3000});
for(const k of variants){
 fields.variant.value=k;
 fields.variant.change();
 const expected=vm.runInContext("data.variants."+k+".flipped",context);
 assert.equal(fields.flips.textContent,expected+" / 277");
 const read=id=>Number(fields[id].textContent);
 assert.equal(read("lost")+read("gained"),expected);
 assert.equal(["lost","gained","both","neither"].reduce((n,id)=>n+read(id),0),277);
 for(const checked of [false,true]){
  fields["changed-only"].checked=checked;
  fields["changed-only"].change();
  const plot=fields.plot.innerHTML;
  assert.equal((plot.match(/<circle/g)||[]).length,277);
  for(const key of ["mae","correct","false","flips","table-note","variant-note","first","second","plot"]){
    const t=fields[key].textContent||fields[key].innerHTML;
    assert.ok(t.length>0&&!/NaN|undefined|Infinity/.test(t));
  }
  assert.equal((fields.ranked.innerHTML.match(/<tr/g)||[]).length,checked?Math.min(8,expected):8);
 }
}
console.log("Verified 4 variants × 2 selection modes, 277 pairs each.");
