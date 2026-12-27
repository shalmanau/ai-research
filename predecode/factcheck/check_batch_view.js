const assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm");
const doc=fs.readFileSync(process.argv[2]||"batch_view.html","utf8");
const fields={};
for(const m of doc.matchAll(/\bid="([^"]+)"/g)){
  assert.ok(!fields[m[1]]);
  fields[m[1]]={textContent:"",innerHTML:"",addEventListener:(name,f)=>fields[m[1]][name]=f};
}
const variants=[...doc.split("<script>")[0].matchAll(/<option value="([^"]+)"/g)].map(m=>m[1]);
assert.deepEqual(variants,["u8","both","fp32"]);
fields.mode.value="u8";
const script=doc.match(/<script>([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fields[k]}});
vm.runInContext(script,context,{timeout:5000});
const d=vm.runInContext("data",context);
const peers=vm.runInContext("peers",context);
const n=d.examples.length;
assert.equal(n,1024);
assert.equal((fields.table.innerHTML.match(/class="row"/g)||[]).length,d.results.length);
for(const t of d.results){
 assert.equal(n-t.correct,t.falsePositive+t.falseNegative);
 assert.ok(fields.table.innerHTML.includes(t.name));
}
for(let i=0;i<n;i++){
 const a=peers(i,0),b=peers(i,1);
 assert.equal(a.length,8);
 assert.equal(b.length,8);
 assert.equal(a[i%8],i);
 assert.equal(b[i%8],i);
 assert.equal(new Set([...a,...b]).size,15);
 assert.ok([...a,...b].every(j=>d.examples[j].width===d.examples[i].width));
}
const sigmoid=x=>1/(1+Math.exp(-x));
const firstId=fields.meta.textContent.split(" · ")[0];
for(const k of variants){
 fields.mode.value=k;
 fields.mode.change();
 assert.equal(fields.meta.textContent.split(" · ")[0],firstId);
 assert.equal((fields.example.innerHTML.match(/<option /g)||[]).length,n);
 const t=d.modes[k];
 let swaps=0,dist=0,hits=[0,0];
 for(const p of d.examples){
  const [a,b]=p[k];
  swaps+=Number((a>=0)!==(b>=0));
  dist+=Math.abs(sigmoid(a)-sigmoid(b));
  hits[0]+=Number((a>=0)===Boolean(p.gold));
  hits[1]+=Number((b>=0)===Boolean(p.gold));
 }
 assert.equal(swaps,t.changed);
 assert.ok(Math.abs(dist/n-t.mae)<1.e-10);
 assert.equal(hits.join(","),t.correct.join(","));
 assert.equal(fields.rate.textContent,swaps+" из "+n);
 assert.equal(fields.correct.textContent,hits.join(" → "));
}
for(const k of variants){
 fields.mode.value=k;
 fields.mode.change();
 for(const j of [0,1,7,8,63,64,127,255,511,1023]){
  fields.example.value=String(j);
  fields.example.change();
  const t=fields.packets.innerHTML;
  assert.equal((t.match(/class="token selected"/g)||[]).length,2);
  assert.equal((t.match(/class="token"/g)||[]).length,14);
  assert.equal(fields.next.disabled,j===n-1);
  assert.equal(fields.prev.disabled,j===0);
  assert.equal(fields.position.textContent,(j+1)+" из "+n);
  for(const name of ["device","table","modeNote","rate","count","correct","mae","meta","packets","explain"]){
   const value=fields[name].textContent||fields[name].innerHTML;
   assert.ok(value.length>0&&!/NaN|undefined|Infinity/.test(value));
  }
 }
 fields.prev.click();
 assert.equal(fields.position.textContent,(n-1)+" из "+n);
 fields.next.click();
 assert.equal(fields.position.textContent,n+" из "+n);
 fields.largest.click();
 assert.equal(fields.position.textContent,"1 из "+n);
 const count=d.examples.filter(t=>{const [a,b]=t[k].map(sigmoid);return Math.max(a,b)>=.9&&Math.min(a,b)<=.1;}).length;
 assert.ok(fields.extreme.textContent.endsWith("— "+count));
}
console.log("Verified",n,"rows and",variants.length,"scenarios with seven changed peers each.");
