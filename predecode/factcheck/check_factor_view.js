"use strict";
const fs=require("node:fs"),vm=require("node:vm"),zlib=require("node:zlib"),assert=require("node:assert/strict");
const doc=fs.readFileSync("factor_view.html","utf8");
const fields={};
for(const m of doc.matchAll(/\bid="([^"]+)"/g)){
  assert.ok(!fields[m[1]]);
  fields[m[1]]={textContent:"",innerHTML:"",addEventListener:(name,f)=>fields[m[1]][name]=f};
}
fields.metric.value="acc";fields.pack.value="both";fields.subset.value="-1";
const script=doc.match(/<script>([\s\S]*?)<\/script>/)[1];
const context=vm.createContext({document:{getElementById:k=>fields[k]}});
vm.runInContext(script,context,{timeout:5000});
const v=key=>vm.runInContext(key,context);
const d=v("d");
assert.equal(d.blocks.length,16);
assert.ok(fields.interval.textContent.includes("от +12,01 до +15,87 п.п. и от −0,39 до +1,42 п.п."));
assert.equal(d.modes.join(","),"narrow_keep,narrow_drop,wide_keep,wide_drop,u8,pair");
assert.ok(fields.timing.textContent.includes("1,0012"));
const raw=zlib.gunzipSync(fs.readFileSync("factor_results/scores.tsv.gz")).toString().trim().split("\n");
const cols=raw.shift().split("\t");
const rows=raw.map(r=>Object.fromEntries(r.split("\t").map((x,i)=>[cols[i],+x])));
let count=0;
for(let block=-1;block<16;block++){
  const group=rows.filter(r=>block<0||r.block===block);
  assert.equal(group.length,block<0?1024:64);
  for(const metric of ["acc","fp","fn","flip"]){
    for(const pack of (metric==="flip"?["both"]:["a","b","both"])){
      fields.metric.value=metric;
      fields.pack.value=pack;
      fields.subset.value=String(block);
      fields.subset.change();
      const s=v("result");
      assert.equal(fields.pack.disabled,metric==="flip");
      const used=group.filter(r=>metric==="fp"?!r.positive:metric==="fn"?r.positive:true);
      assert.equal(s.n,used.length);
      d.modes.forEach((name,j)=>{
        const tally=used.reduce((t,r)=>{
          const a=Number(r[name+"_A"]>=0),b=Number(r[name+"_B"]>=0);
          if(metric==="flip")return t+Number(a!==b);
          const hit=x=>Number((x===r.positive)===(metric==="acc"));
          return t+(pack==="a"?hit(a):pack==="b"?hit(b):(hit(a)+hit(b))/2);
        },0);
        assert.equal(s.vals[j].count,tally);
        assert.equal(s.vals[j].rate,100*tally/used.length);
      });
      for(const field of ["matrix","title","controls","scale","signal","scope","interval"]){
        const val=fields[field].innerHTML+fields[field].textContent;
        assert.ok(val&&!/NaN|undefined|Infinity/.test(val));
      }
      assert.equal((fields.matrix.innerHTML.match(/class="big"/g)||[]).length,4);
      count++;
    }
  }
}
assert.equal(count,170);
console.log("Verified",count,"M view selections against raw signed logits across six modes.");
