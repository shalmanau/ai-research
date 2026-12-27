'use strict';
const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const html=fs.readFileSync('phase_exp.html','utf8');
assert(!/(?:https?:|<img|<link|script src|fetch\()/.test(html));
const fields=new Map();
for(const m of html.matchAll(/\bid="([^"]+)"/g)){
  assert(!fields.has(m[1]));
  fields.set(m[1],{value:'100',style:{},addEventListener(name,fn){this[name]=fn;},querySelector(){return {focus(){}};}});
}
function item(id){assert(fields.has(id));return fields.get(id);}
const context=vm.createContext({document:{getElementById:item}});
vm.runInContext(html.split('<script>')[1].split('</script>')[0]+';this.dump=()=>({seed,state,selected});',context);
let tests=0,labels=0,sets=0;
for(let i=0;i<64;i++){
 for(let pct=5;pct<=100;pct++){
  let {rows,count,top,e,ordinary}=context.game(997*i+7,pct);
  let trueCount=Array(12).fill(0);
  for(let a=0;a<6;a++)for(let b=6;b<12;b++){
    let scores=e.map((v,r)=>((r<6?100:0)+(r===b?pct:0)-(r===a?pct:0))/v);
    let gold=scores.indexOf(Math.max(...scores));
    assert.equal(rows[a][b-6],gold);trueCount[gold]++;labels++;
  }
  assert.deepEqual(Array.from(count),trueCount);
  let max=0;
  for(let a=0;a<12;a++)for(let b=0;b<a;b++){
    max=Math.max(max,count[a]+count[b]);sets++;
  }
  assert.equal(count[top[0]]+count[top[1]],max);
  assert(ordinary.every(i=>i<6));
  const l=context.limits(pct/50);assert(l[0]<=l[1]&&l[1]<=1);
  tests++;
 }
}
assert.equal(item('score').textContent,'24 / 36');
item('opt').click();
assert.equal(item('score').textContent,item('top').textContent);
item('choices').click({target:{closest(){return {dataset:{idx:'11'}};}}});
assert(context.dump().selected.includes(11));
item('c').value='67';item('c').input();
assert.equal(item('cval').textContent,'1,34');
item('reroll').click();
assert.notEqual(context.dump().seed,7);
item('original').click();
assert.deepEqual(context.dump().selected,context.dump().state.ordinary);
console.log({tests,labels,sets});
