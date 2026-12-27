'use strict';
const fs=require('fs');
const vm=require('vm');
const assert=require('node:assert/strict');
const html=fs.readFileSync('boost.html','utf8');
assert(!/(?:https?:|<img|<link|script src|fetch\()/.test(html));
const fields=new Map();
for(const m of html.matchAll(/\bid="([^"]+)"/g)){
  assert(!fields.has(m[1]));
  fields.set(m[1],{value:'',addEventListener(name,fn){this[name]=fn;}});
}
function item(id){assert(fields.has(id));return fields.get(id)}
item('profile').value='skew';item('alpha').value='35';item('budget').value='3';
const context=vm.createContext({document:{getElementById:item}});
vm.runInContext(html.split('<script>')[1].split('</script>')[0],context);
assert.equal(item('regular').textContent,'6 из 8');
assert.equal(item('residual').textContent,'8 из 8');
let tested=0,costs=0;
for(let seed=20;seed<24;seed++){
 for(const profile of ['skew','flat','spike']){
  item('profile').value=profile;
  for(let k=1;k<=7;k++){
   item('budget').value=k;
   let before='';
   for(let a=0;a<=100;a++){
    item('alpha').value=a;item('alpha').input();
    assert.equal(item('residual').textContent,item('maximum').textContent);
    assert(Number(item('regular').textContent[0])<=Number(item('maximum').textContent[0]));
    assert.equal(item('rows').innerHTML.split('<tr>').length,9);
    if(before)assert.equal(before,item('smart').innerHTML);
    before=item('smart').innerHTML;
    costs+=Number(item('exhaustive').textContent.match(/проверено (\d+)/)[1]);
    tested++;
   }
  }
 }
 item('another').click();
}
console.log({tested,costs});
