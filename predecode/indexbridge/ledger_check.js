/* Validate the embedded calculator and all comparison states without browser calls. */
"use strict";
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync("ledger.html","utf8");
const payload=html.match(/<script type="application\/json" id="payload">([\s\S]*?)<\/script>/)[1];
const program=html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const items={};
for(const [,id] of html.matchAll(/\sid="([a-zA-Z]+)"/g)){
 items[id]={textContent:"",innerHTML:"",value:"",style:{},handlers:{},options:[],
             add(option){this.options.push(option)},addEventListener(key,handler){this.handlers[key]=handler}};
}
items.payload.textContent=payload;items.old.value="mini";items.method.value="principal_4";items.dataset.value="0";
class Option{constructor(name,value){this.name=name;this.value=value}}
const state={atob,Option,document:{getElementById:id=>items[id]},console};
vm.createContext(state);
vm.runInContext(program,state);
assert.equal(items.dataset.options.length,3);
let checked=0;
for(const i of [0,1,2])for(const old of ["mini","e5"])for(const kind of ["projection","lexical_4","principal_4"]){
 items.dataset.value=String(i);items.old.value=old;items.method.value=kind;
 items.method.handlers.change();
 assert.ok(items.results.innerHTML.includes("Оба сервиса"));
 assert.ok(!items.results.innerHTML.includes("NaN"));
 assert.ok(items.chart.innerHTML.includes("svg"));
 for(const [button,sign] of [["won",1],["lost",-1]]){
  items[button].handlers.click();
  const delta=vm.runInContext("contrast(Number(el('which').value)-1)",state);
  assert.ok(delta*sign>0);
 }
 items.next.handlers.click();
 items.which.handlers.change({target:{value:"-1"}});
 assert.equal(items.which.value,"1");
 assert.ok(!items.why.textContent.includes("NaN"));
 checked++;
}
assert.equal(checked,18);
console.log("Passed",checked,"offline comparisons, paired deltas, rank sample and navigation.");
