/* Offline, single-process checks of the static reviewer and optional full benchmark parity. */
const assert=require("node:assert/strict");
const fs=require("node:fs"), vm=require("node:vm"), zlib=require("node:zlib");
const markup=fs.readFileSync("listing_tool.html","utf8");
const source=id=>markup.match(new RegExp('<script id="'+id+'">([\\s\\S]*?)</script>'))[1];
const elements=Object.create(null);
const make=()=>({
 value:"", children:[], hidden:false, textContent:"",actions:{},
 addEventListener(event,action){this.actions[event]=action},
 appendChild(item){this.children.push(item)},replaceChildren(){this.children=[]}
});
for(const match of markup.matchAll(/\bid="([^"]+)"/g)){
 assert.ok(!elements[match[1]]);
 elements[match[1]]=make();
}
const context=vm.createContext({document:{getElementById:key=>elements[key],createElement:make}});
for(const id of ["core","ui"])vm.runInContext(source(id),context,{timeout:3000});
const api=context.ListingCheck;
assert.equal(elements.list.children.length,3);
for(const [mode,count] of [["missing",2],["unmentioned",1],["all",3]]){
 elements.mode.value=mode;
 elements.mode.actions.change();
 assert.equal(elements.list.children.length,count);
}
elements["attr-wifi"].value="-1";
elements["attr-wifi"].actions.change();
assert.equal(elements.list.children.length,2);
elements["attr-valet"].value="1";
elements["attr-valet"].actions.change();
assert.equal(elements["attr-parking"].disabled,true);
assert.equal(elements["attr-parking"].value,"1");
elements.clear.actions.click();
assert.equal(elements.list.children.length,0);
elements.description.value="No Wi-Fi.\nWi-Fi availability is not specified.\nReservations are available.";
elements.description.actions.input();
assert.equal(elements.list.children.length,2);
elements.example.actions.click();
assert.equal(elements.list.children.length,3);
console.log("Demo, edits, reset and filters verified");
if(process.argv.includes("--cases")){
 const raw=zlib.gunzipSync(fs.readFileSync("cache/browser_cases.jsonl.gz")).toString("utf8").trim().split("\n");
 let n=0,mismatch=0,missing=0,unmentioned=0;
 for(const line of raw){
  const item=JSON.parse(line);
  const states=api.statuses(item.attributes);
  const topics=api.mentions(item.review);
  for(const [text,expected] of item.rows){
   const flags=api.reviewLine(text,states,topics,"all");
   const actual=flags.map(z=>[z.kind,z.claim,z.field,z.covered]).sort((a,b)=>a[0]<b[0]?-1:a[0]>b[0]?1:0);
   if(JSON.stringify(actual)!==JSON.stringify(expected)){
    mismatch++;
    if(mismatch<6)console.log("Mismatch at",n,expected,actual);
   }
   if(api.reviewLine(text,states,topics,"missing").length)missing++;
   if(api.reviewLine(text,states,topics,"unmentioned").length)unmentioned++;
   n++;
  }
 }
 console.log("Public test with original sentence boundaries", {n,mismatch,missing,unmentioned});
 assert.equal(n,8227);
 assert.equal(mismatch,0);
 assert.equal(missing,307);
 assert.equal(unmentioned,210);
}
