/** Node checks for the exact embedded computation in block_gap.html, no network. */
'use strict';
const fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('block_gap.html','utf8');
const parts=[...source.matchAll(/<script id="([^"]+)">([\s\S]*?)<\/script>/g)];
if(parts.length!==2)throw Error('script count');
const cells={};
const ctx=vm.createContext({console, Blob,URL,document:{
 getElementById(id){if(!cells[id])cells[id]={id};return cells[id]},
 addEventListener(){}}
});
for(const p of parts)vm.runInContext(p[2],ctx);
const checks=vm.runInContext(`
(()=>{
 const checks={bytes:tape.length,classes:classes.length,all_windows:0,critical_samples:0,manual:0};
 for(let index=0;index<classes.length;index++){
  const k=index+11,w=k-5,L=1<<w,base=1<<k,span=3*L+w-1,s=classes[index];
  const marked=new Uint8Array(6*L);
  for(let p=0;p<2;p++){
   let word=0;
   for(let j=0;j<span;j++){
    const b=base+2*(p*span+j);
    invariant(Number(s[(p+j)%6])===bit(b));
    word=((word<<1)|bit(b+1))&(L-1);
    if(j+1<w)continue;
    const i=j+1-w,slot=((p+i)%6)*L+word;
    invariant(!marked[slot]);marked[slot]=1;
    checks.all_windows++;
    if(i===0 || i===1 || i===L-1 || i===3*L-1){
     const seq=Array.from(read(base+2*(p*span+i),2*w),Number);
     const fixed=locate(seq);
     invariant(seq.join('')===read(fixed,2*w));
     let past=[],errors=0;
     for(let q=0;q<seq.length;q++){
      const forecast=(q<12 || q%2===1)?1-seq[q]:seq[q];
      const next=play(past,forecast);
      invariant(next===seq[q]);
      errors+=Number(next!==forecast);
      past.push(next)
     }
     invariant(inspect(past).done && errors===k+1);
     checks.critical_samples++
    }
   }
  }
  invariant(marked.every(a=>a===1))
 }
 for(let mode=0;mode<5;mode++){
  $('reset').onclick();
  while(!inspect(y).done){
   const f=[0,1,y.length%2,majority(),Number(!y[y.length-1])][mode];
   $(f?'one':'zero').onclick();
  }
  invariant(!$('proof').hidden && $('reply').textContent===$('actual').textContent);
  checks.manual++
 }
 $('reset').onclick();$('auto').onclick();
 invariant(g.length===2*(inspect(y).k-5));
 invariant(Number($('wrong').textContent)===inspect(y).k+1);
 checks.automatic={k:inspect(y).k,offset:locate(y),errors:Number($('wrong').textContent),
  displayed:y.length,verified:$('reply').textContent===$('actual').textContent};
 invariant(checks.automatic.verified);
 return checks
})()
`,ctx);
console.log(checks);
fs.writeFileSync('block_gap_demo.json',JSON.stringify(checks,null,2)+'\n');
