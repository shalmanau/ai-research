/* Run the very same WASM/JS implementation against the real public checkpoint with Node.js. */
'use strict';
const fs=require('node:fs'),path=require('node:path');
const local=name=>path.join(__dirname,name);
const runtime=(new Function(fs.readFileSync(local('codec.js'),'utf8')+'\n'+fs.readFileSync(local('decoder.js'),'utf8')+
  '\nreturn {Decoder455,ranking};'))();
const spec=JSON.parse(fs.readFileSync(local('spec.json')));
const root=process.argv[2]||'cache/native/LoopLM-Llama3Arch-2x10-Muon';
function view(name){
  const filename=path.join(root,name),fd=fs.openSync(filename,'r'),size=fs.fstatSync(fd).size;
  return {size,read(offset,count){
    if(offset<0||count<0||offset+count>size)throw Error('Range error');
    const buf=new Uint8Array(count);
    if(fs.readSync(fd,buf,0,count,offset)!==count)throw Error('I/O');
    return buf;
  }};
}
(async()=>{
  fs.mkdirSync('cache/original/js',{recursive:true});
  const net=new runtime.Decoder455(spec);
  console.time('verified all chunks');await net.load(view('model.safetensors'),view('tokenizer.json'));console.timeEnd('verified all chunks');
  const pulses=['10','8','12','beta3@8','beta-3@12','lead@8','wait1'];
  const data=JSON.parse(fs.readFileSync(local('observations.json'))); const texts=[0,12,22].map(i=>data.sentences[i].prompt);
  for(let i=0;i<texts.length;i++){
    console.time('prompt '+i);
    const p=await net.trace(texts[i]);
    console.log('ids',p.ids,'bend',p.bend.map(v=>v.toFixed(2)));
    const ys=[p.z[10],p.z[8],p.z[12],net.changed(p,8,'faster'),net.changed(p,12,'slower'),
              net.changed(p,8,'lead'),net.changed(p,12,'wait')].map(y=>net.exit(y));
    const a=await net.unembed(ys);
    for(let j=0;j<a.length;++j){
      const label=pulses[j],prefix='cache/original/js/'+i+'-'+label;
      const top=runtime.ranking(a[j]).tops[0];
      console.log(i,label,top,JSON.stringify(net.tokenizer.decode([top[0]])));
      fs.writeFileSync(prefix+'.bin',Buffer.from(a[j].buffer));
      fs.writeFileSync(prefix+'.hidden',Buffer.from(ys[j].buffer));
    }
    console.timeEnd('prompt '+i);
  }
})().catch(err=>{console.error(err);process.exitCode=1;});
