/* Node cross-check of the packed model. No browser APIs beyond those shared with a worker. */
'use strict';
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib');
globalThis.crypto??=require('node:crypto').webcrypto;
const home=__dirname,src=(k)=>fs.readFileSync(path.join(home,k),'utf8');
const models=new Function(src('../original/decoder.js')+'\n'+src('small.js')+'\nreturn {Joint,asBF16};')();
const cache=path.join(home,'../../cache/weight');
const spec=JSON.parse(src('weights.json')),records=JSON.parse(src('recordings.json'));
const buf=(k)=>fs.readFileSync(path.join(cache,k));
function npy(k){
  const u=buf(k),offset=u.readUInt16LE(8)+10;
  if(u[6]!==1||!u.toString('ascii',10,offset).includes("'<f4'"))throw Error('npy type mismatch');
  return new Float32Array(u.buffer.slice(u.byteOffset+offset,u.byteOffset+u.length));
}
function error(h,v){
  let E=0,Z=0,m=0;if(h.length!==v.length)throw Error('shape');
  for(let i=0;i<v.length;i++){
    const d=Math.abs(h[i]-v[i]);E+=d*d;Z+=v[i]*v[i];m=Math.max(m,d);
  }
  return [Math.sqrt(E/Z),m];
}
(async()=>{
  const joint=new models.Joint(spec);
  await joint.init();
  for(let i=0;i<spec.parts.length;i++){
    const b=zlib.inflateSync(buf('piece-'+String(i).padStart(2,'0')+'.deflate'));
    await joint.receive(i,b);
  }
  joint.finish();
  const ids=[0,3,12,22];
  const output=['prompt,setting,weight,step,logits,rel_logits,max_logits,rel_hidden,max_hidden,max_absgate,angle_error,decision'];
  let hits=0,count=0;
  for(const mode of [1,2,3,0]){
    const ref={};
    for(const k of [8,10])ref[k]=[npy('full-'+mode+'-'+k+'.npy'),npy('out-'+mode+'-'+k+'.npy')];
    for(let i=0;i<ids.length;i++){
      const n=ids[i],s=records.prompts[n],rule=s.rows[mode];
      const start=performance.now();
      const f=joint.run(s.ids,rule.weight,spec.outputs,true);
      if(joint.map.getUint16(joint.focus,true)!==0x3efe)throw Error('failed to undo');
      if(f.weight!==rule.weight)throw Error('rounding');
      const eg=error(f.gate,rule.gate)[1],ea=error(f.angle,rule.angle)[1];
      for(let k=6;k<=12;k++){
        if(f.top[k][0][0]===rule.top[k][0][0])hits++;
        count++;
        if(k!==8&&k!==10)continue;
        const [L,H]=ref[k];
        const l=Float32Array.from(spec.outputs,v=>L[i*128256+v]),h=H.slice(i*1536,(i+1)*1536);
        const err0=error(f.debug[k].scores,l),err1=error(f.debug[k].final,h);
        output.push([n,mode,f.weight,k,spec.outputs.length,...err0,...err1,eg,ea,f.top[k][0][0]].join(','));
        if(!(err0[0]<.0002&&err1[0]<.0002&&eg<.03&&ea<.02))throw Error('divergence '+output.at(-1));
      }
      console.log('setting',mode,'prompt',n,'ms',Math.round(performance.now()-start),'decisions',hits,count);
      fs.writeFileSync(path.join(home,'../../results/weight-numeric.csv'),output.join('\n')+'\n');
    }
  }
  if(hits!==count)throw Error('top decision mismatch');
  for(const v of [-40.1,-24.12,-.125,.49609375,12.0625,16.0625]){
    const a=models.asBF16(v);
    if(models.asBF16(a.value).code!==a.code)throw Error('BF16 consistency');
  }
  console.log('verified small decoder',hits,'/',count);
})().catch(err=>{console.error(err);process.exitCode=1;});
