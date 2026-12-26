/* All arithmetic here uses Number (binary64). No network or external data. */
function affRead(payload) {
  function unpack(s) {
    const raw=atob(s), storage=Uint8Array.from(raw,c=>c.charCodeAt(0));
    const data=new DataView(storage.buffer);
    return Float64Array.from({length:storage.length/4},(_,j)=>data.getFloat32(j*4,true));
  }
  const p={...payload};
  for (const k of ['gain','bias','donor_gain','donor_bias','old','donor','strip']) p[k]=unpack(p[k]);
  p.w=p.gain.map(v=>1/v); p.B=affDot(p.w,p.bias);
  return p;
}
function affDot(a,b) {let s=0; for(let i=0;i<a.length;i++)s+=a[i]*b[i]; return s}
function affNorm(a) {return Math.sqrt(affDot(a,a))}
function affDiff(a,b) {return affNorm(a.map((x,i)=>x-b[i]))}
function affBracket(x,fmt,w) {
  // Symmetric row scale is the smallest binary32 >= max(abs(x))/127.
  const maximum=Math.max(...x.map(Math.abs)),store=new ArrayBuffer(4);
  const bytes=new DataView(store); bytes.setFloat32(0,maximum/127,true);
  if(bytes.getFloat32(0,true)*127<maximum)bytes.setUint32(0,bytes.getUint32(0,true)+1,true);
  const scale=bytes.getFloat32(0,true);
  const a=Array.from(x,(u,i)=>{
    const step=fmt==='int8'?scale:Math.pow(2,Math.max(-24,Math.floor(Math.log2(Math.abs(u)))-10));
    const l=Math.floor(u/step),h=Math.ceil(u/step),v=l*step,z=h*step;
    const dist=(u-v)-(z-u);
    const near=dist<0||dist===0&&l%2===0?v:z;
    return {i,u,lo:w[i]<0?z:v,hi:w[i]<0?v:z,a:Math.abs(w[i])*(z-v),near};
  });
  return {a,scale};
}
function affRound(x,w,B,bracket,mode,r) {
  const edges=bracket.a;
  const nearest=Float64Array.from(edges,e=>e.near);
  if(mode==='nearest')return nearest;
  const initial=mode==='measured'?0:B/r-affDot(x,w);
  const items=edges.slice().sort((a,b)=>b.a-a.a);
  let plus=0,minus=0;
  for(let j=items.length-1;j>=0;j--){
    const e=items[j];e.pos=plus;e.neg=minus;
    plus+=e.p=w[e.i]*(e.u-e.lo);minus+=e.n=w[e.i]*(e.u-e.hi);
  }
  const q=nearest.slice(); let error=initial;
  for(const e of items){
    const dist=t=>Math.max(0,t+e.neg,-t-e.pos);
    const l=dist(error+e.p),h=dist(error+e.n),low=l<h||l===h&&e.near===e.lo;
    q[e.i]=low?e.lo:e.hi;
    error+=low?e.p:e.n;
  }
  if(mode.endsWith('_plain'))return q;
  // Reproduce the sorted-neighbor search and tie order used in NumPy.
  function residual(){return initial+affDot(x.map((s,i)=>s-q[i]),w)}
  for(let step=0;step<3;step++){
    const t=residual(),alternative=q.map((v,i)=>v===edges[i].lo?edges[i].hi:edges[i].lo);
    const v=q.map((s,i)=>(alternative[i]-s)*w[i]);
    let first=-1,second=-1,best=Math.abs(t);
    for(let i=0;i<q.length;i++){
      const d=Math.abs(t-v[i]);
      if(d<best){best=d;first=i}
    }
    const ids=Array.from(q.keys()).sort((i,j)=>v[i]-v[j]);
    for(const i of ids) {
      let low=0,high=ids.length;
      while(low<high) {
        const mid=(low+high)>>>1;
        if(v[ids[mid]]<t-v[i])low=mid+1;else high=mid;
      }
      for(let k=low-2;k<=low+1;k++) {
        const j=ids[Math.min(ids.length-1,Math.max(k,0))];
        if(i===j)continue;
        const d=Math.abs((t-v[i])-v[j]);
        if(d<best){best=d;first=i;second=j}
      }
    }
    if(first<0)break;
    const old=q.slice();q[first]=alternative[first];if(second>=0)q[second]=alternative[second];
    if(Math.abs(residual())>=Math.abs(t)){q.set(old);break}
  }
  return q;
}
function affRewrite(q,w,B,gain,bias,newGain,newBias) {
  const h=affDot(q,w)/B;
  const z=q.map((s,i)=>{
    const a=newGain[i]/gain[i];
    return s*a+(newBias[i]-a*bias[i])*h;
  });
  const n=affNorm(z);return {h,y:z.map(s=>s/n)};
}
function affSearch(q,bank){
  let top=-Infinity,id=-1;
  for(let i=0;i<256;i++){
    const score=affDot(q,bank.subarray(i*384,(i+1)*384));
    if(score>top){top=score;id=i}
  }
  return id;
}
function affTrial(p,index,fmt,mode,edit) {
  const x=p.old.slice(index*384,(index+1)*384);
  const r=p.r[index],target=p[edit],fresh=target.slice((256+index)*384,(257+index)*384);
  const bracket=affBracket(x,fmt,p.w);
  const near=affRound(x,p.w,p.B,bracket,'nearest');
  const q=fmt==='fp32'?x:affRound(x,p.w,p.B,bracket,mode,r);
  const gain=edit==='donor'?p.donor_gain:new Float64Array(384).fill(1);
  const bias=edit==='donor'?p.donor_bias:new Float64Array(384);
  const {h,y}=affRewrite(q,p.w,p.B,p.gain,p.bias,gain,bias);
  let count=0;if(fmt!=='fp32')for(let j=0;j<q.length;j++)count+=q[j]!==near[j];
  return {x,q,near,y,r,h,estimate:1/h,error:Math.abs(1/(h*r)-1),distance:affDiff(y,fresh),count,
          reference:affSearch(fresh,target),neighbor:affSearch(y,target),input:affDiff(q,x),scale:bracket.scale};
}
