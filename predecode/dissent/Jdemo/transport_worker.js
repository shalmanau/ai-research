// The generated worker prepends the numerical routines from engine.js.
// The sender's only inputs are two correlation matrices and a codec.
// The receiver runs in a separate worker and gets serialized payloads only.
function roundEven(x){
 const n=Math.floor(x),f=x-n;
 return f>.5 || (f===.5 && (n&1)) ? n+1 : n;
}
function asHalf(value){
 if(!Number.isFinite(value)||Math.abs(value)>65504)throw Error('Число вне диапазона F16');
 const a=Math.abs(value),sign=value<0||Object.is(value,-0)?32768:0;
 if(a<2**-14)return sign+roundEven(a*2**24);
 const e=Math.floor(Math.log2(a));
 return sign+(e+14)*1024+roundEven(a*2**(10-e));
}
function fromHalf(x){
 const exp=(x>>10)&31,f=x&1023;
 return (x&32768?-1:1)*(exp?(1024+f)*2**(exp-25):f*2**-24);
}
function factor(K){
 const L=new Float64Array(NN);
 for(let i=0;i<N;i++)for(let j=0;j<=i;j++){
  const a=i*N,b=j*N;
  let v=K[a+j]+(i===j?1e-6:0);
  for(let k=0;k<j;k++)v-=L[a+k]*L[b+k];
  if(i===j&&!(v>0))throw Error('Ошибка разложения Холецкого');
  L[a+j]=i===j?Math.sqrt(v):v/L[b+j];
 }
 return L;
}
function expected(codec){
 return {f32:295680,f16:147840,chol16:147840,chol_mu8:74306}[codec];
}
function pack(K,codec){
 const bytes=new Uint8Array(expected(codec)),view=new DataView(bytes.buffer);
 const Z=codec.startsWith('chol')?factor(K):K;
 let p=0;
 const half=v=>{view.setUint16(p,asHalf(v),true);p+=2;};
 if(codec==='chol_mu8'){
  let scale=0;
  for(let i=0;i<N;i++)for(let j=0;j<i;j++)scale=Math.max(scale,Math.abs(Z[i*N+j]));
  half(scale);scale=fromHalf(view.getUint16(0,true));
  for(let i=0;i<N;i++)for(let j=0;j<i;j++){
   const x=Z[i*N+j],u=Math.min(1,Math.abs(x)/scale);
   view.setInt8(p++,Math.sign(x)*roundEven(127*Math.log1p(31*u)/Math.log(32)));
  }
  for(let i=0;i<N;i++)half(Z[i*N+i]);
 }else{
  for(let i=0;i<N;i++)for(let j=0;j<=i;j++){
   const x=Z[i*N+j];
   if(codec==='f32'){view.setFloat32(p,x,true);p+=4;}else half(x);
  }
 }
 if(p!==bytes.length)throw Error('Неверная длина посылки');
 return bytes;
}
function unpack(bytes,codec){
 if(bytes.length!==expected(codec))throw Error('Формат посылки не совпал');
 const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),L=new Float64Array(NN);
 let p=0;
 const half=()=>{const v=fromHalf(view.getUint16(p,true));p+=2;return v;};
 if(codec==='chol_mu8'){
  const scale=half();
  for(let i=0;i<N;i++)for(let j=0;j<i;j++){
   const u=view.getInt8(p++)/127;
   L[i*N+j]=Math.sign(u)*scale*Math.expm1(Math.abs(u)*Math.log(32))/31;
  }
  for(let i=0;i<N;i++)L[i*N+i]=half();
 }else for(let i=0;i<N;i++)for(let j=0;j<=i;j++){
  let x;
  if(codec==='f32'){x=view.getFloat32(p,true);p+=4;}else x=half();
  L[i*N+j]=L[j*N+i]=x;
 }
 if(p!==bytes.length)throw Error('Декодирование неполно');
 if(!codec.startsWith('chol'))return new Float32Array(L);
 const R=new Float64Array(NN),d=new Float64Array(N);
 for(let i=0;i<N;i++){
  for(let j=0;j<=i;j++){
   let x=0;
   for(let k=0;k<=j;k++)x+=L[i*N+k]*L[j*N+k];
   R[i*N+j]=x;
  }
  d[i]=Math.sqrt(R[i*N+i]-1e-6);
 }
 const M=new Float32Array(NN);
 for(let i=0;i<N;i++){
  for(let j=0;j<i;j++)M[i*N+j]=M[j*N+i]=R[i*N+j]/d[i]/d[j];
  M[i*N+i]=1;
 }
 return M;
}
function encodePair({K,H,codec}){
 const left=pack(K,codec),right=pack(H,codec);
 const M=unpack(right,codec);
 let rel=0,norm=0;
 for(let k=0;k<NN;k++){rel+=(M[k]-H[k])**2;norm+=H[k]**2;}
 return {left,right,relative:Math.sqrt(rel/norm)};
}
function descriptors(U){
 return [1,2].map(t=>{
  const r=Float64Array.from(U[t],(x,i)=>Math.abs(x)/Math.max(1.e-6,Math.abs(U[0][i])));
  const a=r.reduce((s,x)=>s+x,0)/N;
  const v=Math.max(1.e-8,Math.sqrt(r.reduce((s,x)=>s+(x-a)**2,0)/N));
  return Float32Array.from(r,x=>Math.min(4,Math.max(-4,(x-a)/v)));
 });
}
// Equivalent to moment_order.orient for a three-dimensional subspace.
// First determine the most uniform axis. Then align the remaining 2D
// plane using the fourth moments, solved analytically for a symmetric 2x2.
function orientedBasis(U){
 const a=U.map(v=>v.reduce((s,x)=>s+x,0)),n=Math.hypot(...a);
 if(n<1e-10)throw Error('Не определяется первое направление');
 for(let i=0;i<3;i++)a[i]/=n;
 let k=0;
 for(let i=1;i<3;i++)if(Math.abs(a[i])<Math.abs(a[k]))k=i;
 const b=a.map((x,i)=>((i===k?1:0)-x*a[k])/Math.sqrt(1-a[k]**2));
 const c=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
 const axis=v=>Float64Array.from(U[0],(w,j)=>v[0]*w+v[1]*U[1][j]+v[2]*U[2][j]);
 const first=axis(a),x=axis(b),y=axis(c);
 let xx=0,yy=0,xy=0;
 for(let i=0;i<N;i++){
  const r=x[i]**2+y[i]**2;
  xx+=r*x[i]**2;yy+=r*y[i]**2;xy+=r*x[i]*y[i];
 }
 const phi=.5*Math.atan2(2*xy,xx-yy);
 const lo=Float64Array.from(x,(u,i)=>-Math.sin(phi)*u+Math.cos(phi)*y[i]);
 const hi=Float64Array.from(x,(u,i)=> Math.cos(phi)*u+Math.sin(phi)*y[i]);
 return [first,lo,hi];
}
function solveWire({left,right,codec,mix,receiver,normal,wasm},notify){
 init(wasm);
 const K=alloc(NN),H=alloc(NN);
 K.set(unpack(left,codec));H.set(unpack(right,codec));
 const a=bottomVectors(K),b=bottomVectors(H);
 const residual=Math.max(a.residual,b.residual);
 if(mix){
  // The same fixed random gathering for q2 and q3, unrelated to the
  // feature order. Keep the denominator, both graphs and q1 unchanged.
  let seed=87314593;
  const idx=Array.from({length:N},(_,i)=>i);
  for(let i=N-1;i>0;i--){
   seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;
   const j=(seed>>>0)%(i+1);
   [idx[i],idx[j]]=[idx[j],idx[i]];
  }
  for(const t of [1,2])b.U[t]=Float64Array.from(idx,i=>b.U[t][i]);
 }
 const x=descriptors(receiver?orientedBasis(a.U):a.U),y=descriptors(receiver?orientedBasis(b.U):b.U);
 const {u,v,s}=one(K,H,2,normal);
 const P=alloc(NN),m=alloc(N),h=alloc(NN),L=new Float32Array(NN);
 for(let i=0;i<N;i++)for(let j=0;j<N;j++){
  const k=N*i+j;
  L[k]=-8*((x[0][i]-y[0][j])**2+(x[1][i]-y[1][j])**2);
  h[k]=s[k]+L[k];
 }
 ef.sink(size(h),size(P));
 for(let step=0;step<20;step++){
  if(step<=4){
   const scale=.42*Math.min(4,2+step*.5);
   for(let k=0;k<NN;k++)h[k]=s[k]+L[k]/scale;
  }
  ef.step(size(u),size(v),size(h),size(P),step);
  if(notify&&[0,4,9,14,19].includes(step))notify(step+1);
 }
 ef.assign(size(P),size(m));
 const pi=Array.from(m);
 if(new Set(pi).size!==N||Math.min(...pi)!==0||Math.max(...pi)!==N-1)throw Error('Неверная перестановка');
 // Blind consistency check at lambda=2. Only now, after fixing the answer,
 // assign the rows again under the implied column correspondence.
 const aligned=new Float32Array(NN);
 for(let i=0;i<N;i++)for(let j=0;j<N;j++)aligned[i*N+j]=v[pi[j]*N+pi[i]];
 P.set(product(u,aligned,N));
 ef.assign(size(P),size(m));
 const accepted=m.every((k,i)=>i===k);
 return {pi,accepted,residual,x,y,vectors:b.U,referenceY:codec==="f32"&&!mix?descriptors(orientedBasis(b.U)):null};
}
if(typeof self!=='undefined'){
 self.onmessage=({data})=>{
  try{
   if(data.job==='pack'){
    const o=encodePair(data);
    postMessage({result:o},[o.left.buffer,o.right.buffer]);
   }else if(data.job==='solve'){
    const result=solveWire(data,step=>postMessage({step}));
    postMessage({result});
   }else throw Error('Неизвестный этап расчёта');
  }catch(e){postMessage({error:String(e.message||e)});}
 };
}else if(typeof module!=='undefined'){module.exports={pack,unpack,encodePair,solveWire,asHalf,fromHalf};}
