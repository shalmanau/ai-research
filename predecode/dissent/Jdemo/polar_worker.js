'use strict';
// Relative channel polarities from one lower F16 triangle. No reference packet.
// L1-PCA cell enumeration follows Markopoulos et al. arXiv:1405.6785.
function signedMatrix(raw){
 const view=new DataView(raw.buffer,raw.byteOffset,raw.byteLength);
 if(view.byteLength!==N*(N+1))throw Error('Размер данных не совпадает');
 const K=new Float64Array(NN);
 let p=0;
 for(let i=0;i<N;i++)for(let j=0;j<=i;j++){
  const t=view.getUint16(p,true),s=t&32768?-1:1,e=(t>>10)&31,f=t&1023;
  const x=s*(e?(1+f/1024)*2**(e-15):f*2**(-24));
  K[i*N+j]=K[j*N+i]=x;p+=2;
 }
 return K;
}
function positiveStart(vec){
 return Array.from(vec,v=>v*vec[0]<0?-1:1);
}
function smallestDirection(K,U){
 // Rayleigh-Ritz within the converged subspace, without using an arbitrary
 // output of the inverse iterations as a specific smallest eigenvector.
 const identity=()=>[[1,0,0],[0,1,0],[0,0,1]];
 const dot=(x,y)=>x[0]*y[0]+x[1]*y[1]+x[2]*y[2];
 const tr=a=>a[0].map((_,j)=>a.map(r=>r[j]));
 const mul=(a,b)=>a.map(x=>tr(b).map(y=>dot(x,y)));
 let A=identity(),Q=identity();
 for(let i=0;i<3;i++){
  const z=new Float64Array(N);
  for(let j=0;j<N;j++){
   let t=0;
   for(let h=0;h<N;h++)t+=K[N*j+h]*U[i][h];
   z[j]=t;
  }
  for(let k=0;k<=i;k++)A[i][k]=A[k][i]=z.reduce((v,r,j)=>v+r*U[k][j],0);
 }
 for(let step=0;step<40;step++){
  let p=0,q=1;
  for(let i=0;i<3;i++)for(let j=0;j<i;j++)if(Math.abs(A[i][j])>Math.abs(A[p][q])){p=j;q=i;}
  if(Math.abs(A[p][q])<1e-16)break;
  const angle=.5*Math.atan2(2*A[p][q],A[q][q]-A[p][p]),c=Math.cos(angle),s=Math.sin(angle),G=identity();
  G[p][p]=G[q][q]=c;G[p][q]=s;G[q][p]=-s;
  A=mul(tr(G),mul(A,G));Q=mul(Q,G);
 }
 const col=[0,1,2].sort((a,b)=>A[a][a]-A[b][b])[0];
 return positiveStart(U[0].map((_,i)=>U[0][i]*Q[0][col]+U[1][i]*Q[1][col]+U[2][i]*Q[2][col]));
}
function maximizeL1(U){
 const [x,y,z]=U,m=x.length,q=new Float64Array(m),r=new Int8Array(m),winner=new Int8Array(m);
 for(let i=0;i<m;i++)q[i]=1/Math.hypot(x[i],y[i],z[i]);
 let best=-1,small=1;
 for(let i=0;i<m;i++)for(let j=0;j<i;j++){
  const u=y[i]*z[j]-z[i]*y[j],v=z[i]*x[j]-x[i]*z[j],w=x[i]*y[j]-y[i]*x[j];
  const h=1/Math.hypot(u,v,w);
  let a=0,b=0,c=0;
  for(let t=0;t<m;t++){
   if(t===i||t===j)continue;
   const val=x[t]*u+y[t]*v+z[t]*w;
   small=Math.min(small,Math.abs(val)*q[t]*h);
   const sign=val<0?-1:1;r[t]=sign;
   a+=sign*x[t];b+=sign*y[t];c+=sign*z[t];
  }
  for(let l=-1;l<=1;l+=2)for(let k=-1;k<=1;k+=2){
   const f=(a+l*x[i]+k*x[j])**2+(b+l*y[i]+k*y[j])**2+(c+l*z[i]+k*z[j])**2;
   if(f>best){
    best=f;winner.set(r);winner[i]=l;winner[j]=k;
   }
  }
 }
 if(!(small>1e-14))throw Error('Пересечение границ неоднозначно');
 return {l1:positiveStart(winner),distance:Math.max(0,1-best/m),cell:small};
}
function solveSigns(raw){
 const K=signedMatrix(raw),{U,residual}=bottomVectors(K);
 return {...maximizeL1(U),first:smallestDirection(K,U),residual};
}
if(typeof self!=='undefined'){
 self.onmessage=({data})=>{
  try{postMessage({answer:solveSigns(data)});}
  catch(e){postMessage({error:String(e.message||e)});}
 };
}else if(typeof module!=='undefined'){module.exports={solveSigns,maximizeL1};}
