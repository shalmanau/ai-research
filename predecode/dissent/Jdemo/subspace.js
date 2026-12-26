// Only the span is needed. A residual outside the three-dimensional
// subspace can be small even if its individual axes keep rotating.
function bottomVectors(K) {
 const L=new Float64Array(NN),Lt=new Float64Array(NN);
 let shift=1e-4,ready=false;
 for(let r=0;r<7;r++,shift*=2) {
  ready=true;
  outer:for(let i=0;i<N;i++)for(let j=0;j<=i;j++){
   const row=i*N,col=j*N;
   let v=K[row+j]+(i===j?shift:0);
   for(let k=0;k<j;k++)v-=L[row+k]*L[col+k];
   if(i===j&&!(v>0)){ready=false;break outer;}
   L[row+j]=Lt[col+i]=i===j?Math.sqrt(v):v/L[col+j];
  }
  if(ready)break;
 }
 if(!ready)throw Error('Не удалось найти положительный сдвиг');
 let prng=39192701;
 function noise(){
  prng^=prng<<13;prng^=prng>>>17;prng^=prng<<5;
  return (prng>>>0)/4294967296-.5;
 }
 const U=Array.from({length:3},()=>Float64Array.from({length:N},noise));
 const z=new Float64Array(N);
 let residual=Infinity;
 for(let b=0;b<640;b++){
  for(let i=0;i<3;i++){
   const current=U[i];
   for(let j=0;j<N;j++){
    const r=N*j;
    let v=current[j];
    for(let k=0;k<j;k++)v-=L[r+k]*z[k];
    z[j]=v/L[r+j];
   }
   for(let j=N-1;j>=0;j--){
    const r=N*j;
    let v=z[j];
    for(let k=j+1;k<N;k++)v-=Lt[r+k]*current[k];
    current[j]=v/L[r+j];
   }
   for(let twice=0;twice<2;twice++)for(let a=0;a<i;a++){
    let t=0;
    for(let j=0;j<N;j++)t+=current[j]*U[a][j];
    for(let j=0;j<N;j++)current[j]-=t*U[a][j];
   }
   let norm=0;
   for(let j=0;j<N;j++)norm+=current[j]**2;
   norm=1/Math.sqrt(norm);
   for(let j=0;j<N;j++)current[j]*=norm;
  }
  if(b<9||(b+1)%5)continue;
  residual=0;
  for(let i=0;i<3;i++){
   let distance=0;
   for(let j=0;j<N;j++){
    let v=0;
    for(let k=0;k<N;k++)v+=K[j*N+k]*U[i][k];
    z[j]=v;
   }
   for(let a=0;a<3;a++){
    let t=0;
    for(let j=0;j<N;j++)t+=z[j]*U[a][j];
    for(let j=0;j<N;j++)z[j]-=t*U[a][j];
   }
   for(let j=0;j<N;j++)distance+=z[j]*z[j];
   residual=Math.max(residual,Math.sqrt(distance));
  }
  if(residual<1e-12)break;
 }
 if(!(residual<1e-9))throw Error('Не удалось отделить слабое подпространство');
 return {U,residual};
}
