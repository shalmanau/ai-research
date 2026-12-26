'use strict';
const fs=require('fs'),E=require('./engine.js'),o=JSON.parse(fs.readFileSync('data/channels.json','utf8'));
const N=384,C=2974,range=Array.from({length:N},(_,i)=>i);
const bytes=s=>new Uint8Array(Buffer.from(s,'base64'));
const floats=s=>new Float32Array(bytes(s).buffer);
function full(s){
 const a=floats(s),b=new Float32Array(N*N);
 let k=0;
 for(let i=0;i<N;i++)for(let j=0;j<=i;j++)b[i*N+j]=b[j*N+i]=a[k++];
 return b;
}
function permute(a,pi){
 const b=new Float32Array(N*N);
 for(let i=0;i<N;i++)for(let j=0;j<N;j++)b[i*N+j]=a[pi[i]*N+pi[j]];
 return b;
}
function equal(p,q){let n=0;for(let i=0;i<p.length;i++)n+=p[i]===q[i];return n}
const K=full(o.K),opts=process.argv.slice(2);
const test=opts.length?opts:['ru.full.fine','ko.full.fine','ko.full.coarse','ru.full.raw','ru.small.fine','ko.noise.fine'];
const results=[];
for(const arg of test){
 const [l,cond,choice,shift]=arg.split('.');
 const X=o.languages[l];
 const permutation=shift?range.map(i=>X.base_perm[(i+Number(shift))%N]):X.base_perm;
 const H=permute(full(X.H[cond]),permutation);
 let pi,trace=[],relative,residual;
 E.init(o.wasm);
 const t=Date.now();
 E.solve({K,H,choice,normal:o.normal},r=>{
  pi=r.pi;
  relative=r.relative;residual=r.residual;
  trace.push([r.step,equal(pi.map(j=>permutation[j]),range)]);
 });
 const channels=trace.at(-1)[1];
 const ref=X.base_maps[(cond==='full'?'':cond+'_')+choice];
 const hit=ref&&!shift?equal(pi,ref):null;
 const solve_ms=Date.now()-t;
 console.log(arg,'solve',solve_ms,'trace',JSON.stringify(trace),'agreement with python',hit);
 E.init(o.wasm);
 const T=floats(X.T),obs=new Float32Array(T.length),inverse=[];
 for(let j=0;j<N;j++)inverse[permutation[j]]=j;
 for(let i=0;i<C;i++)for(let j=0;j<N;j++)obs[i*N+j]=T[i*N+permutation[j]];
 const data={Xt:floats(o.Xt),W:floats(o.W),T:obs,maps:{original:inverse,broken:range,restored:pi}},ys={};
 E.classify(data,r=>ys[r.name]=r.y);
 const score=y=>[0,C].map(k=>equal(y.slice(k,k+C),bytes(X.gold).slice(k,k+C)));
 const matches=equal(ys.original,bytes(X.orig)),agreement=equal(ys.restored,ys.original);
 console.log('ms total',Date.now()-t,'orig',score(ys.original),'broken',score(ys.broken),'restored',score(ys.restored),'orig agreement',matches,'equal',agreement);
 if(cond==='full'&&choice==='fine'&&channels!==N)throw Error('fine reconstruction failed');
 if(['second','weak2','recover'].includes(choice)&&channels!==N)throw Error('spectral map failed');
 if(choice==='exchange'&&(!(relative>0&&relative<2e-5)||channels>48))throw Error('unexpected swap result');
 if(['second','exchange','recover','weak2'].includes(choice)&&!(residual<1e-8))throw Error('eigenvector check failed');
 if(channels===N&&agreement!==2*C)throw Error('inexact reconstruction');
 if(matches<2*C-2)throw Error('original head mismatch');
 results.push({arg,trace,channels,hit,relative,residual,solve_ms,elapsed:Date.now()-t,original:score(ys.original),broken:score(ys.broken),restored:score(ys.restored),matches,agreement});
}
fs.writeFileSync('Jdemo/check_result.json',JSON.stringify(results,null,2));
