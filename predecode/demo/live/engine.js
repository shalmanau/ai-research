/* Numerically independent implementation of budget/network.py, including ByteLevel
   BPE, left-to-right attention, tied embeddings and optional per-depth KV cache.
   This file depends on no library, framework, server or browser extension. */
'use strict';
class TextCodec {
  constructor(model) {
    this.enc = new TextEncoder();
    this.dec = new TextDecoder();
    this.byte = new Array(256);
    this.ordinal = new Map();
    let extra=0;
    for(let i=0;i<256;i++) {
      const code=(i>=33&&i<127)||(i>=161&&i<=172)||(i>=174) ? i : 256+extra++;
      this.byte[i]=String.fromCodePoint(code);
      this.ordinal.set(this.byte[i],i);
    }
    const vocab=new Map(Object.entries(model.vocab));
    this.vocab=vocab;
    this.words=Array.from(vocab.keys());
    for(const [w,i] of vocab) this.words[i]=w;
    this.rules=new Map();
    model.merges.forEach(([a,b],rank)=>this.rules.set(vocab.get(a)*65536+vocab.get(b),[rank,vocab.get(a+b)]));
    this.seg=/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
    this.memo=new Map();
  }
  units(word) {
    const found=this.memo.get(word);
    if(found) return found;
    if(word==='<eos>'||word==='<unk>')return [this.vocab.get(word)];
    let ss=Array.from(this.enc.encode(word),n=>this.vocab.get(this.byte[n])??1);
    // Pick the highest-priority pair and merge its non-overlapping occurrences.
    for(;;) {
      let priority=Infinity, src=-1,result=0;
      for(let j=1;j<ss.length;j++) {
        const key=ss[j-1]*65536+ss[j],rule=this.rules.get(key);
        if(rule&&rule[0]<priority) {priority=rule[0];src=key;result=rule[1];}
      }
      if(src<0)break;
      const out=[];
      for(let j=0;j<ss.length;) {
        if(j+1<ss.length&&ss[j]*65536+ss[j+1]===src) {out.push(result);j+=2;}
        else {out.push(ss[j]);j++;}
      }
      ss=out;
    }
    if(this.memo.size>5000)this.memo.clear();
    this.memo.set(word,ss);
    return ss;
  }
  encode(text) {
    const out=[];
    for(const part of text.split(/(<eos>|<unk>)/)) {
      if(part==='<eos>'||part==='<unk>')out.push(...this.units(part));
      else for(const piece of part.match(this.seg)||[])out.push(...this.units(piece));
    }
    return out;
  }
  decode(ids) {
    let buf=[],text='';
    const flush=()=>{text+=this.dec.decode(Uint8Array.from(buf));buf=[];};
    for(const id of ids) {
      if(id<2) {flush();text+=this.words[id];}
      else for(const ch of this.words[id])buf.push(this.ordinal.get(ch));
    }
    flush();
    return text;
  }
}
function vecNorm(x) {
  let total=0;
  for(let i=0;i<x.length;i++)total+=x[i]*x[i];
  return Math.sqrt(total);
}
function angle(x,y) {
  let inner=0;
  for(let i=0;i<x.length;i++)inner+=x[i]*y[i];
  const cos=inner/(vecNorm(x)*vecNorm(y));
  return Math.acos(Math.max(-1,Math.min(1,cos)))*180/Math.PI;
}
function softmax(x,offset=0,width=x.length-offset) {
  let best=-Infinity,at=-1,z=0;
  for(let i=offset;i<offset+width;i++)if(x[i]>best){best=x[i];at=i-offset;}
  for(let i=offset;i<offset+width;i++)z+=Math.exp(x[i]-best);
  return [best+Math.log(z),at];
}
function describe(logits,k,codec) {
  const [z,argmax]=softmax(logits),top=[];
  let entropy=0;
  for(let i=0;i<logits.length;i++) {
    const prob=Math.exp(logits[i]-z);
    entropy+=prob*(z-logits[i]);
    if(top.length<k||prob>top[top.length-1].p) {
      let j=0;while(j<top.length&&top[j].p>=prob)j++;
      top.splice(j,0,{id:i,p:prob,word:codec.decode([i])});
      if(top.length>k)top.pop();
    }
  }
  return {entropy,top,argmax};
}
class LoopNet {
  constructor(packageData,weightBytes,wasmBytes,useSimd=true) {
    this.cfg=packageData.config;
    this.mode=packageData.mode;
    this.codec=new TextCodec(packageData.lex);
    this.weights={};
    const c=this.cfg;
    // The exported module accepts padded rows of 4 and a contracted dimension divisible by 8.
    this.base=(weightBytes.byteLength+63)&~63;
    const maxRows=((c.T+1+3)&~3),largest=Math.max(c.width,c.ff);
    const largestOut=Math.max(2*c.ff,3*c.width,c.vocab);
    const bytes=this.base+4*maxRows*(largest+largestOut);
    let buffer;
    if(useSimd&&typeof WebAssembly!=='undefined') {
      try {
        this.mem=new WebAssembly.Memory({initial:Math.ceil(bytes/65536)});
        const mod=new WebAssembly.Module(wasmBytes);
        this.gemm=(new WebAssembly.Instance(mod,{env:{mem:this.mem}})).exports.linear;
        buffer=this.mem.buffer;
      } catch(_) {this.gemm=null;}
    }
    if(!buffer)buffer=new ArrayBuffer(this.base);
    new Uint8Array(buffer,0,weightBytes.byteLength).set(weightBytes);
    for(const [key,[off,len]] of Object.entries(packageData.weights))
      this.weights[key]=new Float32Array(buffer,off,len);
    this.bus=buffer;
    this.ready=!!this.gemm;
    if(c.width%c.heads!==0||c.width%8||c.ff%8)throw Error('Unsupported layer dimensions');
  }
  linear(x,key,k) {
    const w=this.weights[key],m=x.length/k,n=w.length/k;
    if(!(Number.isInteger(m)&&Number.isInteger(n)&&m>0&&n>0&&m<=this.cfg.T+1))throw Error('Invalid matrix product');
    if(this.gemm) {
      const rows=(m+3)&~3,px=this.base,py=px+4*rows*k;
      const buf=new Float32Array(this.bus,px,rows*k);
      buf.set(x);buf.fill(0,x.length);
      this.gemm(px,w.byteOffset,py,rows,n,k);
      return new Float32Array(this.bus,py,m*n).slice();
    }
    const a=new Float32Array(m*n);
    for(let i=0;i<m;i++)for(let j=0;j<n;j++){
      let total=0;for(let p=0;p<k;p++)total+=x[i*k+p]*w[j*k+p];
      a[i*n+j]=total;
    }
    return a;
  }
  rms(x,key) {
    const out=new Float32Array(x.length),w=this.weights[key],d=w.length;
    for(let i=0;i<x.length;i+=d) {
      let ss=0;
      for(let j=0;j<d;j++)ss+=x[i+j]*x[i+j];
      const v=1/Math.sqrt(ss/d+this.cfg.eps);
      for(let j=0;j<d;j++)out[i+j]=x[i+j]*v*w[j];
    }
    return out;
  }
  unembed(x) {
    return this.linear(this.rms(x,'last.weight'),'embedding.weight',this.cfg.width);
  }
  block(x,num,pos,cache,metrics) {
    const {width:d,heads:n,ff:f}=this.cfg,h=d/n,r=h/2,B=x.length/d;
    const prefix='blocks.'+num+'.',W=this.weights;
    const qkv=this.linear(this.rms(x,prefix+'ln1.weight'),prefix+'qkv.weight',d);
    const K=cache.k,V=cache.v;
    const invscale=1/Math.sqrt(h),out=new Float32Array(B*d),p=new Float64Array(pos+B);
    const C=W.cos,S=W.sin;
    let mass=0,count=0;
    for(let t=0;t<B;t++) {
      const time=pos+t,off=t*3*d;
      // Apply the same complex rotation to our new queries and keys.
      for(let j=0;j<n;j++)for(let i=0;i<r;i++) {
        const c=C[time*r+i],s=S[time*r+i];
        const from=off+j*h+i,dst=time*d+j*h+i;
        const a=qkv[from],b=qkv[from+r];
        qkv[from]=a*c-b*s;qkv[from+r]=b*c+a*s;
        const u=qkv[from+d],v=qkv[from+d+r];
        K[dst]=u*c-v*s;K[dst+r]=v*c+u*s;
      }
      V.set(qkv.subarray(off+2*d,off+3*d),time*d);
      for(let head=0;head<n;head++) {
        const q=off+head*h,where=t*d+head*h;
        let mx=-Infinity,total=0;
        for(let i=0;i<=time;i++) {
          const j=i*d+head*h;let z=0;
          for(let t0=0;t0<h;t0++)z+=qkv[q+t0]*K[j+t0];
          p[i]=z*invscale;
          if(p[i]>mx)mx=p[i];
        }
        for(let i=0;i<=time;i++){p[i]=Math.exp(p[i]-mx);total+=p[i];}
        if(time>0){mass+=p[0]/total;count++;}
        for(let j=0;j<h;j++) {
          let y=0;
          for(let i=0;i<=time;i++)y+=p[i]*V[i*d+head*h+j];
          out[where+j]=y/total;
        }
      }
    }
    if(metrics)metrics.push(count?mass/count:0);
    const a=this.linear(out,prefix+'proj.weight',d);
    for(let j=0;j<x.length;j++)x[j]+=a[j];
    const g=this.linear(this.rms(x,prefix+'ln2.weight'),prefix+'up.weight',d);
    const u=new Float32Array(B*f);
    for(let i=0;i<B;i++)for(let j=0;j<f;j++) {
      const v=g[2*i*f+j];
      u[i*f+j]=Math.fround(v/(1+Math.exp(-v)))*g[2*i*f+f+j];
    }
    const b=this.linear(u,prefix+'down.weight',f);
    for(let j=0;j<x.length;j++)x[j]+=b[j];
  }
  session(K,hint=K,mode=this.mode) {
    const {width:d,depth:l,T}=this.cfg;
    if(!(K>=1&&K<=32&&Number.isInteger(K)&&hint>1&&hint<=48))throw Error('Invalid budget');
    const net=this,W=this.weights,alpha=(hint-1)/5;
    let pos=0;
    const cache=Array.from({length:K*l},()=>({k:new Float32Array((T+1)*d),v:new Float32Array((T+1)*d)}));
    return {
      get size(){return pos;},
      consume(ids,{trace=false,loss=false}={}) {
        const first=pos===0,m=ids.length+Number(first);
        if(!ids.length||pos+m>T+1)throw Error('Input outside context');
        const x=new Float32Array(m*d);
        if(first)x.set(W.prefix);
        for(let i=0;i<ids.length;i++){
          const start=ids[i]*d;
          x.set(W['embedding.weight'].subarray(start,start+d),d*(i+Number(first)));
        }
        const points=[];
        for(let i=0;i<K;i++){
          if(i===1){
            if(['clock','scale','rest'].includes(mode)) {
              let begin=first&&mode==='rest'?d:0,end=mode==='clock'?(first?d:0):x.length;
              for(let j=begin;j<end;j++)x[j]*=alpha;
            }
            if(mode==='vector'||(mode==='prefix'&&first)){
              for(let j=0;j<(mode==='prefix'?d:x.length);j++)x[j]+=W.level[j%d]*Math.log(alpha);
            }
          }
          if(mode==='step') {
            for(let j=0;j<x.length;j++)x[j]+=W.level[j%d]*Math.log(alpha)+W.time[j%d]*(hint-1-i)/5;
          }
          const saved=trace?x.slice(0,d):null,reads=[];
          for(let j=0;j<l;j++)net.block(x,j,pos,cache[i*l+j],reads);
          if(trace){
            const after=x.subarray(0,d);
            const summary={depth:i+1,norm:vecNorm(after),start:vecNorm(saved),angle:angle(saved,after),reads};
            const y=net.unembed(x.subarray(x.length-d));
            points.push({...summary,...describe(y,6,net.codec)});
          }
        }
        pos+=m;
        const logits=net.unembed(x.subarray(x.length-d));
        const result={logits,points,...describe(logits,10,net.codec)};
        if(loss&&first&&ids.length>=2){
          const q=net.unembed(x.subarray(d,x.length-d));
          let nll=0,hits=0;
          const V=net.cfg.vocab;
          for(let i=1;i<ids.length;i++) {
            const start=(i-1)*V,[z,arg]=softmax(q,start,V);
            nll+=z-q[start+ids[i]];
            hits+=Number(arg===ids[i]);
          }
          result.nll=nll/(ids.length-1);result.hits=hits;
        }
        return result;
      }
    };
  }
}
if(typeof module!=='undefined')module.exports={LoopNet,TextCodec,describe,angle};
