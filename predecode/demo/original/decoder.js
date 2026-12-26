/* Original BF16 file, F32 recurrence. Check all 55 file ranges before reading model data.
   All matrices are the unmodified checkpoint. The SIMD dot product widens BF16, it never truncates the activations. */
'use strict';
const D=1536,G=384,F=5376,H=12,S=128,TMAX=48,VOC=128256;
const f32=Math.fround;
const F32=Float32Array;
const raw64=s=>Uint8Array.from(atob(s),x=>x.charCodeAt(0));
const sha=async u=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',u)),x=>x.toString(16).padStart(2,'0')).join('');
function widen(u){
  const n=u.length>>1,src=new Uint16Array(u.buffer,u.byteOffset,n),a=new Uint32Array(n);
  for(let i=0;i<n;++i)a[i]=src[i]<<16;
  return new F32(a.buffer);
}
function norm(h,scale){
  const y=new F32(h.length);
  for(let row=0;row<h.length;row+=D){
    let s=0;for(let i=row;i<row+D;i++)s+=h[i]*h[i];
    const c=f32(1/Math.sqrt(f32(s/D)+1e-5));
    for(let i=0;i<D;i++)y[row+i]=f32(h[row+i]*c)*scale[i];
  }
  return y;
}
function add_(a,b){
  for(let j=0;j<a.length;++j)a[j]+=b[j];
}
function pulse_(a,d,mul){
  for(let j=D;j<a.length;++j)a[j]+=f32(d[j%D]*mul);
}
function cos(a,b){
  let s=0,x=0,y=0;
  for(let i=0;i<a.length;i++){s+=a[i]*b[i];x+=a[i]*a[i];y+=b[i]*b[i];}
  return Math.max(-1,Math.min(1,s/Math.sqrt(x*y)));
}
function mag(a){
  let x=0;for(const z of a)x+=z*z;return Math.sqrt(x);
}
function ranking(x){
  let peak=-Infinity;
  for(let i=0;i<x.length;i++)if(x[i]>peak)peak=x[i];
  let z=0,moment=0;const top=[];
  for(let i=0;i<x.length;i++){
    const p=Math.exp(x[i]-peak);
    z+=p;moment+=p*x[i];
    if(top.length<6||p>top[5][1]){
      top.push([i,p]);top.sort((a,b)=>b[1]-a[1]);top.length=Math.min(6,top.length);
    }
  }
  if(!(z>0&&Number.isFinite(z)))throw Error('Не удалось получить конечное распределение.');
  return {tops:top.map(([i,p])=>[i,p/z]),entropy:peak+Math.log(z)-moment/z};
}
function phases(){
  const c=new F32(TMAX*64),s=new F32(TMAX*64);
  for(let y=0;y<64;y++){
    let hz=f32(1/f32(Math.pow(500000,y/64)));
    const wave=2*Math.PI/hz;
    const u=Math.min(1,Math.max(0,(8192/wave-1)/3));
    hz=f32(hz*(u+(1-u)/8));
    for(let i=0;i<TMAX;i++){const a=f32(i*hz);c[64*i+y]=Math.cos(a);s[64*i+y]=Math.sin(a);}
  }
  return [c,s];
}
function rotate(a,n,width,c,s){
  for(let i=1;i<n;i++)for(let j=i*width;j<(i+1)*width;j+=128){
    for(let y=0;y<64;y++){
      const x=a[j+y],z=a[j+y+64],ct=c[64*i+y],sn=s[64*i+y];
      a[j+y]=f32(x*ct)-f32(z*sn);a[j+y+64]=f32(z*ct)+f32(x*sn);
    }
  }
}
function attend(q,k,v,n){
  const y=new F32(n*D),tmp=new Float64Array(n);
  for(let i=0;i<n;i++)for(let h=0;h<H;h++){
    const a=D*i+h*S,b=(h>>2)*S;
    let mx=-Infinity;
    for(let j=0;j<=i;j++){
      const p=G*j+b;
      let s=0;for(let f=0;f<S;f++)s+=q[a+f]*k[p+f];
      s/=Math.sqrt(S);tmp[j]=s;mx=Math.max(mx,s);
    }
    let sum=0;
    for(let j=0;j<=i;j++)sum+=(tmp[j]=Math.exp(tmp[j]-mx));
    for(let j=0;j<=i;j++){
      const p=G*j+b,w=tmp[j]/sum;
      for(let f=0;f<S;f++)y[a+f]+=v[p+f]*w;
    }
  }
  return y;
}
class Decoder455 {
  constructor(spec,onProgress=()=>{}){
    this.spec=spec;this.note=onProgress;
    this.w=new Map();this.scales=new Map();
    const [c,s]=phases();this.c=c;this.s=s;
  }
  async load(file,lex,verify=true){
    const meta=this.spec;
    if(file.size!==meta.size)throw Error('Длина файла весов отличается от выбранной ревизии 2×10.');
    if(lex.size!==meta.token_size)throw Error('Нужен tokenizer.json из той же ревизии.');
    this.file=file;
    const lexdata=await lex.read(0,lex.size);
    if(await sha(lexdata)!==meta.token_sha)throw Error('Проверка tokenizer.json не пройдена.');
    this.tokenizer=new Words(JSON.parse(new TextDecoder().decode(lexdata)));
    const start=meta.weights['model.layers.layers.0.input_layernorm.weight'][0];
    const core=meta.size-start;
    this.input=Math.ceil((core+64)/64)*64;
    this.output=this.input+TMAX*F*4;
    this.head=this.output+TMAX*F*4;
    this.page=4096;
    const bytes=this.head+this.page*D*2;
    this.mem=new WebAssembly.Memory({initial:Math.ceil(bytes/65536)});
    this.u8=new Uint8Array(this.mem.buffer);this.f=new F32(this.mem.buffer);
    const kernel=await WebAssembly.instantiate(raw64(meta.kernel),{env:{mem:this.mem}});
    this.linear=kernel.instance.exports.linear;
    for(let j=0;j<meta.checks.length;j++){
      const off=j*meta.part,end=Math.min(meta.size,off+meta.part);
      if(verify||end>start){
        const part=await file.read(off,end-off);
        if(verify&&await sha(part)!==meta.checks[j])throw Error('Файл весов отличается от проверенных весов. Фрагмент '+(j+1)+'.');
        const left=Math.max(off,start);
        if(left<end)this.u8.set(part.subarray(left-off),left-start);
      }
      this.note('Проверяю файл модели',(j+1)/meta.checks.length);
    }
    for(const [name,[off,len,n,k]] of Object.entries(meta.weights)){
      if(off<start)continue;
      if(k)this.w.set(name,[off-start,n,k]);
      else this.scales.set(name,widen(this.u8.subarray(off-start,off-start+len)));
    }
    const p=new F32(raw64(meta.pulse).buffer),a=new F32(D);
    for(let g=0;g<4;g++)for(let h=0;h<S;h++)a[(4+g)*S+h]=p[h]*p[S+g];
    this.d=this.dense(a,'model.layers.layers.0.self_attn.o_proj.weight');
  }
  dense(x,key){
    const [ptr,n,k]=this.w.get(key);
    const rows=x.length/k;
    if(!Number.isInteger(rows)||rows>TMAX||rows<1)throw Error('Недопустимый размер матрицы.');
    const m=Math.ceil(rows/4)*4;
    this.f.set(x,this.input>>2);
    this.linear(this.input,ptr,this.output,m,n,k);
    return this.f.slice(this.output>>2,(this.output>>2)+rows*n);
  }
  async embed(ids){
    const h=new F32(D*ids.length),base=this.spec.weights['model.embed_tokens.weight'][0];
    for(let i=0;i<ids.length;i++){
      if(!Number.isInteger(ids[i])||ids[i]>=VOC||ids[i]<0)throw Error('Неизвестный токен.');
      h.set(widen(await this.file.read(base+2*D*ids[i],2*D)),D*i);
    }
    return h;
  }
  layer(h,idx,beta=0){
    const pre='model.layers.layers.'+idx+'.',stem=pre+'self_attn.';
    const x=norm(h,this.scales.get(pre+'input_layernorm.weight')),n=h.length/D;
    const q=this.dense(x,stem+'q_proj.weight');
    const k=this.dense(x,stem+'k_proj.weight');
    const v=this.dense(x,stem+'v_proj.weight');
    rotate(q,n,D,this.c,this.s);rotate(k,n,G,this.c,this.s);
    add_(h,this.dense(attend(q,k,v,n),stem+'o_proj.weight'));
    if(beta)pulse_(h,this.d,beta);
    const u=norm(h,this.scales.get(pre+'post_attention_layernorm.weight'));
    const up=this.dense(u,pre+'mlp.up_proj.weight'),z=this.dense(u,pre+'mlp.gate_proj.weight');
    for(let i=0;i<up.length;i++)up[i]*=f32(z[i]/(1+Math.exp(-z[i])));
    add_(h,this.dense(up,pre+'mlp.down_proj.weight'));
  }
  exit(h){
    return norm(h.subarray(h.length-D),this.scales.get('model.norm.weight'));
  }
  async unembed(states){
    const n=states.length,m=Math.ceil(n/4)*4;
    if(n===0||m>12)throw Error('Слишком много одновременных прогнозов.');
    const out=states.map(()=>new F32(VOC));
    states.forEach((v,i)=>this.f.set(v,(this.input>>2)+i*D));
    for(let start=0;start<VOC;start+=this.page){
      const size=Math.min(this.page,VOC-start),base=this.spec.weights['lm_head.weight'][0];
      const part=await this.file.read(base+start*D*2,size*D*2);
      this.u8.set(part,this.head);
      this.linear(this.input,this.head,this.output,m,size,D);
      for(let i=0;i<n;i++){
        const j=(this.output>>2)+i*size;
        out[i].set(this.f.subarray(j,j+size),start);
      }
      this.note('Сверяю 128 256 продолжений',(start+size)/VOC);
    }
    return out;
  }
  async trace(text,steps=12){
    if(!text.trim()||text.length>500)throw Error('Введите фразу длиной от 1 до 500 знаков.');
    const ids=this.tokenizer.encode(text);
    if(ids.length<2||ids.length>TMAX)throw Error('Получилось '+ids.length+' токенов. Нужна фраза длиной от 2 до '+TMAX+' токенов.');
    const x=await this.embed(ids),z=[x];
    for(let j=1;j<=steps;j++){
      const y=z[j-1].slice();
      this.layer(y,0);this.layer(y,1);z.push(y);
      this.note('Полная траектория',j/steps);
    }
    const first=z.map(a=>a.slice(0,D));
    const bend=first.slice(1).map((w,j)=>Math.acos(cos(w,first[j]))*180/Math.PI);
    return {prompt:text,ids,z,first,bend,length:first.map(mag)};
  }
  changed(path,k,mode){
    const lead=mode==='lead'&&k<10;
    const wait=mode==='wait'&&k>10;
    const beta=mode==='faster'?3:mode==='slower'?-3:0;
    if(!(lead||wait||beta))return path.z[k];
    const start=lead?0:wait?1:3;
    const y=path.z[start].slice();
    if(lead)y.set(path.first[10-k]);
    for(let j=start;j<k;j++){
      if(wait)y.set(path.first[Math.min(j,Math.max(1,j-k+10))]);
      this.layer(y,0,j>=3&&j<6?beta:0);
      this.layer(y,1);
      this.note('Меняю время вычисления',(j-start+1)/(k-start));
    }
    return y;
  }
  async compare(path,k,mode){
    const y=this.changed(path,k,mode);
    const outputs=await this.unembed([this.exit(path.z[10]),this.exit(path.z[k]),this.exit(y)]);
    const scores=outputs.map(ranking);
    const gloss={};
    for(const w of path.ids)gloss[w]=this.tokenizer.decode([w]);
    for(const p of scores)for(const [i] of p.tops)gloss[i]=this.tokenizer.decode([i]);
    return {prompt:path.prompt,ids:path.ids,bend:path.bend,length:path.length,scores,gloss};
  }
}
