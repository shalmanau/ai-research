/* Exact BF16 recurrent blocks. The two vocab-sized tables contain only the rows identified by the lab. */
const baseValue=.49609375;
function asBF16(v){
  const u=new F32([v]),bits=new Uint32Array(u.buffer);
  const a=bits[0],x=(a+32767+((a>>>16)&1))>>>16;
  bits[0]=x<<16;
  return {code:x,value:u[0]};
}
class Joint extends Decoder455{
  async init(){
    const a=this.spec;
    this.input=Math.ceil((a.total+64)/64)*64;
    this.output=this.input+TMAX*F*4;
    this.mem=new WebAssembly.Memory({initial:Math.ceil((this.output+TMAX*F*4)/65536)});
    this.u8=new Uint8Array(this.mem.buffer);this.f=new F32(this.mem.buffer);
    const kernel=await WebAssembly.instantiate(raw64(a.kernel),{env:{mem:this.mem}});
    this.linear=kernel.instance.exports.linear;
    this.part=0;
    this.focus=a.address-a.start;
    this.lut=new Map(a.inputs.map((t,i)=>[t,a.inputAt+i*D*2]));
    this.outputs=new Map(a.outputs.map((t,i)=>[t,i]));
    this.map=new DataView(this.mem.buffer);this.cache=new Map();
  }
  async receive(index,buf){
    if(index!==this.part)throw Error('Неверный порядок данных.');
    const [off,len,check]=this.spec.parts[index];
    if(buf.length!==len||await sha(buf)!==check)throw Error('Данные повреждены. Блок '+(index+1)+'.');
    this.u8.set(buf,off);this.part++;
    this.note('Сверяю веса с исходным файлом',this.part/this.spec.parts.length);
  }
  async fromFile(file){
    const meta=this.spec;
    if(file.size!==meta.size)throw Error('Нужен исходный файл выбранной модели. Размер не совпадает.');
    for(const [key,words,offset] of [['model.embed_tokens.weight',meta.inputs,meta.inputAt],['lm_head.weight',meta.outputs,meta.outputAt]]){
      const base=meta.weights[key][0];
      for(let j=0;j<words.length;j+=32){
        const tasks=words.slice(j,j+32).map(async (wid,i)=>{
          const a=base+2*D*wid;
          this.u8.set(new Uint8Array(await file.slice(a,a+2*D).arrayBuffer()),offset+(j+i)*2*D);
        });
        await Promise.all(tasks);
      }
    }
    for(let i=0;i<meta.parts.length;i++){
      const [off,n]=meta.parts[i],end=Math.min(off+n,meta.coreSize);
      if(end>off)this.u8.set(new Uint8Array(await file.slice(meta.start+off,meta.start+end).arrayBuffer()),off);
      await this.receive(i,this.u8.slice(off,off+n));
    }
  }
  finish(){
    const a=this.spec;
    if(this.part!==a.parts.length||this.map.getUint16(this.focus,true)!==asBF16(baseValue).code)throw Error('Не удалось проверить исходную матрицу.');
    for(const [key,[off,len,n,k]] of Object.entries(a.weights)){
      if(off<a.start)continue;
      if(k)this.w.set(key,[off-a.start,n,k]);
      else this.scales.set(key,widen(this.u8.subarray(off-a.start,off-a.start+len)));
    }
    this.w.set('read',[a.outputAt,a.outputs.length,D]);
    const [off,rows,cols]=this.w.get('model.layers.layers.0.mlp.up_proj.weight');
    if(rows!==5376||cols!==D||off+2*(3051*D+762)!==this.focus)throw Error('Не совпал адрес параметра.');
    const down=this.w.get('model.layers.layers.0.mlp.down_proj.weight')[0];
    const v=new F32(D);
    for(let i=0;i<D;i++)v[i]=widen(this.u8.subarray(down+2*(i*F+3051),down+2*(i*F+3052)))[0];
    this.strength=mag(v);
    this.ready=true;
  }
  embedSync(ids){
    const x=new F32(D*ids.length);
    ids.forEach((v,j)=>{
      const offset=this.lut.get(v);
      if(offset===undefined)throw Error('Нет нужного входного токена.');
      x.set(widen(this.u8.subarray(offset,offset+2*D)),j*D);
    });
    return x;
  }
  dense(x,key){
    const y=super.dense(x,key);
    if(key==='model.layers.layers.0.mlp.gate_proj.weight'){
      let a=-Infinity,b=0;
      const val=(g,c)=>Math.abs(g/(1+Math.exp(-g))*c*(this.dial-baseValue))*this.strength;
      for(let j=1;j<x.length/D;j++){
        const g=y[j*F+3051];a=Math.max(a,g);b=Math.max(b,val(g,x[j*D+762]));
      }
      this.capture=[y[3051],a,val(y[3051],x[762]),b];
    }
    return y;
  }

  run(ids,w,candidates,save=false){
    if(!this.ready)throw Error('Нужно включить вычисления.');
    if(ids.length<2||ids.length>TMAX)throw Error('Проверьте длину.');
    if(!Number.isFinite(w)||w< -48||w>40)throw Error('Выберите число от −48 до +40.');
    if(!candidates.length||!candidates.every(x=>this.outputs.has(x)))throw Error('Недоступная строка словаря.');
    const tweak=asBF16(w),modified=tweak.value;
    const h=this.embedSync(ids),row={weight:modified,gate:[],other:[],direct:[],maxOther:[],angle:[],norm:[mag(h.subarray(0,D))],top:{}};
    const original=this.map.getUint16(this.focus,true);
    if(original!==asBF16(baseValue).code)throw Error('Сбой предыдущего отката.');
    this.dial=modified;
    this.map.setUint16(this.focus,tweak.code,true);
    try{
      const names=['gate','other','direct','maxOther'];
      for(let j=1;j<=12;j++){
        const prev=h.slice(0,D);
        this.layer(h,0);this.layer(h,1);
        const first=h.subarray(0,D);
        row.angle.push(Math.acos(cos(first,prev))*180/Math.PI);row.norm.push(mag(first));
        names.forEach((v,i)=>row[v].push(this.capture[i]));
        if(j>=6){
          const final=this.exit(h),scores=this.dense(final,'read');
          const subset=F32.from(candidates,t=>scores[this.outputs.get(t)]);
          const z=ranking(subset);
          row.top[j]=z.tops.map(([idx,prob])=>[candidates[idx],prob,subset[idx]]);
          if(save){
            if(!row.debug)row.debug={};
            row.debug[j]={final,scores};
          }
        }
        this.note('Вычисляю проход '+j+' из 12',j/12);
      }
    }finally{
      this.map.setUint16(this.focus,original,true);
      this.dial=baseValue;
    }
    return row;
  }
}
