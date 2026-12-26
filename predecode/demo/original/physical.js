/* This extension changes the two BF16 bytes in the working copy only. Restoration is mandatory. */
class Adjustable455 extends Decoder455{
  changed(path,k,mode){
    const labels={weight:-24,feedback:-19.375,delay:12};
    if(!(mode in labels))return super.changed(path,k,mode);
    const v=labels[mode];
    const buffer=new Float32Array([v]),bits=new Uint32Array(buffer.buffer)[0];
    const [ptr,n,kdim]=this.w.get('model.layers.layers.0.mlp.up_proj.weight');
    const off=ptr+2*(3051*D+762);
    const io=new DataView(this.mem.buffer),old=io.getUint16(off,true);
    if(kdim!==D||n!==F||old!==0x3efe||(bits&65535))throw Error('Ошибка при проверке позиции веса.');
    io.setUint16(off,bits>>>16,true);
    try{
      const h=path.z[0].slice();
      for(let j=0;j<k;j++){
        this.layer(h,0);this.layer(h,1);
        this.note('Расчёт с заменой веса', (j+1)/k);
      }
      return h;
    }finally{io.setUint16(off,old,true);}
  }
}
