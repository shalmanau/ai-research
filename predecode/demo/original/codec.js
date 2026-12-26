/* ByteLevel BPE of the reviewed checkpoint. Input characters never leave this Worker. */
'use strict';
class Words {
  constructor(model) {
    this.enc=new TextEncoder();this.dec=new TextDecoder();
    this.byte=[];this.index=new Map();let extra=0;
    for(let i=0;i<256;i++){
      const n=(i>=33&&i<127)||(i>=161&&i<=172)||i>=174?i:256+extra++;
      this.byte.push(String.fromCodePoint(n));this.index.set(this.byte[i],i);
    }
    const vocab=this.vocab=new Map(Object.entries(model.model.vocab));
    this.words=[];
    for(const [w,id] of vocab)this.words[id]=w;
    this.rules=new Map();
    model.model.merges.forEach(([a,b],rank)=>{
      const x=vocab.get(a),y=vocab.get(b),z=vocab.get(a+b);
      this.rules.set(x*131072+y,rank*131072+z);
    });
    this.added=new Map(model.added_tokens.map(o=>[o.content,o.id]));
    for(const [s,id] of this.added)this.words[id]=s;
    this.seg=/'(?:[sStT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
    this.extra=/(<\|[^<>]{1,64}\|>)/gu;
  }
  units(word) {
    const bytes=Array.from(this.enc.encode(word),n=>this.byte[n]);
    const exact=this.vocab.get(bytes.join(''));
    if(exact!==undefined)return [exact];
    let ids=bytes.map(w=>this.vocab.get(w));
    for(;;){
      let rank=Infinity,pair=0,id=0;
      for(let j=1;j<ids.length;j++){
        const key=ids[j-1]*131072+ids[j],rule=this.rules.get(key);
        if(rule===undefined)continue;
        const r=Math.floor(rule/131072);
        if(r<rank){rank=r;pair=key;id=rule%131072;}
      }
      if(!Number.isFinite(rank))return ids;
      const out=[];
      for(let j=0;j<ids.length;){
        if(j+1<ids.length&&ids[j]*131072+ids[j+1]===pair){out.push(id);j+=2;}
        else out.push(ids[j++]);
      }
      ids=out;
    }
  }
  encode(text) {
    const seq=[];let start=0;
    const plain=x=>{for(const piece of x.match(this.seg)||[])seq.push(...this.units(piece));};
    for(const found of text.matchAll(this.extra)){
      const id=this.added.get(found[0]);
      if(id===undefined)continue;
      plain(text.slice(start,found.index));seq.push(id);
      start=found.index+found[0].length;
    }
    plain(text.slice(start));
    return seq;
  }
  decode(ids) {
    let a=[],s='';
    const flush=()=>{s+=this.dec.decode(Uint8Array.from(a));a=[];};
    for(const id of ids){
      if(id>=128000){flush();s+=this.words[id];}
      else for(const ch of this.words[id])a.push(this.index.get(ch));
    }
    flush();
    return s;
  }
}
