/* Worker for local full-precision generation. Posts only small summaries back to the UI. */
let network,manual;
function cleanResult(item){
  const {logits, ...brief}=item;
  return brief;
}
function comparePair(a,b) {
  const x=a.logits,y=b.logits;
  const [u]=softmax(x),[v]=softmax(y);
  let tv=0,js=0;
  for(let i=0;i<x.length;i++){
    const p=Math.exp(x[i]-u),q=Math.exp(y[i]-v),r=.5*(p+q);
    tv+=.5*Math.abs(p-q);
    if(p)js+=.5*p*Math.log2(p/r);
    if(q)js+=.5*q*Math.log2(q/r);
  }
  return {x:cleanResult(a),y:cleanResult(b),tv,js,match:a.argmax===b.argmax};
}
function pair(keys,k,hint,extended) {
  const left=network.session(k,k),right=network.session(k,hint);
  const a=left.consume(keys,{trace:true,loss:extended});
  const b=right.consume(keys,{trace:true,loss:extended});
  manual=[{session:left,guess:a},{session:right,guess:b}];
  return comparePair(a,b);
}
function advance(prog,n) {
  const choices=[];
  for(let j=0;j<n;j++){
    const id=prog.guess.argmax;
    if(id===0||prog.session.size>=network.cfg.T+1)break;
    choices.push(id);
    prog.guess=prog.session.consume([id]);
  }
  return {text:network.codec.decode(choices),ids:choices,ended:prog.guess.argmax===0};
}
self.onmessage=event=>{
  const {type,id,k,hint,text}=event.data;
  try {
    if(type==='init'){
      const {metadata,buf,wasm}=event.data;
      network=new LoopNet(metadata,new Uint8Array(buf),new Uint8Array(wasm));
      const info={size:network.cfg.T,mode:metadata.mode,fast:network.ready,run:metadata.run,source:metadata.source,
        tokens:metadata.tokens,params:metadata.params,model:metadata.sha};
      self.postMessage({type:'ready',id,info});
      return;
    }
    const start=performance.now();
    const keys=network.codec.encode(text);
    if(!keys.length)throw Error('Введите начало истории.');
    if(keys.length>network.cfg.T)throw Error('Получилось '+keys.length+' токенов. Сократите текст до '+network.cfg.T+'.');
    if(type==='compare'){
      const data=pair(keys,k,hint,true);
      self.postMessage({type:'score',id,...data,count:keys.length,ms:performance.now()-start});
    } else if(type==='write') {
      const pairs=manual.map(p=>advance(p,12));
      self.postMessage({type:'continuation',id,items:pairs,ms:performance.now()-start});
    }
  } catch(e) {self.postMessage({type:'problem',id,reason:e.message});}
};
