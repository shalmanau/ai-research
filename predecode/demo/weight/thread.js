let machine;
const progress=(message,fraction)=>postMessage({kind:'status',message,fraction});
function readyOrAsk(){
  if(machine.part===machine.spec.parts.length){
    machine.finish();postMessage({kind:'loaded'});
  }else postMessage({kind:'next',index:machine.part});
}
onmessage=async({data:d})=>{
  try{
    if(d.kind==='prepare'){
      if(!self.crypto||!crypto.subtle)throw Error('Для проверки нужен современный браузер. Скачайте HTML и откройте его с диска.');
      if(!d.file&&!self.DecompressionStream)throw Error('Включите поддержку DecompressionStream в браузере или откройте файл в более новом браузере.');
      machine=new Joint(d.meta,progress);await machine.init();
      if(d.file)await machine.fromFile(d.file);
      readyOrAsk();
    }else if(d.kind==='chunk'){
      const body=new Blob([d.chunk]).stream().pipeThrough(new DecompressionStream('deflate'));
      const bytes=new Uint8Array(await new Response(body).arrayBuffer());
      await machine.receive(d.index,bytes);readyOrAsk();
    }else if(d.kind==='predict'){
      const begin=performance.now();
      const options=d.options||machine.spec.outputs;
      const key=d.ids.join(',')+'/'+options.length;
      let base=machine.cache.get(key);
      if(!base){
        base=machine.run(d.ids,baseValue,options);
        if(machine.cache.size>48)machine.cache.clear();
        machine.cache.set(key,base);
      }
      const edited=d.weight===baseValue?base:machine.run(d.ids,d.weight,options);
      postMessage({kind:'results',signature:d.signature,base,edited,elapsed:performance.now()-begin});
    }
  }catch(e){postMessage({kind:'problem',text:e.message||String(e)});}
}
