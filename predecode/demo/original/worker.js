let engine,path;
const note=(title,p)=>postMessage({kind:'progress',title,p});
const asView=file=>{
  const io=new FileReaderSync();
  return {size:file.size,read(start,n){
    const u=new Uint8Array(io.readAsArrayBuffer(file.slice(start,start+n)));
    if(u.length!==n)throw Error('Не удалось прочитать фрагмент файла на диске.');
    return u;
  }};
};
onmessage=async({data})=>{
  try{
    if(data.kind==='load'){
      if(!self.crypto||!crypto.subtle)throw Error('Для проверки файлов откройте эту страницу с диска в свежем Chrome, Edge или Firefox.');
      const e=new Adjustable455(data.meta,note);
      await e.load(asView(data.model),asView(data.tokenizer));
      engine=e;path=null;postMessage({kind:'ready'});return;
    }
    if(!engine)throw Error('Сначала выберите файлы модели.');
    const {prompt,k,mode}=data;
    const start=performance.now();
    if(!path||prompt!==path.prompt)path=await engine.trace(prompt);
    const result=await engine.compare(path,k,mode);
    postMessage({kind:'result',result,k,mode,ms:performance.now()-start});
  }catch(err){
    const hint=err instanceof WebAssembly.CompileError?'Нужна поддержка WebAssembly SIMD. ':''; 
    postMessage({kind:'error',title:hint+err.message});
  }
};
