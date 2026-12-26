'use strict';
const by=id=>document.getElementById(id);
const view=(id,x)=>{by(id).hidden=!x;};
const el=(tag,cls='',text='')=>{
  const z=document.createElement(tag);z.className=cls;z.textContent=text;return z;
};
const pretty=(n,p=1)=>n.toLocaleString('ru-RU',{minimumFractionDigits:p,maximumFractionDigits:p});
const fmt=p=>p<.00005?'<0,005%':pretty(100*p,p<.01?2:1)+'%';
const visible=s=>s.replace(/ /g,'␣').replace(/\n/g,'↵').replace(/\r/g,'␍').replace(/\t/g,'⇥')||'∅';
const short=s=>s.trim()||visible(s);
const selected=()=>Number(by('select').value);
const presets=measured.sentences;
let custom=false,busy=false,worker=null,loaded=false,live=null;
const cfg=()=>({k:Number(by('count').value),mode:by('method').value});
const txt=(id,text)=>{by(id).textContent=text;};
function modes(){
  const {mode}=cfg(),slider=by('count');
  const range=({weight:[6,12,8],feedback:[6,12,8],delay:[6,12,12],faster:[6,12,8],slower:[6,12,12],lead:[7,9,8],wait:[11,12,12]})[mode];
  slider.min=range[0];slider.max=range[1];slider.value=range[2];
}
function controls(){
  const {k,mode}=cfg(),isLead=mode==='lead',isWait=mode==='wait',isAdd=mode==='faster';
  const slider=by('count');slider.disabled=busy||isWait;
  txt('current',k);txt('budget',k*2+' из 20 слоёв'+(isLead?' для остальных':''));
  if(k>10)txt('budget','Слоёв — '+k*2+' вместо 20');
  const trace=by('beats');trace.replaceChildren();
  const advance=isLead?10-k:0;
  const physical=({weight:'−24',feedback:'−19,375',delay:'+12'})[mode];
  
  for(let i=1;i<=12;++i){
    const pre=i<=advance,off=i>k+advance,pause=isWait&&(i===2||i===3);
    const pulse=physical?i<=k:!isLead&&!isWait&&i>=4&&i<=6;
    const label=pre?'+'+i:String(i-advance);
    const c=off?'off':pause?'rest':pre||pulse?'hit':'';
    trace.append(el('span','beat '+c,label));
  }
  const msg=physical?'В памяти меняем ровно один вес BF16 с 0,49609375 на '+physical+'. Элемент [3051, 762] первой матрицы up_proj применяется во всех позициях на каждом проходе. Файл на диске остаётся исходным.':isLead?'Первый токен проходит пару слоёв отдельно. Фора в проходах — '+advance+'. Затем все токены проходят через сеть вместе.':
    isWait?'После первого прохода на два шага замораживаем состояние первого токена. Остальные продолжают вычисление без пауз.':
    (isAdd?'Прибавляем':'Вычитаем')+' один и тот же вектор на проходах 4, 5 и 6. Меняются состояния всех токенов, кроме первого. Множитель '+(isAdd?'+3.':'−3.');
  txt('mechanism',msg);
  for(const name of ['pair','calculate','phrase','method','release'])by(name).disabled=busy;
  by('calculate').disabled=busy||!loaded;
  by('samples').disabled=busy;by('own').disabled=busy;
  view('pending',busy);
  view('loader',custom&&!loaded);view('loaded',custom&&loaded);view('runset',custom&&loaded);
  view('library',!custom);view('personal',custom);
  by('own').setAttribute('aria-pressed',String(custom));by('samples').setAttribute('aria-pressed',String(!custom));
  document.querySelectorAll('[data-prompt]').forEach(x=>x.setAttribute('aria-pressed',String(+x.dataset.prompt===selected())));
}
function card(label,kind,data,gloss,max){
  const block=el('article','card '+kind);
  block.append(el('h3','caps',label));
  const title=el('div','best'),[w,p]=data.tops[0];
  const winner=el('bdi','winner',short(gloss[w]));
  winner.title='Токен №'+w+' · '+visible(gloss[w]);
  title.append(winner,el('div','prob',fmt(p)));block.append(title);
  for(const [id,q] of data.tops.slice(0,5)){
    const row=el('div','chance');row.title='Токен №'+id;
    row.append(el('bdi','label',visible(gloss[id])),el('span','num',fmt(q)));
    row.style.setProperty('--p',100*q/max+'%');
    block.append(row);
  }
  return block;
}
function graph(data){
  const {length:norm,bend,gloss,ids}=data;
  const first=visible(gloss[ids[0]]);
  const peak=Math.max(...bend.slice(5)),at=bend.indexOf(peak,5)+1;
  txt('sender','Первый токен «'+first+'» не видит остаток фразы. Его состояние зависит только от него самого и числа проходов. Другие токены могут читать это состояние через внимание.');
  txt('turn','Самый резкий поворот после пятого прохода случился на проходе '+at+' и составил '+pretty(peak)+'°. Здесь показана траектория без вмешательства.');
  const chart=by('curve');chart.replaceChildren();let alt=[];
  bend.forEach((v,i)=>{
    const x=el('div',i===at-1?'hot':''),bar=el('i');
    bar.style.height=Math.max(.4,100*v/180)+'%';
    x.append(bar,el('span','',i+1));chart.append(x);
    x.title='Проход '+(i+1)+' · '+pretty(v,2)+'° · норма '+pretty(norm[i+1]);
    alt.push(x.title);
  });
  chart.setAttribute('aria-label',alt.join('. '));
}
function draw(data,ms){
  const {prompt,gloss,ids,scores}=data,{k,mode}=cfg(),[base,raw,tweaked]=scores;
  const [ref,r,t]=scores.map(x=>x.tops[0][0]);
  const scale=Math.max(...scores.map(x=>x.tops[0][1]));
  const quote=by('quote');quote.replaceChildren();
  const first=gloss[ids[0]];
  if(prompt.startsWith(first))quote.append(el('mark','',first),prompt.slice(first.length));
  else quote.append(prompt);
  quote.append(el('span','next',' ▍'));
  const naming={weight:'Вес −24',feedback:'Вес −19,375',delay:'Вес +12',lead:'Фора',wait:'Пауза',faster:'С прибавкой',slower:'С вычитанием'};
  by('grid').replaceChildren(
    card('Обычная · '+k,'raw',raw,gloss,scale),
    card(naming[mode]+' · '+k,'middle',tweaked,gloss,scale),
    card('Полная · 10','orig',base,gloss,scale));
  const same=r===t,restored=t===ref;
  const story=same?(restored?'Все три варианта выбрали один токен':'Выбор сохранился и отличается от полной модели'):
      restored?'Снова тот же токен, что за 10 проходов':ref===r?'Было совпадение, стало расхождение':'Модель выбрала третье продолжение';
  txt('story',story);
  const label=ms===undefined?'Готовый расчёт · PyTorch':'На устройстве · '+pretty(ms/1000)+' с';
  txt('origin',label);by('origin').className='tag'+(ms===undefined?' neutral':'');
  txt('why','Во всех трёх случаях сеть предсказывает один следующий токен. Совпадение с полной моделью не гарантирует правильного ответа.'+
    (!custom&&selected()===3?' Самая большая планета Солнечной системы — Юпитер.':''));
  txt('footer','Токенов во фразе — '+ids.length+' · словарь 128 256');
  graph(data);
}
function update(){
  controls();const {k,mode}=cfg();
  const valid=live&&live.mode===mode&&live.k===k&&live.result.prompt===by('phrase').value;
  view('view',!custom||valid);view('lower',!custom||valid);
  txt('stale',busy||valid?'':'Для новой настройки запустите расчёт.');
  if(custom){
    if(valid)draw(live.result,live.ms);
    else txt('footer','Расчёт в браузере');
    return;
  }
  const a=presets[selected()];
  const changed=({weight:'weight@'+k,feedback:'feedback@'+k,delay:'delay@'+k,lead:'lead@'+k,wait:'wait1',faster:'beta3@'+k,slower:'beta-3@'+k})[mode];
  draw({...a,gloss:measured.gloss,scores:['10',String(k),changed].map(x=>a.scores[x])});
}
function showState(n){
  by('select').value=(n+presets.length)%presets.length;update();
}
function reset(){
  if(worker)worker.terminate();
  worker=null;live=null;loaded=false;busy=false;
  by('pair').value='';txt('problem','');update();
}
function begin(title){
  busy=true;by('ratio').value=0;txt('problem','');txt('phase',title);update();
}
function upload(){
  const files=Array.from(by('pair').files),model=files.find(v=>v.size===spec.size),tokenizer=files.find(v=>v.size===spec.token_size);
  if(!model||!tokenizer||files.length!==2){
    txt('problem','Выберите вместе model.safetensors и tokenizer.json из указанной ревизии. Проверьте размер файлов.');
    by('pair').value='';return;
  }
  begin('Открываю файлы на диске');
  try{
    const url=URL.createObjectURL(new Blob([workerSource],{type:'text/javascript'}));
    worker=new Worker(url);URL.revokeObjectURL(url);
    worker.onerror=e=>{reset();txt('problem','Браузер прервал расчёт. '+(e.message||'Проверьте поддержку WebAssembly SIMD и доступную память.'));};
    worker.onmessage=({data})=>{
      if(data.kind==='progress'){
        txt('phase',data.title+' · '+Math.round(data.p*100)+'%');by('ratio').value=data.p;return;
      }
      busy=false;
      if(data.kind==='error'){
        if(!loaded)reset();
        txt('problem',data.title);
      }else if(data.kind==='ready')loaded=true;
      else if(data.kind==='result')live=data;
      update();
    };
    worker.postMessage({kind:'load',model,tokenizer,meta:spec});
  }catch(e){reset();txt('problem',e.message);}
}
function compute(){
  if(!loaded||busy)return;
  live=null;
  begin('Делю текст на токены');
  worker.postMessage({kind:'eval',prompt:by('phrase').value,...cfg()});
}
presets.forEach(({prompt},i)=>{
  const o=el('option','',String(i+1).padStart(2,'0')+'  '+prompt.replaceAll('\n',' ↵ '));o.value=i;by('select').append(o);
});
by('method').onchange=()=>{modes();update();};
by('count').oninput=update;
by('select').onchange=update;
by('prev').onclick=()=>showState(selected()-1);by('next').onclick=()=>showState(selected()+1);
document.querySelectorAll('[data-prompt]').forEach(x=>x.onclick=()=>showState(+x.dataset.prompt));
by('samples').onclick=()=>{custom=false;txt('problem','');update();};
by('own').onclick=()=>{
  custom=true;
  if(!by('phrase').value)by('phrase').value=presets[selected()].prompt;
  update();
};
by('pair').onchange=upload;by('calculate').onclick=compute;
by('phrase').oninput=()=>{txt('problem','');update();};
by('phrase').onkeydown=ev=>{if((ev.ctrlKey||ev.metaKey)&&ev.key==='Enter'){ev.preventDefault();compute();}};
by('cancel').onclick=reset;by('release').onclick=reset;
modes();showState(3);
