'use strict';
const N=384,C=2974,range=Array.from({length:N},(_,i)=>i);
const el=id=>document.getElementById(id);
const put=(id,t)=>el(id).textContent=t;
const lang=()=>el('lang').value,cond=()=>el('cond').value,choice=()=>el('choice').value;
const local=()=>PAYLOAD.languages[lang()];
const fmt=n=>n.toLocaleString('ru-RU',{useGrouping:true});
const pct=(x,n)=>(x*100/n).toLocaleString('ru-RU',{minimumFractionDigits:1,maximumFractionDigits:1})+'%';
const methods={broken:'После перестановки',degree:'Сортировка строк',marginal_dense:'Одномерные распределения',initializer:'Начальное приближение',gw_scaled:'Транспорт по корреляциям',raw:'Без фильтра',mid:'Фильтр λ = 2',fine:'Фильтр λ = 0,15',coarse:'Три этапа',connected:'До перестановки'};
const steps=['second','exchange','recover'],special=[...steps,'weak2'];
Object.assign(methods,{second:'Вторая ось',exchange:'После обмена',recover:'Обмен и три оси',weak2:'Две оси'});
const explanations={second:'Используем второе направление снизу по дисперсии. Вторая кнопка меняет два близких собственных значения.',exchange:'Меняем местами второе и третье собственные значения только в целевой таблице. Тестовые векторы остаются прежними.',recover:'Проекция на три направления сохраняет длину при обмене двух осей внутри этого подпространства.',weak2:'Используем длины проекций на два направления с самой низкой дисперсией без изменения таблицы.'};
const probes=new Map();
const extras={full:'Наборы имеют разные идентификаторы команд. Возможны дословные повторы.',strict:'Совпадения проверены также по текстам на двух языках, с приведением регистра и знаков препинания.',small:'Взята первая случайная группа из 512 фраз. Попробуйте на русском сравнить «Фильтр λ = 0,15» и «Три этапа» при одной перестановке.',noise:'К каждому числу калибровочного набора добавлен нормальный шум с отклонением, равным отклонению этого канала. Тестовые векторы не зашумлены.'};
function bytes(s){
 if(typeof Uint8Array.fromBase64==='function')return Uint8Array.fromBase64(s);
 const a=atob(s),b=new Uint8Array(a.length);
 for(let i=0;i<a.length;i++)b[i]=a.charCodeAt(i);
 return b;
}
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
function mixed(seed){
 const pi=range.slice();
 let x=seed;
 for(let i=N-1;i>0;i--){
  x^=x<<13;x^=x>>>17;x^=x<<5;
  const j=Math.floor((x>>>0)/4294967296*(i+1));
  [pi[i],pi[j]]=[pi[j],pi[i]];
 }
 return pi;
}
function equal(p,q,lo=0,hi=p.length){
 let n=0;
 for(let j=lo;j<hi;j++)n+=p[j]===q[j];
 return n;
}
const item=(name,t='',sty='')=>{let e=document.createElement(name);e.textContent=t;if(sty)e.className=sty;return e};
let answers={},gold=bytes(local().gold),example=0,seed=0,active=false;
function board(pi){
 const g=el('board').getContext('2d');g.clearRect(0,0,960,544);
 for(let j=0;j<N;j++){
  g.fillStyle=!pi?'#386459':pi[j]===j?'#99efbc':'#eb805b';
  const x=j%24*40+2,y=Math.floor(j/24)*34+2;
  g.beginPath();
  if(g.roundRect)g.roundRect(x,y,34,28,5);
  else g.rect(x,y,34,28);
  g.fill();
 }
 const n=pi?equal(pi,range):0;
 put('recovered',pi?n:'—');
 el('board').setAttribute('aria-label',pi?'Верно восстановлено '+n+' из 384 каналов':'Ожидание запуска');
}
function sample(){
 const x=local().samples[example];
 put('ordinal',(example+1)+' из '+local().samples.length);
 put('query','«'+x.text+'»');
 el('query').lang=lang();
 const bar=el('answers');bar.replaceChildren();
 for(const [key,name] of [['gold','Разметка'],['original','Исходный ответ'],['broken','После перестановки'],['restored','После коррекции']]){
  const y=key==='gold'?gold:answers[key],id=C+x.i;
  const m=y&&key!=='gold'?(gold[id]===y[id]?' ok':' fail'):'';
  const d=item('div','','response'+m);d.append(item('span',name),item('b',y?ACTIONS[y[id]]:'—'));
  bar.append(d);
 }
}
function scores(){
 const root=el('charts');root.replaceChildren();
 for(const [title,offset] of [['Тема · 18 классов',0],['Намерение · 60 классов',C]]){
  const block=item('div','','hits');block.append(item('h3',title));
  for(const [key,name,clr] of [['original','Исходно','#627871'],['broken','Перемешано','#bc5834'],['restored','Исправлено','#00815c']]){
   const y=answers[key],n=y?equal(y,gold,offset,offset+C):0;
   const tr=item('div','','ind'),b=item('span'),fill=item('i');
   fill.style.width=n*100/C+'%';fill.style.background=clr;b.append(fill);
   tr.append(item('span',name),b,item('b',y?pct(n,C):'—'));
   if(y)tr.title=n+' правильных ответов из '+C;
   block.append(tr);
  }
  root.append(block);
 }
 const b=el('agreement');b.replaceChildren();
 if(answers.restored){
  const n=equal(answers.original,answers.restored);
  b.append(item('strong',fmt(n)+' из '+fmt(2*C)),item('p','решений совпали с исходными, включая исходные ошибки.','hint'));
 }else b.append(item('p','После запуска браузер сопоставит все 5 948 решений с исходными.','hint'));
 sample();
}
function bench(){
 const use=SUMMARY[cond()]?cond():'full',rows=SUMMARY[use];
 const label=el('cond').querySelector('[value="'+use+'"]').textContent;
 put('benchTitle','Сравнение методов · '+label.toLowerCase());
 put('benchIntro','В таблице приведены результаты эксперимента на Python с фиксированными перестановками. Выделен выбранный метод. Ваш запуск выше на эту таблицу не влияет.');
 el('metrics').replaceChildren();
 for(const [key,name] of Object.entries(methods)){
  const r=rows[key];if(!r)continue;
  const row=item('tr');row.dataset.match=String(choice()===key);
  for(const q of [name,fmt(r.ch),r.perfect,pct(r.massive[0],C*16),pct(r.intents[0],C*16),fmt(r.intents[1]+r.massive[1])])row.append(item('td',q));
  el('metrics').append(row);
 }
}
function reset(){
 if(active)return;
 if(cond()!=='small'&&special.includes(choice()))el('choice').value='fine';
 const here=local();gold=bytes(here.gold);answers={original:bytes(here.orig)};example=0;
 const name=lang()==='ru'?'русских':'корейских';
 put('explain','Для сопоставления использованы 1 536 английских и '+fmt(here.sizes[cond()])+' '+name+' фраз. '+(explanations[choice()]||extras[cond()]));
 for(const m of steps){
  const record=probes.get(lang()+'.'+m);
  el(m).setAttribute('aria-pressed',String(m===choice()));
  el(m).querySelector('strong').textContent=record&&record.seed===seed?record.n+'/384':'';
 }
 put('drift','');
 put('status','Запустите опыт. Каждый прямоугольник соответствует одной координате E5.');
 put('progress','До запуска');
 put('timer','Сейчас показан исходный результат из файла.');
 el('repeat').hidden=!seed;
 board();scores();bench();
}
function lock(on){
 active=on;
 for(const id of ['lang','cond','choice','run','repeat',...steps])el(id).disabled=on;
 put('run',on?'Идёт расчёт…':'Перемешать и восстановить');
}
function worker(msg,handle){
 return new Promise((resolve,reject)=>{
  const url=URL.createObjectURL(new Blob([ENGINE],{type:'text/javascript'}));
  const w=new Worker(url);
  const close=()=>{w.terminate();URL.revokeObjectURL(url)};
  w.onmessage=e=>{
   const d=e.data;
   if(d.error){close();reject(Error(d.error));return}
   if(d.done){close();resolve();return}
   try{handle(d)}catch(x){close();reject(x)}
  };
  w.onerror=e=>{close();reject(Error(e.message||'Ошибка фонового расчёта'))};
  w.postMessage({...msg,wasm:PAYLOAD.wasm});
 });
}
async function run(reuse){
 if(active)return;
 if(!reuse||!seed)seed=crypto.getRandomValues(new Uint32Array(1))[0]||29;
 reset();lock(true);
 const ix=mixed(seed),begin=performance.now(),data=local();
 const duration=()=>((performance.now()-begin)/1000).toLocaleString('ru-RU',{maximumFractionDigits:1,minimumFractionDigits:1})+' с';
 const update=()=>put('timer','Запуск '+seed+' · '+duration());
 const timer=setInterval(update,220);update();
 let finalMap=null,solution=null;
 try{
  board(ix);
  put('status','Перестановка создана. Вычисляем форму строк и связи между ними.');
  put('progress','Начало');
  await worker({kind:'solve',K:full(PAYLOAD.K),H:permute(full(data.H[cond()]),ix),choice:choice(),normal:PAYLOAD.normal},msg=>{
   if(msg.relative)put('drift','Таблица изменилась на '+(msg.relative*100).toLocaleString('ru-RU',{minimumFractionDigits:5,maximumFractionDigits:5})+'% по норме Фробениуса. Изменение рассчитано сейчас.');
   solution=msg.pi;finalMap=solution.map(j=>ix[j]);board(finalMap);
   put('status','Сопоставляем строки, уточняя результат по соседним каналам.');
   put('progress','Шаг '+msg.step+' / 20');
  });
  const n=equal(finalMap,range);
  put('status','Назначение зафиксировано. Считаем решения классификатора на всех запросах.');
  const canonical=floats(data.T),observed=new Float32Array(C*N),inverse=new Array(N);
  for(let i=0;i<N;i++)inverse[ix[i]]=i;
  for(let i=0;i<C;i++)for(let j=0;j<N;j++)observed[i*N+j]=canonical[i*N+ix[j]];
  await worker({kind:'classify',Xt:floats(PAYLOAD.Xt),W:floats(PAYLOAD.W),T:observed,maps:{original:inverse,broken:range,restored:solution}},r=>{
   answers[r.name]=r.y;scores();
   const label={original:'Исходный порядок проверен.',broken:'Перестановка проверена.',restored:'Все три варианта проверены.'}[r.name];
   put('status',label+' Считаем результаты на 2 974 фразах.');
  });
  if(n===N&&equal(answers.original,answers.restored)!==2*C)throw Error('Карта восстановлена, но решения различаются');
  if(steps.includes(choice())){
   probes.set(lang()+'.'+choice(),{seed,n});
   el(choice()).querySelector('strong').textContent=n+'/384';
  }
  put('progress','20 шагов · готово');
  put('status',n===N?'Все каналы на месте. Проверьте ответы модели ниже или повторите опыт без фильтра.':'Порядок восстановлен частично. Ошибки видны на карте и в ответах классификатора.');
  el('repeat').hidden=false;
 }catch(err){
  put('progress','Ошибка');
  put('status','Расчёт прерван. '+String(err.message||err)+'. Попробуйте современный браузер с поддержкой WebAssembly SIMD.');
 }finally{clearInterval(timer);update();lock(false);}
}
for(const id of ['lang','cond'])el(id).addEventListener('change',reset);
el('choice').addEventListener('change',()=>{if(special.includes(choice()))el('cond').value='small';reset()});
for(const tag of steps)el(tag).onclick=()=>{el('cond').value='small';el('choice').value=tag;run(true)};
el('run').onclick=()=>run(false);
el('repeat').onclick=()=>run(true);
el('back').onclick=()=>{example=(example+local().samples.length-1)%local().samples.length;sample()};
el('next').onclick=()=>{example=(example+1)%local().samples.length;sample()};
reset();
