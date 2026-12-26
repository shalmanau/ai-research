'use strict';
const byId=id=>document.getElementById(id);
const show=(id,t)=>byId(id).textContent=t;
const formatted=(x,d=0)=>x.toLocaleString('ru-RU',{minimumFractionDigits:d,maximumFractionDigits:d});
const plain=x=>formatted(x);
const ratio=(x,d=3)=>formatted(100*x,d)+'%';
const trials=['f32','f16','receiver','chol16','chol_mu8','joint_shuffle'];
const titles={
 f32:'Полная запись F32',f16:'Напрямую F16',receiver:'F16 с поправкой при чтении',f16_psd:'F16 с исправлением спектра',chol16:'Холецкий F16',root16:'Симметричный корень F16',
 raw8:'Напрямую int8',mu8:'Напрямую μ8',chol8:'Холецкий int8',chol_mu8:'Холецкий μ8',root8:'Симметричный корень int8',root_mu8:'Симметричный корень μ8',
 eig2_i8:'μ8 и два направления int8',eig3_i8:'μ8 и три направления int8',eig3_f16:'μ8 и три направления F16',
 joint_shuffle:'F32, испорчены q₂ и q₃',independent_shuffle:'F32, независимое перемешивание',swap_numerators:'F32, обмен q₂ и q₃ с одной стороны',swap_both:'F32, обмен с обеих сторон'
};
const names=['f32','f16','receiver','f16_psd','chol16','root16','raw8','mu8','chol8','chol_mu8','root8','root_mu8','eig2_i8','eig3_i8','eig3_f16','joint_shuffle','independent_shuffle','swap_numerators','swap_both'];
const annotations={
 f32:'Исходные таблицы переданы точно. По этой строке считаем сходство двух направлений для других форматов.',
 f16:'Округлили каждое число таблицы до 16 бит. Сравните ошибку таблицы с тем, насколько развернулось второе направление.',
 receiver:'Мы повторно использовали те же байты F16. Сходство исходных направлений до поправки то же. При чтении выбираем новые оси внутри общего пространства из трёх слабых направлений. Устройство, передавшее таблицу, ничего не пересчитывает.',
 chol16:'При том же числе байтов запишем треугольный множитель Холецкого. Умножая его на собственную транспонированную копию, восстанавливаем связи и слабые направления.',
 chol_mu8:'Оставили 8 бит вне диагонали множителя, применив логарифмическое сжатие. Общая ошибка выросла. Сравните, насколько сохранились два важных направления и ответы классификатора.',
 joint_shuffle:'Обе таблицы переданы без искажений. В одной таблице алгоритму дали значения q₂ и q₃ от других каналов. Это контроль роли слабых направлений отдельно от точности записи.'
};
const source=fullCorrelation(BASE.K),target=fullCorrelation(BASE.H);
const asFloats=s=>new Float32Array(decodeStr(s).buffer);
const weights=asFloats(BASE.W),xt=asFloats(BASE.X),T=asFloats(BASE.T);
const original=predictTiny(T,xt,weights);
const taskNames=[THEMES,ACTIONS];
const runtime=URL.createObjectURL(new Blob([ENGINE],{type:'text/javascript'}));
let selected=false,active=false,index=0,mode='f32',results={},inverse=[],broken=[],trialNumber=null;
let permutation=[],distorted;
const liveRows={},cells=[];
const before=['','Байт / таблица','Ошибка','Сходство q₂','Сходство q₃','Из 384','Из 24 ответов'];
function element(tag,parent,text){
 const z=document.createElement(tag);parent.appendChild(z);
 if(text!==undefined)z.textContent=text;
 return z;
}
function appendRow(parent,entries,labels){
 const row=element('tr',parent);
 entries.forEach((v,j)=>{const td=element('td',row,v);if(labels)td.dataset.name=labels[j]});
 return row;
}
for(const [id,k] of [['16','f16'],['Chol','chol16'],['8','chol_mu8']]){
 show('score'+id,plain(BASE.pool[k].hits));
 byId('bar'+id).style.width=100*BASE.pool[k].hits/7680+'%';
}
for(const k of names){
 const q=BASE.pool[k];
 appendRow(byId('pool'),[titles[k],plain(q.bytes_per_matrix),plain(q.hits),q.exact,q.accepted,q.accepted_wrong],['','Байт / таблица','Из 7 680','Точных карт','Принято','С ошибкой']);
}
for(const k of trials){
 const row=appendRow(byId('live'),['',plain(BASE.pool[k].bytes_per_matrix),'—','—','—','—','—'],before);
 const button=element('button',row.cells[0],titles[k]);button.disabled=true;
 button.addEventListener('click',()=>{selected=true;select(k)});
 const option=element('option',byId('view'),titles[k]);option.value=k;option.disabled=true;
 liveRows[k]={row,button,option};
}
for(let i=0;i<TD;i++){
 const cell=element('span',byId('grid'));
 cells.push(cell);cell.className='cell';
 cell.addEventListener('click',()=>{byId('channel').value=String(i+1);updateFeature()});
}
function execute(data,onstep,transfer=[]){
 return new Promise((resolve,reject)=>{
  const w=new Worker(runtime);
  const close=()=>w.terminate();
  w.addEventListener('error',e=>{close();reject(Error(e.message||'Ошибка запуска вычислителя'))});
  w.addEventListener('message',({data:reply})=>{
   if(reply.step){if(onstep)onstep(reply.step);return;}
   close();
   if(reply.error)reject(Error(reply.error));else resolve(reply.result);
  });
  w.postMessage(data,transfer);
 });
}
function sample(){
 const r=results[mode],s=BASE.samples[index];
 show('example',(index+1)+' из '+BASE.samples.length);
 show('sentence','«'+s.text+'»');
 const box=byId('samplerows');box.replaceChildren();
 for(const [name,y,color] of [['По разметке',s.gold,false],['Исходный',original[index],false],['Перепутан',broken[index],true],['Восстановлен',r.actual[index],true]]){
  const tr=appendRow(box,[name,...taskNames.map((t,j)=>t[y[j]])]);
  if(color)tr.dataset.ok=String(y[1]===original[index][1]);
 }
 show('samplemethod',titles[mode]+'. Среди 24 решений совпало с исходными после перестановки '+countEqual(original,broken)+', после восстановления '+r.same+'.');
}
function updateFeature(){
 if(!results[mode])return;
 const i=Number(byId('channel').value)-1,j=inverse[i],r=results[mode],k=r.pi[i];
 cells.forEach((cell,idx)=>cell.dataset.focus=String(i===idx));
 show('statement','У канала № '+(i+1)+' настоящее место '+(j+1)+'. Алгоритм выбрал '+(k+1)+'. '+(j===k?'Совпадение.':'Ошибка.'));
 byId('statement').className=j===k?'good':'bad';
 const box=byId('featrows');box.replaceChildren();
 for(const [label,z,idx] of [['Английский канал',r.x,i],['Русский до передачи',mode==='receiver'?results.f32.referenceY:results.f32.y,j],['Русский после',r.y,j],['Выбранный алгоритмом',r.y,k]]){
  appendRow(box,[label,formatted(z[0][idx],3),formatted(z[1][idx],3)]);
 }
}
function select(k){
 if(!results[k])return;
 mode=k;
 const r=results[mode];
 byId('view').value=k;
 for(const t of trials){
  liveRows[t].row.dataset.active=String(k===t);
  liveRows[t].button.setAttribute('aria-pressed',String(k===t));
 }
 cells.forEach((cell,i)=>{
  const ok=r.pi[i]===inverse[i];cell.dataset.hit=String(ok);
  cell.title='Канал '+(i+1)+' · найдено место '+(r.pi[i]+1)+' · '+(ok?'верно':'ошибка');
 });
 byId('explore').hidden=false;
 show('explanation',annotations[k]+' Повторное назначение строк '+(r.accepted?'подтвердило':'не подтвердило')+' этот порядок. Выберите строку опыта, чтобы проверить любой канал и ответы ниже.');
 updateFeature();sample();
}
function updateRepeat(){
 const s=byId('seed').value;
 byId('repeat').disabled=active||!/^\d{1,10}$/.test(s)||!(Number(s)>0&&Number(s)<=4294967295);
}
function displayResult(k){
 const r=results[k],{row,button,option}=liveRows[k];
 [plain(r.bytes),ratio(r.relative,4),formatted(r.cos[1],5),formatted(r.cos[2],5),r.hits,r.same].forEach((value,i)=>row.cells[i+1].textContent=value);
 row.cells[5].className=r.hits===384?'good':'bad';
 row.cells[6].className=r.same===24?'good':'bad';
 button.disabled=false;option.disabled=false;
 if(!selected&&(k==='f32'||k==='f16'))select(k);
}
function tick(i,a,event){
 show('scope',i+' / '+trials.length);show('status',event);
 byId('progress').value=i*20+a;
}
async function run(id){
 if(active)return;
 active=true;selected=false;trialNumber=id;index=0;mode='f32';results={};
 byId('run').disabled=true;byId('seed').disabled=true;byId('seed').value=String(id);updateRepeat();
 byId('explore').hidden=true;
 for(const k of trials){
  const {row,button,option}=liveRows[k];button.disabled=true;option.disabled=true;row.dataset.active='false';
  for(let j=2;j<=6;j++){row.cells[j].textContent='—';row.cells[j].className='';}
 }
 try{
  show('explanation','Все шесть строк используют одну перестановку. Пока идут вычисления, уже готовые строки можно открыть.');
  permutation=newOrder(id);
  inverse=[];permutation.forEach((k,i)=>inverse[k]=i);
  const H=permuteCorrelation(target,permutation);
  distorted=reorderedQueries(T,permutation);
  broken=predictTiny(distorted,xt,weights);
  let saved=null;
  for(let i=0;i<trials.length;i++){
   const k=trials[i],mix=k==='joint_shuffle',receiver=k==='receiver',codec=mix?'f32':receiver?'f16':k;
   tick(i,0,titles[k]+(receiver?' · те же данные F16':' · запись двух таблиц'));
   const {left,right,relative}=receiver?saved:await execute({job:'pack',codec,K:source,H});
   if(k==='f16')saved={left:left.slice(),right:right.slice(),relative};
   const bytes=left.byteLength;
   if(bytes!==BASE.pool[k].bytes_per_matrix||right.byteLength!==bytes)throw Error('Размер данных расходится с протоколом');
   tick(i,1,titles[k]+' · поиск слабых направлений');
   const r=await execute({job:'solve',codec,mix,receiver,left,right,normal:BASE.normal,wasm:BASE.wasm},n=>tick(i,n,titles[k]+' · шаг '+n+' из 20'),[left.buffer,right.buffer]);
   const hits=r.pi.reduce((n,x,j)=>n+(inverse[j]===x),0);
   const actual=predictTiny(reorderedQueries(distorted,r.pi),xt,weights),same=countEqual(original,actual);
   if(hits===TD&&same!==2*original.length)throw Error('Нет совпадения исходной модели');
   const ref=i===0?r:results.f32;
   const cos=ref.vectors.map((v,j)=>directionCos(v,r.vectors[j]));
   results[k]={...r,hits,actual,same,cos,relative,bytes};
   displayResult(k);
  }
  tick(trials.length,0,'Готово. Выберите способ в таблице и сравните ответы модели.');
  if(!selected)select('receiver');
 }catch(e){show('status','Расчёт прерван. '+String(e.message||e)+'. Нужен современный браузер с WebAssembly SIMD.');}
 finally{active=false;byId('run').disabled=false;byId('seed').disabled=false;updateRepeat();}
}
byId('channel').addEventListener('input',updateFeature);
byId('view').addEventListener('change',e=>{selected=true;select(e.target.value)});
for(const [id,d] of [['prev',-1],['next',1]])byId(id).addEventListener('click',()=>{index=(index+d+original.length)%original.length;sample()});
byId('run').addEventListener('click',()=>run(crypto.getRandomValues(new Uint32Array(1))[0]||1));
byId('seed').addEventListener('input',updateRepeat);
byId('repeat').addEventListener('click',()=>run(Number(byId('seed').value)));
