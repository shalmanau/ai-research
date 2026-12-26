'use strict';
const byId=id=>document.getElementById(id);
const presets={
 full:['Исходная E5','Складываем вход с исходным ответом полносвязной ветви. Здесь 1 181 568 параметров.'],
 skip:['Отключить ветвь','Убираем полносвязную ветвь полностью. Следом остаётся финальная нормировка.'],
 project:['Проекция · 768 чисел','Вместо всей ветви вычитаем проекцию на два направления, найденных по весам. Два вектора по 384 числа.'],
 teacher:['Регрессия по данным','Линейная поправка ранга два со смещением обучена предсказывать исходный ответ ветви по 20 177 токенам.'],
 plane100:['Убрать компенсацию','Убираем только изменчивую часть ответа исходной ветви в двух найденных направлениях.'],
 orth0:['Сместить в сторону','Вносим поправку точно такой же длины для каждого токена, как при удалении компенсации, но в перпендикулярной плоскости.']
};
const X=compactFloats(data.X),W=compactFloats(data.W),indices=Array.from({length:384},(_,i)=>i);
const buttons={},summaryRows={},cells=[];
let mode='project',result=null,permutation=null,active=false,lastSeed=null;
const percent=(x,n=1)=>x.toLocaleString('ru-RU',{style:'percent',minimumFractionDigits:n,maximumFractionDigits:n});
function showLabel(box,id,pred,truth){
 byId(id).textContent=pred==null?'…':ACTIONS[pred];
 if(pred==null)delete byId(box).dataset.ok;else byId(box).dataset.ok=String(pred===truth);
}
function showQuery(){
 const languages=byId('lang').value;
 const q=data.queries.filter(x=>x.language===languages)[Number(byId('which').value)];
 const v=directResult(data,q,mode,X,W);
 byId('phrase').textContent=q.text;
 byId('translation').textContent=q.language==='ko'?'Английская версия · '+q.english:'Английская версия из тестовой части MASSIVE';
 byId('sample').textContent='ID '+q.id+' · '+v.tokens+' позиций с учётом префикса и служебных токенов';
 byId('answerKey').textContent=ACTIONS[q.gold];
 byId('cosine').textContent=Math.min(v.cosine,1).toFixed(5).replace('.',',');
 byId('signal').textContent=percent(v.remaining,2);
 showLabel('resultA','base',v.original,q.gold);
 showLabel('resultB','altered',v.guess,q.gold);
 const scrambled=permutation?orderResult(v.x,permutation,indices,X,W):null;
 const restored=result?orderResult(v.x,permutation,result.pi,X,W):null;
 showLabel('resultC','broken',scrambled,q.gold);
 showLabel('resultD','restored',restored,q.gold);
 let text='После запуска здесь появятся ответы для нового порядка.';
 if(result){
  text=result.hits===384?'Все индексы возвращены. Ответ после восстановления совпадает с ответом изменённой модели.':
   (restored===v.guess?'Порядок восстановлен с ошибками, но на этом примере ответ совпал с ответом изменённой модели.':'Ошибки в найденном порядке изменили решение классификатора.');
 }
 byId('readout').textContent=text;
 return {gold:q.gold,original:v.original,selected:v.guess,scrambled,restored,cosine:v.cosine,remaining:v.remaining};
}
function clear(){
 result=null;permutation=null;
 byId('fill').style.width='0';
 byId('score').textContent='… / 384';
 byId('status').textContent='Нажмите «Восстановить». Другой номер изменит только перестановку.';
 for(const b of cells)delete b.dataset.found;
 showQuery();
}
function choose(next){
 if(active)return;
 mode=next;
 for(const tag of Object.keys(presets)){
  buttons[tag].setAttribute('aria-pressed',String(tag===mode));
  summaryRows[tag].classList.toggle('selected',tag===mode);
 }
 byId('note').textContent=presets[mode][1];
 if(permutation)run(false);else clear();
}
function alignPackets(left,right){
 return new Promise((resolve,reject)=>{
  const url=URL.createObjectURL(new Blob([engine],{type:'text/javascript'}));
  const worker=new Worker(url); URL.revokeObjectURL(url);
  const end=()=>worker.terminate();
  worker.onmessage=({data:r})=>{
   if(r.step){byId('fill').style.width=(5*r.step)+'%';return;}
   end();
   if(r.error){reject(Error(r.error));return;}
   resolve(r.result);
  };
  worker.onerror=e=>{end();reject(Error(e.message||'Ошибка WebAssembly'));};
  worker.postMessage({job:'solve',left,right,codec:'f16',mix:false,receiver:true,normal:data.normal,wasm:data.wasm});
 });
}
async function run(fresh){
 if(active)return;
 let seed=Number(byId('seed').value);
 if(fresh){do{seed=crypto.getRandomValues(new Uint32Array(1))[0];}while(!seed||seed===lastSeed);}
 if(!Number.isInteger(seed)||seed<=0||seed>4294967295){clear();byId('status').textContent='Введите целый номер от 1 до 4 294 967 295.';return;}
 clear();
 active=true;lastSeed=seed;byId('seed').value=seed;
 const controls=[...Object.values(buttons),byId('run'),byId('again'),byId('seed')];
 controls.forEach(b=>b.disabled=true);
 try{
  permutation=positionOrder(seed);
  byId('status').textContent='Ищем три слабых направления и уточняем соответствие по связям.';
  showQuery();
  const answer=await alignPackets(bytesOf(data.source),scramble(data.target[mode],permutation));
  result=evaluateOrder(permutation,answer);
  byId('score').textContent=result.hits+' / 384';
  byId('fill').style.width='100%';
  byId('status').textContent=result.accepted?'Проверка согласованности пройдена. Точный счёт получен по известной перестановке.':'Проверка согласованности отклонила карту. Показываем результат её применения.';
  cells.forEach((b,i)=>{b.dataset.found=String(result.found[i]);});
  showQuery();
 }catch(e){clear();byId('status').textContent='Ошибка расчёта. '+e.message;}
 finally{active=false;controls.forEach(b=>b.disabled=false);}
}
for(const [tag,[title]] of Object.entries(presets)){
 const button=document.createElement('button');button.textContent=title;button.id='choose-'+tag;button.onclick=()=>choose(tag);
 buttons[tag]=button;byId('presets').append(button);
 const tr=document.createElement('tr');summaryRows[tag]=tr;
 const r=data.metrics[tag];
 for(const value of [title,r.hits+' / 384',...['en_direct','en_mapped','ko_direct','ko_mapped'].map(t=>percent(r[t]/2974,2))]){
  const td=document.createElement('td');td.textContent=value;tr.append(td);
 }
 byId('fixed').append(tr);
}
for(let i=0;i<8;i++){
 const opt=document.createElement('option');opt.value=String(i);opt.textContent='№ '+(i+1)+' · ID '+data.queries[i].id;
 byId('which').append(opt);
}
for(let i=0;i<384;i++){
 const el=document.createElement('span');el.setAttribute('aria-hidden','true');byId('grid').append(el);cells.push(el);
}
byId('lang').onchange=showQuery;byId('which').onchange=showQuery;
byId('run').onclick=()=>run(false);byId('again').onclick=()=>run(true);
byId('seed').oninput=()=>{if(!active)clear();};
choose(mode);
