'use strict';
const byId=id=>document.getElementById(id);
let working=false,seed=null,input=null,shown=null,truth=null,answer=null,method='l1',flips=0;
const cells=[];
function methodButtons(){
 for(const m of ['first','l1']){
  byId(m).setAttribute('aria-pressed',String(m===method));
  byId(m+'Score').textContent=answer?compareSigns(answer[m],truth)+' / 384':'… / 384';
 }
}
function reset(){
 if(working)return;
 answer=null;seed=null;truth=null;input=null;shown=null;flips=0;
 byId('flip').disabled=true;byId('anchor').disabled=true;byId('anchor').checked=false;
 const meta=data[byId('lang').value];
 byId('inputInfo').textContent=meta.n+' предложений · '+(meta.n<384?'Проверка при нехватке данных.':'Сжатая матрица F16. Меняется порядок и знак каждой выбранной позиции.');
 byId('status').textContent='Нажмите «Определить знаки». Вторая таблица и веса не используются.';
 byId('comparison').textContent='После расчёта выберите любой из двух способов.';
 byId('score').textContent='… / 384';byId('bytes').textContent='… байт';
 byId('orientation').textContent='Без подсказки программа всегда считает первую позицию положительной.';
 for(const b of cells)delete b.dataset.found;
 methodButtons();
}
function render(){
 methodButtons();
 if(!answer)return;
 const use=byId('anchor').checked;
 const correction=use?truth[0]:1;
 const pred=answer[method],matches=pred.map((v,i)=>v*correction===truth[i]);
 const current=applySigns(input,truth);
 const delta=current.reduce((s,v,i)=>s+(v!==shown[i]),0);
 cells.forEach((b,i)=>b.dataset.found=String(matches[i]));
 byId('score').textContent=matches.filter(Boolean).length+' / 384';
 byId('comparison').textContent=method==='l1'?'Проверено 294 144 варианта, включая повторы. Внизу видна выбранная ориентация.':'Использован собственный вектор с наименьшим собственным значением. Внизу видна выбранная ориентация.';
 byId('orientation').textContent=use?'Открыт один бит. Знак первой позиции '+(truth[0]>0?'положительный.':'отрицательный.'):'Первая позиция принята за положительную. Эта договорённость оставляет две возможные ориентации.';
 byId('bytes').textContent=flips?delta+' байт':'Нажмите «Обратить»';
}
function solveOne(bytes){
 return new Promise((resolve,reject)=>{
  const url=URL.createObjectURL(new Blob([engine],{type:'text/javascript'})),w=new Worker(url); URL.revokeObjectURL(url);
  w.onmessage=({data:r})=>{w.terminate();if(r.error)reject(Error(r.error));else resolve(r.answer);};
  w.onerror=e=>{w.terminate();reject(Error(e.message||'Ошибка вычисления'));};
  w.postMessage(bytes);
 });
}
async function run(fresh){
 if(working)return;
 let v=Number(byId('seed').value);
 if(fresh){do{v=crypto.getRandomValues(new Uint32Array(1))[0];}while(!v||v===seed);}
 reset();
 if(!Number.isInteger(v)||v<=0||v>4294967295){byId('status').textContent='Введите целый номер от 1 до 4 294 967 295.';return;}
 working=true;seed=v;byId('seed').value=v;
 const controls=['lang','seed','run','fresh'].map(byId);
 controls.forEach(b=>b.disabled=true);
 try{
  const meta=data[byId('lang').value];
  input=scramble(meta.packet,positionOrder(v));
  truth=randomSigns(v);shown=applySigns(input,truth);
  byId('status').textContent='Ищем слабые направления и перебираем области на сфере.';
  answer=await solveOne(shown);
  byId('status').textContent='Готово. Вычислитель получил одну таблицу. Проверка правильности выполнена отдельно.';
  byId('flip').disabled=false;byId('anchor').disabled=false;
  render();
 }catch(e){byId('status').textContent='Ошибка расчёта. '+e.message;}
 finally{working=false;controls.forEach(b=>b.disabled=false);}
}
for(const [lang,meta] of Object.entries(data)){
 const opt=document.createElement('option');opt.value=lang;opt.textContent=meta.title;byId('lang').append(opt);
}
for(let i=0;i<384;i++){
 const cell=document.createElement('span');cell.setAttribute('aria-hidden','true');byId('grid').append(cell);cells.push(cell);
}
byId('anchor').onchange=render;
byId('flip').onclick=()=>{truth=truth.map(x=>-x);flips++;render();};
byId('seed').oninput=reset;byId('lang').onchange=reset;
byId('run').onclick=()=>run(false);byId('fresh').onclick=()=>run(true);
for(const m of ['first','l1'])byId(m).onclick=()=>{method=m;render();};
reset();
