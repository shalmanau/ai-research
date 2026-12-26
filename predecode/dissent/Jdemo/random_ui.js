const byId=id=>document.getElementById(id);
const labels={uniform12:'Случайные токены',normal12:'Гауссов шум',real_moment3:'Английские команды'};
const modes=Object.keys(labels);
const buttons={},cells=[];
let selected=modes[0],answers={},active=false,trial=0;
function selectSource(mode){
 selected=mode;
 const v=answers[selected];
 for(const m of modes){
  buttons[m].setAttribute('aria-pressed',String(m===mode));
  buttons[m].lastChild.textContent=answers[m]?answers[m].hits+' / 384':'… / 384';
  buttons[m].disabled=!answers[m];
 }
 cells.forEach((b,i)=>{
  if(v)b.dataset.hit=v.found[i];else delete b.dataset.hit;
 });
 byId('accepted').textContent=v?((v.accepted?'Проверка согласованности пройдена. ':'Проверка согласованности отклонила карту. ')+' Точность выше определена по известному ответу.'):'После расчёта выберите строку, чтобы проверить любой канал. Эти результаты считаются заново.';
 trace();
}
function trace(){
 const idx=Number(byId('channel').value)-1,v=answers[selected];
 cells.forEach((b,i)=>b.classList.toggle('current',i===idx));
 byId('which').textContent='Канал '+(idx+1);
 byId('trace').textContent=v?'Верная позиция '+(v.correct[idx]+1)+' · Найдена '+(v.pi[idx]+1)+(v.found[idx]?' · Совпало':' · Ошибка'):'Позиции появятся после сравнения.';
}
function reset(){
 if(active)return;
 const lang=byId('language').value,n=data.target[lang].n;
 byId('targetTitle').textContent=n+([2,3,4].includes(n%10)?' настоящих предложения':' настоящих предложений');
 byId('targetNote').textContent=lang==='tha'?'Пример отказа. После вычитания среднего осталось не более 35 независимых направлений для 384 каналов.':(['ru','ko'].includes(lang)?'Этот язык использовался при выборе входа.':'Этот язык отложили для проверки входа.')+' Статистика получена по фразам Tatoeba.';
 byId('status').textContent='Нажмите кнопку. Номер задаёт только перестановку.';
 byId('fill').style.width='0';
 answers={};selectSource(modes[0]);
}
function fit(left,right,index){
 return new Promise((resolve,reject)=>{
  const url=URL.createObjectURL(new Blob([engine],{type:'text/javascript'}));
  const worker=new Worker(url); URL.revokeObjectURL(url);
  const end=()=>worker.terminate();
  worker.onmessage=({data:r})=>{
   if(r.step){byId('fill').style.width=(100*(index+r.step/20)/modes.length)+'%';return;}
   end();
   if(r.error){reject(Error(r.error));return;}
   resolve(r.result);
  };
  worker.onerror=e=>{end();reject(Error(e.message||'Ошибка WebAssembly'));};
  worker.postMessage({job:'solve',left,right,codec:'f16',mix:false,receiver:true,normal:data.normal,wasm:data.wasm});
 });
}
async function run(automatic){
 if(active)return;
 const s=byId('seed');
 let seed=Number(s.value);
 if(automatic){
  do{seed=crypto.getRandomValues(new Uint32Array(1))[0];}while(!seed||seed===trial);
 }
 if(!Number.isInteger(seed)||seed<=0||seed>4294967295){byId('status').textContent='Введите целый номер от 1 до 4 294 967 295.';return;}
 s.value=seed;
 reset();
 active=true;trial=seed;
 const controls=['again','run','seed','language'].map(byId);
 controls.forEach(b=>b.disabled=true);
 const p=positionOrder(seed);
 const H=scramble(data.target[byId('language').value].input,p);
 try{
  for(const [j,m] of modes.entries()){
   byId('status').textContent='Расчёт '+(j+1)+' из 3 · '+labels[m].toLowerCase();
   const v=await fit(bytesOf(data.source[m]),H,j);
   answers[m]=evaluateOrder(p,v);
   selectSource(selected);
  }
  byId('status').textContent='Готово. Выберите строку сравнения или канал.';
 }catch(error){byId('status').textContent='Расчёт остановлен. '+error.message;}
 finally{active=false;controls.forEach(b=>b.disabled=false);}
}
for(const [l,name] of Object.entries(data.names)){
 const option=document.createElement('option');
 option.value=l;option.textContent=name;byId('language').append(option);
}
for(const id of data.sample[0]){
 const mark=document.createElement('span');mark.textContent=id;byId('tokens').append(mark);
}
for(const m of modes){
 const b=document.createElement('button');b.className='method';
 for(const text of [labels[m],'… / 384']){
  const part=document.createElement('span');part.textContent=text;b.append(part);
 }
 b.onclick=()=>selectSource(m);buttons[m]=b;byId('results').append(b);
 const [n,d]=data.stats[m];
 const row=document.createElement('div');row.className='row';
 row.innerHTML='<header><div>'+labels[m]+'</div><b>'+n.toLocaleString('ru-RU')+' / '+d.toLocaleString('ru-RU')+'</b></header><div class="bar"><span style="width:'+(100*n/d)+'%"></span></div>';
 byId('published').append(row);
}
for(let i=0;i<384;i++){
 const b=document.createElement('button');b.tabIndex=-1;b.className='cell';
 b.title='Канал '+(i+1);b.setAttribute('aria-label',b.title);
 b.onclick=()=>{byId('channel').value=i+1;trace();};
 cells.push(b);byId('grid').append(b);
}
byId('channel').oninput=trace;
byId('language').onchange=reset;
byId('run').onclick=()=>run(true);
byId('again').onclick=()=>run(false);
reset();
