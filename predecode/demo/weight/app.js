'use strict';
const by=id=>document.getElementById(id);
const show=(id,yes)=>{by(id).hidden=!yes;};
const set=(id,x)=>{by(id).textContent=x;};
const press=(o,yes)=>o.setAttribute('aria-pressed',String(yes));
const each=(sel,fn)=>document.querySelectorAll(sel).forEach(fn);
const fmt=(x,n=1)=>Number(x).toLocaleString('ru-RU',{maximumFractionDigits:n,minimumFractionDigits:n,useGrouping:false}).replace('-','−');
const signed=x=>((x>0&&x!==.49609375)?'+':'')+String(x).replace('.',',').replace('-','−');
const degree=n=>fmt(n,1)+'°';
const pct=n=>n<.00005?'<0,01%':fmt(100*n,n<.1?2:1)+'%';
const escapeHTML=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function options(el,strings){strings.forEach((s,i)=>el.add(new Option(s,i)));}
let mode='static',setting=1,worker=null,ready=false,busy=false,result=null,tag=0,picked=-24;
function rounding(w){
  const u=new Float32Array([w]),v=new Uint32Array(u.buffer);
  v[0]=(v[0]+32767+((v[0]>>>16)&1))&0xffff0000;
  return u[0];
}
function state(){
  if(mode==='live')return result;
  const sample=data.prompts[+by('item').value];
  return {text:sample.text,lex:data.lex,base:sample.rows[0],edited:sample.rows[setting]};
}
function visibleWord(token){
  if(token==='\n')return '↵';
  if(!token.trim())return token===' '?'пробел':'пробелы';
  return token.trim();
}
function card(q,ref,k,kind,heading){
  const tok=ref.top[k],winner=tok[0][0];
  const format=id=>escapeHTML(visibleWord(q.lex[id]));
  let text='<section class="card '+kind+'"><div class="head">'+heading+'<span>'+k+' проходов</span></div>';
  text+='<div class="winner" data-token="'+winner+'">'+format(winner)+'</div><div class="ranks">';
  for(const [id,p] of tok.slice(0,3)){
    text+='<div class="rank"><span class="name" title="ID '+id+' · '+format(id)+'">'+format(id)+'</span>';
    text+='<span class="bar"><i style="width:'+Math.min(100,p*100)+'%"></i></span><b>'+pct(p)+'</b></div>';
  }
  return text+'</div></section>';
}
const peak=arr=>arr.slice(3).indexOf(Math.max(...arr.slice(3)))+4;
function chart(){
  const q=state();if(!q||by('display').hidden)return;
  const W=by('plot').clientWidth;if(W<120)return;
  const after=q.edited.angle,before=q.base.angle;
  const K=+by('depth').value,hi=Math.min(180,Math.max(60,Math.ceil(Math.max(...before.slice(3),...after.slice(3))/15)*15));
  const H=W<400?203:230,bottom=H-32;
  const left=41,dx=(W-left-13)/8;
  const x=i=>left+dx*(i-4),y=a=>bottom-(bottom-17)*a/hi;
  const a=peak(before),b=peak(after);
  let stream='<svg width="100%" height="'+H+'" viewBox="0 0 '+W+' '+H+'" role="img" aria-label="Наибольший поворот после третьего шага. Исходная сеть — шаг '+a+', после замены — '+b+'."><g font-size="12" fill="#4a635f" font-family="Arial, sans-serif">';
  for(let i=0;i<4;i++){
    const v=i*hi/3;
    stream+='<path d="M'+left+' '+y(v)+' H'+(W-10)+'" stroke="#dce4df"/><text x="1" y="'+(y(v)+4)+'">'+Math.round(v)+'°</text>';
  }
  stream+='<path d="M'+x(K)+' 9 V'+(bottom+5)+'" stroke="#284445" stroke-dasharray="4 4"/>';
  for(let j=4;j<=12;j++){
    if(j===K)stream+='<circle r="11" cx="'+x(j)+'" cy="'+(H-13)+'" fill="#183c3b"/>';
    stream+='<text x="'+x(j)+'" y="'+(H-9)+'" text-anchor="middle" fill="'+(j===K?'white':'#4a635f')+'">'+j+'</text>';
  }
  for(const [r,color,which] of [[before,'#bd5b22','Исходный'],[after,'#086956','С заменой']]){
    const points=r.slice(3).map((v,i)=>x(i+4)+','+y(v)).join(' ');
    stream+='<polyline points="'+points+'" fill="none" stroke="'+color+'" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>';
    for(let j=4;j<=12;j++){
      stream+='<circle cx="'+x(j)+'" cy="'+y(r[j-1])+'" r="'+(j===K?5:3.3)+'" fill="'+color+'" stroke="white" stroke-width="1.2"><title>'+which+' · '+j+' · '+degree(r[j-1])+'</title></circle>';
    }
  }
  by('plot').innerHTML=stream+'</g></svg>';
  set('pk',a+' → '+b);
  set('desc','На шаге '+K+' поворот исходной сети составил '+degree(before[K-1])+', после замены — '+degree(after[K-1])+'. Пик отмечает наибольший поворот за шаги 4–12. Он может не совпадать с лучшим ответом.');
}

function draw(){
  const q=state(),live=mode==='live',i=+by('item').value,k=+by('depth').value;
  show('display',!!q);show('settings',!live);by('tuner').classList.toggle('single',live);
  each('[data-prompt]',el=>press(el,+el.dataset.prompt===i));
  each('[data-w]',el=>press(el,+el.dataset.w===setting));
  each('[data-step]',el=>press(el,+el.dataset.step===k));
  set('k',String(k));if(!q)return;
  set('question',q.text);by('question').parentElement.classList.toggle('program',q.text.includes('\n'));
  set('mtype',live?'Расчёт на устройстве':'Сохранённый расчёт');
  set('vocabulary',live?'Выбор только среди 28 имён':'Весь словарь · 128 256 токенов');
  by('predictions').innerHTML=card(q,q.base,k,'','Исходный вес')+card(q,q.edited,k,'alt','Вес '+signed(q.edited.weight))+card(q,q.base,10,'ref','Исходная сеть');
  const a=q.base.top[k][0][0],b=q.edited.top[k][0][0],c=q.base.top[10][0][0];
  let msg;
  if(live){
    const first=a===q.goal,last=b===q.goal;
    msg='Заданное имя — '+q.lex[q.goal]+'. '+(first?(last?'Оба варианта его воспроизвели.':'После замены модель ошиблась.'):(last?'После замены модель воспроизвела имя.':'Оба варианта выбрали другое имя.'));
    msg+=' Вероятности пересчитаны среди 28 имён.';
  }else if(a!==b&&b===c)msg='После замены первый выбор совпал с ответом исходной сети на десятом проходе.';
  else if(a!==b&&a===c)msg='После замены исчезло совпадение с ответом исходной сети на десятом проходе.';
  else if(a===b)msg='Первый выбор у двух вариантов одинаков. Сравните вероятности продолжений.';
  else msg='Все три ответа различаются. По этому примеру видно, что совпадение не гарантировано.';
  set('note',msg);
  const g=q.edited.gate[2],other=q.edited.other[2];
  set('gate',fmt(g));set('other',fmt(other));
  set('specific',g>10&&other< -8?'Для этой фразы на третьем шаге нейрон выделяет только первую позицию. На последующих шагах картина может измениться.':'На этой фразе разделение позиций на третьем шаге менее выражено. Оно зависит от входных токенов и значения веса.');
  set('key','Вес '+signed(q.edited.weight));
  chart();
}
function modeIs(x){
  mode=x;
  press(by('static'),x==='static');press(by('live'),x==='live');
  show('work',x==='live');show('example',x==='static');
  draw();
}
function status(s='',p=null,error=false){
  set('status',s);by('status').classList.toggle('problem',error);show('progress',p!==null);
  if(p!==null)by('progress').value=p;
}
function updateDial(v){
  picked=rounding(v);by('value').value=String(picked);set('actual',signed(picked));
  by('value').setAttribute('aria-valuetext',signed(picked));
  each('[data-set]',b=>press(b,+b.dataset.set===picked));
}
function change(){
  result=null;draw();status('Нажмите «Рассчитать», чтобы получить новый ответ.');
}
function pending(yes){
  busy=yes;each('#controls input,#controls select,#controls button,#start,#source',v=>{v.disabled=yes;});
  by('reset').disabled=yes;
}
function fail(s){
  if(worker){worker.terminate();worker=null;}
  pending(false);ready=false;result=null;show('preflight',true);show('controls',false);
  status(s,null,true);draw();
}
function kickoff(){
  if(!ready||busy)return;
  const role=+by('pet').value,person=+by('person').value,slot=data.combo.entries[role],ids=slot[person].ids;
  const options=slot.map(v=>v.goal);
  result=null;draw();pending(true);status('Рассчитываю исходный вариант и вариант с новым весом…',0);
  worker.postMessage({kind:'predict',signature:++tag,ids,options,weight:picked});
}
function unpack(s){
  if(typeof Uint8Array.fromBase64==='function')return Uint8Array.fromBase64(s);
  const z=atob(s),a=new Uint8Array(z.length);
  for(let j=0;j<a.length;j++)a[j]=z.charCodeAt(j);
  return a;
}

function handle(d){
  if(d.kind==='status'){status(d.message,d.fraction);return;}
  if(d.kind==='problem'){fail(d.text);return;}
  if(d.kind==='next'){
    const a=unpack(by('bin-'+d.index).textContent);
    worker.postMessage({kind:'chunk',index:d.index,chunk:a.buffer},[a.buffer]);return;
  }
  if(d.kind==='loaded'){
    ready=true;pending(false);show('preflight',false);show('controls',true);
    kickoff();return;
  }
  if(d.kind==='results'&&d.signature===tag){
    const i=+by('person').value,j=+by('pet').value,c=data.combo,r=c.pets[j],v=c.people[i];
    const lex=Object.fromEntries(c.entries[j].map((e,h)=>[e.goal,c.people[h]]));
    const text='The name of my '+r+' is '+v+'. My '+r+' is called';
    result={text,lex,base:d.base,edited:d.edited,goal:c.entries[j][i].goal};
    pending(false);
    status('Готово за '+fmt(d.elapsed/1000,2)+' с. Исходный расчёт повторно используется для той же фразы.');
    draw();
  }
}
function init(){
  if(busy||ready)return;
  const file=embedded?undefined:by('source').files[0];
  if(!file&&!embedded){status('Сначала выберите файл model.safetensors.',null,true);return;}
  try{
    pending(true);status('Подготавливаю матрицы…',0);
    const uri=URL.createObjectURL(new Blob([workerSource],{type:'text/javascript'}));
    worker=new Worker(uri);URL.revokeObjectURL(uri);
    worker.onmessage=e=>{try{handle(e.data);}catch(err){fail(err.message);}};
    worker.onerror=e=>fail('Не удалось запустить расчёт. '+(e.message||'Откройте скачанный HTML в современном браузере.'));
    worker.postMessage({kind:'prepare',file,meta:spec});
  }catch(e){fail(e.message);}
}
options(by('item'),data.prompts.map((r,j)=>(j+1).toString().padStart(2,'0')+'   '+r.text.replace(/\n/g,' ')));
options(by('pet'),data.combo.pets);options(by('person'),data.combo.people);
set('fingerprint',spec.sha);set('version',embedded?'Автономная сборка':'Компактная сборка');
set('local',embedded?'Веса внутри файла':'Без отправки данных');
show('included',embedded);show('external',!embedded);
for(let j=6;j<=12;j++){
  const el=document.createElement('button');el.dataset.step=j;el.textContent=String(j);
  el.onclick=()=>{by('depth').value=String(j);draw();};by('numbers').append(el);
}
by('start').onclick=init;by('compute').onclick=kickoff;
by('live').onclick=()=>modeIs('live');by('static').onclick=()=>modeIs('static');
by('depth').oninput=draw;
by('item').onchange=draw;
by('next').onclick=()=>{by('item').value=String((+by('item').value+1)%data.prompts.length);draw();};
by('value').oninput=e=>{updateDial(+e.target.value);change();};
by('person').onchange=change;by('pet').onchange=change;
each('[data-prompt]',v=>{v.onclick=()=>{by('item').value=v.dataset.prompt;draw();};});
each('[data-w]',v=>{v.onclick=()=>{setting=+v.dataset.w;draw();};});
each('[data-set]',v=>{v.onclick=()=>{updateDial(+v.dataset.set);change();};});
function reset(){
  if(busy)return;
  by('item').value='12';by('depth').value='8';setting=1;
  by('person').value=by('pet').value='0';updateDial(-24);result=null;
  if(ready)status('Нажмите «Рассчитать», чтобы получить ответ.');
  modeIs('static');
}
by('reset').onclick=reset;
if('ResizeObserver'in window)new ResizeObserver(()=>chart()).observe(by('plot'));
else window.addEventListener('resize',chart);
reset();
