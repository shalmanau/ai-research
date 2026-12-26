'use strict';
const by=id=>document.getElementById(id);
const show=(n,p=1)=>n.toLocaleString('ru-RU',{maximumFractionDigits:p,minimumFractionDigits:p});
const pct=(p,d=1)=>show(100*p,d)+'%';
const presets=['The little boy wanted to play with his red','It was raining, so Lena opened her','One day, a little kitten got lost. It was very'];
const word=w=>w==='<eos>'?'Конец':w==='<unk>'?'?':w===' '?'Пробел':w.replaceAll('\n','↵').replaceAll('\t','⇥').trim()||'Пробел';
function node(tag,text='',name=''){
  const e=document.createElement(tag);e.className=name;e.textContent=text;return e;
}
let serial=0,timer=null,ready=false,busy=false,model=null,data=null,source=null,worker=null,complete=false;
for(const el of document.querySelectorAll('.steps'))for(let i=3;i<=12;i++)el.append(node('span',i));
function updateLabels(){
  by('loopValue').textContent=by('passes').value;
  by('hintValue').textContent=by('hint').value;
}
function args(){
  return {text:by('text').value,k:Number(by('passes').value),hint:Number(by('hint').value)};
}
function pending(active,info){
  busy=active;
  by('output').setAttribute('aria-busy',String(active));by('go').disabled=!ready||active;
  by('story').disabled=!ready||active||!data||complete||data.count>=model.size;
  by('feed').textContent=info;
}
function problem(reason){
  ready=!!model;data=null;
  pending(false,'Расчёт остановлен.');
  by('two').replaceChildren();by('distance').textContent='';by('comparison').textContent='';by('fig').hidden=true;
  by('count').textContent='На английском языке';by('alert').textContent=reason;
}
function request(){
  clearTimeout(timer);
  if(!ready)return;
  source=args();complete=false;
  serial++;by('alert').textContent='';
  if(!source.text.trim()){problem('Введите начало истории.');return;}
  pending(true,'Сеть сравнивает два прогноза…');
  worker.postMessage({id:serial,type:'compare',...source});
}
function queue(delay){
  clearTimeout(timer);serial++;
  updateLabels();
  if(ready){pending(true,'Новые условия…');timer=setTimeout(request,delay);}
}
function renderRun(x,side,max){
  const run=node('section','',side?'run alt':'run');
  const label=side?'Второй запуск':'Свой сигнал';
  const hd=node('header');
  const hint=side?source.hint:source.k;
  hd.append(node('h2',label),node('span','Сигнал '+hint,'which'));
  const line=node('div','','sample');
  const lead=node('span',word(x.top[0].word),'word');
  lead.lang='en';
  line.append(lead,node('span',pct(x.top[0].p),'rate'));
  run.append(hd,line,node('div','Пять первых вариантов','label'));
  for(const entry of x.top.slice(0,5)){
    const row=node('div','','chance'),bar=node('div','','bar'),i=node('i');
    i.style.width=(100*entry.p/max)+'%';bar.append(i);bar.setAttribute('aria-hidden','true');
    const t=node('span',word(entry.word),'name');t.lang='en';
    row.append(t,bar,node('span',pct(entry.p),'pvalue'));run.append(row);
  }
  const cap=node('div','','fine');
  cap.append(node('span','Множитель ×'+show((hint-1)/5,2)));
  if(x.nll!=null)cap.append(node('span','Ошибка '+show(x.nll,2)+' нат'));
  const stage=node('div','','continue');stage.hidden=true;stage.lang='en';
  stage.id=side?'finishB':'finishA';
  run.append(cap,stage);
  return run;
}
function draw(){
  if(!data||by('fig').hidden)return;
  const svg=by('chart'),w=svg.clientWidth,h=svg.clientHeight;
  if(!w||!h)return;
  const add=(name,attrs,text=null)=>{
    const el=document.createElementNS('http://www.w3.org/2000/svg',name);
    for(const [key,val] of Object.entries(attrs))el.setAttribute(key,val);
    if(text!=null)el.textContent=text;
    svg.append(el);return el;
  };
  svg.replaceChildren();
  const a=data.x.points,b=data.y.points;
  const max=Math.max(...a.map(v=>v.norm),...b.map(v=>v.norm)) *1.08;
  const step=Math.pow(10,Math.floor(Math.log10(max/4)));
  const unit=Math.max(1,Math.ceil(max/(4*step)))*step,cap=4*unit;
  const left=49,right=w-17,bottom=h-28;
  const x=i=>left+(right-left)*i/Math.max(1,a.length-1);
  const y=v=>bottom-(bottom-10)*v/cap;
  const style={fill:'var(--faint)','font-size':12,'font-family':'var(--mono)'};
  for(let j=0;j<=4;j++){
    const ly=y(j*unit);add('line',{x1:left,y1:ly,x2:right,y2:ly,stroke:'var(--border)'});
    add('text',{x:left-9,y:ly+4,'text-anchor':'end',...style},show(j*unit,Math.max(0,-Math.floor(Math.log10(step)))));
  }
  const active=Number(by('selectStep').value)-1;
  add('line',{x1:x(active),x2:x(active),y1:10,y2:bottom,stroke:'var(--muted)','stroke-dasharray':'2 4'});
  for(const [list,col,shape] of [[a,'var(--a)','round'],[b,'var(--b)','square']]) {
    const path=list.map((d,i)=>(i?'L':'M')+x(i)+' '+y(d.norm)).join(' ');
    add('path',{d:path,stroke:col,'stroke-width':shape==='square'?2.5:3,fill:'none','stroke-dasharray':shape==='square'?'6 4':'none','stroke-linejoin':'round'});
    list.forEach((v,i)=>{
      const xx=x(i),yy=y(v.norm);
      if(shape==='round')add('circle',{r:i===active?7:4,cx:xx,cy:yy,fill:col});
      else {
        const d=i===active?6:4;
        add('path',{d:'M'+xx+' '+(yy-d)+' l'+d+' '+d+' -'+d+' '+d+' -'+d+' -'+d+' Z',fill:col});
      }
    });
  }
  a.forEach((v,i)=>{
    const text=add('text',{x:x(i),y:h-6,'text-anchor':'middle',...style},String(i+1));
    if(i===active){text.setAttribute('font-weight','bold');text.setAttribute('fill','var(--ink)');}
  });
  svg.onclick=e=>{
    const col=(e.clientX-svg.getBoundingClientRect().left-left)/(right-left);
    by('selectStep').value=String(1+Math.round(col*(a.length-1)));inspect();
  };
}
function inspect(){
  if(!data)return;
  const which=Number(by('selectStep').value)-1;
  by('readStep').textContent=which+1+' / '+source.k;
  for(const [key,d] of [['inspectA',data.x],['inspectB',data.y]]){
    const c=d.points[which],mean=c.reads.reduce((x,y)=>x+y,0)/c.reads.length;
    const target=by(key);
    target.replaceChildren(node('span','Длина '+show(c.norm,2)+' · '+pct(mean)),node('b',word(c.top[0].word)+'  '+pct(c.top[0].p)));
  }
  draw();
}
function render(d){
  data=d;complete=false;
  const max=Math.max(d.x.top[0].p,d.y.top[0].p);
  by('two').replaceChildren(renderRun(d.x,0,max),renderRun(d.y,1,max));
  by('comparison').textContent=d.match?'Первый вариант совпал':'Первый вариант изменился';
  by('distance').textContent='При смене сигнала перераспределилось '+pct(d.tv,2)+' вероятностной массы по всему словарю.';
  by('count').textContent=d.count+' из '+model.size+' токенов';
  by('fig').hidden=false;
  by('selectStep').max=source.k;by('selectStep').value=source.k;inspect();
  let note='Готово за '+show(d.ms/1000,2)+' с.';
  if(![3,5,7,9].includes(source.k)||![3,5,7,9].includes(source.hint))note+=' Такое число проходов или сигнал не встречались при обучении.';
  if(d.count>=model.size)note+=' Для продолжения сократите текст.';
  pending(false,note);
}
function continueText(d){
  complete=true;
  d.items.forEach((r,i)=>{
    const a=by(i?'finishB':'finishA');
    a.replaceChildren(node('span',source.text,'source'),node('em',r.text+(r.ended?'  ◼':'')));
    a.hidden=false;
  });
  pending(false,'Обе ветви выбрали наиболее вероятные токены за '+show(d.ms/1000,2)+' с.');
}
by('go').onclick=request;
by('text').addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();request();}});
by('text').addEventListener('input',()=>queue(550));
for(const b of document.querySelectorAll('[data-sample]'))b.onclick=()=>{by('text').value=presets[Number(b.dataset.sample)];request();};
for(const name of ['passes','hint'])by(name).oninput=()=>queue(170);
by('story').onclick=()=>{
  if(!ready||busy||complete)return;
  pending(true,'Сеть продолжает историю…');
  worker.postMessage({type:'write',id:serial,...source});
};
by('selectStep').oninput=inspect;
window.addEventListener('resize',draw);
function unpack(id){
  const input=by(id),text=atob(input.textContent.trim()),out=new Uint8Array(text.length);
  for(let i=0;i<text.length;i++)out[i]=text.charCodeAt(i);
  input.remove();return out.buffer;
}
try{
  const wk=by('work').textContent;
  const url=URL.createObjectURL(new Blob([wk],{type:'text/javascript'}));
  worker=new Worker(url);worker.onerror=()=>problem('Браузер заблокировал локальный расчёт. Откройте скачанный файл в современном браузере.');
  worker.onmessage=e=>{
    const d=e.data;
    if(d.type==='ready'){
      URL.revokeObjectURL(url);
      model=d.info;ready=true;
      by('local').textContent=model.fast?'Без сети · WebAssembly':'Без сети · JavaScript';
      by('stamp').replaceChildren(node('span',model.run+' · '+show(model.params,0)+' параметров · '+show(model.tokens,0)+' обучающих токенов · FP32'),node('br'),node('code','SHA-256 весов и таблиц вращения  '+model.model));
      updateLabels();request();return;
    }
    if(d.id!==serial)return;
    if(d.type==='problem')problem(d.reason);
    if(d.type==='score')render(d);
    if(d.type==='continuation')continueText(d);
  };
  const metadata=JSON.parse(by('data').textContent),buf=unpack('weights'),wasm=unpack('wasm');
  worker.postMessage({type:'init',id:0,metadata,buf,wasm},[buf,wasm]);
} catch(e){problem('Запуск расчёта невозможен. Откройте скачанный файл в браузере с поддержкой Web Workers.');}
