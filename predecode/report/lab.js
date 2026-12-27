'use strict';
const $=id=>document.getElementById(id),html=(id,s)=>$(id).innerHTML=s,txt=(id,s)=>$(id).textContent=s;
const data=JSON.parse($('data').textContent),nf=(v,t=0)=>Number(v).toLocaleString('ru-RU',{minimumFractionDigits:t,maximumFractionDigits:t}),pct=(v,t=1)=>nf(v*100,t)+'%';
const labels=['Противоречие','Следование','Нейтрально'],colors=['#cf4f2e','#0f7669','#6167ac'],refFor=k=>k==='rte'?'flag':'base';
const press=(s,b)=>document.querySelectorAll('#'+s+' button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
const list=(id,arr)=>$(id).replaceChildren(...arr.map(([k,a])=>new Option(a,k)));
const escapeText=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let stage='cpu',set='rte',mode='ordinary',pos=0,gridSettings;
const explain={
ordinary:'В этом режиме все 277 пар получили один и тот же ответ. Даже когда гипотеза не следует из текста.',
flag:'Штатная настройка session.x64quantprecision включена. Эталон здесь — точное произведение целочисленных весов.',
widen:'Те же коэффициенты записаны со сдвигом на 128. Все 831 логит совпали с точным режимом.',
perm00flag:'При точном вычислении перестановка сохранила все 831 логит. Это контроль математической эквивалентности.',
base:'Точное целочисленное произведение без насыщения. Прогнозы не обязаны быть правильными даже в таком режиме.',
lead:'В единственном выходе 684 из 3 072 второй проекции расширения FFN оставили ошибку попарного сложения.',
lead_zero:'Вместо всей ошибки канала подставили только отклик проекции на нулевой вход при том же коде нуля.',
lead_residual:'Из ошибки вычли отклик на нулевой вход. Остаток отличается от нуля, поэтому решения могут измениться.',
random:'Изолировали ошибку контрольного канала 2 339. Его выбрали без учёта величины эффекта.',
layer:'Сохранили ошибку всех выходов одной проекции. Изменился и преобладающий класс.',
channel:'На Xeon ошибку оставили только в канале 684. Значения проверены по реальной целочисленной операции.',
direct:'В следующем умножении оставили лишь прямой вклад изменившейся координаты.',
scale:'Оставили только изменение остальных координат из-за общей шкалы следующего округления.',
stock:'Обычное исполнение на Xeon. Здесь могут ошибаться и другие проекции.',
layer_zero:'Все отклонения проекции заменили откликом на нулевой вход.',
layer_residual:'Из всех отклонений проекции вычли отклик на нулевой вход.'
};
function choices(){
 const is=set==='rte',hw=set==='hw';
 let items=is?[['flag','Точный режим'],['ordinary','Обычный S8'],['perm','Перестановка'],['perm00flag','Перестановка + флаг'],['widen','Копия U8']]:
 hw?[['base','Точный режим'],['channel','Канал 684'],['direct','Прямой вклад'],['scale','Остальные'],['layer','Весь слой']]:
 [['base','Точный режим'],['lead','Канал 684'],['lead_zero','Только ноль'],['lead_residual','Вычесть ноль'],['random','Случайный канал'],['layer','Весь слой']];
 $('arms').replaceChildren(...items.map(([a,b])=>{
  const c=document.createElement('button');c.textContent=b;c.dataset.test=a;
  c.onclick=()=>{mode=a==='perm'?$('source').value:a;refresh()};return c;
 }));
}
function showObs(which){
 const cpu=which==='cpu';
 set=cpu?'rte':'hw';mode=cpu?'ordinary':'channel';
 list('source',cpu?Array.from({length:16},(_,i)=>['perm'+String(i).padStart(2,'0'),'Порядок № '+(i+1)]):[['hw','Xeon · измерение'],['zero','EPYC · расчёт ошибки']]);
 $('source').onchange=()=>{
  if(cpu)mode=$('source').value;else{set=$('source').value;mode=set==='hw'?'channel':'lead_zero';choices()}
  refresh()
 };
 txt('obsTag',cpu?'06  /  Измерение  ·  MiniLM  ·  GLUE RTE':'07  /  Вмешательство  ·  MiniLM  ·  MNLI');
 txt('obsTitle',cpu?'Одна модель. 277 одинаковых ответов.':'Один канал меняет сотни решений.');
 txt('obsLead',cpu?'Модель проверяет, следует ли утверждение из текста. Переключи режим CPU или переставь слагаемые. У модели те же численные веса, и все примеры идут в одном порядке.':'В изменённой модели допускаем ошибку только в одной координате одного слоя. Выбери «EPYC», чтобы заменить эту ошибку откликом на полный ноль или вычесть его.');
 html('obsNotes',cpu?
 '<div><h2>Почему порядок важен</h2><p>На испытанном Xeon без VNNI промежуточная сумма двух произведений может выйти за диапазон от −32 768 до 32 767. Тогда процессор ограничивает её до ближайшей границы. Позже ошибка уже не отменяется.</p><p>В режиме перестановки входы и соответствующие строки весов меняются местами согласованно. При точном сложении они дают тот же ответ. В 10 из 16 перестановок обычный путь выдал один класс для всей выборки.</p></div><div><h2>Что именно измерено</h2><p>Полный набор из 277 пар RTE. Противоречие и нейтральность объединяются в «не следует» при оценке точности. Цвет карты показывает исходный выбор из трёх классов. Числа рядом с классами — оценки модели до нормировки, они округлены.</p><p>ONNX Runtime 1.24.4, CPUExecutionProvider. При другом файле, процессоре или ядре результат может отличаться. <a href="#pairs">Проверить арифметику →</a></p></div>':
 '<div><h2>Как нашли координату</h2><p>На 36 парах RTE выбрали канал по наибольшему изменению после GELU. На этом экране показан другой набор из 1 024 пар MNLI. Индекс 684 отсчитывается с нуля. Он обозначает одну координату на всех позициях токенов.</p><p>На Xeon один канал изменил 685 ответов. Прямой вклад воспроизвёл 674 смены. Ошибка всего слоя даёт иной класс. Исправлять один канал во всей повреждённой сети недостаточно.</p></div><div><h2>Откуда взялся ноль</h2><p>В целочисленном представлении ноль может кодироваться, например, байтом 236. Из результата умножения вычитается линейная поправка. Если сумма уже достигла предела, поправка неполная.</p><p>В расчёте на EPYC отклик нулевой строки воспроизвёл 678 из 684 смен. После его вычитания 999 решений совпали с точным вариантом. На двух процессорах немного различается и исходный результат. <a href="#pairs">Посчитать самому →</a></p></div>');
 choices();const z=data[set];pos=Array.from(z.v[mode].pred).findIndex((a,i)=>a!==z.v[refFor(set)].pred[i]);pos=Math.max(pos,0);
 $('itemRange').max=z.ids.length-1; refresh()
}
function grid(){
 if($('observations').hidden)return;
 const v=data[set].v[mode],c=$('matrix'),width=Math.floor(c.clientWidth),cols=set==='rte'?(width>480?32:22):(width>480?64:40);
 const rows=Math.ceil(v.pred.length/cols),size=width/cols,height=rows*size,ratio=Math.min(devicePixelRatio||1,3);
 c.width=width*ratio;c.height=height*ratio;c.style.height=height+'px';
 const ctx=c.getContext('2d');ctx.scale(ratio,ratio);
 for(let i=0;i<v.pred.length;i++){
  const x=i%cols*size,y=Math.floor(i/cols)*size,s=size*.82,e=(size-s)/2;
  ctx.fillStyle=colors[Number(v.pred[i])];ctx.beginPath();
  if(ctx.roundRect)ctx.roundRect(x+e,y+e,s,s,s*.16);else ctx.rect(x+e,y+e,s,s);
  ctx.fill();
  if(i===pos){
   ctx.strokeStyle='#142333';ctx.lineWidth=1.8;ctx.strokeRect(x+1,y+1,size-2,size-2);
   ctx.beginPath();ctx.fillStyle='#fff';ctx.arc(x+size/2,y+size/2,s*.26,0,Math.PI*2);ctx.fill();
  }
 }
 gridSettings={size,cols}
}
function selectItem(i){
 const p=data[set],z=p.v[mode],tag=Number(z.pred[i]);const yes=set==='rte'?Number(tag===1)===p.truth[i]:tag===p.truth[i];
 pos=i;$('itemRange').value=i;txt('itemName','Пример '+(i+1)+' / '+p.ids.length+' · ID '+p.ids[i]);
 html('itemScores',labels.map((v,j)=>'<div style="font-weight:'+(tag===j?700:400)+'"><i class="dot" style="background:'+colors[j]+'"></i>'+v+'<span>'+nf(z.logits[i][j],4)+'</span></div>').join(''));
 const gold=set==='rte'?(p.truth[i]?'следует':'не следует'):labels[p.truth[i]].toLowerCase();
 html('itemExplain','<b class="'+(yes?'green':'red')+'">'+(yes?'Верно':'Ошибка')+'</b>По разметке — '+gold+'.<br>В точном режиме — '+labels[Number(p.v[refFor(set)].pred[i])].toLowerCase()+'.');
 grid()
}
function refresh(){
 const z=data[set].v[mode],base=data[set].v[refFor(set)],n=z.pred.length;
 document.querySelectorAll('#arms button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.test===mode||(b.dataset.test==='perm'&&/^perm\d\d$/.test(mode)))));
 const swaps=Array.from(z.pred).filter((a,i)=>a!==base.pred[i]).length;
 txt('matrixTitle',nf(n)+' пар предложений');txt('matrixNote','Одна клетка — один ответ');
 html('counts',labels.map((v,j)=>'<span><i class="dot" style="background:'+colors[j]+'"></i>'+v+' <b>'+nf([...z.pred].filter(i=>Number(i)===j).length)+'</b></span>').join(''));
 html('quality',nf(z.ok)+'<small> / '+nf(n)+'</small>');
 html('meter','<div style="width:'+(100*z.ok/n)+'%"></div>');
 html('qualityCompare','<b>'+pct(z.ok/n)+'</b> · '+nf(swaps)+' отличий от точного режима');
 txt('detail',explain[mode]||'Входные каналы и соответствующие веса переставлены одинаково. Выбери другой порядок в списке, чтобы сравнить варианты.');
 $('nextDiff').disabled=swaps===0;
 selectItem(pos);
}
$('matrix').onclick=e=>{
 const {size,cols}=gridSettings,b=$('matrix').getBoundingClientRect();
 const i=Math.floor((e.clientY-b.top)/size)*cols+Math.floor((e.clientX-b.left)/size);
 if(i>=0&&i<data[set].ids.length)selectItem(i)
};
$('itemRange').oninput=e=>selectItem(+e.target.value);
$('iprev').onclick=()=>selectItem(Math.max(0,pos-1));$('inext').onclick=()=>selectItem(Math.min(data[set].ids.length-1,pos+1));
$('nextDiff').onclick=()=>{
 const y=data[set].v[mode].pred,b=data[set].v[refFor(set)].pred;
 for(let j=1;j<=y.length;j++){let i=(pos+j)%y.length;if(y[i]!==b[i])return selectItem(i)}
};


let grouping=[2,7,5,0,6,3,1,4],which=2,saturate=true;
function pairs(){
 const z=+$('level').value,ix=grouping.indexOf(which),who=grouping[ix^1],w=i=>i===which?-128:-1-i;
 let a=0,sub=0;
 for(let j=0;j<8;j+=2){
  let x=z*(w(grouping[j])+w(grouping[j+1]));
  a+=saturate?Math.max(-32768,Math.min(x,32767)):x;sub+=x
 }
 const y=a-sub;txt('zeroCode',z);txt('picked','№ '+(1+which));
 press('pairSettings',document.querySelector('[data-mode='+(saturate?'clip':'exact')+']'));
 $('pairRows').replaceChildren(...Array.from({length:8},(_,j)=>{
  const t=document.createElement('button');t.innerHTML='<b>'+(j+1)+'</b><span>'+w(j)+'</span>';
  t.setAttribute('aria-label','Вход '+(j+1)+', вес '+w(j));t.setAttribute('aria-pressed',String(j===which));
  if(j===who&&z===255&&y)t.className='partner';
  t.onclick=()=>{which=j;pairs()};return t
 }));
 txt('pairValue',nf(y));
 const cell=z*(-128-who-1);
 html('pairEquation','Сумма пары &nbsp; '+nf(cell)+'<br>После ограничения &nbsp; '+nf(saturate?Math.max(-32768,cell):cell)+'<br>Ожидалось &nbsp; 0');
 html('partner',z===255&&y?'<h2>Сосед — вход № '+((y+128)/255)+'</h2><p>('+nf(y)+' + 128) / 255 = '+(who+1)+'</p>':y===0?'<h2>Сосед не виден</h2><p>Линейная поправка точно погасила сумму. Выбери насыщение и выставь 255.</p>':'<h2>Ошибка есть</h2><p>Формула с постоянной 128 работает при коде 255.</p>');
 const res=[['1.24.4 / EPYC','cy-amd.json.gz'],['1.24.4 / Xeon','cy-old.json.gz'],['1.32.0 / Xeon','cy-new.json.gz']];
 html('pairReal','<p>Совпало с прогнозом по восстановленным парам, включая режимы с флагом точности.</p>'+res.map(([a,b],j)=>{
  const y=data.pairs.filter(v=>v.file===b),cells=y.reduce((s,z)=>s+Number(z.cells),0),err=y.reduce((s,z)=>s+Number(z.wrong),0);
  return '<div class="rowStat"><span>'+a+'</span><b>'+nf(cells-err)+' / '+nf(cells)+'</b></div>'
 }).join(''))
}
$('level').oninput=pairs;
$('resetPairs').onclick=()=>{$('level').value=255;pairs()};
$('shuffle').onclick=()=>{
 const old=grouping[grouping.indexOf(which)^1];
 do{for(let i=7;i>0;i--){const j=Math.floor(Math.random()*(i+1));[grouping[i],grouping[j]]=[grouping[j],grouping[i]]}}while(grouping[grouping.indexOf(which)^1]===old);pairs()
};
document.querySelectorAll('#pairSettings button').forEach(x=>x.onclick=()=>{saturate=x.dataset.mode==='clip';pairs()});
let setting='shift',paths,step;
function table(w,h,s){
 const pad='2'.repeat(w)+'\n',row='0'.repeat(w-1)+'1\n',head=pad+'0'+pad.slice(1)+'00'+pad.slice(2)+'2'.repeat(w-1)+'1\n';
 let prefix=head+(s==='boundary'?row.slice(0,-1)+'|':row)+pad+row.repeat(16);
 if(s==='clean')prefix=row.repeat(22);
 return [prefix,row.repeat(h)]
}
function offer(seq,n,w){
 for(let k=Math.min(n,seq.length-1);k>0;k--){
  const ctx=seq.slice(-k),where=seq.indexOf(ctx);
  if(where<seq.length-k)return {guess:seq.slice(where+k,where+k+w),ctx,where}
 }
 return {guess:'',ctx:'',where:-1}
}
function play(prompt,y,width,n,safe=false){
 let i=0,tail=null,balance=0,out=[],baseWidth=width-1;
 function open(j){if(tail===null)tail=offer(prompt+y.slice(0,j),n,baseWidth).guess}
 while(i<y.length){
  const q=offer(prompt+y.slice(0,i),n,width);let guess=q.guess,guarded=false;
  if(safe&&balance===0&&i<y.length-1){open(i);if(!guess.startsWith(tail)){guess=tail;guarded=true}}
  let matches=0;while(matches<guess.length&&i+matches<y.length&&guess[matches]===y[i+matches])matches++;
  const b=Math.min(i+matches+1,y.length);
  if(safe){
   balance--;
   for(let j=i;j<b;j++){
    open(j);if(j+1===y.length||tail[0]!==y[j]){tail=null;balance++}else tail=tail.slice(1)
   }
   if(balance<0)throw new Error('Проверок израсходовано больше лимита')
  }
  out.push({a:i,b,guess,ctx:q.ctx,where:q.where,guarded,matches});i=b;
 }
 return out
}
function showTokens(){
 const w=+$('width').value,h=+$('rows').value,n=+$('order').value;
 const [prompt,y]=table(w,h,setting);
 const p=[play(prompt,y,w,n),play(prompt,y,w+1,n),play(prompt,y,w+1,n,true)];
 const s=p[0].length,limit=1+w*(s-1);
 if(p[1].length>limit||p[2].length>s||p[2].some((t,i)=>t.b<p[0][i].b))throw Error('Нарушена граница');
 paths={w,h,n,prompt,y,p};txt('wVal',w);txt('hVal',h);txt('prompt',prompt);txt('answer',y);
 press('cases',document.querySelector('[data-s="'+setting+'"]'));
 txt('boundLine','В нашем расчёте короткий режим вызывает модель '+s+' раз. Каждый его блок содержит до '+(w+1)+' токенов. Если длинный вариант стартует в начале такого блока, он проходит его за один вызов. Иначе внутри остаётся максимум '+w+' стартов. В самом первом блоке старт общий. Верхняя граница равна 1 + '+w+' × ('+s+' − 1) = '+limit+'. Получено '+p[1].length+'.');
 $('stepper').max=p[1].length;$('stepper').value=Math.min(2,p[1].length);paintStep();
}
const letters=s=>s.replaceAll('\n','↵');
function paintStep(){
 const {w,h,n,prompt,y,p}=paths;step=+$('stepper').value;
 const chosen=p[1][step-1],items=['Короткий · '+w,'Длинный · '+(w+1),'С защитой · '+(w+1)],pal=['#448f86','#cc5435','#2a6074'];
 const line=p.map((path,j)=>{
  let rect='';
  path.forEach((v,t)=>{
   const a=1000*v.a/y.length,b=1000*v.b/y.length;
   const cut=Math.min(.55,(b-a)*.22);
   rect+='<rect x="'+(a+cut)+'" y="0" width="'+(b-a-2*cut)+'" height="32" fill="'+(j===1&&t===step-1?'#152135':pal[j])+'" opacity="'+(t<step?1:.27)+'"/>'
  });
  const a=1000*path[Math.min(step,path.length)-1].b/y.length;
  return '<div class="track"><b>'+items[j]+'</b><svg viewBox="0 0 1000 32" preserveAspectRatio="none" aria-label="'+path.length+' вызовов">'+rect+'<path d="M'+a+' 0v32" stroke="#142132" stroke-width="2.5"/></svg><strong>'+path.length+'</strong></div>'
 });
 html('tracks','<div class="between"><div class="key">Прогресс после '+step+' выз. · один прямоугольник за вызов</div><div class="key">Всего вызовов</div></div>'+line.join(''));
 txt('turn','Вызов '+step+' из '+p[1].length+'   /   готово '+chosen.b+' из '+y.length+' токенов');
 const {a,b,matches,guess,ctx,where}=chosen,shown=Math.min(matches,guess.length);
 let proposal=letters(guess.slice(0,shown));
 if(shown<guess.length)proposal+='<span class="wrong">'+letters(guess[shown])+'</span>'+letters(guess.slice(shown+1));
 html('currently','<div class="fine">Контекст «'+letters(ctx)+'» · первое совпадение с позиции '+(where+1)+'</div><div class="sequence">'+proposal+'</div><div class="fine">Выдано с позиции '+(a+1)+'</div><div class="sequence">'+letters(y.slice(a,a+shown))+'<mark>'+letters(y.slice(a+shown,b))+'</mark></div>');
 let why='Принято '+matches+' из '+guess.length+' догадок.';
 if(b<y.length||shown+a<b){
  if(matches===guess.length)why+=' Следом модель дописала «'+letters(y[b-1])+'».';
  else why+=' Модель исправила первое несовпадение на «'+letters(y[b-1])+'».'
 }
 if(setting==='shift'&&n===2&&step===1)why+=' Перевод строки угадан. Бонус уже занял первую цифру новой строки. Сделай следующий шаг.';
 else if(!matches)why+=' По этому контексту в начале таблицы встречается другая цифра. Продвижение всего на один токен.';
 else if(setting==='boundary'&&matches===w)why+=' В одном месте вместо перевода строки стоит |. Проверка возвращает курсор в начало строки.';
 html('why','<p>'+why+'</p><p class="fine">Зелёный фон — токен от модели. Оранжевый — первая ошибка. Бледные блоки ещё не пройдены.</p>')
}
['width','rows','order'].forEach(s=>$(s).oninput=showTokens);
$('stepper').oninput=paintStep;
const goStep=d=>{$('stepper').value=step+d;paintStep()};
$('stepPrev').onclick=()=>goStep(-1);$('stepNext').onclick=()=>goStep(1);$('startOver').onclick=()=>goStep(-1e5);
function example(w,h){$('width').value=w;$('rows').value=h;$('order').value='2';setting='shift';showTokens();goStep(-1e4)}
$('bigCase').onclick=()=>example(64,8);$('smallCase').onclick=()=>example(10,12);
document.querySelectorAll('#cases button').forEach(b=>b.onclick=()=>{setting=b.dataset.s;showTokens()});
list('live',data.live.map((z,i)=>[i,z.model+' · W='+z.w+' · '+z.kind+' · № '+z.trial]));
$('live').value=data.live.findIndex(z=>z.model==='Qwen3-8B'&&z.w===64);
$('live').onchange=()=>{
 const d=data.live[+$('live').value];
 html('liveInfo','<div class="resultNum">'+d.calls.join(' → ')+'</div><p>Время в секундах &nbsp; '+d.time.map(x=>nf(x,3)).join(' → ')+'</p><p class="fine">Цифры '+d.digits+', '+d.rows+' строк. '+(d.equal?'Все три полных ответа одинаковы.':'Полные длины или ответы различаются. Сравнение ограничено запрошенным числом токенов.')+' '+(d.expected?'Получена ожидаемая таблица.':'Хотя бы один полный вывод отличается от ожидаемой таблицы.')+'</p>');
};$('live').onchange();


function tree(){
 const d=+$('d').value/100,K=+$('k').value,N=+$('n').value;
 const hit=k=>(1-d)*(1-(d/(1+d))**k);
 txt('dVal',nf(d,2));txt('kVal',K);txt('nVal',N);
 txt('treeHit',pct(hit(K),2));txt('treeEq','K = '+K+'     δ = '+nf(d,2)+'     предел = '+pct(1-d,1));
 txt('treeExplain','Один кандидат гарантирует '+pct(hit(1),2)+'. Добавление ещё одного к выбранным '+K+' даёт '+nf((hit(K+1)-hit(K))*100,4)+' процентного пункта.');
 html('bars',Array.from({length:16},(_,i)=>'<div class="'+(K===i+1?'sel':'')+'" title="'+(i+1)+' · '+pct(hit(i+1),3)+'"><span style="height:'+hit(i+1)*100+'%"></span><i>'+(i+1)+'</i></div>').join(''));
 let root={a:[],v:1,children:[]},l=[root],pending=[],sum=0;
 function add(u){if(u.a.length>=8)return;for(let i=1;i<=N;i++)pending.push({a:u.a.concat(i),v:u.v*((1-d)/(1+d))*(d/(1+d))**(i-1),parent:u,children:[]})}
 function compare(x,y){if(x.v!==y.v)return y.v-x.v;if(x.a.length!==y.a.length)return x.a.length-y.a.length;
  for(let j=0;j<x.a.length;j++)if(x.a[j]!==y.a[j])return x.a[j]-y.a[j];return 0}
 add(root);
 while(l.length<=N){pending.sort(compare);let first=pending.shift();l.push(first);first.parent.children.push(first);sum+=first.v;add(first)}
 let leaves=0;
 function offset(b){b.x=b.a.length;if(!b.children.length){b.y=leaves++;return}b.children.forEach(offset);b.y=(b.children[0].y+b.children.at(-1).y)/2}
 offset(root);
 const h=Math.max(154,leaves*42),width=860,deps=Math.max(...l.map(t=>t.x));
 const x=t=>26+(width-52)*t.x/deps,y=t=>h*(t.y+.5)/leaves;
 $('treeGraph').setAttribute('viewBox','0 0 '+width+' '+h);
 html('treeGraph',l.slice(1).map(t=>'<line stroke="#a2b9ba" stroke-width="2.2" x1="'+x(t.parent)+'" x2="'+x(t)+'" y1="'+y(t.parent)+'" y2="'+y(t)+'"/>').join('')+
 l.map(t=>'<g transform="translate('+x(t)+','+y(t)+')"><title>'+t.a.join(' · ')+'  '+nf(t.v,6)+'</title><circle r="16" fill="'+(t.x?'#145e59':'#182637')+'"/><text fill="#fff" font-family="monospace" font-size="16" x="0" y="5" text-anchor="middle">'+(t.a.at(-1)||'•')+'</text></g>').join(''));
 txt('treeCost','Среднее число принятых догадок ≥ '+nf(sum,3))
}
['n','k','d'].forEach(s=>$(s).oninput=tree);
function future(){
 if(!data.cz)return;
 const q=data.cz;
 html('futureView','<div class="intro"><div class="over">02 &nbsp; / &nbsp; Измерение &nbsp; · &nbsp; Сравнение при одном размере входа</div><h1>Будущее меняет решение модели</h1><p class="lead">Предложи один токен жадному декодеру. Он должен проверить его, глядя только на прошлое. Здесь сохранены результаты реальных вызовов для трёх разных догадок из одного состояния.</p></div><div class="panel"><div class="tool split"><select id="futureCase" aria-label="Пример из эксперимента"></select><div class="buttons" id="futureMode"><button data-local="0">Исходная проверка</button><button data-local="1">Отдельные шкалы</button></div></div><div class="duo"><div><div class="key">Предложенные токены</div><div class="buttons" style="margin:22px 0" id="futureChoices"></div><div id="futureMap"></div><p class="fine" style="margin-top:14px">Знак ␣ обозначает пробел. Число справа — разница между двумя наибольшими логитами. Условие принятия — совпадение номера токена с максимумом до округления.</p></div><div class="ink"><div class="key">Кандидат → прогноз</div><h2 style="margin-top:18px;font-size:31px;color:var(--lime);overflow-wrap:anywhere" id="fPath"></h2><p id="fExplain"></p><button id="fStep">Предложить прогноз ещё раз</button></div></div></div><div class="notes"><div><h2>Что здесь неизменно</h2><p>Одна и та же модель получает кэш первых 32 токенов, затем текущий токен и догадку. По первой из этих двух позиций она оценивает следующую. Меняется только догадка. Размеры всех тензоров и маска прежние. Случайного выбора нет.</p><p>Из-за общей шкалы квантизации будущее способно поменять округление уже видимого входа. На экране показаны специально отобранные свидетели. Это не случайная выборка примеров для оценки частоты.</p></div><div><h2>Что означает цикл</h2><p>При повторном предложении результата из одного и того же состояния две догадки могут бесконечно сменять друг друга. Обычный последовательный генератор не обязан зацикливаться. Два разных токена, каждый из которых подтверждает сам себя, означают другую форму сбоя.</p><p>Отдельные шкалы устраняют зависимость от содержания суффикса в проверенном окне. Совпадение разных по размеру вызовов требует дополнительных условий.</p></div></div>');
 list('futureCase',q.map((x,i)=>[i,x.title+' · № '+x.id]));
 let idx=0,local=0,a=0,path=[];
 const word=s=>s.replaceAll(' ','␣').replaceAll('\n','↵');
 function describe(r){let k=q[idx].ids.indexOf(r);return k<0?'#'+r:word(q[idx].names[k])}
 function render(){
  const item=q[idx],rows=local?item.local:item.base;
  const n=rows[a][0],b=item.ids.indexOf(n),current=item.ids[a],next=describe(n);
  if(!path.length)path.push(current);path.push(n);
  $('futureChoices').replaceChildren(...item.ids.map((v,i)=>{
   let bb=document.createElement('button');bb.textContent=describe(v);bb.setAttribute('aria-pressed',String(i===a));bb.onclick=()=>{a=i;path=[];render()};return bb
  }));
  press('futureMode',document.querySelector('[data-local="'+local+'"]'));
  const correct=rows.filter((r,i)=>r[0]===item.ids[i]).length;
  html('futureMap',rows.map((r,i)=>'<div class="rowStat" style="font-family:var(--mono)"><span>'+escapeText(describe(item.ids[i]))+' → '+escapeText(describe(r[0]))+'</span><span>'+nf(r[1],4)+'</span></div>').join(''));
  txt('fPath',path.slice(-5).map(describe).join(' → '));
  let note='Проверка отклонила догадку.';
  if(current===n)note='Модель приняла эту догадку.';
  if(correct>1)note+=' Есть два разных самоподтверждающихся ответа. Попробуй оба.';
  if(b>=0&&b!==a&&rows[b][0]===current)note+=' Если повторно предлагать прогноз, он будет переключаться между двумя токенами.';
  if(new Set(rows.map(r=>r[0])).size===1)note+=' Все три предложения дали один и тот же прогноз.';
  txt('fExplain',note);$('fStep').disabled=b<0||b===a;$('fStep').onclick=()=>{a=b;render()}
 }
 function reset(){idx=+$('futureCase').value;local=0;a=q[idx].first;path=[];render()}
 $('futureCase').onchange=reset;document.querySelectorAll('#futureMode button').forEach(b=>b.onclick=()=>{local=+b.dataset.local;path=[];render()});reset()
}
function ghost(){
 const tests=data.db;
 let m=0,idx=0,sep=0,step=5;
 list('gSet',tests.map((v,i)=>[i,v.title]));
 const ws=s=>s.replaceAll('\n','↵').replaceAll('\r','↵').replaceAll('\t','⇥');
 const unit=s=>escapeText(ws(s).replaceAll(' ','␣'));
 function show(){
  const test=tests[m],card=test.items[idx],q=sep?card.local:card.observed,u=card.names;
  const [eligible,changed,total]=test.stats[sep?'local':'base'],n=q.later[0].length;
  step=Math.min(step,n);
  const same=q.kv[0]===q.kv[1];
  press('gMode',document.querySelector('[data-g="'+sep+'"]'));
  txt('gCurrent',ws(u[0]).trim()||'␣');txt('gSameKey','одинаковый вход');
  html('gArms',[0,1].map(k=>{
   const full=q.later[k].slice(0,step),last=full.pop();
   const orig=escapeText(ws(u[0]+u[1]+full.join('')).trimStart());
   const mark=last===undefined?'':'<em class="'+(!same&&step===n?'different':'match')+'">'+escapeText(ws(last))+'</em>';
   return '<div class="gArm"><div class="key">Путь '+(k?'Б':'А')+'</div><div class="gLine"><del>'+unit(u[2+k])+'</del><span>→</span><b>'+unit(u[1])+'</b></div><div class="fine">Отклонено → напечатано</div><div class="gKv">Кэш &nbsp;'+q.kv[k].slice(0,10)+'…</div><div class="gAnswer" id="gAns'+k+'">'+orig+mark+'</div></div>'
  }).join(''));
  txt('gExplanation',same?'Содержимое кэша совпало побитно.':step<n?'Текст совпадает. Записи в кэше уже разные.':'Одинаковое исправление дало разные продолжения.');
  txt('gCell',nf(q.cells)+' отличий в кэше');
  html('gTotal',total+' <span>/ '+eligible+'</span>');
  $('gGrid').setAttribute('aria-label',total+' расхождений среди '+eligible+' подходящих из '+test.count+' текстов');
  html('gGrid',Array.from({length:test.count},(_,i)=>'<i class="'+(i<total?'flip':i<eligible?'ok':'excluded')+'"></i>').join(''));
  html('gCountText','<div>За четыре шага &nbsp; <b>'+pct(total/eligible)+'</b></div><div>Различия в кэше &nbsp; <b>'+changed+' / '+test.count+'</b></div><div class="gMuted">Вне сравнения &nbsp; '+(test.count-eligible)+'</div>');
  $('gControl').replaceChildren(...Array.from({length:n+1},(_,i)=>{
   const b=document.createElement('button');b.textContent=i?'+'+i:'После отказа';b.setAttribute('aria-pressed',String(i===step));b.onclick=()=>{step=i;show()};return b
  }));
  txt('gStepText','Показано последующих токенов — '+step+' из '+n+(sep?'':' до первого расхождения'));
  txt('gStudy','Взяты '+test.count+' текстов LAMBADA. В обоих запусках предлагали второй и третий варианты по прогнозу модели. В сравнение вошли '+eligible+' текстов с двумя отказами и одинаковым исправлением. Один квадрат — один текст. Красные обозначают расхождение, серые исключены. Примеры в меню отобраны по расхождению с общей шкалой. Это записи запусков.');
  html('gEvidence','Файл &nbsp; '+escapeText(test.file)+'<br>Документ &nbsp; '+card.id+'<br>Текущий токен, исправление, варианты А и Б &nbsp; '+card.ids.join(' · ')+'<br>Исходный кэш &nbsp; '+card.state+'<br>После обрезки А &nbsp; '+q.kv[0]+'<br>После обрезки Б &nbsp; '+q.kv[1]+'<br>Отрывы исправления от второго места &nbsp; '+q.gap.map(x=>nf(x,6)).join(' · ')+'<br>Логиты сразу после восстановления А &nbsp; '+q.reset[0]+'<br>Логиты сразу после восстановления Б &nbsp; '+q.reset[1]);
 }
 function select(){idx=+$('gCase').value;step=5;show()}
 function reset(){m=+$('gSet').value;list('gCase',tests[m].items.map((r,i)=>[i,'Текст № '+r.id]));select()}
 $('gNext').onclick=()=>{$('gCase').value=String((idx+1)%tests[m].items.length);select()};
 $('gSet').onchange=reset;$('gCase').onchange=select;
 document.querySelectorAll('#gMode button').forEach(b=>b.onclick=()=>{sep=+b.dataset.g;step=5;show()});
 reset()
}

function probabilityRow(label,value,highlight=false,cap=1,precision=3){
 const w=Math.min(100,Math.max(0,value*100/cap));
 return '<div class="pRow'+(highlight?' mainRow':'')+'"><div class="pLabel">'+escapeText(label)+'</div><div class="pRail"><b style="width:'+w+'%"></b></div><strong>'+pct(value,precision)+'</strong></div>'
}
function mass(){
 const options=data.mass;
 list('mCase',options.map((q,i)=>[i,q.label+' / № '+q.id]));
 let q=options[0],temp=2,mode=0;
 const paint=()=>{
  const n=+$('mTerms').value,alt=n>3,keys=mode?q.p:q.scores;
  let values=keys.slice(0,n).map(t=>t[temp]),total=values.reduce((s,x)=>s+x,0),lower=(alt?q.lower:q.lower3)[temp];
  press('mMode',document.querySelector('[data-m="'+mode+'"]'));
  press('mTemps',document.querySelector('[data-temp="'+temp+'"]'));
  let terms=q.names.slice(0,3).map((w,i)=>[w.replaceAll(' ','␣').replaceAll('\n','↵'),values[i]]);
  if(alt)terms.push(['Ещё 13 начал',values.slice(3).reduce((s,x)=>s+x,0)]);
  txt('mSize','В словаре '+nf(q.size)+' токенов');
  html('mLines',terms.map(([w,x])=>probabilityRow(w,x)).join(''));
  txt('mTotal',pct(total,3));$('mTotal').style.color=total>1.000001?'#ff9775':'var(--lime)';
  $('mMeter').querySelector('b').style.width=Math.min(50,total*50)+'%';
  $('mMeter').querySelector('i').style.width=Math.min(50,Math.max(0,(total-1)*50))+'%';
  txt('mConclusion',total>1.000001?'Уже на '+nf(100*(total-1),3)+' п. п. больше, чем допускает сумма по всему словарю.':mode?'Все показанные доли взяты из одного распределения.':'По этим началам нарушения не видно. Остальные доли могут увеличить сумму.');
  txt('mCert',mode?'Всего '+nf(q.size-n)+' начал вне выборки. Вместе с ними получится ровно 100%.':'Проверенная нижняя граница суммы по всему словарю ≥ '+nf(Math.floor(lower/10000)/1000000,6)+'%.');
  txt('mStudy','Документ № '+q.id+'. Первые три кандидата выбраны по обычному прогнозу при том же контексте. В двадцати историях с наибольшей суммой при T = 1 проверены ещё 13 кандидатов.');
  txt('mTrace','python ghost.py --model '+q.tag+' --document '+q.id+' --mass '+n+' --temperature '+q.T[temp]+' --only-mass\n\nТокены  '+q.ids.slice(0,n).join(' · ')+'\nSHA-256 пошагового прогноза  '+q.sha);
 };
 const selectCase=()=>{
  q=options[+$('mCase').value];
  list('mTerms',q.ids.length>3?[[16,'16 начал'],[3,'3 начала']]:[[3,'3 начала']]);
  temp=q.id===674&&q.tag==='smol'?2:q.id===2961&&q.tag==='smol'?5:0;
  $('mTemps').replaceChildren(...q.T.map((x,i)=>{
   let b=document.createElement('button');b.dataset.temp=i;b.textContent=nf(x,x===1?0:x<.1?2:1);b.onclick=()=>{temp=i;paint()};return b
  }));paint()
 };
 $('mTerms').onchange=paint;$('mCase').onchange=selectCase;
 document.querySelectorAll('#mMode button').forEach(b=>b.onclick=()=>{mode=+b.dataset.m;paint()});
 selectCase()
}
function stochasticEvent(x,lambda,aligned){
 // The event is frozen before moving the slider. Only the draft distribution changes.
 const weights=x.q.map((z,j)=>z*(1-lambda)+(j?0:lambda)),mass=aligned?[x.pmass,x.pmass,x.pmass]:x.Kmass;
 let R=0,accepted=0;
 for(let j=0;j<3;j++){
  const k=aligned?x.p:x.K[j],common=k.map((u,h)=>Math.min(u,weights[h]));
  const hit=common[j],rejected=weights[j]-hit;
  const total=1-common.reduce((a,b)=>a+b,0),part=mass[j]-common.reduce((a,b,h)=>a+b*x.mask[h],0);
  accepted+=hit;R+=hit*x.mask[j];
  if(rejected>0){
   if(!(total>0&&part>=-1e-10&&part<=total+1e-10))throw Error('Residual mismatch');
   R+=rejected*part/total
  }
 }
 if(!lambda&&!aligned&&Math.abs(R-x.R)>1e-9)throw Error('Saved event did not replay');
 if(aligned&&Math.abs(R-x.pmass)>1e-9)throw Error('An aligned row changed');
 return {R,accepted,mass,weights}
}
function proposalEvent(row){
 const sum=v=>v.reduce((a,b)=>a+b,0);
 const m={...row,mask:[1,1,1],size:3,Kmass:row.K.map(sum),pmass:sum(row.p)};
 // At lambda=0 the forward replay also checks the event against a saved probability.
 // The complement of the proposal support is one of the recorded events.
 m.R=row.three;
 return m
}
function sampling(){
 const rows=data.sampling;let mode=0;
 list('sDoc',rows.map((r,j)=>[j,'Текст № '+r.id]));
 function paint(){
  const initial=rows[+$('sDoc').value],blend=+$('sSeek').value/100;
  const three=$('sEvent').value==='offers',s=three?proposalEvent(initial):initial;
  const {R,accepted,mass,weights}=stochasticEvent(s,blend,mode);
  const ceiling=Math.max(...mass,s.pmass),floor=Math.min(...mass,s.pmass);
  const gap=Math.max(R-ceiling,floor-R,0);
  const max=1;
  press('sMode',document.querySelector('[data-s="'+mode+'"]'));
  const names3=s.id===2013?['␣of','␣to','␣you']:s.ids.map(i=>'ID '+i);
  txt('sSize',three?names3.join(' · '):nf(s.size)+' из '+nf(s.total));
  const names=['Пошагово',...names3.map(x=>'С '+x),'Итог'];
  html('sLines',[s.pmass,...mass,R].map((p,i)=>probabilityRow(names[i],p,i===4,max)).join(''));
  txt('sInfo','Предел шкалы '+pct(max,0)+'. Все пять строк суммируют вероятности одних и тех же токенов.');
  txt('sMix',weights.map((m,i)=>names3[i]+' · '+pct(m,2)).join('     /     '));
  txt('sTotal',pct(R,3));$('sTotal').style.color=gap>1e-7?'#ff9775':'var(--lime)';
  txt('sCompare',gap>1e-7?'На '+nf(100*gap,3)+' п. п. '+(R>ceiling?'выше максимума':'ниже минимума')+' всех четырёх прогнозов.':mode?'Результат совпадает с пошаговым при любом положении ползунка.':'Для этой группы итог входит в диапазон. Совпадение на других событиях не гарантировано.');
  txt('sDetail','Вероятность принять предложение '+pct(accepted,2)+'. Вероятность замены '+pct(1-accepted,2)+'.');
  if(three)txt('sStudy','Здесь сложены шансы ровно тех трёх токенов, которые предлагает малая модель. Сама вероятность принятия '+pct(accepted,3)+' уже задаёт нижнюю границу конечной вероятности этой тройки. Если она больше всех исходных оценок, никакая замена при отказе этого не исправит.');else txt('sStudy','Для каждого из '+rows.length+' текстов подобрано своё подмножество словаря. В начале списка — наибольшее превышение. На '+rows.filter(t=>t.lower>.01).length+' текстах итог превысил все четыре прогноза более чем на один процентный пункт при исходных шансах малой модели.');
 }
 $('sEvent').onchange=paint;$('sDoc').onchange=()=>{$('sSeek').value=0;paint()};$('sSeek').oninput=paint;
 $('sReset').onclick=()=>{$('sSeek').value=0;paint()};
 document.querySelectorAll('#sMode button').forEach(b=>b.onclick=()=>{mode=+b.dataset.s;paint()});paint()
}
function replay(){
 const rows=data.replay;let mode=0,pos=0;
 list('rDoc',rows.map((r,j)=>[j,r.domain+' / № '+r.i]));
 function paint(){
  const x=rows[+$('rDoc').value];
  const outside=v=>v<.8||v>1.2;
  press('rMode',document.querySelector('[data-r="'+mode+'"]'));
  txt('rSize',nf(x.n)+' токенов на входе');
  $('rTiles').replaceChildren(...x.rows.map((v,k)=>{
   const b=document.createElement('button'),r=v[2][mode];
   b.className=r<.8?'low':r>1.2?'high':'steady';
   b.setAttribute('aria-pressed',String(pos===k));
   b.setAttribute('aria-label','Позиция '+(k+1)+', отношение '+nf(r,4));
   b.textContent=nf(r,2);b.onclick=()=>{pos=k;paint();$('rTiles').children[pos].focus({preventScroll:true})};
   return b
  }));
  const [id,score,ratio,flips]=x.rows[pos],r=ratio[mode];
  txt('rWhich','Позиция '+(pos+1)+' · ID '+id);
  txt('rRatio',nf(r,4)+'×');$('rRatio').style.color=outside(r)?'#ff9775':'var(--lime)';
  txt('rInfo','Шаг за шагом '+pct(Math.exp(score),5)+'. В блоке '+pct(Math.exp(score)*r,5)+'.');
  txt('rChange',(flips[mode]?'Лидер изменился. ':'Первое место сохранилось. ')+(pos>=x.live?'Позиция после окончания ответа. ':'')+'За пределами интервала в этом ответе '+x.rows.filter(z=>outside(z[2][mode])).length+' из 32.');
  const bad=rows.flatMap(t=>t.rows).filter(z=>outside(z[2][mode])).length,affected=rows.filter(t=>t.rows.some(z=>outside(z[2][mode]))).length;
  txt('rAll','Вне интервала '+nf(bad)+' из '+nf(rows.length*32)+' · в '+affected+' из '+rows.length+' ответов');
  txt('rStudy','Сравнение включает по 24 запроса каждого из четырёх наборов. Все 32 позиции учтены для одинаковой длины, в том числе после маркера конца ответа. Список упорядочен по числу расхождений в исходном режиме.');
 }
 $('rDoc').onchange=()=>{const r=rows[+$('rDoc').value].rows;pos=r.map(v=>Math.abs(Math.log(v[2][0]))).reduce((a,c,i,t)=>t[a]>c?a:i,0);paint()};
 document.querySelectorAll('#rMode button').forEach(b=>b.onclick=()=>{mode=+b.dataset.r;paint()});
 $('rDoc').onchange()
}
function variations(){
 const d=data.branches,options=Object.entries(d.groups).flatMap(([key,words],i)=>words.map(w=>[w,key,i]));
 options.sort((a,b)=>a[0].localeCompare(b[0],'en'));
 function show(i){
  const [word,line,num]=options[i],s=d.current.trimStart()+d.replacement;
  txt('manyTitle','Отвергнуто «'+word.trim()+'» · Вариант '+(num+1)+' из 13');
  txt('manyText',s+line);txt('manyClean',s+d.ref);
  txt('manyNote','SmolLM2, EPYC, текст № '+d.doc+'. Это продолжение дали '+d.groups[line].length+' из 32 догадок. При всех 32 догадках различались оставшиеся записи в памяти. Для the, of и and повтор с восстановленной памятью воспроизвёл чистый прогноз.');
  press('manyChoices',$('manyChoices').children[i])
 }
 $('manyChoices').replaceChildren(...options.map(([w],i)=>{
  let b=document.createElement('button');b.textContent=w.trim();b.onclick=()=>show(i);return b
 }));
 show(options.findIndex(t=>t[0].trim()==='the'))
}
variations();
/*PEERS*/
function route(){
 for(const a of ["sampling","replay","peers"])$(a+"Tab").hidden=!data[a];
 if(data.cz)$('futureTab').hidden=false;
 const hash=location.hash.slice(1);
 stage=['ghost','mass',...(data.peers?['peers']:[]),...(data.sampling?['sampling']:[]),...(data.replay?['replay']:[]),'cpu','zero','pairs','token','tree',...(data.cz?['future']:[])].includes(hash)?hash:'ghost';
 const visible=['cpu','zero'].includes(stage)?'observations':stage+'View';
 document.querySelectorAll('.view').forEach(s=>s.hidden=s.id!==visible);
 document.querySelectorAll('nav a').forEach(a=>{let b=a.hash==='#'+stage;a.classList.toggle('active',b);if(b){a.setAttribute('aria-current','page');a.scrollIntoView({block:'nearest',inline:'nearest'})}else a.removeAttribute('aria-current')});
 if(visible==='observations')showObs(stage);else if(stage==='pairs')pairs();else if(stage==='token')showTokens();else if(stage==='tree')tree();else if(stage==='ghost')ghost();else if(stage==='peers')peers();else if(stage==='mass')mass();else if(stage==='sampling')sampling();else if(stage==='replay')replay();else future();
 window.scrollTo(0,0)
}
window.addEventListener('hashchange',route);window.addEventListener('resize',grid);route();
