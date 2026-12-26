const byId=id=>document.getElementById(id);
const db=affRead(JSON.parse(byId('data').textContent));
const SAMPLE=['Письмо','Список покупок','Встреча в понедельник','Настроение','Списки','Плейлист','Оповещения','Вопрос о спортсмене'];
for(let i=0;i<8;i++)byId('query').add(new Option((i+1)+' · '+SAMPLE[i],i));
byId('query').value='2';
let format='int8';
const fmt=(x,n=5)=>x.toFixed(n).replace('.',',');
function small(x) {
  if(x===0)return '0';
  if(Math.abs(x)>=.0001&&Math.abs(x)<1000)return fmt(x,Math.max(1,3-Math.floor(Math.log10(Math.abs(x)))));
  const [m,e]=x.toExponential(2).split('e');
  return m.replace('.',',')+' × 10<sup>'+Number(e).toString().replace('-','−')+'</sup>';
}
function show() {
  const idx=+byId('query').value,target=byId('edit').value,known=byId('known').checked;
  const left=affTrial(db,idx,format,'nearest',target), right=affTrial(db,idx,format,known?'actual':'measured',target);
  const number=v=>v.h>0?fmt(v.estimate):'<span class="wrong">Знак изменён</span>';
  const neighbor=v=>'<span class="'+(v.neighbor===v.reference?'good':'wrong')+'">№ '+db.ids[v.neighbor]+'</span>';
  const row=(title,f)=>'<tr><th scope="row">'+title+'</th><td>'+f(left)+'</td><td>'+f(right)+'</td></tr>';
  byId('original').textContent=fmt(right.r);
  byId('metrics').innerHTML=row('Длина из записи',number)+row('Ошибка длины',v=>'<span class="strong">'+small(v.error*100)+'%</span>')+
    row('Ошибка на входе',v=>small(v.input))+row('После правки',v=>small(v.distance))+row('Ближайшая запись',neighbor);
  const ok=right.neighbor===right.reference;
  byId('found').className=ok?'':'warn';
  const ref='При полном пересчёте по токенам получается запись № '+db.ids[right.reference]+' («'+db.themes[right.reference]+'»). ';
  byId('found').textContent=ref+(left.neighbor===left.reference?(ok?'Оба способа округления дали тот же ответ.':'После поправки сосед изменился.'):(ok?'Поправка вернула нужного соседа.':'Оба способа дали другой ответ.'));
  byId('reference').textContent='Код запроса № '+db.ids[idx+256]+'. База из 256 записей. Сосед выбирается по максимальному косинусу.';
  byId('change').textContent='Другой выбор в '+right.count+' из 384';
  const matrix=byId('matrix');matrix.replaceChildren();let marked=0;
  matrix.setAttribute('aria-label','Пересмотрено округление у '+right.count+' из 384 координат');
  for(let i=0;i<384;i++){
    const dot=document.createElement('i'),diff=right.q[i]!==right.near[i];
    dot.className=diff?'active':'';
    const view='№ '+(i+1)+'   '+fmt(right.x[i],6)+'   →   '+fmt(right.near[i],6)+'   /   '+fmt(right.q[i],6);
    dot.title=view;
    if(diff&&marked++===0)byId('value').textContent=view;
    dot.addEventListener('mouseenter',()=>byId('value').textContent=view);
    matrix.append(dot);
  }
  byId('target').textContent=(known?'Используем измеренную длину до нормировки, чтобы задать целевую проекцию.':'Целью служит проекция старой записи FP32. Её исходная длина в выборе округления не участвует.')+
   (format==='int8'?' Общий масштаб INT8 равен '+fmt(right.scale,7)+'.':'');
}
for(const id of ['query','edit','known'])byId(id).addEventListener('change',show);
for(const id of ['fp16','int8'])byId(id).addEventListener('click',()=>{
  format=id;
  for(const name of ['fp16','int8'])byId(name).setAttribute('aria-pressed',String(id===name));
  show();
});
show();
