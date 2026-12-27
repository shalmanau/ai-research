let peerModel=0,peerMode=1,peerIndex=null;
function peers(){
 const ds=data.peers[peerModel],rows=ds.cases,k=peerMode;
 if(peerIndex===null)peerIndex=Math.max(0,rows.findIndex(x=>x.id===ds.default));
 const r=rows[peerIndex],changed=x=>x.text[k]!==x.text[k+1],n=rows.filter(changed).length;
 list('pModel',data.peers.map((x,j)=>[j,x.label]));$('pModel').value=peerModel;
 list('pCase',rows.map((x,j)=>[j,(changed(x)?'● ':'○ ')+'№ '+x.id]));$('pCase').value=peerIndex;
 $('pModel').onchange=e=>{peerModel=Number(e.target.value);peerIndex=null;peers()};
 $('pCase').onchange=e=>{peerIndex=Number(e.target.value);peers()};
 document.querySelectorAll('#pMode button').forEach(b=>{b.setAttribute('aria-pressed',String(Number(b.dataset.p)===k));b.onclick=()=>{peerMode=Number(b.dataset.p);peers()}});
 $('pNext').disabled=!n;
 $('pNext').onclick=()=>{for(let j=1;j<=rows.length;j++){let i=(peerIndex+j)%rows.length;if(changed(rows[i])){peerIndex=i;break}}peers()};
 function suffix(s,t){
  const u=[...s],v=[...t];let same=0;
  while(same<u.length&&u[same]===v[same])same++;
  const plain=escapeText(u.slice(0,same).join('')),diff=escapeText(u.slice(same).join(''));
  return plain+(diff?'<mark>'+diff+'</mark>':'')||'∅'
 }
 function lane(a,j,title){
   const queue=a<0?'':'<div class="pQueue">'+r.peers[a].map((x,i)=>'<span class="'+(i===r.slot?'own':'')+'">'+x+'</span>').join('')+'</div>';
   const diff=r.diff[j];
   let caption=diff[0]?'Первый другой токен на позиции '+diff[0]+' относительно одиночного вызова':(diff[1]||diff[2]?'Те же токены, другие внутренние числа':'Токены, логиты и записи памяти совпадают с одиночным вызовом');
   const answer=a<0?escapeText(r.text[0])||'∅':suffix(r.text[j],r.text[k+1-a]);
   return '<div class="pLane"><div class="key">'+title+'</div>'+queue+'<div class="pText">'+answer+'</div>'+(a<0?'':'<div class="fine">'+caption+'</div>')+'</div>';
 }
 html('pRows',lane(0,k,'Пакет A · запрос № '+r.id+' на месте '+(r.slot+1))+lane(1,k+1,'Пакет B · заменены семь соседей')+lane(-1,0,'Тот же запрос отдельно'));
 txt('pScore',n+' / '+rows.length);$('pScore').style.color=n?'var(--hot)':'var(--accent)';
 txt('pBlurb','Доля '+pct(n/rows.length)+'. Меняется только состав соседних запросов. Выделена часть ответа после первого различающегося символа.');
 $('pMini').replaceChildren(...rows.map((x,j)=>{
   const b=document.createElement('button');b.title='№ '+x.id+(changed(x)?', ответ изменён':', совпадение');
   b.setAttribute('aria-label',b.title);b.classList.toggle('changed',changed(x));b.setAttribute('aria-current',String(j===peerIndex));
   b.onclick=()=>{peerIndex=j;peers()};return b
 }))
}
