"use strict";
const $=id=>document.getElementById(id);
const add=(el,tag,text='',cls='')=>{let e=document.createElement(tag);e.className=cls;e.textContent=text;el.append(e);return e};
const fmt=(x,n=1)=>Number(x).toFixed(n).replace('.',',').replace('-','−');
const pct=x=>fmt(100*x)+'%';
const label=k=>({raw:'Исходная',early:'Опережение',delay:'Вес +12',az:'Вес −24',feedback:'Вес −19,375'}[k.split('@')[0]])+' · '+k.split('@')[1]+' циклов';
let tape,hidden=false;
const cache=new Map();
function read(k,i) {
    const pos=(k*672+i)*4*31;
    return Array.from({length:4},(_,j)=>tape.subarray(pos+31*j,pos+31*(j+1)));
}
function solve(scores,soft){
    // No target indices, prompt, story number, role or token IDs are arguments to this function.
    const normalized=scores.map(q=>{
        if(!soft)return q;
        const max=Math.max(...q),w=Array.from(q,x=>Math.exp(x-max)),sum=w.reduce((a,b)=>a+b,0);
        return w.map(x=>x/sum);
    });
    const data=Array.from({length:28},(_,col)=>{
        const z=normalized.map(r=>r[col]);
        return {col,z,value:((z[0]-z[1])-(z[2]-z[3]))*.5};
    }).sort((a,b)=>b.value-a.value||a.col-b.col);
    return {a:data[0].value===data[1].value?-1:data[0].col,b:data[27].value===data[26].value?-1:data[27].col,data};
}
function outcome(k,i,soft){
    const rows=read(k,i),u=i%14,v=u+14;
    const guessed=solve(rows.map(r=>r.subarray(3)),soft);
    const ok=[u,v,v,u].map((n,j)=>DATA.ids[n]===rows[j][0]);
    const pool=rows.map(r=>r.subarray(3)).map(q=>q.indexOf(Math.max(...q)));
    return {...guessed,u,v,rows,ok,count:ok.filter(Boolean).length,
        direct:ok[0]&&ok[1],pool:pool[0]===u&&pool[1]===v,correct:guessed.a===u&&guessed.b===v};
}
function summary(k,soft){
    const id=k+':'+soft;if(cache.has(id))return cache.get(id);
    let s={n:0,correct:0,pair:0,pool:0,four:0,wrong:[],surprise:[]};
    for(let i=0;i<672;i++){
        const d=outcome(k,i,soft);s.n+=d.count;s.correct+=+d.correct;s.pair+=+d.direct;
        s.pool+=+d.pool;s.four+=+(d.count===4);
        if(!d.correct)s.wrong.push(i);
        else if(!d.count)s.surprise.push(i);
    }
    cache.set(id,s);return s;
}
function showScores(k,soft){
    const s=summary(k,soft);
    $('model').textContent=label(DATA.keys[k]);
    $('scores').replaceChildren();
    for(const [x,y,l] of [[s.n,2688,'Верных прямых ответов из 2 688'],[s.correct,672,'Обе роли восстановлены из 28 имён'],
        [s.four,672,'Все четыре прямых ответа верны'],[s.surprise.length,672,'Пара найдена при четырёх ошибках']]){
        let a=add($('scores'),'div');add(a,'strong',String(x)+' / '+String(y));add(a,'span',l+' · '+pct(x/y));
    }
    const kind=DATA.keys[k].split('@')[0];
    $('sweep').replaceChildren();
    DATA.keys.forEach((v,j)=>{
        if(v.split('@')[0]!==kind)return;
        let btn=add($('sweep'),'button',v.split('@')[1]+' циклов');btn.setAttribute('aria-pressed',j===k);
        add(btn,'b',pct(summary(j,soft).correct/672));btn.onclick=()=>{$('mode').value=String(j);render()};
    });
    $('comment').textContent='Кнопки показывают долю восстановленных пар из 672 при разных глубинах. Если взять два первых ответа из тех же 28 имён без вычитания, оба верны в '+s.pool+' историях. По всему словарю таких историй '+s.pair+'. Четыре пробы стоят дороже одного запроса.';
    for(let [key,arr] of [['surprise',s.surprise],['miss',s.wrong]]){
        $(key).disabled=!arr.length;$(key).onclick=()=>{let i=Number($('ix').value)-1;go(arr.find(x=>x>i)??arr[0]);$('text').scrollIntoView({block:'start'})};
    }
}

function render(){
    const k=Number($('mode').value),i=Number($('ix').value)-1,soft=$('read').value==='p';
    const d=outcome(k,i,soft);
    $('probes').replaceChildren();
    d.rows.forEach((v,j)=>{
        let e=add($('probes'),'div','','probe');add(e,'div',String(j+1),'num');
        const q=add(e,'div',hidden?'Вопрос '+(j+1)+' · ':DATA.text[i][j]+' ');
        let token=DATA.words[v[0]];
        const word=add(q,'span',token.trim()||JSON.stringify(token),d.ok[j]?'good':'bad');
        word.title='Токен № '+v[0]+'. Вероятность правильного продолжения '+fmt(100*Math.exp(-v[2]),3)+'%';
        add(q,'span',pct(Math.exp(v[1])),'pct');
    });
    $('truth').textContent=hidden?'закрыта':[d.u,d.v].map(x=>DATA.names[x]).join(' · ');
    $('ok').textContent='Верно '+d.count+' из 4';
    const value=x=>fmt(x,soft?5:3);
    const scale=Math.max(...d.data.map(r=>Math.abs(r.value)))||1;
    $('plot').replaceChildren();
    $('plot').setAttribute('aria-label','Четыре наибольшие и четыре наименьшие разности');
    for(let r of [...d.data.slice(0,4),...d.data.slice(-4)]){
        const row=add($('plot'),'div','','bar');add(row,'b',DATA.names[r.col]);
        const t=add(row,'i');let bar=add(t,'em','',r.value<0?'minus':'');
        bar.style.width=50*Math.abs(r.value)/scale+'%';bar.style[r.value<0?'right':'left']='50%';
        add(row,'span',value(r.value));
    }
    $('first').textContent=DATA.names[d.a]||'ничья';
    $('second').textContent=DATA.names[d.b]||'ничья';
    $('answer').textContent=d.correct?'Оба имени на местах':(d.a===d.v&&d.b===d.u?'Порядок перепутан':(d.a===d.u||d.b===d.v?'Верно одно имя':'Оба мимо'));
    $('answer').className=d.correct?'good':'bad';
    $('matrix').replaceChildren();
    $('how').textContent=(soft?'Вероятности при выборе из 28 имён.':'Логиты до нормировки.')+' Последний столбец равен (1 − 2 − 3 + 4) / 2. Считаем до округления.';
    for(let r of d.data){
        const line=add($('matrix'),'tr');add(line,'td',DATA.names[r.col]);
        for(let x of [...r.z,r.value])add(line,'td',value(x));
    }
    showScores(k,soft);
}
function go(i){
    if(!Number.isFinite(i))i=0;
    $('ix').value=String(1+((Math.round(i)%672+672)%672));render();
}
function initial(){
    $('mode').value=String(DATA.keys.indexOf('raw@8'));$('read').value='z';
    hidden=false;$('hide').textContent='Скрыть тексты';$('hide').setAttribute('aria-pressed','false');
    $('detail').hidden=true;$('numbers').setAttribute('aria-expanded','false');$('numbers').textContent='Все числа';
    go(1);
}
async function boot(){
    if(!globalThis.DecompressionStream)throw Error('Для распаковки нужен современный браузер с поддержкой gzip.');
    let bin=atob(ZIP),raw=new Uint8Array(bin.length);
    for(let i=0;i<bin.length;i++)raw[i]=bin.charCodeAt(i);
    const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'));
    const bytes=await new Response(stream).arrayBuffer();
    if(globalThis.crypto?.subtle){
        const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(v=>v.toString(16).padStart(2,'0')).join('');
        if(hash!==DATA.sha256)throw Error('Ошибка контрольной суммы.');
    }
    tape=new Float32Array(bytes);if(tape.length!==24*672*4*31)throw Error('Неверный размер массива.');
    DATA.keys.forEach((k,i)=>add($('mode'),'option',label(k)).value=String(i));
    $('mode').onchange=$('read').onchange=render;
    $('back').onclick=()=>go(Number($('ix').value)-2);$('next').onclick=()=>go(Number($('ix').value));
    $('random').onclick=()=>go(Math.floor(Math.random()*672));
    $('ix').onchange=()=>go(Math.min(671,Math.max(0,Number($('ix').value)-1)));
    $('ix').onkeydown=ev=>{if(ev.key==='Enter')$('ix').blur()};
    $('numbers').onclick=()=>{let n=$('detail');n.hidden=!n.hidden;$('numbers').setAttribute('aria-expanded',!n.hidden);$('numbers').textContent=n.hidden?'Все числа':'Свернуть'};
    $('hide').onclick=()=>{hidden=!hidden;$('hide').textContent=hidden?'Открыть тексты':'Скрыть тексты';$('hide').setAttribute('aria-pressed',hidden);render()};
    $('reset').onclick=initial;
    initial();$('status').hidden=true;$('lab').hidden=false;
}
boot().catch(err=>{$('status').textContent='Не удалось загрузить таблицу. '+err.message;console.error(err)});
