"""Build the four-page Russian snapshot from the frozen audit tables."""
from pathlib import Path
import csv,os
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
here=Path(__file__).resolve().parent
os.chdir(here.parent)
for name,face in [('r','Regular'),('b','Bold')]:
    pm.registerFont(TTFont(name,'/usr/share/fonts/truetype/noto/NotoSans-'+face+'.ttf'))
C=Canvas(str(here/'Research-10h-RU.pdf'),pagesize=A4,invariant=1)
C.setTitle('Можно ли заставить языковую модель отвечать раньше?  •  26.12.2026')
C.setAuthor('Исследование архитектур языковых моделей')
W,H=A4
L,R=39,W-39
A=R-L
ink='#102940'; soft='#405872'; line='#D5E1EA'; green='#006D5F'; mint='#E6F5EE'; navy='#244F83'; pale='#EFF4F9'; red='#AA4226'; white='#FFFFFF'
repo='https://github.com/shalmanau/ai-research/blob/research/predecode-reading/predecode/'
def csvread(p):
    with open(p,encoding='utf8') as f:return list(csv.DictReader(f))
def rect(x,y,w,h,co):
    C.setFillColor(HexColor(co));C.rect(x,H-y-h,w,h,fill=1,stroke=0)
def seg(x,y,X,Y,co=line,lw=.6):
    C.setStrokeColor(HexColor(co));C.setLineWidth(lw);C.line(x,H-y,X,H-Y)
def width(s,f,z):return pm.stringWidth(s,f,z)
def txt(x,y,s,z=10,f='r',co=ink,a='l'):
    w=width(s,f,z)
    if a=='r':x-=w
    if a=='c':x-=w/2
    assert x>20 and x+w<W-20,(s,x,w)
    C.setFillColor(HexColor(co));C.setFont(f,z);C.drawString(x,H-y,s)
def para(y,s,x=L,w=A,z=10.65,lh=15.4,co=ink,f='r',limit=None):
    rows=simpleSplit(s,f,z,w)
    for i,ss in enumerate(rows):txt(x,y+i*lh,ss,z,f,co)
    end=y+lh*(len(rows)-1)
    if limit is not None and end>limit:print('over',round(end-limit,2),s[:45])
    return end
def title(y,s,z=15):txt(L,y,s,z,'b')
def link(x,y,label,path):
    z=8.7;w=width(label,'b',z)
    txt(x,y,label,z,'b',green);seg(x,y+2,x+w,y+2,green,.45)
    C.linkURL(path if path.startswith('https') else repo+path,(x,H-y-4,x+w,H-y+12),relative=0,thickness=0)
    return x+w+17
def page(i,section):
    C.bookmarkPage('page-'+str(i));C.addOutlineEntry(section,'page-'+str(i))
    rect(L,26,17,5,green);txt(L+25,32,'ИССЛЕДОВАНИЕ ЯЗЫКОВЫХ МОДЕЛЕЙ',8.4,'b',green)
    txt(R,32,'26 ДЕКАБРЯ 2026     /     09:44–19:44 UTC',8.4,'b',soft,'r')
    seg(L,44,R,44)
    txt(L,65,section.upper(),9.2,'b',soft)
    seg(L,796,R,796);txt(L,814,'ШАГИ И РЕЗУЛЬТАТЫ ЗА ДЕСЯТЬ ЧАСОВ',8.2,'b',soft)
    txt(R,814,f'{i}   /   4',9,'b',ink,'r')
def finish(links):
    x=L
    for label,path in links:x=link(x,777,label,path)
    assert x<R+18
    C.showPage()
def table(y,heads,rows,centers,accent=2,h=25,z=10.4):
    rect(L,y,A,h,ink)
    for k,row in enumerate([heads]+rows):
        top=y+k*h
        if k>0:
            rect(L,top,A,h,white if k%2 else pale)
            seg(L,top+h,R,top+h)
        for j,(cell,x) in enumerate(zip(row,centers)):
            zz=9.0 if not k else z
            f='b' if not k or j==accent else 'r'
            col=white if not k else (green if j==accent else ink)
            txt(x,top+h*.5+zz*.34,cell,zz,f,col,'l' if j==0 else 'c')
def box(y,h,t,s,z=10.5):
    rect(L,y,A,h,mint);rect(L,y,3,h,green)
    txt(L+14,y+21,t,11.3,'b',green)
    para(y+40,s,L+14,A-28,z,14.4,limit=y+h-7)
def pc(v):return f'{float(v):.2f}'.replace('.',',')+'%'
page(1,'01    Главный результат')
title(108,'Когда ещё 28 слоёв мешают ответу',25.3)
para(138,'В готовой модели IFM Ouro один блок из 28 слоёв обрабатывает текст четыре раза. Я дал первому токену два дополнительных прохода заранее. В результате модель стала лучше предсказывать продолжение уже на третьем проходе. Четвёртый стал мешать.',z=11.6,lh=17.1,limit=194)
title(222,'Что меняется при переходе от трёх проходов к четырём',14.3)
txt(L,242,'Точность следующего токена на 24 отрывках из WikiText-2. Выше — лучше.',10.25,'r',soft)
data=csvread('data/ifmthree/ifm3_results/summary.csv')
def acc(s,k):
    row=next(row for row in data if list(row.values())[:2]==[s,k])
    return float(list(row.values())[-2])
x0,x1=199,407
def gy(v):return 438-v*4.05
for t in range(0,41,10):
    seg(77,gy(t),R,gy(t),line,.6)
    txt(68,gy(t)+3,str(t)+'%',8.6,'r',soft,'r')
for k1,k2,co in [('raw3','full4',navy),('H2','H2at4',green)]:
    v0,v1=acc('wiki',k1),acc('wiki',k2)
    seg(x0,gy(v0),x1,gy(v1),co,2.7)
    for x,v,mul in [(x0,v0,-1),(x1,v1,1)]:
        C.setFillColor(HexColor(co));C.circle(x,H-gy(v),4.3,fill=1,stroke=0)
        xx=x+mul*11
        rect(xx-52*(mul<0),gy(v)-10,52,19,white)
        txt(xx,gy(v)+4,pc(v),11.5,'b',co,'r' if mul<0 else 'l')
txt(x0,455,'3 общих прохода',9.6,'b',soft,'c');txt(x1,455,'4 общих прохода',9.6,'b',soft,'c')
for xx,co,label in [(91,navy,'Обычный режим'),(283,green,'Первый токен на два прохода впереди')]:
    seg(xx,476,xx+16,476,co,2.6);txt(xx+22,479,label,9.3,'b',co)
para(506,'Первый токен не видит следующих слов. Через механизм внимания другие токены получают его состояние с более позднего прохода. Текст и веса модели остаются прежними. Меняется только момент, когда первый токен проходит через блок.',limit=553)
title(579,'Насколько устойчив этот результат')
para(601,'На всех 84 фрагментах из статей, новостей и книг польза четвёртого прохода уменьшилась. На 74 из 84 она сменила знак. В новостях прибавка в 31,64 процентного пункта сменилась потерей 10,36 пункта. На книгах средняя потеря 4,12 пункта статистически совместима с нулём.',limit=655)
box(673,81,'Что я проверяю сейчас','Можно ли добиться раннего ответа, изменив одно число в представлении служебного токена начала текста? На двух моделях идут испытания на 144 новых текстах и 864 запросах с именами. Подробности на странице 4.')
finish([('Протокол','ifmtest/confirm-plan.md'),('Проверка 84 фрагментов','ifmtest/confirm-results.md'),('Таблица эффектов','results/ifm3-reversal.csv'),('Модель IFM Ouro','https://huggingface.co/IFM/LoopedLM-P1-dense-ouro-336b')])
page(2,'02    Проверка на задачах и замеры скорости')
title(106,'710 дополнительных верных слов',24.6)
para(135,'У модели Muon с 455 млн параметров один блок обычно выполняется десять раз. Я оставил восемь проходов для всего текста, а два дополнительных дал только первому токену. Веса сети не менялись.',z=11.35,lh=16.5,limit=177)
title(207,'LAMBADA  /  угадать последнее слово в 5 153 отрывках',14.3)
tasks=csvread('results/nforge-task.csv')
ll={r['method']:float(r['estimate']) for r in tasks if r['task']=='lambada' and r['metric']=='exact_word'}
for i,(key,label,col) in enumerate([('raw-2','Обычные 8',soft),('pre-2','8 с опережением',green),('full','Полные 10',navy)]):
    y=227+i*28
    val=ll[key];v=round(val*5153/100)
    txt(L,y+11,label,10.4,'b' if i==1 else 'r',col);rect(165,y,268,13,pale)
    rect(165,y,268*val/32,13,col);txt(R,y+11,f'{v:,}'.replace(',',' ')+'   /   '+pc(val),10.6,'b',col,'r')
para(326,'Исправлено 770 ошибок, испорчено 60 верных ответов. Разница +13,78 процентного пункта. Парный 95%-й интервал от +12,75 до +14,85. При девяти проходах другой метод, экстраполяция состояния, дал 30,18%. Это выше результата полной модели.',limit=371)
table(388,['Тест','8','8 с опереж.','9','10'],[
['ARC Easy  ·  2 376','42,00%','47,14%','48,11%','48,99%'],
['ARC Challenge  ·  1 172','25,17%','25,77%','24,91%','26,28%'],
['HellaSwag  ·  1 024','30,76%','32,62%','33,59%','35,64%'],
['WikiText-2  ·  5 904','25,19%','31,55%','31,66%','33,10%'],
['AG News  ·  5 904','20,48%','25,80%','25,59%','26,98%']],[L+9,243,332,422,510],h=24.2)
para(554,'Первые три строки — выбор из вариантов, последние две — доля правильно предсказанных токенов. У ARC Challenge и HellaSwag интервал прироста включает ноль. На HumanEval и MBPP оценивалась вероятность эталонного кода. Работоспособность программ по ней определить нельзя.',z=10.1,lh=14.1,co=soft,limit=601)
title(628,'Скорость на Tesla T4')
para(651,'Для одного запроса из 128 токенов и ещё 24 шагов генерации полная модель затратила 437 мс. Простой выход на восьмом проходе занял 363 мс, с опережением — 367 мс. Так можно вернуть часть качества почти без потери скорости.',limit=697)
para(713,'В 180 замерах пяти режимов на двух длинах ввода и двух размерах пакета ускорение относительно полных десяти проходов составило 1,19–1,23 раза. Кэш внимания уменьшился на 20%. Загрузка модели и токенизация исключены.',z=10.15,lh=14.4,co=soft,limit=754)
finish([('Все режимы','results/nforge-task.csv'),('Парные сравнения','results/nforge-paired.csv'),('Замеры времени','results/nforge-speeds.csv'),('Код проверки','native/compare_tasks.py')])
