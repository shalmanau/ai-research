"""Always regenerate all STS table values from the immutable exported row scores."""
from pathlib import Path
from channel_scale_plot import Page,rows
import math
P=Path('E5_SIMILARITY.md')
S=rows('compact_similarity_summary.csv');L=rows('compact_similarity_rows.csv')
index={(r['dataset'],r['subset'],r['edit'],r['condition']):r for r in S}
pair={(r['language'],r['subset'],r['edit'],r['condition']):r for r in L}
edits=list(dict.fromkeys(r['edit'] for r in S))
languages=list(dict.fromkeys(r['language'] for r in L))
assert len(edits)==16 and len(languages)==12 and languages[0]=='sts-b'
def val(d,e,m='mixed',subset='all',measure='spearman',source=index):
 return float(source[d,subset,e,m][measure])
def fmt(v):return f'{float(v):.4f}'.replace('.',',').replace('-','−')
def col(a):return '| '+' | '.join(map(str,a))+' |'
def chart():
 p=Page(1280,585,'Как разрыв порядка координат меняет оценку близости предложений','Спирмен по одиннадцати наборам STS17 до и после попытки восстановления порядка выходов по одной опоре из случайных входов.')
 ink='#14373e';sub='#48676c';green='#106751';blue='#285587';rust='#aa4c26'
 p.put(42,52,'Сходство по смыслу до и после потери порядка',32,700,color=ink)
 p.put(43,87,'Первую фразу кодирует полная E5, вторую — один из четырёх вариантов модели.',18,420,color=sub)
 p.put(43,113,'Средняя корреляция Спирмена по 11 наборам STS17. Правее — ближе к человеческим оценкам.',17,420,color=sub)
 p.circle(51,155,7,blue);p.put(67,160,'Порядок известен',16,570,color=ink)
 p.circle(282,155,7,green);p.put(298,160,'После восстановления всех позиций',16,570,color=ink)
 p.circle(681,155,7,rust);p.put(697,160,'После восстановления части позиций или ни одной',16,570,color=ink)
 px=lambda v:360+v*760
 for i in [0,.2,.4,.6,.8]:
  x=px(i)
  p.line(x,218,x,468,'#d7e2db',1.3)
  p.put(x,205,str(i).replace('.',','),14,490,'middle',sub)
 for x,label in [(36,'Последняя ветвь'),(1048,'Спирмен'),(1187,'Каналы')]:p.put(x,205,label,15,640,'middle' if x>1000 else 'start',ink)
 for j,(k,title) in enumerate([('full','Исходная E5'),('project','Проекция ранга два'),('teacher','Обученная замена'),('skip','Ветвь пропущена')]):
  y=246+64*j
  a=val('sts17',k);b=val('sts17',k,'moment3_3')
  assert -.025<b<.79
  hits=int(val('sts17',k,'moment3_3',measure='hits'));clr=green if hits==384 else rust
  p.put(37,y+5,title,18,640,color=ink)
  p.line(311,y,970,y,'#e1e9e5',2)
  p.line(px(a),y-6,px(b),y+6,clr,2)
  p.circle(px(a),y-6,7,blue);p.circle(px(b),y+6,7,clr)
  p.put(1048,y-2,fmt(a),15,600,'middle',blue);p.put(1048,y+18,fmt(b),15,630,'middle',clr)
  p.put(1187,y+6,str(hits)+' / 384',18,660,'middle',clr)
 p.put(41,513,'Одни и те же 1 536 английских команд для калибровки и одна скрытая перестановка во всех четырёх опытах.',16,500,color=ink)
 p.put(41,540,'Изменённая ветвь действует только на одной стороне. Опора по случайным входам всегда получена от полной E5.',16,500,color=ink)
 p.save('compact_similarity.svg')
def tables():
 arms=[];langs=[];control=[]
 for e in edits:
  vals=[fmt(val(d,e,m)) for d in ('sts-b','sts17') for m in ['direct','mixed','moment3_3']]
  arms.append(col([e,int(val('sts17',e,'moment3_3',measure='hits'))]+vals))
 for l in languages[1:]:
  vals=[fmt(val(l,e,m,source=pair)) for e in ['full','project','teacher','skip'] for m in (['mixed'] if e=='full' else ['mixed','moment3_3'])]
  langs.append(col([l,pair[l,'all','full','direct']['n']]+vals))
 for e in ('full','project','teacher','skip'):
  vals=[]
  for method in ('moment3','joint'):
   for i in range(4):
    m=method+'_'+str(i)
    vals.append(str(int(val('sts17',e,m,measure='hits')))+' / '+fmt(val('sts17',e,m)))
  control.append(col([e]+vals[:4]+[vals[-1]]))
 def header(labels,body):
  return [col(labels),col(['---']+['---:']*(len(labels)-1))]+body
 return [header(['Замена','Позиции','B, обе','B, одна','B, карта','17, обе','17, одна','17, карта'],arms),
         header(['Набор','Пар','E5','Проекция','По карте','Обученная','По карте','Пропуск','По карте'],langs),
         header(['Вариант','512, первая','512, вторая','512, третья','1 536','Контроль, 1 536'],control)]
def render():
 chart()
 t=P.read_text()
 for name,lines in zip(('MODELS','BY_FILE','CONTROL'),tables()):
  start='<!-- '+name+' -->';stop='<!-- /'+name+' -->'
  assert t.count(start)==t.count(stop)==1
  t=t.split(start)[0]+start+'\n'+'\n'.join(lines)+'\n'+stop+t.split(stop)[1]
 P.write_text(t)
if __name__=='__main__':render()
