"""Small self-contained visual check of preregistered score differences."""
from pathlib import Path
import math,csv,sys,html
def num(x,sgn=False):
 return (('{:+.2f}' if sgn else '{:.2f}').format(100*x)).replace('.',',').replace('-','−')
def plot(limit):
 folder=Path('results')/f'n{limit}'
 pairs=list(csv.DictReader((folder/'paired.csv').open()))
 scores=list(csv.DictReader((folder/'summary.csv').open()))
 cases=[('scifact','mini'),('scifact','e5'),('nfcorpus','mini'),('nfcorpus','e5')]
 j={(r['task'],r['old'],r['method'],r['reference']):r for r in pairs if r['group']=='u10'}
 v={(r['task'],r['old'],r['method']):float(r['ndcg']) for r in scores if r['group']=='u10'}
 comp=[('update+bm','Полное обновление'),('prior+bm','Без новых документов'),('sum+bm','Прямая сумма')]
 key='posterior+bm'
 extent=max(abs(float(j[*c,key,who][a])) for c in cases for who,_ in comp for a in ('lo','hi'))
 step=max(1,int(math.ceil(100*extent/3+.03)))
 d=3*step
 paper='#f8f6f0';ink='#172c3c';muted='#4e6573';line='#d6d9d4'
 blue='#176461';orange='#a84a1c'
 svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="824" viewBox="0 0 1180 824" role="img" aria-labelledby="top desc">',
      '<title id="top">Перенос поиска после замены кодировщика</title>',
      '<desc id="desc">Числа показывают качество по размеченным запросам. Интервалы показывают неопределённость разности.</desc>',
      f'<rect width="1180" height="824" fill="{paper}"/>']
 def text(x,y,s,sz=16,color=ink,weight=400,anchor='start'):
  svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{sz}" font-weight="{weight}" fill="{color}">{html.escape(s)}</text>')
 def draw(x,y,x1,y1,color=line,w=1):
  svg.append(f'<line x1="{x:.2f}" x2="{x1:.2f}" y1="{y:.2f}" y2="{y1:.2f}" stroke="{color}" stroke-width="{w}"/>')
 text(40,54,'Замена кодировщика при сохранённом индексе',29,ink,700)
 text(40,91,f'Новая модель обрабатывает 10% документов. До {limit} токенов на вход. У всех вариантов одинаковый BM25.',16,muted)
 text(40,122,'Показано среднее по трём случайным выборкам. Каждую пару оцениваем на одних и тех же запросах.',15,muted)
 text(40,163,'Старый → новый',15,ink,700)
 text(262,163,'С чем сравниваем',15,ink,700)
 text(555,163,'nDCG × 100',15,ink,700,'end')
 text(827,163,'Перенос минус контроль, 95% интервал',15,ink,700,'middle')
 text(1130,163,'Разность',15,ink,700,'end')
 scale=lambda val:827+194*val/d
 for tick in range(-d,d+1,step):
  x=scale(tick)
  text(x,191,str(tick).replace('-','−'),13,muted,400,'middle')
  draw(x,199,x,687,muted if not tick else line,1.3 if not tick else .8)
 for i,c in enumerate(cases):
  top=207+122*i
  draw(40,top,1130,top,line,1)
  text(40,top+29,'SciFact  ·  300' if i<2 else 'NFCorpus  ·  323',18,ink,700)
  text(40,top+58,'MiniLM → E5' if c[1]=='mini' else 'E5 → MiniLM',17,muted)
  text(40,top+91,'Перенос  '+num(v[*c,key]),18,blue,700)
  for m,(who,title) in enumerate(comp):
   y=top+27+33*m
   r=j[*c,key,who]
   yval,lo,hi=map(lambda k:float(r[k]),('delta_ndcg','lo','hi'))
   x,x1,x2=[scale(100*z) for z in (yval,lo,hi)]
   color=orange if hi<0 else blue if lo>0 else muted
   draw(x1,y,x2,y,color,2.4)
   draw(x1,y-5,x1,y+5,color,1.8);draw(x2,y-5,x2,y+5,color,1.8)
   svg.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{color}"/>')
   text(262,y+5,title,14)
   text(555,y+5,num(v[*c,who]),15,ink,400,'end')
   text(1130,y+5,num(yval,True),16,color,700,'end')
 draw(40,696,1130,696,line,1)
 text(40,731,'Правее нуля — у переноса выше nDCG@10. Интервалы получены парным бутстрепом запросов.',16,muted)
 text(40,762,'«Без новых документов» использует прогноз из исходного индекса и BM25. «Прямая сумма» также знает',15,muted)
 text(40,786,'новые векторы выбранных документов, но применяет одинаковые веса для всех направлений.',15,muted)
 svg.append('</svg>')
 (folder/'overview.svg').write_text('\n'.join(svg))
if __name__=='__main__':plot(int(sys.argv[1]))
