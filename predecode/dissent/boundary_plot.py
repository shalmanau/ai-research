"""Generate the Russian figure using only saved aggregate tables and the stdlib."""
from pathlib import Path
import csv,html
P=Path('results')
def tab(name):
 with (P/(name+'_summary.csv')).open() as f:
  return {r['method']:int(r['hits']) for r in csv.DictReader(f) if r['group']=='adequate' and r.get('cohort','main')=='main' and int(r['channels'])==7296}
results=tab('channel_boundary')
rot=tab('channel_rotation')
assert results['moment3']==rot['base_moment']
gray='#425369';faint='#e3eaf1';blue='#285a88';green='#076c59';red='#b44934';black='#182938'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="765" viewBox="0 0 1260 765" role="img" aria-labelledby="tit desc">',
 '<title id="tit">Восстановление порядка каналов E5 после прямого округления в F16</title>',
 '<desc id="desc">Граница после третьего собственного направления. При поворотах внутри тройки координаты восстанавливаются одинаково. Смешивание третьего направления с четвёртым разрушает результат.</desc>']
def box(x,y,w,h,c,r=0):
 out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
def t(x,y,s,sz=18,c=gray,bold=False,end='start'):
 weight='bold' if bold else 'normal'
 out.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,sans-serif" font-size="{sz}" fill="{c}" text-anchor="{end}" font-weight="{weight}">{html.escape(s)}</text>')
def n(h):return f'{h:,}'.replace(',',' ')
def bar(x,y,w,h,score,c):
 box(x,y,w,h,faint,4)
 box(x,y,max(.1,w*score/7296),h,c,min(3,score/7296*w/2))
def b1(i,name,score,c=blue):
 y=205+45*i
 t(53,y,name,18,black)
 bar(275,y-15,210,16,score,c)
 t(574,y,n(score),18,c,True,'end')
box(0,0,1260,765,'#f4f7fa')
t(35,47,'Какая информация вернула порядок каналов E5',32,black,True)
t(36,86,'Один и тот же протокол на 19 языках. Считаем верные позиции из 7 296. Каждая сторона передаёт 147 840 байт.',18)
box(30,114,570,365,'white',14)
box(624,114,606,365,'white',14)
box(30,501,1200,201,'white',14)
t(53,155,'Способ чтения одной таблицы F16',22,black,True)
b1(0,'Отдельные оси¹',results['old_ratios'],red)
b1(1,'Длина в тройке',results['length3'])
b1(2,'Две оси',results['moment2'])
b1(3,'Три оси',results['moment3'],green)
b1(4,'Четыре оси',results['moment4'])
t(53,428,'¹ Отношения компонент до повторного выбора осей.',15)
t(53,454,'В трёх последних строках оси выбраны по моментам.',15)
t(649,155,'Поворот внутри тройки и за её пределы',22,black,True)
t(649,194,'Внутри тройки все 5 способов поворота сохранили',16)
t(649,219,'одинаковый ответ на каждом языке.',16,green,True)
t(649,257,'При смешивании третьей и четвёртой осей',17,black,True)
for i,angle in enumerate([0,5,15,30,45,90]):
 x=705+87*i
 v=rot['cross_'+str(angle)] if angle else rot['base_moment']
 y=412-100*v/7296
 box(x-20,y,40,412-y,green if i==0 else red)
 t(x,y-9,n(v),16,black,True,'middle')
 t(x,444,str(angle)+'°',17,gray,False,'middle')
box(649,412,554,1,gray)
t(53,540,'Изменение самой матрицы при одинаковой величине возмущения²',22,black,True)
for i,(key,name) in enumerate([('swap34','Поменяли третью и четвёртую оси'),('matched4max','Повернули четвёртую и самую сильную оси')]):
 y=585+i*43
 v=rot['physical_'+key];c=red if i==0 else green
 t(53,y,name,18,black)
 bar(560,y-16,520,17,v,c)
 t(1175,y,n(v),19,c,True,'end')
t(53,672,'² Одинаковая норма Фробениуса до восстановления единиц на диагонали. В обеих строках признаки вычислены заново.',16)
t(36,737,'MASSIVE → Tatoeba   /   multilingual-e5-small   /   1 536 фраз слева и 483–488 справа   /   384 канала на язык',17,gray)
out.append('</svg>')
(P/'channel_boundary.svg').write_text('\n'.join(out)+'\n')
