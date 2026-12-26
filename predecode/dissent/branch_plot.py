"""Last-block contributions for new English commands and three local interventions."""
from channel_scale_plot import Page,rows
import numpy as np
from pathlib import Path
from collections import defaultdict
def normed(x):return (x-x.mean())/x.std()
def run():
 p=Page(1280,824,'Две почти полностью скомпенсированные проекции E5','Второе и третье слабые направления получают сопоставимые противоположные вклады от остатка и выхода последнего полносвязного блока.')
 p.put(46,52,'Где исчезает разброс векторов E5',33,700)
 p.put(47,87,'Каждая точка обозначает одну из 512 английских команд. Направления выбраны по другим 1 536 фразам.',18,400,color='#4a6358')
 p.put(47,117,'По горизонтали — вклад остатка, по вертикали — вклад полносвязного блока. Обе шкалы приведены к единичному разбросу.',16,400,color='#4a6358')
 with np.load(Path('results/channel_branch/en.npz')) as z:
  a=z['r'].astype('d');b=z['g'].astype('d')
 data=[(normed(a[:,j]),normed(b[:,j])) for j in (1,2,3)]
 scale=max(4.,np.ceil(max(float(abs(v).max()) for x,y in data for v in (x,y))))
 for i,(u,v) in enumerate(data):
  left=66+404*i;top=193;width=334
  tx=lambda t:left+width*(.5+t/(scale*2.))
  ty=lambda t:top+width*(.5-t/(scale*2.))
  color='#006756' if i<2 else '#a3532a'
  p.put(left,168,'Направление '+str(i+2),20,700)
  p.put(left+width,168,'r = '+('%.4f'%np.corrcoef(u,v)[0,1]).replace('.',','),17,600,'end',color)
  p.fill(left,top,width,width,'#eaf0e8')
  for t in (-3,-2,-1,0,1,2,3):
   line='#92a6a0' if t==0 else '#d3dfd9'
   p.line(tx(t),top,tx(t),top+width,line)
   p.line(left,ty(t),left+width,ty(t),line)
   if t%2==0:
    p.put(tx(t),top+width+22,t,14,500,'middle','#50675e')
    p.put(left-10,ty(t)+5,t,14,500,'end','#50675e')
  p.line(tx(-scale),ty(scale),tx(scale),ty(-scale),'#4a6358',1.8,'4 7')
  for x,y in zip(u,v):
   p.svg.append(f'<circle cx="{tx(x):.2f}" cy="{ty(y):.2f}" r="2.85" fill="{color}" opacity="0.62"/>')
 p.put(47,594,'Во сколько раз выросла дисперсия после удаления части вклада блока',23,650)
 records=defaultdict(list)
 for r in rows('channel_branch_changes.csv'):records[r['language'],int(r['axis'])].append(float(r['multiple']))
 p.put(47,636,'Изменённая часть',16,700,color='#4a6358')
 for i,desc in enumerate(('Английские команды','Корейские фразы','Греческие фразы')):
  p.put(550+270*i,636,desc,16,700,'middle','#4a6358')
 p.line(48,651,1227,651)
 for k,label in enumerate(('Вдоль второго направления','Вдоль третьего направления','Максимум у 16 контролей')):
  y=678+k*36
  p.put(47,y,label,17,550)
  for i,l in enumerate(('en','ko','ell')):
   v=records[l,k+2][0] if k<2 else max(records[l,2][1:]+records[l,3][1:])
   text=(('%.1f'%v) if k<2 else ('%.3f'%v)).replace('.',',')+'×'
   p.put(550+270*i,y,text,18,700,'middle','#006756' if k<2 else '#4a6358')
 p.put(47,798,'В контроле изменение той же нормы направлено перпендикулярно измеряемой оси до финального LayerNorm.',15,400,color='#4a6358')
 p.save('channel_branch.svg')
if __name__=='__main__':run()
