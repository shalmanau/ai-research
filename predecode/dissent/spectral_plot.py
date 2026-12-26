"""Replot one real E5 spectrum and every saved swap control."""
from channel_scale_plot import ROOT,Page,rows,fmt
from pathlib import Path
import numpy as np
from channel_swap import change
def chart():
 with np.load('examples/ru_small.npz') as z:K,H=z['source'],z['target']
 with np.load(ROOT/'channel_swap/ru_small.npz') as z:p=z['permutation']
 def absolute(M):return abs(np.linalg.eigh(M.astype('d'))[1][:,1])
 B=change(H)
 x=absolute(K);y=absolute(H)[np.argsort(p)];v=absolute(B)[np.argsort(p)]
 measures=rows('channel_swap_mechanism.csv')
 assert len(measures)==48
 ru=next(z for z in measures if z['language']=='ru' and z['condition']=='small')
 assert np.isclose(float(ru['base_aligned_second']),np.corrcoef(x,y)[0,1])
 assert np.isclose(float(ru['exchange_aligned_second']),np.corrcoef(x,v)[0,1])
 totals={z['method']:z for z in rows('channel_swap_summary.csv') if z['condition']=='all512'}
 assert all(int(z['channels'])==18432 for z in totals.values())
 green='#00765b';rust='#aa431b';gray='#51695e';purple='#654fa1'
 a=Page(1300,752,'Когда перестаёт работать слабое направление','Слева модули второго собственного вектора E5 на английском и русском, до и после перестановки двух собственных значений. Справа доля восстановленных каналов на 48 проверках.')
 a.put(44,55,'Как потерять порядок 384 каналов E5',34,700)
 a.put(46,94,'Во второй таблице меняем местами два близких собственных значения. Тестовые векторы остаются прежними.',18,400,color=gray)
 a.line(45,122,1258,122)
 a.put(46,162,'Один язык, 384 координаты',21,650)
 a.put(694,162,'Все 16 языков, 48 перестановок',21,650)
 a.put(46,194,'Модуль второго собственного вектора',16,400,color=gray)
 a.put(694,194,'Доля правильных позиций среди 18 432',16,400,color=gray)
 lim=np.ceil(max(x.max(),y.max(),v.max())*10)/10
 for left,target,title,color in [(85,y,'Исходный признак',green),(385,v,'После обмена',rust)]:
  bar=235;bottom=486
  a.put(left+bar/2,233,title,16,650,'middle',color)
  for r in np.linspace(0,lim,int(round(lim*10))+1):
   frac=r/lim
   a.line(left,bottom-frac*bar,left+bar,bottom-frac*bar,'#d7e1d9')
   a.line(left+frac*bar,bottom-bar,left+frac*bar,bottom,'#d7e1d9')
   label=f'{r:.1f}'.replace('.',',')
   a.put(left+frac*bar,bottom+23,label,14,400,'middle',gray)
   a.put(left-9,bottom-frac*bar+5,label,14,400,'end',gray)
  a.line(left,bottom,left+bar,bottom-bar,'#677f70',1.5,'4 4')
  a.svg.append('<g opacity="0.62">')
  for u,w in zip(x,target):
   a.svg.append(f'<circle cx="{left+u/lim*bar:.2f}" cy="{bottom-w/lim*bar:.2f}" r="2.8" fill="{color}"/>')
  a.svg.append('</g>')
  a.put(left+bar/2,554,'r = '+f'{np.corrcoef(x,target)[0,1]:.3f}'.replace('.',','),22,700,'middle',color)
 a.put(46,597,'По горизонтали английская сторона, по вертикали русская.',15,400,color=gray)
 a.put(46,622,'Для рисунка использован известный порядок каналов.',15,400,color=gray)
 data=[('second','Исходный признак',green),('placebo','Контрольный поворот',green),('target_exchange','Обмен с одной стороны',rust),('change_prior','Только в признаке',rust),('change_graph','Только в графе',green),('both_exchange','Обмен с двух сторон',green),('bottom3_exchange','Обмен, проекция на 3 оси',purple)]
 for i,(tag,label,color) in enumerate(data):
  y0=247+55*i
  v=float(totals[tag]['fraction'])
  a.put(694,y0,label,16,600,color=color)
  a.fill(942,y0-16,235,20,'#e1e9e1')
  a.fill(942,y0-16,max(1,235*v),20,color)
  a.put(1257,y0,fmt(v,0 if v==1 else 2)+'%',16,650,'end',color)
 a.line(45,653,1258,653)
 delta=np.mean([float(r['exchange_relative']) for r in measures])
 a.put(46,690,'Среднее относительное изменение целевой таблицы по норме Фробениуса — '+fmt(delta,5)+'%.',17,600)
 a.put(46,722,'На одну карту приходится 1 536 английских и 512 целевых фраз. На каждом языке использованы три группы команд.',16,400,color=gray)
 a.save('channel_swap.svg')
if __name__=='__main__':chart()
