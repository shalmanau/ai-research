"""One fixed sign intervention and the main calibration curve."""
from channel_scale_plot import Page,rows
import numpy as np
from pathlib import Path
def run():
 p=Page(1280,777,'Относительные знаки 384 каналов E5','Греческая таблица F16. Слева знаки слабейшей оси, справа оптимум в трёхмерном подпространстве. Внизу частота полных совпадений при разных объёмах данных.')
 p.put(45,52,'Где 16 бит теряют знаки, а три оси их возвращают',33,700)
 p.put(46,89,'487 предложений на греческом  ·  384 координаты E5  ·  одна таблица F16  ·  у всех знаков возможен общий переворот',17,400,color='#4a6358')
 with np.load(Path('results/channel_polarity/main_ell.npz')) as z:
  truth=np.random.default_rng(int(z['seed'])).choice([-1,1],size=384)
  for col,(tag,label) in enumerate([('first','Одна ось'),('l1','Три оси и L1-PCA')]):
   good=truth==z[tag]
   if good.sum()<192:good=~good
   count=int(good.sum())
   assert count==[254,384][col]
   x=46+606*col
   p.put(x,146,label,23,700)
   p.put(x+570,146,str(count)+' из 384',21,600,'end')
   for i,yes in enumerate(good):
    xx=x+(i%32)*18;yy=167+(i//32)*18
    if yes:p.fill(xx,yy,15,15,'#096958')
    else:
     p.fill(xx,yy,15,15,'#f2b989');p.line(xx+4.5,yy+7.5,xx+10.5,yy+7.5,'#8a401e',2.2)
 p.fill(46,410,15,15,'#096958');p.put(72,424,'Знак совпал',16,600)
 p.fill(260,410,15,15,'#f2b989');p.line(264.5,417.5,270.5,417.5,'#8a401e',2.2)
 p.put(286,424,'Ошибка',16,600)
 p.put(457,424,'При проверке выбран лучший из двух общих знаков.',16,400,color='#4a6358')
 p.line(46,458,1229,458)
 p.put(46,504,'Как часто совпадают все 384 знака',23,700)
 p.put(1228,504,'Число успешных опытов из 14',16,500,'end','#4a6358')
 t={(r['group'],r['method']):r for r in rows('channel_polarity_summary.csv')}
 p.put(46,549,'Предложений',16,600)
 p.put(46,595,'Одна ось',16,600)
 p.put(46,644,'Три оси и L1-PCA',16,600)
 for j,n in enumerate([352,384,400,416,448,512,576,640,768,896,'full']):
  x=261+j*88
  p.put(x+40,549,str(n) if n!='full' else 'Все',16,600,'middle')
  for i,m in enumerate(['first','l1']):
   r=t['density_'+str(n),m];assert int(r['sets'])==14
   v=int(r['all_relative']);a=v/14
   lo=(233,240,230);hi=(0,89,70);color='#'+''.join(f'{int(u*(1-a)+w*a):02x}' for u,w in zip(lo,hi))
   y=569+49*i;p.fill(x,y,80,37,color);p.put(x+40,y+26,str(v),20,650,'middle','#fff' if a>.56 else '#143528')
 p.put(46,704,'На каждой длине использованы одни и те же фразы для двух способов. Каждый следующий набор включает предыдущий.',16,400,color='#455f52')
 p.put(46,736,'В полном наборе от 998 до 1 000 предложений на язык. Сетка сверху и таблица снизу относятся к разным опытам.',16,400,color='#455f52')
 p.save('channel_polarity.svg')
if __name__=='__main__':run()
