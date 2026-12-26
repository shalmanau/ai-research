"""Empirical F16 orientation curve on identical prefixes of each language."""
from channel_scale_plot import Page,rows
S=(352,384,400,416,448,512,576,640,768,896,'full')
N=[str(k) for k in S]
def main():
 t={(r['size'],r['precision'],r['method']):r for r in rows('channel_density_summary.csv')}
 assert len(t)==44 and all(int(r['channels'])==5376 for r in t.values())
 p=Page(1280,775,'Ориентация слабых направлений E5 при округлении F16','Те же предложения использованы для двух форматов и двух способов определения осей. Показаны результаты 14 языков в зависимости от длины выборки.')
 p.put(45,52,'Когда 16 бит хватает для восстановления порядка',33,700)
 p.put(46,90,'14 языков Tatoeba  ·  384 канала  ·  1 536 английских команд MASSIVE  ·  одна перестановка на язык',18,400,color='#4a6358')
 classes=[('f16','moment3','F16, повторная ориентация','#006451','none'),
          ('f16','old_ratios','F16, собственные векторы','#ad4c1d','none'),
          ('f32','moment3','F32, ориентация','#225e9b','6 6'),
          ('f32','old_ratios','F32, собственные векторы','#775087','5 7')]
 for x,(_,_,label,color,dash) in zip((46,371,703,954),classes):
  p.line(x,136,x+26,136,color,3,dash);p.put(x+37,142,label,16,600,color=color)
 for slot,title in enumerate(('Доля каналов на правильных местах','Полностью верные карты из 14')):
  base=89+slot*605
  x=lambda i:base+i*51
  y=lambda v:551-v*320
  p.put(base,198,title,21,700)
  for q in (range(0,101,20) if slot==0 else range(0,15,2)):
   pos=y(q/(100 if slot==0 else 14));p.line(base,pos,base+510,pos)
   p.put(base-12,pos+5,str(q)+('%' if slot==0 else ''),14,500,'end','#50675e')
  for i,s in enumerate(N):
   p.put(x(i),579,s if s!='full' else 'Все',14,500,'middle','#50675e')
  p.put(base+255,614,'Предложений на язык',17,600,'middle')
  for precision,method,label,color,dash in reversed(classes):
   def v(n):return int(t[n,precision,method]['hits' if slot==0 else 'exact'])/(5376 if slot==0 else 14)
   xy=[(x(i),y(v(n))) for i,n in enumerate(N)]
   for a,b in zip(xy,xy[1:]):p.line(*a,*b,color,3.8 if precision=='f16' else 2.5,dash)
   for a,b in xy:p.circle(a,b,5.6 if precision=='f16' else 3.9,color)
 p.put(46,666,'При 512 фразах ориентация по четвёртым моментам возвращает 5 370 позиций в F16. Исходные оси дают 1 314.',16,500,color='#24513e')
 p.put(46,700,'В полной выборке от 998 до 1 000 предложений на язык. Все четыре варианта меняют местами две позиции у португальского.',15,400,color='#455f52')
 p.put(46,733,'Каждая следующая группа включает предыдущую. По горизонтали показаны проверенные размеры с неравными интервалами.',15,400,color='#455f52')
 p.save('channel_density.svg')
if __name__=='__main__':main()
