"""Presentation of the fixed English subset and the unmatched local subset."""
from channel_scale_plot import *
def common():
 all16={(int(r['width']),r['task'],r['mode'],r['method']):r for r in rows('compress_shared_summary.csv') if r['group']=='all16'}
 widths=(32,64,96,128,192,256,320)
 assert len(all16)==len(widths)*2*(20+3)
 p=Page(1280,790,'Сжатие векторов E5 на 16 языках','Результаты одного английского набора каналов для всех языков сравниваются с порядком хранения, случайным выбором и проекцией PCA.')
 p.put(44,55,'Сколько координат E5 нужно для классификации',33,700)
 p.put(45,90,'16 языков  ·  2 974 фразы в каждом  ·  1 536 английских примеров  ·  одна общая схема для всех языков',18,400,color='#4a6358')
 classes=[('conditional','chosen','Старый классификатор','#006451','none'),
          ('refit','chosen','Переобучение','#2c65a0','none'),
          ('conditional','pca','Плотная проекция PCA','#a55122','none'),
          ('conditional','random','Случайные каналы','#775087','7 5'),
          ('conditional','first','Первые каналы','#71786c','7 5')]
 for j,(mode,method,label,color,dash) in enumerate(classes):
  x=(45,330,535,807,1049)[j]
  p.line(x,136,x+26,136,color,3,dash);p.put(x+37,142,label,16,600,color=color)
 for slot,t,label in ((0,'massive','18 тем'),(1,'intents','60 намерений')):
  base=85+slot*602;x=lambda width:base+(width-32)/352*508
  y=lambda a:596-435*a
  p.put(base,195,label,23,700)
  for q in (0,20,40,60,80):
   p.line(base,y(q/100),base+508,y(q/100));p.put(base-12,y(q/100)+5,str(q)+'%',14,500,'end','#50675e')
  for k in widths+(384,):p.put(x(k),620,k,14,500,'middle','#50675e')
  p.put(base+254,652,'Координат на фразу',17,600,'middle')
  ref=float(all16[32,t,'conditional','chosen']['base'])
  p.line(base,y(ref),base+508,y(ref),'#758c7e',1.8,'3 6')
  p.put(base+502,y(ref)-16,'Все 384  ·  '+fmt(ref,2)+'%',15,600,'end','#365e4e')
  for mode,method,_,color,dash in reversed(classes):
   q=[(x(k),y(float(all16[k,t,mode,method]['accuracy']))) for k in widths]
   q.append((x(384),y(ref)))
   for a,b in zip(q,q[1:]):p.line(*a,*b,color,3.8 if method=='chosen' else 2.4,dash)
   for a,b in q:p.circle(a,b,5.4 if method=='chosen' else 3.9,color)
  p.circle(x(384),y(ref),6.5,'#153f31')
 p.put(46,697,'Зелёная и синяя линии используют подмножества, выбранные по английской валидации отдельно для каждого режима.',15,400,color='#455f52')
 p.put(46,726,'Для старой модели отсутствующие координаты восстановлены линейной регрессией. Переобучение использует сжатые векторы.',15,400,color='#455f52')
 p.put(46,755,'PCA вычисляет новые координаты из всех 384 исходных. В точке 384 показан общий исходный классификатор без сжатия.',15,400,color='#455f52')
 p.save('compress_shared.svg')
def local():
 raw={(int(r['width']),r['task'],r['method']):r for r in rows('compress_local_summary.csv') if r['group']=='held14'}
 assert {int(r['languages']) for r in raw.values()}=={14}
 assert len(raw)==3*2*14
 p=Page(1280,810,'Локальное сокращение векторов без списка координат','Точность классификатора на 14 языках при локальном выборе каналов и английской схеме.')
 p.put(44,54,'Что происходит, если каждый язык выбирает свои каналы',31,700)
 p.put(45,91,'На устройстве остаются признаки с наибольшей дисперсией на местных фразах. Индексы знает только устройство.',17,400,color='#466456')
 p.put(45,126,'14 языков  ·  41 636 проверочных команд  ·  английский классификатор и все его веса зафиксированы',17,400,color='#466456')
 for j,k in enumerate((192,256,320)):
  base=380+j*283
  p.put(base+122,185,str(k)+' из 384',22,700,'middle')
  for a,name in enumerate(('Каналы','Темы','Намерения')):p.put(base+33+88*a,218,name,14,600,'middle','#50675e')
 p.line(43,235,1231,235)
 entries=[('rank','Порядок по дисперсии','Ранги как в английском'),('graph','Только корреляции','Без значений дисперсии'),('rank_graph','Корреляции и ранги','С учётом порядка выдачи'),('mean_graph','Корреляции и средние','Нужны дополнительные данные'),('oracle','Известны индексы','То же местное подмножество'),('fixed_chosen','Единая английская схема','На устройстве другие каналы'),('original','Все каналы','Исходная модель без сжатия')]
 for i,(tag,label,note) in enumerate(entries):
  y=270+i*65
  p.put(46,y,label,18,650);p.put(46,y+22,note,14,400,color='#4a6358')
  for j,k in enumerate((192,256,320)):
   base=380+j*283
   values=[float(raw[k,'massive',tag]['exact']) if i<=4 else None,float(raw[k,'massive',tag]['accuracy']),float(raw[k,'intents',tag]['accuracy'])]
   for a,v in enumerate(values):
    x=base+88*a
    if v is None:p.put(x+33,y+8,'—',17,500,'middle','#627065');continue
    color='#'+''.join(f'{round(c*(1-v)+b*v):02x}' for c,b in zip((235,240,231),(0,86,69)))
    p.fill(x-6,y-19,79,43,color);p.put(x+33,y+9,fmt(v,0 if v==1 else 1)+'%',16,650,'middle','#fff' if v>.54 else '#163b30')
  p.line(43,y+34,1231,y+34)
 p.put(46,731,'«Каналы» показывает долю точно установленных индексов. Последние две строки используют систему с заранее известным порядком.',15,400,color='#455f52')
 p.put(46,759,'В строке «Известны индексы» сервер получил правильный список от устройства. Русский и корейский служили для разработки.',15,400,color='#455f52')
 p.save('compress_local.svg')
if __name__=='__main__':common();local()
