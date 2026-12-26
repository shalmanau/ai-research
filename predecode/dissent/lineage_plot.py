"""One reproducible figure for the frozen common-architecture comparison."""
from channel_scale_plot import Page,rows
NAMES={'e5m':'Multilingual E5-small','base':'Multilingual MiniLM','para':'Paraphrase MiniLM','en1':'E5-small','en2':'E5-small-v2','mini':'All-MiniLM-L12-v2','bge':'BGE-small-en-v1.5'}
def decimal(x,k=3):
 return (('%.'+str(k)+'f')%x).replace('.',',')
def run():
 p=Page(1280,938,'Семь моделей и замена последней ветви','Вверху измерено совпадение предсказанной и наблюдаемой плоскости. Внизу видна роль двух матриц полносвязного слоя по отдельности и вместе.')
 p.put(46,52,'Где возникает подавление двух направлений',33,700)
 p.put(47,89,'Семь моделей по 12 слоёв и 384 координаты. На вход поданы одни и те же 1 536 английских команд.',18,400,color='#4a6358')
 p.put(47,137,'Совпадение измеренной плоскости с прогнозом по весам',23,650)
 p.put(47,166,'Шкала от 0 до 1. Единица означает полное совпадение.',16,400,color='#4a6358')
 p.fill(762,154,16,12,'#006756')
 p.put(788,166,'Среднее по токенам',15,600)
 p.fill(1021,154,16,12,'#c06430')
 p.put(1047,166,'Первый токен',15,600)
 a={(r['model'],r['readout']):float(r['mass']) for r in rows('channel_lineage_native.csv') if r['method']=='odd'}
 assert len(a)==14
 left=336;width=673
 for j in range(5):
  x=left+width*j/4
  p.line(x,212,x,481,'#d7e1d8')
  p.put(x,201,decimal(j/4,2) if 0<j<4 else str(j//4),14,500,'middle','#50675e')
 p.put(1103,201,'Среднее',14,600,'middle','#006756')
 p.put(1202,201,'Первый',14,600,'middle','#a3532a')
 for j,tag in enumerate(sorted(NAMES,key=lambda t:-a[t,'mean'])):
  y=234+38*j
  p.put(47,y+5,NAMES[tag],17,600)
  for t,w,col,offset in [('mean',1103,'#006756',-10),('CLS',1202,'#c06430',2)]:
   v=a[tag,t]
   p.fill(left,y+offset,max(v*width,1.3),9,col)
   p.put(w,y+5,decimal(v),17,650,'middle',col)
 p.line(48,500,1227,500)
 p.put(47,541,'Что изменилось после замены одной полносвязной ветви',23,650)
 p.put(47,577,'В столбцах показано, какую часть последней сети другой модели мы вставили в исходную модель.',16,400,color='#4a6358')
 p.put(47,604,'В ячейках — доля дисперсии двух проекций E5, оставшаяся после сложения с этой ветвью до LayerNorm.',16,400,color='#4a6358')
 records={(r['backbone'],r['donor'],r['mode']):float(r['suppression_e5']) for r in rows('channel_lineage_swaps.csv') if r['readout']=='mean'}
 p.put(47,645,'Исходная модель',16,650)
 p.put(306,645,'Модель-донор',16,650)
 cols=[('own','Без замены'),('first','Только W₁'),('second','Только W₂'),('both','W₁ и W₂')]
 for j,(tag,label) in enumerate(cols):p.put(649+163*j,645,label,16,650,'middle')
 labels={'e5m':'E5','base':'MiniLM','para':'Paraphrase'}
 for i,(a,b) in enumerate([('base','e5m'),('e5m','base'),('para','e5m'),('e5m','para'),('base','para'),('para','base')]):
  y=680+i*35
  p.put(47,y,labels[a],16,600);p.put(306,y,labels[b],16,600)
  for j,(tag,label) in enumerate(cols):
   v=records[a,a,'both'] if tag=='own' else records[a,b,tag]
   x=649+163*j
   color='#006756' if v<.25 else '#d3ebdc' if v<.7 else '#e9eee6' if v<1.3 else '#f7e3d3'
   p.fill(x-73,y-21,146,29,color)
   p.put(x,y,decimal(100*v,2)+'%',16,650,'middle','#fff' if v<.25 else '#18382d')
 p.put(47,914,'Сравнение относится к английским командам и фиксированным направлениям Multilingual E5-small.',15,400,color='#4a6358')
 p.save('channel_lineage.svg')
if __name__=='__main__':run()
