"""Geometry and measured rounding errors for a Russian reader."""
from channel_scale_plot import Page,rows
import math
ink='#153b3d';secondary='#51696d';green='#117058';blue='#285da7';rust='#ac4f23';light='#e5ede9'
def plot():
 p=Page(1290,656,'Куда пропала длина единичного вектора','Слева пересечение луча и плоскости выходов модели. Справа ошибки длины и совпадения первого соседа при переносе конечных параметров многоязычной E5.')
 p.put(42,52,'Где хранится прежняя длина единичного вектора',34,700,color=ink)
 p.put(43,87,'Multilingual E5-small   /   1 280 запросов   /   поиск среди 256 фраз после замены масштабов и сдвигов',18,400,color=secondary)
 p.fill(32,116,458,439,'#ffffff');p.fill(502,116,752,439,'#ffffff')
 p.put(54,155,'Восстановление по направлению',20,680,color=ink)
 p.put(54,185,'Схема в двух измерениях',15,450,color=secondary)
 x=172;y=408;radius=91
 p.svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="#f3f6f7" stroke="#8fa3b4" stroke-width="1.5" stroke-dasharray="5 6"/>')
 p.line(57,255,457,255,green,3)
 p.put(58,235,'Плоскость  wᵀz = B',16,650,color=green)
 p.line(x,y,x,255,green,1.8,'4 4')
 p.put(157,289,'w',18,640,'end',green)
 p.svg.append('<path d="M 167 274 L 172 263 L 177 274" fill="none" stroke="'+green+'" stroke-width="2"/>')
 for xx,name,col,off in [(349,'z',blue,-10),(434,'',rust,0)]:
  angle=math.atan2(y-255,xx-x)
  X=x+radius*math.cos(angle);Y=y-radius*math.sin(angle)
  p.line(x,y,xx,255,col,2.4)
  p.circle(xx,255,6,col);p.circle(X,Y,6,col)
 p.circle(x,y,5,ink);p.put(x-14,y+21,'0',17,620,color=ink)
 p.put(328,233,'z = r y',17,650,color=blue)
 p.put(227,312,'y',18,650,'end',blue)
 p.put(293,390,'Луч после',15,600,color=rust)
 p.put(293,412,'округления',15,600,color=rust)
 p.line(288,380,263,358,rust,1.3)
 p.put(284,470,'r = B / (wᵀy)',21,670,color=ink)
 p.put(53,531,'Округление может сдвинуть точку пересечения.',15,400,color=secondary)
 p.put(523,155,'Ошибка длины и точность пересчёта',21,680,color=ink)
 p.put(523,183,'Медиана относительной ошибки. Ось логарифмическая, левее — точнее.',15,450,color=secondary)
 t={(r['format'],r['method']):r for r in rows('affine_adjust.csv') if r['model']=='e5m'}
 x0=772;x1=1032
 px=lambda v:x0+(math.log10(v)+5)*(x1-x0)/5
 for j,st in enumerate(['10⁻⁵','10⁻⁴','10⁻³','10⁻²','10⁻¹','1']):
  tx=x0+(x1-x0)*j/5
  p.line(tx,234,tx,481,light,1.5)
  p.put(tx,223,st,13,530,'middle',secondary)
 p.put(523,223,'При записи',14,620,color=secondary)
 p.put(1110,223,'Ошибка',14,620,'middle',secondary)
 p.put(1205,223,'Из 1 280',14,620,'middle',secondary)
 for i,(fmt,method,desc,number,col) in enumerate([
     ('int8','nearest','INT8  ·  ближайшее','0,645',rust),
     ('int8','measured','INT8  ·  отрезки','0,0436',blue),
     ('int8','measured_pair','INT8  ·  отрезки и пары','1,70 × 10⁻⁵',green),
     ('fp16','nearest','FP16  ·  ближайшее','0,0336',rust),
     ('fp16','measured','FP16  ·  отрезки','1,89 × 10⁻⁵',blue),
     ('fp16','measured_pair','FP16  ·  отрезки и пары','1,41 × 10⁻⁵',green)]):
  rec=t[fmt,method];err=float(rec['radius_rel_median']);count=int(rec['donor_matches'])
  assert math.isclose(err,float(number.replace(' × 10⁻⁵','e-5').replace(',','.')),rel_tol=.005)
  yy=253+i*40+(12 if i>2 else 0)
  p.put(523,yy+5,desc,15,560,color=ink)
  p.line(x0,yy,x1,yy,'#e8eeed',2)
  p.circle(px(err),yy,6.8,col)
  p.put(1110,yy+5,number,15,600,'middle',col)
  p.put(1205,yy+5,f'{count:,}'.replace(',',' '),17,650,'middle',ink)
 p.put(523,525,'Справа — совпадения ближайшего соседа с прямым расчётом по токенам.',15,400,color=secondary)
 p.put(42,593,'Все варианты получают только старую запись FP32 и параметры LayerNorm. Дополнительных байтов для длины нет.',16,500,color=ink)
 p.put(42,622,'INT8 занимает 388 байт, FP16 занимает 768. Проверена точность переноса параметров BGE, без оценки качества самого поиска.',15,400,color=secondary)
 p.save('affine.svg')
if __name__=='__main__':plot()
