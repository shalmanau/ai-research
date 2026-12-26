"""Generate reproducible standalone SVGs from the saved 16-language calibration curve."""
from pathlib import Path
import csv
from xml.sax.saxutils import escape
ROOT=Path('results')
SIZES=(512,768,1024,1536)
NAMES={'de':'Немецкий','es':'Испанский','ru':'Русский','fr':'Французский','it':'Итальянский','pt':'Португальский','nl':'Нидерландский','pl':'Польский','tr':'Турецкий','ar':'Арабский','ja':'Японский','zh-CN':'Китайский','ko':'Корейский','hi':'Хинди','he':'Иврит','id':'Индонезийский'}
STYLE={'coarse':('#235699','Три этапа'),'fine':('#007c59','Фильтр λ = 0,15'),'mid':('#a94c23','Фильтр λ = 2'),'raw':('#7a588e','Без фильтра'),'local_coarse':('#757b72','Старт без итераций')}
def rows(name):
 return list(csv.DictReader((ROOT/name).open()))
def fmt(x,precision=1):
 return (('%.'+str(precision)+'f')%(100*x)).replace('.',',')
class Page:
 def __init__(self,width,height,title,description):
  self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',f'<title id="title">{escape(title)}</title>',f'<desc id="description">{escape(description)}</desc>',f'<rect width="{width}" height="{height}" fill="#f8faf5"/>','<g font-family="DejaVu Sans, Arial, sans-serif">']
 def put(self,x,y,label,size=15,weight=400,anchor='start',color='#17382e'):
  self.svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(label))}</text>')
 def line(self,x,y,x1,y1,color='#d1dcd5',width=1,dash='none'):
  self.svg.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" stroke-linecap="round"/>')
 def fill(self,x,y,w,h,clr):
  self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" ry="5" fill="{clr}"/>')
 def circle(self,x,y,r,clr):
  self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{clr}" stroke="white" stroke-width="1"/>')
 def save(self,name):
  (ROOT/name).write_text('\n'.join(self.svg+['</g>','</svg>']))
def chart():
 table={(int(r['size']),r['method']):r for r in rows('channel_scale_summary.csv')}
 for (n,m),r in table.items():assert int(r['languages'])==16 and int(r['runs'])=={512:48,768:32,1024:48,1536:16}[n]
 p=Page(1280,662,'Сколько примеров нужно для восстановления каналов E5','Слева доля правильных каналов, справа число полностью восстановленных карт. Фильтры и контроль вычислены на одинаковых входах.')
 p.put(45,50,'Сколько примеров нужно для восстановления каналов E5',32,700)
 p.put(46,85,'16 языков  ·  384 канала  ·  1 536 английских фраз  ·  нет общих ID с целевой калибровкой',18,400,color='#4a6358')
 for x,m in zip((47,240,479,703,911),STYLE):
  color,label=STYLE[m]
  p.line(x,126,x+28,126,color,3,'6 4' if m=='local_coarse' else 'none')
  p.put(x+39,132,label,16,650)
 p.put(82,182,'Доля каналов на своих местах',21,700)
 p.put(688,182,'Полностью восстановленные карты',21,700)
 xx=lambda k:84+(k-512)/1024*520
 yy=lambda q:516-305*q
 for tick in range(0,101,20):
  y=yy(tick/100);p.line(84,y,604,y);p.put(73,y+5,str(tick)+'%',14,400,'end','#50675e')
 for n in SIZES:
  p.put(xx(n),543,f'{n:,}'.replace(',',' '),15,500,'middle','#50675e')
 for m in reversed(STYLE):
  color,_=STYLE[m]
  q=[(xx(n),yy(float(table[n,m]['fraction']))) for n in SIZES]
  for a,b in zip(q,q[1:]):p.line(*a,*b,color,3.8 if m in ('coarse','fine') else 2.7,'6 4' if m=='local_coarse' else 'none')
  for x,y in q:p.circle(x,y,5.5 if m in ('coarse','fine') else 4,color)
 p.put(342,576,'Фраз в целевой калибровке',16,650,'middle')
 p.put(690,221,'Фраз',15,600,color='#4a6358')
 for j,n in enumerate(SIZES):
  p.put(950+79*j,221,f'{n:,}'.replace(',',' '),15,650,'middle')
 p.line(690,235,1229,235)
 for i,m in enumerate(list(STYLE)+['selected']):
  y=267+i*42
  color,label=STYLE.get(m,('#153a30','Выбор из четырёх'))
  p.put(690,y,label,16,600,color=color)
  for j,n in enumerate(SIZES):
   r=table[n,m];p.put(950+79*j,y,r['perfect']+'/'+r['runs'],16,550,'middle')
  p.line(690,y+13,1229,y+13)
 p.put(690,516,'В одной карте 384 позиции. Для полного успеха',15,400,color='#466456')
 p.put(690,541,'нужно поставить на место каждую из них.',15,400,color='#466456')
 p.put(45,613,'В каждой группе фраз применялась новая перестановка каналов. При 512 и 768 фразах группы внутри размера раздельны.',15,400,color='#466456')
 p.put(45,639,'Наборы по 1 024 пересекаются попарно на 512 фразах. На разных размерах повторно использованы те же данные.',15,400,color='#466456')
 p.save('channel_scale.svg')
def heatmap():
 rows_lang={(r['language'],int(r['size']),r['method']):r for r in rows('channel_scale_by_language.csv')}
 p=Page(1150,843,'Восстановление по языкам','Процент верных координат по каждому языку для метода с тремя этапами и наименьшей регуляризацией.')
 p.put(42,49,'Где удаётся восстановить порядок координат',30,700)
 p.put(43,82,'Процент верных позиций по языкам и числу целевых калибровочных фраз',17,400,color='#50675e')
 for i,(m,label) in enumerate([('coarse','Три этапа'),('fine','Фильтр λ = 0,15')]):
  base=244+447*i
  p.put(base+203,130,label,22,650,'middle')
  for j,n in enumerate(SIZES):p.put(base+51+102*j,164,f'{n:,}'.replace(',',' '),16,600,'middle')
  for j,l in enumerate(NAMES):
   y=180+36*j
   if i==0:p.put(44,y+22,NAMES[l],17,500)
   for k,n in enumerate(SIZES):
    r=rows_lang[l,n,m]
    x=base+102*k;v=float(r['correct'])/int(r['channels'])
    lo=(233,240,230);hi=(0,89,70);color='#'+''.join(f'{int(a*(1-v)+b*v):02x}' for a,b in zip(lo,hi))
    p.fill(x,y,97,32,color)
    p.put(x+49,y+22,fmt(v,0 if v==1 else 1)+'%',16,650,'middle','#fff' if v>.56 else '#143528')
 p.put(44,788,'Использованы 3 повтора по 512, 2 по 768, 3 по 1 024 и 1 по 1 536. Проценты усреднены по повторам.',15,400,color='#50675e')
 p.put(44,814,'Повторы по 1 024 пересекаются на 512 фразах. У всех языков английская калибровка из 1 536 фраз.',15,400,color='#50675e')
 p.save('channel_scale_languages.svg')
if __name__=='__main__':chart();heatmap()
