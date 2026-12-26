"""Generate a two-column-per-method scorecard for all 24 fixed primary packets."""
from channel_scale_plot import Page,rows
NAMES=dict(afr_Latn='Африкаанс',amh_Ethi='Амхарский',ben_Beng='Бенгальский',bul_Cyrl='Болгарский',ces_Latn='Чешский',fin_Latn='Финский',kat_Geor='Грузинский',khm_Khmr='Кхмерский',mar_Deva='Маратхи',swh_Latn='Суахили',urd_Arab='Урду',yor_Latn='Йоруба')
METHODS=dict(graph='Только граф',old='Исходные оси',real='Английские фразы',uniform12='Случайные токены',repeat1='Второе зерно',repeat2='Третье зерно')
def main():
 t={(r['language'],r['split'],r['method']):r for r in rows('channel_flores_maps.csv')}
 assert len(t)==324
 p=Page(1296,835,'24 калибровки E5 на языках FLORES-200','Число неверных координат из 384 на двух выборках каждого языка. Нули выделены зелёным.')
 p.put(45,52,'Где пришлось бы исправлять порядок каналов',32,700)
 p.put(46,89,'Число ошибок из 384  ·  512 фраз на выборку  ·  у каждого языка свои перестановки для dev и devtest',18,400,color='#4a6358')
 p.put(46,148,'Язык',17,650)
 p.line(46,180,1250,180)
 for i,l in enumerate(NAMES):p.put(46,213+37*i,NAMES[l],17,500)
 for j,(m,name) in enumerate(METHODS.items()):
  x=209+j*176
  p.put(x+79,137,name,15.2,650,'middle')
  count=0
  for k,h in enumerate(('dev','devtest')):
   x0=x+81*k
   p.put(x0+38,165,h,14,500,'middle','#547064')
   for i,l in enumerate(NAMES):
    y=191+37*i
    r=t[l,h,m];assert int(r['slots'])==384
    n=384-int(r['hits']);count+=n
    fill,text=('#086956','#ffffff') if n==0 else (('#f8dfbf','#6f370c') if n<=12 else ('#9d4b28','#ffffff'))
    p.fill(x0,y,76,32,fill)
    p.put(x0+38,y+22,n,16,650,'middle',text)
  p.put(x+79,676,f'{count:,}'.replace(',',' '),20,700,'middle')
 p.line(46,644,1250,644)
 p.put(46,675,'Из 9 216',17,650)
 p.put(46,726,'У первых двух вариантов опора тоже построена из случайных токенов. В четырёх последних столбцах метод один и тот же.',16,400,color='#455f52')
 p.put(46,757,'На английских фразах получено 15 точных карт из 24. На трёх опорах из случайных токенов точны 24, 23 и 24 карты.',16,400,color='#455f52')
 p.put(46,788,'Языки могут включать переводы общих исходных фраз. Каждая карта вычислена отдельно.',16,400,color='#455f52')
 p.save('channel_flores.svg')
if __name__=='__main__':main()
