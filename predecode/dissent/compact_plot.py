"""Generate a compact figure with proper-order and repaired intent accuracy side by side."""
from channel_scale_plot import Page,rows,fmt
def main():
 t={(r['edit'],r['language'],r['method']):r for r in rows('channel_perturb_tasks.csv') if r['task']=='intent' and r['subset']=='all' and r['method'] in ('moment3','direct') and int(r['block']) in (-1,3)}
 hits={r['edit']:int(r['combined']) for r in rows('channel_perturb_summary.csv') if r['method']=='moment3'}
 assert len(t)==64 and len(hits)==16
 chosen=[('full','Исходная сеть'),('skip','Без последней ветви'),('plane100','Убрана компенсация в плоскости'),('orth0','Контроль в другой плоскости № 1'),('orth1','Контроль в другой плоскости № 2'),('orth2','Контроль в другой плоскости № 3'),('orth3','Контроль в другой плоскости № 4'),('project','Проекция из весов, 768 чисел'),('teacher','Регрессия ранга два по данным'),('odd_svd','Разложение SVD ранга два'),('project_bias','Проекция и константа'),('random_bias','Случайная проекция и константа')]
 p=Page(1280,927,'Компенсация в двух направлениях E5 и работа классификатора','Число правильных позиций и точность определения намерения пользователя в известном и восстановленном порядке каналов. Полные 2 974 команды каждого языка.')
 p.put(45,53,'Как сохранить ответы и потерять порядок каналов',33,700)
 p.put(46,91,'Опорная таблица на случайных токенах  ·  местная калибровка на 1 536 английских командах',18,400,color='#4a6358')
 p.put(46,126,'Показано 12 из 16 заранее заданных вариантов. На каждом языке 2 974 запроса и один неизменный классификатор.',16,400,color='#4a6358')
 p.put(46,196,'Последняя ветвь E5',19,700)
 positions=(507,697,830,1020,1153)
 p.put(507,181,'Верные каналы',17,700,'middle')
 p.put(764,181,'Порядок известен',17,700,'middle')
 p.put(1087,181,'После восстановления',17,700,'middle')
 for x,s in zip(positions,['из 384','Английский','Корейский','Английский','Корейский']):p.put(x,209,s,15,600,'middle','#50675e')
 p.line(46,226,1231,226)
 for i,(tag,label) in enumerate(chosen):
  y=258+i*46
  if i in (0,7,8):p.fill(36,y-25,372,38,'#e1eee4')
  p.put(46,y,label,17,700 if i in (0,7,8) else 450)
  nums=[hits[tag]/384]+[float(t[tag,l,m]['accuracy']) for m in ['direct','moment3'] for l in ['en','ko']]
  for j,(x,v) in enumerate(zip(positions,nums)):
   u=max(0.,min(1.,v/(1. if j==0 else .85)))
   c1=(239,241,233);c2=(0,95,74) if j==0 else (25,84,145)
   clr='#'+''.join(f'{round(a*(1-u)+b*u):02x}' for a,b in zip(c1,c2))
   p.fill(x-56,y-25,112,38,clr)
   p.put(x,y,str(hits[tag]) if j==0 else fmt(v,2)+'%',17,650,'middle','white' if u>.61 else '#11372f')
 p.line(46,788,1231,788)
 p.put(46,820,'В синих столбцах показана точность выбора одного из 60 намерений. Правые два включают ошибки восстановления.',16,400,color='#455f52')
 p.put(46,855,'Во всех четырёх контролях воздействие до LayerNorm имеет ту же норму на каждом токене, что и при удалении компенсации.',15,400,color='#455f52')
 p.put(46,889,'Проекция использует веса последнего блока без примеров. Для регрессии использованы ответы ветви на 20 177 токенах.',15,400,color='#455f52')
 p.save('channel_compact.svg')
if __name__=='__main__':main()
