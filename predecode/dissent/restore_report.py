"""Generate the twelve-row table, control diagram and post hoc ID uncertainty."""
from channel_scale_plot import Page,rows
from pathlib import Path
import csv
TABLE=rows('compact_restore_tasks.csv');MAP=rows('compact_restore_maps.csv');STS=rows('compact_restore_sts_summary.csv')
M={(r['edit'],r['block']):int(r['hits']) for r in MAP}
TASK={(r['edit'],r['language'],r['block'],r['subset']):r for r in TABLE if r['task']=='intent'}
CORR={(r['edit'],r['dataset']):float(r['spearman']) for r in STS if r['condition']=='mixed'}
EDIT=list(dict.fromkeys(r['edit'] for r in MAP))
def answer(e,l='ko',b='3',part='all',key='correct'):
 return float(TASK[e,l,b,part][key])
def chart():
 p=Page(1290,640,'Одинаковая точность перед потерей порядка','Две проекции дают по 1 779 правильных ответов. После попытки определить позиции по опоре от исходной E5 одна возвращает 1 772 правильных ответа, другая 112.')
 ink='#14373e';sub='#48676c';green='#106751';blue='#285587';rust='#aa4c26'
 p.put(42,52,'Равная точность до перемешивания выходов',32,700,color=ink)
 p.put(43,86,'В обоих опытах у обученной замены последнего блока вычитается проекция на две оси.',18,480,color=sub)
 p.put(43,115,'2 974 корейские команды   /   60 намерений   /   общая перестановка 384 каналов   /   опора из исходной E5',17,450,color=sub)
 for x,s in [(44,'Две оси'),(392,'Порядок известен'),(724,'Вернули позиции'),(1030,'После попытки')]:
  p.put(x,179,s,19,640,color=ink)
 for x,s in [(392,'правильных ответов'),(724,'из 384 координат'),(1030,'правильных ответов')]:
  p.put(x,206,s,16,480,color=sub)
 for i,(tag,note,detail,col) in enumerate([('teacher_project','Из весов E5','Прежняя плоскость',green),('teacher_random','По жребию','Случайная плоскость',rust)]):
  y=220+142*i
  p.fill(31,y,1220,128,'#ffffff')
  p.put(44,y+52,note,24,700,color=ink);p.put(44,y+84,detail,17,500,color=sub)
  for x,width,value,total,clr in [(391,229,answer(tag,'ko','direct'),2974,blue),(724,184,M[tag,'3'],384,col),(1030,187,answer(tag),2974,col)]:
   p.put(x,y+58,f'{value:,.0f}'.replace(',',' '),36,690,color=clr)
   p.fill(x,y+80,width,12,'#e2e8e4')
   p.fill(x,y+80,max(2,width*value/total),12,clr)
 p.put(42,550,'Смысловая близость фраз также сравнима. При известном порядке средний Спирмен на STS17 равен',17,480,color=ink)
 p.put(42,577,'0,7361 и 0,7356. При восстановлении позиций результаты зависят от того, какая версия дала опорную таблицу.',17,480,color=ink)
 p.put(42,610,'Для определения порядка использованы 1 536 команд, не встречавшихся при обучении замены.',16,450,color=sub)
 p.save('compact_restore.svg')
def report():
 p=Path('E5_RESTORE.md');s=p.read_text()
 header='| Вариант | Позиции, 3 × 512 | Из 384 | EN до | EN после | KO до | KO после | Косинус KO | STS-B | STS17 |'
 lines=[header,'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for e in EDIT:
  vals=[e,str(sum(M[e,str(i)] for i in range(3))),str(M[e,'3'])]
  vals.extend([f"{answer(e,l,b,key='accuracy')*100:.2f}" for l in ['en','ko'] for b in ['direct','3']])
  vals.extend([f"{answer(e,key='vector_cosine'):.5f}",f"{CORR[e,'sts-b']:.4f}",f"{CORR[e,'sts17']:.4f}"])
  lines.append(('| '+' | '.join(vals)+' |').replace('.',','))
 start='<!-- CONTROL -->';end='<!-- /CONTROL -->'
 assert s.count(start)==s.count(end)==1
 p.write_text(s.split(start)[0]+start+'\n'+'\n'.join(lines)+'\n'+end+s.split(end)[1])
def bootstrap():
 import numpy as np
 pairs=[('teacher_project','teacher_random'),('teacher_project','teacher'),('teacher_project','rank3'),('teacher_project','rank4'),('teacher_project','optimized'),('full_project','full_random'),('full_project','full'),('project','random_skip')]
 output=[]
 for l in ['en','ko']:
  with np.load(f'results/compact_restore/queries_{l}.npz') as ar:z=dict(ar)
  with np.load(f'results/channel_perturb/queries_{l}.npz') as old:
   assert np.array_equal(old['ids'],z['ids'])
   gold=old['gold'][1]
  assert len(gold)==2974
  delta=[];keys=[]
  for first,second in pairs:
   for j in ('direct','0','1','2','3'):
    a=z[first+'_'+j][1];b=z[second+'_'+j][1]
    d=(a==gold).astype('i2')-(b==gold).astype('i2')
    assert d.sum()==int(answer(first,l,j))-int(answer(second,l,j))
    delta.append(d)
    keys.append(dict(language=l,first=first,second=second,block=j,n=len(gold),same=int((a==b).sum()),
                     improved=int((d>0).sum()),lost=int((d<0).sum()),change=float(d.mean())))
  rng=np.random.default_rng(85531)
  counts=np.array([np.bincount(rng.integers(len(gold),size=len(gold)),minlength=len(gold)) for i in range(2000)],dtype='d')
  estimates=np.array(delta)@counts.T/len(gold)
  for k,values in zip(keys,estimates):
   a,b=np.quantile(values,[.025,.975]);output.append(dict(k,lower=float(a),upper=float(b)))
 with open('results/compact_restore_paired.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=output[0]);w.writeheader();w.writerows(output)
 print('Checked and resampled',len(output),'comparisons keyed to official test IDs.')
if __name__=='__main__':chart();report();bootstrap()
