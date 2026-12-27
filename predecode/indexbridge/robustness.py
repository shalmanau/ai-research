"""Simultaneous article-cluster multiplier intervals for 48 explicit comparisons."""
from pathlib import Path
import numpy as np
from tables import Table,interval
from reserve_tables import label,SPLITS
from experiment import emit_csv
ROOT=Path('reserve')
def resample(blocks,n):
 rng=np.random.default_rng(334655)
 draws=[]
 for i in range(40):
  rows=rng.integers(0,n,size=(50,n))
  parts=np.array([np.bincount(row,minlength=n) for row in rows])
  draws.append(blocks@parts.T/n)
 return np.quantile(np.hstack(draws),[.025,.975],axis=1)
def run():
 labels=[];values=[]
 universe={};family=[];errors=[]
 for d,tag in SPLITS:
  with np.load(ROOT/f'{d}_lexical.npz',allow_pickle=False) as service,np.load(ROOT/f'{d}_reference.npz',allow_pickle=False) as ref:
   keep=ref['strata']==tag
   assert np.array_equal(service['strata'],ref['strata'])
   scores={str(k):a[0,keep].astype('d') for z,q in ((service,'metrics'),(ref,'scores')) for k,a in zip(z['names'],z[q])}
   anchors=ref['cluster'][keep]
  n=len(anchors)
  groups,codes=np.unique(anchors,return_inverse=True)
  ids=[universe.setdefault((d,int(key)),len(universe)) for key in groups]
  cases=[]
  for key,other in (('mini','e5'),('e5','mini')):
   for name,width in (('principal_4',64),('direct',16)):
    method=key+'_'+name
    for target in (key+'_hybrid',other+'_hybrid','rm3','tuned'):
     cases.append((key,width,method,target))
  diff=np.stack([scores[a]-scores[b] for k,w,a,b in cases])
  mean=diff.mean(1)
  lo,hi=resample(diff,n)
  for j,(k,w,a,b) in enumerate(cases):
   v=np.bincount(codes,weights=diff[j]-mean[j],minlength=len(groups))/n
   se=np.linalg.norm(v)*np.sqrt(len(groups)/(len(groups)-1))
   assert se>0 and abs(v.sum())<1.e-10
   family.append(dict(zip(ids,v/np.linalg.norm(v))))
   values.append(dict(task=d,split=tag,old=k,width=w,method=a,reference=b,
      questions=n,groups=len(groups),delta=mean[j],lo=lo[j],hi=hi[j],cluster_se=se))
 assert len(family)==48
 matrix=np.zeros((48,len(universe)))
 for i,m in enumerate(family):
  for key,w in m.items():matrix[i,key]=w
 gram=matrix@matrix.T
 assert np.max(abs(np.diag(gram)-1.))<1.e-10
 eigen,axes=np.linalg.eigh(gram)
 assert min(eigen)>-1.e-9
 l=axes*np.sqrt(np.maximum(0,eigen))
 assert np.max(abs(l@l.T-gram))<1.e-10
 rng=np.random.default_rng(323801)
 draws=l@rng.normal(size=(48,20000))
 critical=np.quantile(np.max(abs(draws),axis=0),.95)
 for r in values:
  se=r['cluster_se'];m=r['delta']
  r.update(common_threshold=critical,joint_lo=m-critical*se,joint_hi=m+critical*se)
 emit_csv(ROOT/'robustness.csv',values)
 print('Verified',len(family),'contrasts,',len(universe),'groups, threshold',critical)
 report(values,critical,len(universe))
def report(values,critical,groups):
 t=Table()
 t.p('# Чувствительность к выбору ориентира')
 t.p('При отключении модели можно сравнивать остаточный поиск со старым исправным сервисом или с новым после полной замены. Качество этих ориентиров отличается. Для [дополнительной проверки](ROBUSTNESS_PROTOCOL.md) используются измерения автономных программ и те же запросы. Все разности приведены в процентных пунктах nDCG@10. Сравнение справа в каждой паре отдельно учитывает зависимость вопросов и выбор варианта из заданной группы.')
 t.p(f'Слева интервал по вопросам, 2 000 выборок с возвращением. Справа приближённый одновременный 95% интервал для 48 сравнений по {groups} группам вопросов, учитывая общие статьи между поднаборами NFCorpus. Использовано 20 000 выборок нормальных множителей. Порог максимального стандартизованного отклонения {critical:.3f}. Поправка охватывает только эту совокупность сравнений.')
 for d,part in SPLITS:
  t.p('## '+label(d,part))
  t.header('Источник и байты на строку','Соперник','Прямой интервал','Одновременный интервал')
  for r in values:
   if r['task']!=d or r['split']!=part:continue
   source=('M' if r['old']=='mini' else 'E')+' · '+str(r['width'])
   target={'mini_hybrid':'Гибрид M','e5_hybrid':'Гибрид E','rm3':'Расширение','tuned':'С подбором'}[r['reference']]
   t.row(source,target,interval(r,'delta'),interval(r,'delta','joint_lo','joint_hi'))
  t.p()
 t.p('M означает MiniLM, E означает E5. Каждый гибрид использует полнотекстовый поиск и исправную нейросеть. При проверке потери меньше одного пункта нижний предел должен быть строго выше −1,00. Для превосходства над лексической псевдообратной связью нужен положительный нижний предел.')
 t.p('[Все числа](reserve/robustness.csv) · [процедура](robustness.py) · [лексические контроли](LEXICAL.md).')
 t.write('ROBUSTNESS.md')
if __name__=='__main__':run()
