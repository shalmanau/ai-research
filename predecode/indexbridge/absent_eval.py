"""Recount all eligible items by set intersection, without using BM25."""
import re,sys,json,time,gc
from pathlib import Path
import numpy as np
from absent import OUT,METRICS,GROUPS,DRAWS
from reserve import split,TASKS,ROOT
from reserve_eval import sample_weights
from zero import snowball
from experiment import emit_csv
START=time.process_time()

def direct_sets(task,keep,total,tops,z):
 base,questions,gold,meta,fields=split(task)
 stem=snowball()
 where={k:i for i,k in enumerate(base['doc_ids'])}
 def get(q):
  words=re.findall(r'\w+',q.casefold())
  stems={stem(w) for w in words}
  grams={w[i:i+4] for w in words for i in range(len(w)-3)}
  return stems,grams
 cache={}
 checked=np.zeros_like(total)
 live=set()
 for text in base['docs']:live.update(get(text)[0])
 eligible=[]
 for i,(query,row) in enumerate(zip(questions,gold)):
  qwords,qgrams=get(query)
  targets=[set(),set()]
  for key in row:
   j=where[key]
   if j not in cache:cache[j]=get(base['docs'][j])
   words,grams=cache[j]
   if not qwords&words:
    targets[0].add(j)
    if not qgrams&grams:targets[1].add(j)
  if not (qwords&live and targets[0]):continue
  eligible.append((i,targets))
 assert np.array_equal(keep,[r[0] for r in eligible])
 assert np.array_equal(total,np.array([[len(s) for s in row] for _,row in eligible]).T)
 nqueries=len(eligible)
 for name,ids in tops.items():
  expected=np.array([[bool(target&set(rank)) for target in row] for (_,row),rank in zip(eligible,ids)]).T
  assert np.array_equal(z[name][:,1],expected)
 shared=[]
 for source in ('reference','systems'):
  with np.load(ROOT/f'{task}_{source}.npz',allow_pickle=False) as data:
   for key,prior in zip(data['names'],data['tops']):
    if key not in tops:continue
    ix=tops[key]
    shared.append(dict(method=str(key),n=nqueries,changed=int(np.any(prior[keep]!=ix,axis=1).sum())))
 return dict(methods=len(z),questions=nqueries,shared=shared)

def run(task):
 path=OUT/f'{task}_conditional.npz'
 with np.load(path,allow_pickle=False) as data:
  assert list(data['metrics'])==list(METRICS)
  scores={str(k):a.astype('d') for k,a in zip(data['names'],data['values'])}
  tops=dict(zip(data['names'],data['top10']))
  total=data['totals'];keep=data['keep'];cluster=data['cluster'];strata=data['strata'];size=data['eligible']
  meta=json.loads(str(data['meta']))
 assert meta['mini_identity_error']<1.e-8 and meta['e5_identity_error']<1.e-8
 record=direct_sets(task,keep,total,tops,scores)
 (OUT/f'{task}_audit.json').write_text(json.dumps(dict(metadata=meta,**record),indent=2))
 links=[]
 for old,new in (('mini','e5'),('e5','mini')):
  a=lambda k:old+'_'+k
  for k in ('length','signed'):
   scores[a(k)]=np.stack([scores[a(k)+f'_{i}'] for i in range(len(DRAWS))]).mean(0)
  targets=[a(k) for k in ('diagonal','gram','length','signed','L','rocchio','hybrid','dense')]
  targets+=['bm','lex_projection','lex_L','rm3','char4',new+'_hybrid',new+'_dense']
  links.extend((a('projection'),k) for k in targets)
  links.extend((a('L'),k) for k in ('bm','lex_projection','lex_L','char4',new+'_hybrid'))
 out=[];comp=[]
 for part in ('train','dev'):
  for i,group in enumerate(GROUPS):
   mask=(strata==part)&(total[i]>0)
   if not mask.sum():continue
   n=int(mask.sum());count=int(total[i,mask].sum())
   info=dict(task=task,split=part,condition=group,n=n,groups=len(np.unique(cluster[mask])),targets=count,
             mean_pool=float(size[i,mask].mean()))
   for name,v in scores.items():
    selected=v[i][:,mask]
    row=dict(**info,method=name)
    row.update(dict(zip(METRICS,selected.mean(1))))
    row['micro_recall100']=selected[-1].sum()/count
    out.append(row)
   differences=np.stack([(scores[a][i]-scores[b][i])[:4,mask] for a,b in links])
   weights=sample_weights(np.arange(n),334655)
   draw=(differences.reshape(-1,n)@weights.T).reshape(len(links),4,2000)
   lo,hi=np.quantile(draw,[.025,.975],axis=-1)
   alt=sample_weights(cluster[mask],334656)
   cluster_lo,cluster_hi=np.quantile(differences[:,0]@alt.T,[.025,.975],axis=1)
   for j,(a,b) in enumerate(links):
    change=differences[j]
    w=np.count_nonzero(change[0]>1.e-7);l=np.count_nonzero(change[0]<-1.e-7)
    row=dict(**info,a=a,b=b,wins=w,ties=n-w-l,losses=l,cluster_lo=cluster_lo[j],cluster_hi=cluster_hi[j])
    for h,key in enumerate(METRICS[:4]):
     row[key]=change[h].mean();row[key+'_lo']=lo[j,h];row[key+'_hi']=hi[j,h]
    comp.append(row)
 emit_csv(OUT/f'{task}_summary.csv',out)
 emit_csv(OUT/f'{task}_pairs.csv',comp)
 print(task,'matched',len(keep),'questions',len(scores),'methods CPU',time.process_time()-START,flush=True)
if __name__=='__main__':
 for task in sys.argv[1:] or TASKS:
  if (OUT/f'{task}_conditional.npz').exists():run(task);gc.collect()
