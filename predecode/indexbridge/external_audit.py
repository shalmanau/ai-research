"""Re-open public judgments and independently reconstruct all captured top tens."""
import sys,json,time
from pathlib import Path
import numpy as np
from external import public_data
from dataset import fetch_data,canon
from experiment import emit_csv
from reserve_eval import sample_weights
ROOT=Path('external')
def overlap(data):
 oldq=set();oldd=set()
 for task in ('scifact','nfcorpus'):
  d=fetch_data(Path('corpus'),task)
  oldd.update(map(canon,d['docs']))
  # Include all previous questions, not just those in the first test.
  from dataset import read_text,combined
  oldq.update(canon(combined(row)) for row in read_text(Path('corpus')/f'{task}_queries.parquet').values())
 common=np.array([canon(doc) in oldd for doc in data['docs']])
 same=np.array([canon(q) in oldq for q in data['queries']])
 involved=np.array([common[list(row)].any() for row in data['truth']])
 return dict(common_docs=int(common.sum()),common_queries=int(same.sum()),shared_relevant=int(involved.sum()))
def run(task):
 path=ROOT/f'{task}_external.npz'
 data=public_data(task)
 with np.load(path,allow_pickle=False) as z:
  m=json.loads(str(z['meta']))
  for k,v in data['meta'].items():assert m[k]==v
  names=list(z['names']);metrics=z['metrics'].astype('d')
  tops=z['top10'].astype('i4')
  assert len(set(names))==len(names)
  assert len(names)==(23 if task=='scidocs' else 22)
  assert np.all(np.diff(np.sort(tops,axis=2),axis=2)>0)
  assert tops.min()>=0 and tops.max()<len(data['docs'])
  assert metrics.min()>=0 and metrics.max()<=1 and np.isfinite(metrics).all()
 truth=data['truth']
 d=1./np.log2(2+np.arange(10))
 ideal=np.array([sum(v*w for v,w in zip(sorted(y.values(),reverse=True)[:10],d)) for y in truth])
 totals=np.array(list(map(len,truth)))
 maxscore=np.array([max(q.values()) for q in truth])
 stats={};out=[];err=0.
 for name,obs,rank in zip(names,metrics,tops):
  for i,best in enumerate(rank):
   if len(data['candidates'][i])!=len(data['docs']):assert np.isin(best,data['candidates'][i]).all()
  grades=np.array([[g.get(j,0.) for j in rr] for g,rr in zip(truth,rank)])
  nd=(grades@d)/ideal
  rr=np.max((grades>0)/np.arange(1,11),axis=1)
  highest=grades.max(1)==maxscore
  err=max(err,np.max(abs(nd-obs[0])),np.max(abs(rr-obs[2])),np.max(abs(highest-obs[3])))
  selected=obs[1]*totals
  assert np.max(abs(selected-np.rint(selected)))<1.e-4
  assert (np.rint(selected)>=(grades>0).sum(1)).all() and (np.rint(selected)<=100).all()
  stats[name]=obs
  out.append(dict(task=task,n=len(truth),method=name,ndcg=obs[0].mean(),recall=obs[1].mean(),mrr=obs[2].mean(),
                  highest10=obs[3].mean()))
 assert err<2.e-7
 links=[]
 for old,new in (('mini','e5'),('e5','mini')):
  a=lambda k:old+'_'+k
  u=new+'_hybrid'
  for method,controls in [('projection',[u,a('hybrid'),'bm','rm3','lex_L',a('rocchio'),a('L')]),
                          ('L',[u,a('hybrid'),'bm','lex_L',a('projection')]),
                          ('F',[u,a('hybrid'),'bm','lex_L',a('projection'),a('L')]),
                          ('principal',[u,a('projection'),'bm','lex_L',a('pq')]),
                          ('lexical',[u,a('projection'),'bm','lex_L',a('pq'),a('principal')]),
                          ('pq',[u,a('projection'),'bm','lex_L'])]:
   links.extend((a(method),k) for k in controls)
 diff=np.stack([stats[a]-stats[b] for a,b in links])
 n=len(truth)
 boot=(diff.reshape(-1,n)@sample_weights(np.arange(n),334655).T).reshape(len(links),4,2000)
 lo,hi=np.quantile(boot,[.025,.975],axis=-1)
 pairs=[]
 for i,(a,b) in enumerate(links):
  changed=diff[i]
  w=np.count_nonzero(changed[0]>1.e-7);l=np.count_nonzero(changed[0]<-1.e-7)
  row=dict(task=task,a=a,b=b,n=n,wins=w,ties=n-w-l,losses=l)
  for j,key in enumerate(('ndcg','recall','mrr','highest10')):
   row[key]=changed[j].mean();row[key+'_lo']=lo[i,j];row[key+'_hi']=hi[i,j]
  pairs.append(row)
 meta=dict(**m,**overlap(data),methods=len(names),max_error=err,checks=len(names)*n)
 (ROOT/f'{task}_audit.json').write_text(json.dumps(meta,indent=2))
 emit_csv(ROOT/f'{task}_summary.csv',out)
 emit_csv(ROOT/f'{task}_pairs.csv',pairs)
 print(task,'checked',len(names)*n,'rankings. Maximum score error',err,flush=True)
if __name__=='__main__':
 for task in sys.argv[1:] or ('scidocs','doris'):
  if (ROOT/f'{task}_external.npz').exists():run(task)
