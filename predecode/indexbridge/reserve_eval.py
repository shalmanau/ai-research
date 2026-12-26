"""Audit per-query results, paired intervals over queries and reference-document clusters."""
import json,time,sys,gc
from pathlib import Path
import numpy as np
from reserve import Evaluation,split,ROOT,TASKS,CHUNK,Text
from experiment import emit_csv
from zero_run import old_docs
START=time.process_time()
def read(task,base,gold,fields,meta,labels=('reference','systems')):
 by={};indices={};audits=[]
 where={k:i for i,k in enumerate(base['doc_ids'])}
 truth=[{where[k]:v for k,v in row.items()} for row in gold]
 d=1./np.log2(2+np.arange(10))
 ideal=np.array([d[:len(row)].dot(sorted(row.values(),reverse=True)[:10]) for row in truth])
 counts=np.array([len(row) for row in truth])
 for role in labels:
  path=ROOT/f'{task}_{role}.npz'
  with np.load(path,allow_pickle=False) as z:
   record=json.loads(str(z['meta']))
   for k,v in meta.items():assert record[k]==v
   for k,v in fields.items():assert np.array_equal(z[k],v)
   if 'm' in z.files:fields['m']=z['m']
   scores=z['scores'].astype('d')
   tops=z['tops'].astype('i4')
   assert np.all(np.diff(np.sort(tops,axis=2),axis=2)>0)
   assert tops.min()>=0 and tops.max()<len(where)
   assert scores.min()>=0 and scores.max()<=1 and np.isfinite(scores).all()
   maxerr=0.
   for name,a,ix in zip(z['names'],scores,tops):
    name=str(name)
    assert name not in by and a.shape==(3,len(truth))
    values=np.array([[row.get(doc,0) for doc in best] for row,best in zip(truth,ix)])
    nd=(values@d)/ideal
    rr=np.max((values>0)/np.arange(1,11),axis=1)
    maxerr=max(maxerr,np.max(abs(nd-a[0])),np.max(abs(rr-a[2])))
    selected=a[1]*counts
    assert np.max(abs(selected-np.rint(selected)))<1.e-4
    assert np.all(np.rint(selected)>=(values>0).sum(1)) and np.all(np.rint(selected)<=100)
    by[name]=a;indices[name]=ix
   assert maxerr<2.e-7
   audits.append(dict(task=task,source=role,methods=len(scores),scores=int(np.prod(scores.shape[:1])*len(counts)),
                      max_error=float(maxerr),metadata=record))
 return by,indices,audits

def replay(task,base,q,gold,ids,by,fields):
 # No neural module. Fit P by direct Cholesky-free linear solve and compare
 # to the projection results for an independently determined sample.
 keep=np.sort(np.random.default_rng(44562).permutation(len(q))[:64])
 t=Text(base['docs'],[q[i] for i in keep],True)
 j=Evaluation(base['doc_ids'],[gold[i] for i in keep],{}, {})
 center=lambda a:a-a.mean(axis=1,keepdims=True)
 standard=lambda a:center(a)/np.maximum(1.e-7,a.std(axis=1,keepdims=True))
 m=np.asarray((t.q[:,t.df<=.1*t.n]>0).sum(axis=1)).ravel()
 assert np.array_equal(fields['m'][keep],m)
 a=t.b.astype('d')
 errors=[]
 for key in ('mini','e5'):
  x=old_docs(base,task,256,key).astype('d')
  x=x-x.mean(0)
  x*=np.sqrt(len(x)/np.square(x).sum())
  b=standard(a)
  z=np.linalg.solve(x.T@x+(len(x)/384)*np.eye(384),x.T@b.T)
  p=standard((x@z).T)
  score=standard(t.b)+p
  name=key+'_projection'
  j.add(name,score)
  ix=ids[name][keep]
  got=j.tops[name]
  gap=np.max(abs(np.take_along_axis(score,ix,axis=1)-np.take_along_axis(score,got,axis=1)))
  assert gap<2.e-5
  recall=np.max(abs(j.scores[name][1]-by[name][1,keep]))
  assert recall<1.e-5
  errors.append(dict(old=key,total=len(keep),changed=int((got!=ix).any(1).sum()),gap=float(gap),recall=float(recall)))
 return errors

def sample_weights(clusters,seed):
 _,rev,counts=np.unique(clusters,return_inverse=True,return_counts=True)
 rng=np.random.default_rng(seed)
 units=len(counts)
 w=np.zeros((2000,units),dtype='d')
 for i in range(len(w)):
  w[i]=np.bincount(rng.integers(units,size=units),minlength=units)
 return w[:,rev]/(w@counts)[:,None]

def paired(scores,fields):
 out=[];comp=[];detail=[]
 links=[]
 for old,updated in (('mini','e5'),('e5','mini')):
  a=lambda k:old+'_'+k
  u=updated+'_hybrid'
  for method,controls in [('projection',[u,a('hybrid'),'bm','title','rm3','lex_L','lex_projection',a('rocchio'),a('L')]),
                          ('L',[u,a('hybrid'),'bm','lex_L',a('projection'),a('mean'),a('scrambled')]),
                          ('F',[u,a('hybrid'),'bm','lex_L','lex_projection',a('half'),a('opposite'),a('L'),a('projection')])]:
   links.extend((a(method),k) for k in controls)
 for name in ('train','dev'):
  sel=fields['strata']==name
  if not sel.any():continue
  cluster=fields['cluster'][sel];n=int(sel.sum());nc=len(np.unique(cluster))
  info=dict(split=name,n=n,nclusters=nc)
  for m,v in scores.items():
   row=dict(**info,method=m)
   row.update(dict(zip(('ndcg','recall','mrr'),v[:,sel].mean(1))))
   out.append(row)
   k=fields['m']
   for key,sub in [('no_overlap',fields['unseen']&~fields['copy']),('copy',fields['copy']),('m0_2',k<=2),('m3_6',(k>2)&(k<=6)),('m7plus',k>6)]:
    mask=sel&sub
    if not mask.sum():continue
    nd,re,rr=v[:,mask].mean(1)
    detail.append(dict(split=name,method=m,subset=key,n=int(mask.sum()),ndcg=nd,recall=re,mrr=rr))
  diff=np.stack([(scores[a]-scores[b])[:,sel] for a,b in links])
  replicates=diff.reshape(-1,n)@sample_weights(np.arange(n),334655).T
  low,high=np.quantile(replicates.reshape(len(diff),3,2000),[.025,.975],axis=-1)
  crep=diff[:,0]@sample_weights(cluster,334656).T
  clo,chi=np.quantile(crep,[.025,.975],axis=1)
  for i,(a,b) in enumerate(links):
   d=diff[i]
   w=np.count_nonzero(d[0]>1.e-7);l=np.count_nonzero(d[0]<-1.e-7)
   row=dict(**info,a=a,b=b,wins=w,ties=n-w-l,losses=l,cluster_lo=clo[i],cluster_hi=chi[i])
   for j,key in enumerate(('ndcg','recall','mrr')):
    row[key]=d[j].mean();row[key+'_lo']=low[i,j];row[key+'_hi']=high[i,j]
   comp.append(row)
 return out,comp,detail

def run(task):
 base,q,gold,meta,fields=split(task)
 by,ids,audit=read(task,base,gold,fields,meta)
 confirm=replay(task,base,q,gold,ids,by,fields)
 tables=paired(by,fields)
 for key,r in zip(('summary','pairs','strata'),tables):emit_csv(ROOT/f'{task}_{key}.csv',r)
 record=dict(audit=audit,replay=confirm)
 (ROOT/f'{task}_audit.json').write_text(json.dumps(record,indent=2))
 print(task,len(q),'replayed',confirm,'CPU',round(time.process_time()-START,2),flush=True)

if __name__=='__main__':
 for task in sys.argv[1:] or TASKS:
  run(task);gc.collect()
