"""Audit conditional coverage and paired recovery from compact releases."""
from pathlib import Path
import numpy as np
from growth import OUT,SEEDS,PERCENT,METHODS,FIELDS,KEYS,split,new_rows,input_groups,emit_csv
from reserve_eval import sample_weights
from judge import Judgments
from reserve import ROOT
CONTROLS=('bm','lex_projection','rm3','mini_principal_4','e5_principal_4','mini_hybrid','e5_hybrid')
def baselines(task,fields):
 scores={}
 for role in ('reference','systems','compress'):
  with np.load(ROOT/f'{task}_{role}.npz',allow_pickle=False) as z:
   assert np.array_equal(z['ids'],fields['ids'])
   for name,a in zip(z['names'],z['scores']):
    if name in CONTROLS:
     assert name not in scores
     scores[str(name)]=a.astype('d')
 assert set(scores)==set(CONTROLS)
 return scores
def validate(task,ratio,seed,g,groups):
 with np.load(OUT/f'{task}_{ratio}_{seed}.npz',allow_pickle=False) as z:
  assert (str(z['task']),int(z['seed']),int(z['ratio']))==(task,seed,ratio)
  assert np.array_equal(z['groups'],groups)
  assert np.array_equal(z['keys'],KEYS) and np.array_equal(z['methods'],METHODS) and np.array_equal(z['fields'],FIELDS)
  mask=new_rows(groups,ratio,seed)
  assert np.array_equal(mask,z['new'])
  total=(g.G[:,mask]>0).sum(1)
  assert np.array_equal(total,z['novel'])
  ranks=z['ranks'].astype('i4')
  assert np.all(np.diff(np.sort(ranks,axis=2),axis=2)>0)
  assert ranks.min()>=0 and ranks.max()<len(mask)
  scores=z['metrics'].astype('d')
  costs=[dict(zip(map(str,z['parameters']),values)) for values in z['detail']]
  errors=[]
  for key,rank,r in zip(KEYS,ranks,scores):
   grades=g.G[np.arange(len(rank))[:,None],rank]
   dcg=grades@g.dc/g.ideal
   rr=np.max((grades>0)/np.arange(1,11),axis=1)
   measured=r[METHODS.index('complete')]
   err=max(np.max(abs(measured[0]-dcg)),np.max(abs(measured[2]-rr)))
   assert err<2.e-7
   retained=np.rint(measured[1]*g.total)
   assert np.all(retained>=(grades>0).sum(1)) and retained.max()<=100
   active=total>0
   observed=np.rint(measured[3,active]*total[active])
   assert (observed<=retained[active]).all()
   assert (observed>=((grades>0)&mask[rank]).sum(1)[active]).all()
   assert np.max(abs(r[:,1]*g.total-np.rint(r[:,1]*g.total)))<1.e-4
   assert np.max(abs(r[:,3,active]*total[active]-np.rint(r[:,3,active]*total[active])))<1.e-4
   assert np.isnan(r[:,3,~active]).all()
   errors.append(err)
 return scores,[dict(task=task,index=key,ratio=ratio,seed=seed,documents=len(mask),groups=len(np.unique(groups)),
           new_documents=int(mask.sum()),relevant_new=int(total.sum()),questions=len(g.total),has_new=int(active.sum()),
           top_error=err,**cost) for key,err,cost in zip(KEYS,errors,costs)]
def average(a):
 count=np.isfinite(a).sum(0)
 return np.where(count>0,np.nansum(a,axis=0)/np.maximum(1,count),np.nan)
def run():
 runs=[];est=[];comparisons=[];audits=[]
 for task in ('nfcorpus','scifact'):
  base,_,gold,meta,fields=split(task)
  g=Judgments(base['doc_ids'],gold)
  groups=input_groups(task,base)
  controls=baselines(task,fields)
  for ratio in PERCENT:
   all_seeds=[]
   for seed in SEEDS:
    result,details=validate(task,ratio,seed,g,groups)
    all_seeds.append(result);audits.extend(details)
   data=np.array(all_seeds)
   reduced=average(data)
   for part in ('train','dev'):
    keep=fields['strata']==part
    if not keep.any():continue
    for ix,key in enumerate(KEYS):
     base=dict(task=task,split=part,old=key,percent=ratio)
     rows={name:v[:,keep] for name,v in zip(METHODS,reduced[ix])}
     for name,v in controls.items():
      rows[name]=np.vstack([v[:,keep],np.full(np.count_nonzero(keep),np.nan)])
     for name,v in rows.items():
      metrics={label:(np.nanmean(q) if np.isfinite(q).any() else '') for label,q in zip(FIELDS,v)}
      est.append(dict(**base,name=name,n=v.shape[1],eligible=np.isfinite(v[3]).sum(),**metrics))
     for i,seed in enumerate(SEEDS):
      for name,v in zip(METHODS,data[i,ix]):
       scores=v[:,keep]
       metrics={label:np.nanmean(q) for label,q in zip(FIELDS,scores)}
       runs.append(dict(**base,seed=seed,name=name,n=scores.shape[1],eligible=np.isfinite(scores[3]).sum(),**metrics))
     current=rows['complete']
     refs=[name for name in rows if name!='complete']
     for label in ('ndcg','novel'):
      j=FIELDS.index(label)
      use=np.isfinite(current[j])
      targets=[k for k in refs if np.isfinite(rows[k][j,use]).all()]
      deltas=np.stack([current[j,use]-rows[a][j,use] for a in targets])
      selected=np.flatnonzero(use)
      weights=sample_weights(selected,847491)
      low,high=np.quantile(deltas@weights.T,[.025,.975],axis=1)
      del weights
      for a,vec,l,h in zip(targets,deltas,low,high):
       comparisons.append(dict(**base,metric=label,reference=a,queries=len(selected),
                       delta=vec.mean(),lo=l,hi=h,better=np.count_nonzero(vec>1.e-7),worse=np.count_nonzero(vec<-1.e-7)))
  print(task,'checked',sum(int(r['questions']) for r in audits if r['task']==task),'candidate lists',flush=True)
 for name,rows in [('seeds',runs),('scores',est),('pairs',comparisons),('audit',audits)]:emit_csv(OUT/(name+'.csv'),rows)
if __name__=='__main__':run()
