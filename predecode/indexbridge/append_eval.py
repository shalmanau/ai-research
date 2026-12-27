"""Read release metadata, recompute scores for all stored top tens, and paired comparisons."""
from append_score import OUT,KEYS,MEASURES,METHODS,DRAWS,ROOT,PART,split,emit_csv,Judgments
from reserve_eval import sample_weights
import numpy as np
from tables import read
def verify(task,key,base,extra,gold,fields,z):
 held=len(extra);tags=z['tags']
 g=Judgments(base['doc_ids'],gold+base['qrels'][PART:])
 assert len(tags)==len(g.total)
 assert np.array_equal(tags[:held],fields['strata'])
 assert (tags[held:]=='test').all()
 assert np.array_equal(z['names'],METHODS) and np.array_equal(z['fields'],MEASURES)
 factors=z['scores'].astype('d')
 assert np.isfinite(factors[:,:3]).all()
 assert np.nanmin(factors)>=0 and np.nanmax(factors)<=1
 active=(z['top10'][:,:,0]>=0)
 assert np.all(active==active[0])
 errors=[]
 for top,new,metrics in zip(z['top10'],z['new'],factors):
  assert np.all((top>=0)==active[0,:,None])
  assert np.all(np.diff(np.sort(top[active[0]],axis=1),axis=1)>0)
  assert np.max(top)<len(base['doc_ids'])
  grades=g.G[np.arange(len(top))[:,None],np.maximum(0,top)]*active[0,:,None]
  nd=(grades@g.dc)/g.ideal
  rr=np.max((grades>0)/np.arange(1,11),axis=1)
  novel=(g.G[:,new]>0).sum(axis=1)
  total=metrics[1]*g.total
  hits=np.nan_to_num(metrics[3])*novel+np.nan_to_num(metrics[4])*(g.total-novel)
  assert np.max(abs(hits-total))<1.e-4
  assert np.all(np.rint(total)>=(grades>0).sum(1))
  assert np.max(abs(total-np.rint(total)))<1.e-4
  err=max(np.max(abs(nd-metrics[0])),np.max(abs(rr-metrics[2])))
  assert err<2.e-7
  errors.append(err)
 with np.load(ROOT/f'{task}_lexical.npz',allow_pickle=False) as t:
  assert np.array_equal(t['active'],active[0,:held])
  for short,long in [('bm','bm'),('rm3','rm3'),('tuned','tuned'),('fresh',key+'_principal_4')]:
   a=t['metrics'][list(t['names']).index(long),:,:held]
   b=z['pooled'][METHODS.index(short),:3,:held]
   diff=abs(a-b)
   if diff.max()>=1.e-6:print(task,key,short,'FP ranking mismatch',np.count_nonzero(diff>1.e-6),diff.max(),flush=True)
   assert np.mean(diff)<.0001
 return max(errors),int(active.size)
def run():
 summary=[];intervals=[];audits=[];tests=[]
 for task in ('nfcorpus','scifact'):
  base,q,gold,meta,fields=split(task)
  for scheme,seeds in DRAWS.items():
   for key in KEYS:
    stem=OUT/f'{task}_{scheme}_{key}'
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:z=dict(data)
    err,n=verify(task,key,base,q,gold,fields,z)
    entry=dict(task=task,index=key,scheme=scheme)
    assert np.array_equal(z['seeds'],seeds)
    metadata=read(stem.with_suffix('.csv'))
    for mask,row in zip(z['new'],metadata):
     assert int(row['added'])==mask.sum() and int(row['initial'])==len(mask)-mask.sum()
     assert int(row['final_bytes'])-int(row['original_bytes'])==64*mask.sum()
     audits.append(dict(**row,top_rows=n//3,max_abs_error=err))
    for tag in np.unique(z['tags']):
     where=z['tags']==tag
     info=dict(**entry,tag=tag)
     scores={name:r[:,where].astype('d') for name,r in zip(METHODS,z['pooled']) if name!='live' or tag=='test'}
     for name,v in scores.items():
      row=dict(**info,method=name,queries=where.sum(),eligible_new=np.isfinite(v[3]).sum(),eligible_old=np.isfinite(v[4]).sum())
      row.update({name:np.nanmean(qv) for name,qv in zip(MEASURES,v)})
      summary.append(row)
     for label in ('ndcg','novel','retained'):
      field=MEASURES.index(label)
      use=np.isfinite(scores['norm4'][field])
      r={name:v[field,use] for name,v in scores.items()}
      assert all(np.isfinite(v).all() for v in r.values())
      refs=[name for name in r if name!='norm4']
      d=[r['norm4']-r[name] for name in refs]
      if label=='novel':
       d.extend([r['norm']-r['mean'],r['recipient']-r['mean'],r['request']-r['mean'],
                 r['recipient']-.75*r['norm']-.25*r['mean'],
                 .75*r['mean']+.25*r['norm']-r['request']])
      d=np.stack(d)
      weights=sample_weights(np.arange(use.sum()),334655)
      low,high=np.quantile(d@weights.T,[.025,.975],axis=1)
      del weights
      for i in range(len(d)):
       record=dict(**info,metric=label,n=use.sum(),delta=d[i].mean(),lo=low[i],hi=high[i])
       if i<len(refs):intervals.append(dict(**record,reference=refs[i]))
       else:tests.append(dict(**record,contrast=['norm','recipient','request','receiver75','request25'][i-len(refs)]))
    print(task,scheme,key,n,'rank checks','max error',err,flush=True)
 for name,rows in [('summary',summary),('pairs',intervals),('audit',audits),('roles',tests)]:
  emit_csv(OUT/f'{name}.csv',rows)
if __name__=='__main__':run()
