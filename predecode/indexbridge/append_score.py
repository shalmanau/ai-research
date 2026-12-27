"""Re-encode only additions from TF-IDF. Evaluate true 4-bit release and causal controls."""
import gc,time,sys,resource,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from growth import input_groups,new_rows,training_rows,SEEDS,KEYS
from lexical_service import Expansion
from retired_append import append,HEADER,Code,pack_index
from zero import Text,length
from bridge import Z
from judge import Judgments,load_corpus,PART
from reserve import split,ROOT
from experiment import emit_csv
from tables import read
OUT=Path('append')
TOPICAL=(485801,485802,485803)
DRAWS={'random':SEEDS,'topic':TOPICAL}
MEASURES=('ndcg','recall','mrr','novel','retained','share')
METHODS=('bm','rm3','tuned','zero','mean','gain','request','recipient','norm','norm4','fresh','live')
START=time.process_time()
def log(*msg):print(*msg,'CPU',round(time.process_time()-START,1),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
def distribution(codes,n,k):
 return csr_matrix((np.ones(n),(np.arange(n),codes)),shape=(n,k))
def topic_groups(tf,groups,seed):
 # Spherical k-means on normalized group centroids, with no neural geometry or qrels.
 unique,codes=np.unique(groups,return_inverse=True)
 g=len(unique)
 membership=distribution(codes,len(groups),g)
 means=(membership.T@tf).tocsr()
 size=np.sqrt(length(means.multiply(means)))
 x=means.multiply((1/np.maximum(size,1.e-10))[:,None]).tocsr()
 rng=np.random.default_rng(seed)
 init=rng.permutation(g)[:48]
 centers=x[init]
 for r in range(10):
  labels=(x@centers.T).toarray().argmax(axis=1)
  buckets=distribution(labels,g,len(init))
  centers=(buckets.T@x).tocsr()
  norm=np.sqrt(length(centers.multiply(centers)))
  centers=centers.multiply((1/np.maximum(norm,1.e-10))[:,None]).tocsr()
 topic=labels[codes]
 # One permutation for initialization, a separate independent draw for cluster order.
 return topic,new_rows(topic,20,seed+100000)
def similarity(tf,old,new):
 peak=[]
 for j in range(0,len(new),256):
  peak.extend(np.asarray((tf[new[j:j+256]]@tf[old].T).max(axis=1).toarray()).ravel().tolist())
 return np.mean(peak)
def ordered(score,g,active):
 top=g.top(score,100).astype('i2')
 top[~active]=-1
 return top
def lexical_scores(task,t,g,active):
 tuned=max(read(ROOT/f'{task}_lexical_training.csv'),key=lambda r:float(r['ndcg']))
 expansion=Expansion(t)
 weighted=expansion.expanded(t.b,int(tuned['articles']),tuned['weighting'],int(tuned['terms']))
 direct=t.q.multiply((1/np.maximum(1.,length(t.q)))[:,None])
 alpha=float(tuned['alpha'])
 answers={k:np.empty((len(t.b),100),dtype='i2') for k in ('bm','rm3','tuned')}
 r3=t.feedback()
 first=(direct@expansion.rows).toarray()
 del direct
 for i in range(0,len(t.b),128):
  sl=slice(i,i+128)
  fit=(weighted[sl]@expansion.rows).toarray()
  answers['bm'][sl]=ordered(t.b[sl],g,active[sl])
  answers['rm3'][sl]=ordered(r3[sl],g,active[sl])
  answers['tuned'][sl]=ordered((1.-alpha)*first[sl].astype('d')+alpha*fit,g,active[sl])
 return answers
def neural_oracles(task,key,t,g,active,held):
 # Only the baseline side receives measured vectors from the added rows.
 _,bank=load_corpus(task,256)
 x=bank[key]['docs'];q=bank[key]['queries'][PART:]
 answers={k:np.full((len(t.b),100),-1,dtype='i2') for k in ('live','fresh')}
 from compression import factors,scalar
 y=scalar(factors(x)[1][:,:128],4).read()
 for i in range(0,len(t.b),128):
  sl=slice(i,i+128)
  b=t.b[sl];z=Z(b.astype('d'))
  pred=(z@y)@y.T
  answers['fresh'][sl]=ordered(Z(b)+Z(pred),g,active[sl])
 answers['live'][held:]=ordered(Z(t.b[held:])+Z(q@x.T),g,np.ones(len(q),dtype=bool))
 return answers
def restored(task,key,base,t,tf,mask,g,active):
 old=np.flatnonzero(~mask);new=np.flatnonzero(mask)
 ids=base['doc_ids'];docs=base['docs'];oldids=[ids[i] for i in old]
 archive=pack_index(oldids,[docs[i] for i in old],training_rows(task,key,base,old),'principal4')
 start=time.process_time()
 packed,state=append(ids,docs,oldids,archive,geometry=tf,extras=True)
 elapsed=time.process_time()-start
 o,n,f,estimate,normalized,radius,saturated=state
 assert np.array_equal(old,o) and np.array_equal(new,n)
 decoded=Code(len(ids),128,4,'scalar',packed[HEADER:]).read()
 assert np.array_equal(decoded[old],f)
 baseline=np.zeros_like(decoded);baseline[old]=f
 mean=baseline.copy();mean[new]=estimate
 norm=baseline.copy();norm[new]=normalized
 scale=np.linalg.norm(estimate)/np.sqrt(len(estimate))
 gain=baseline.copy();gain[new]=estimate*radius/max(scale,1.e-10)
 modes={'zero':(baseline,baseline),'mean':(mean,mean),'gain':(gain,gain),'norm':(norm,norm),
        'request':(norm,mean),'recipient':(mean,norm),'norm4':(decoded,decoded)}
 answers={k:np.empty((len(t.b),100),dtype='i2') for k in modes}
 for j in range(0,len(t.b),128):
  sl=slice(j,j+128);b=t.b[sl]
  stage=Z(b);p=Z(b.astype('d'))
  for method,(query,recipient) in modes.items():
   pred=(p@query)@recipient.T
   answers[method][sl]=ordered(stage+Z(pred),g,active[sl])
 stats=dict(initial=len(old),added=len(new),original_bytes=len(archive),final_bytes=len(packed),
            old_digest=hashlib.sha256(archive).hexdigest(),final_digest=hashlib.sha256(packed).hexdigest(),
            fit_cpu=elapsed,relative_radius=scale/radius,saturated=saturated)
 return answers,stats

def scores(name,top,mask,g,held):
 valid=top>=0
 idx=np.maximum(top,0)
 judge=g.G[np.arange(len(top))[:,None],idx]*valid
 new=mask[idx]&valid
 novel=(g.G[:,mask]>0).sum(1)
 older=g.total-novel
 rnew=(new&(judge>0)).sum(1)
 rold=((~new)&(judge>0)).sum(1)
 ans=np.stack([(judge[:,:10]@g.dc)/g.ideal,(judge>0).sum(1)/g.total,
               np.max((judge[:,:10]>0)/np.arange(1,11),axis=1),
               np.where(novel>0,rnew/np.maximum(novel,1),np.nan),
               np.where(older>0,rold/np.maximum(older,1),np.nan),
               np.where(valid[:,0],new.mean(1),np.nan)])
 assert np.max(abs(rnew+rold-(judge>0).sum(1)))==0
 if name=='live':ans[:,:held]=np.nan
 return ans
def run(task):
 OUT.mkdir(exist_ok=True)
 base,extra,gold,meta,fields=split(task)
 held=len(extra)
 q=extra+base['queries'][PART:]
 g=Judgments(base['doc_ids'],gold+base['qrels'][PART:])
 tags=np.r_[fields['strata'],np.full(len(q)-held,'test')]
 groups=input_groups(task,base)
 t=Text(base['docs'],q,True)
 active=np.any(t.b>0,axis=1)
 tf=t.tfidf(t.tf)
 log(task,'source',held,len(q)-held)
 lexical=lexical_scores(task,t,g,active)
 claims={}
 for mode,seeds in DRAWS.items():
  for seed in seeds:
   if mode=='topic':group,mask=topic_groups(tf,groups,seed)
   else:group=groups;mask=new_rows(groups,20,seed)
   assert not (set(groups[mask])&set(groups[~mask]))
   if mode=='random':
    with np.load(f'growth/{task}_20_{seed}.npz',allow_pickle=False) as z:assert np.array_equal(mask,z['new'])
   sim=similarity(tf,np.flatnonzero(~mask),np.flatnonzero(mask))
   claims[mode,seed]=(mask,len(np.unique(group)),sim)
   log(task,mode,seed,'size',mask.sum(),'nearest',round(sim,4))
 for key in KEYS:
  oracles=neural_oracles(task,key,t,g,active,held)
  for mode,seeds in DRAWS.items():
   target=OUT/f'{task}_{mode}_{key}.npz'
   if target.exists():continue
   store=[];tops=[];metadata=[];masks=[]
   for seed in seeds:
    mask,clusters,maximum=claims[mode,seed]
    local,size=restored(task,key,base,t,tf,mask,g,active)
    scores_by_name=lexical|oracles|local
    assert set(scores_by_name)==set(METHODS)
    metrics=np.stack([scores(n,scores_by_name[n],mask,g,held) for n in METHODS])
    store.append(metrics.astype('f'))
    tops.append(local['norm4'][:,:10])
    masks.append(mask)
    metadata.append(dict(task=task,index=key,scheme=mode,seed=seed,groups=clusters,nearest=maximum,**size))
    log(task,key,mode,seed,'recomputed')
   # All individual metrics are reproducible. Persist the exact compact top ten and
   # fold-specific metrics, minimizing disk via per-query averaged secondary controls.
   details=np.array(store)
   denom=np.isfinite(details).sum(axis=0)
   pooled=np.where(denom>0,np.nansum(details.astype('d'),axis=0)/np.maximum(1,denom),np.nan)
   by_seed=[]
   for s,seed in enumerate(seeds):
    for tag in np.unique(tags):
     for i,method in enumerate(METHODS):
      if method=='live' and tag!='test':continue
      panel=details[s,i][:,tags==tag]
      row=dict(task=task,index=key,scheme=mode,seed=seed,tag=tag,method=method)
      row.update({name:np.nanmean(panel[j].astype('d')) for j,name in enumerate(MEASURES)})
      by_seed.append(row)
   emit_csv(target.with_suffix('.csv'),metadata)
   emit_csv(OUT/f'{task}_{mode}_{key}_seeds.csv',by_seed)
   np.savez_compressed(target,task=task,key=key,mode=mode,seeds=seeds,tags=tags,cluster=np.r_[fields['cluster'],np.full(len(q)-held,-1)],
      names=METHODS,fields=MEASURES,top10=np.array(tops),new=np.array(masks),pooled=pooled.astype('f'),
      scores=details[:,METHODS.index('norm4')])
  del oracles
  gc.collect()
if __name__=='__main__':
 for task in sys.argv[1:] or ('nfcorpus','scifact'):run(task);gc.collect()
