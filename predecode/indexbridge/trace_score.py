"""Use equal costs to compare score components from the same frozen encoder call."""
from pathlib import Path
import numpy as np
from span_score import load,ROOT,quality
from span_inputs import POLICIES
from judge import load_corpus,PART,Judgments
from bridge import Z
from summary import save
import sys
GRID=(0.,.25,.5,1.,2.,4.)
CONVENTIONAL=('exact','raw0','raw_mid','raw_end','sym_end','mid','end')
def rank(stage,top,pool,signal,a,b):
 out=top.copy()
 order=np.argsort(-(stage+a*pool+b*signal),axis=1,kind='stable')
 out[:,:4]=np.take_along_axis(top[:,:4],order,axis=1)
 return out
def fit(g,stage,top,pool,signal):
 best=(-np.inf,0.,0.)
 for a in GRID:
  for b in GRID:
   x=rank(stage[:PART],top[:PART],pool[:PART],signal[:PART],a,b)
   grade=g.G[np.arange(PART)[:,None],x[:,:10]]
   val=((grade@g.dc)/g.ideal[:PART]).mean()
   if val>best[0]:best=(float(val),a,b)
 return best
def analyze(task,key,data):
 old='mini' if key=='e5' else 'e5';base=task+'_'+key
 inp=load(ROOT/f'{base}_candidates.npz');pack=load(ROOT/f'{base}_pack.npz');trace=load(ROOT/f'{base}_trace.npz')
 assert trace['digest']==pack['digest']
 g=Judgments(data['doc_ids'],data['qrels'])
 names=[];scores=[];rankings=[];records=[]
 for i,policy in enumerate(POLICIES):
  slots=inp['map'][i];top=inp['top100'][i];stage=inp['stage'][i]
  pool=Z(pack['scores'][slots])
  def record(name,regime,a,b,signal,obj=None,chosen=''):
   order=rank(stage,top,pool,signal,a,b)
   quality_scores=quality(g,order)[:,PART:]
   names.append('/'.join((policy,name,regime)))
   scores.append(quality_scores)
   rankings.append(order[PART:,:10])
   records.append(dict(task=task,old=old,new=key,policy=policy,feature=name,regime=regime,chosen=chosen,
                       pooled_weight=a,token_weight=b,train='' if obj is None else obj,
                       queries=quality_scores.shape[1],ndcg=quality_scores[0].mean(),recall=quality_scores[1].mean(),mrr=quality_scores[2].mean()))
  fdict={str(label):Z(trace['features'][:,j][slots]) for j,label in enumerate(trace['names'])}
  fdict['pooled']=np.zeros_like(pool)
  trained={}
  for name,signal in fdict.items():
   record(name,'fixed',1.,1. if name!='pooled' else 0.,signal)
   if name!='pooled':record(name,'only',0.,1.,signal)
   v,a,b=fit(g,stage,top,pool,signal)
   trained[name]=(v,a,b)
   record(name,'tuned',a,b,signal,v)
  winner=max(CONVENTIONAL,key=lambda f:trained[f][0])
  v,a,b=trained[winner]
  record('conventional','tuned',a,b,fdict[winner],v,winner)
 np.savez_compressed(ROOT/f'{base}_signal_ranking.npz',names=names,metrics=np.array(scores,dtype='f'),top10=np.array(rankings,dtype='u2'))
 results={n:z for n,z in zip(names,scores)}
 for lim in (64,256):
  p=Path(f'results/n{lim}')/(task+'_'+old+'_all.npz')
  if not p.exists():continue
  baseline=load(p)
  for k,v in zip(baseline['names'],baseline['metrics']):
   if k in ('update+bm','update+tuned','bm25','bm25_title','old+bm','update','old'):
    results[f'{k}/{lim}']=v.astype('d')
 pairs=[]
 for policy in POLICIES:
  for regime in ('fixed','tuned','only'):
   name=f'{policy}/delta/{regime}'
   others=[f'{policy}/{feature}/{regime}' for feature in list(CONVENTIONAL)+['conventional','pooled','last','offdiag']]
   others.extend(f'{policy}/pooled/{mode}' for mode in ('fixed','tuned'))
   others.extend([f'update+bm/{cap}' for cap in (64,256)])
   others.extend([f'update+tuned/{cap}' for cap in (64,256)])
   others.extend([f'{other}/delta/{regime}' for other in POLICIES if other!=policy])
   pairs.extend((name,s) for s in dict.fromkeys(others) if s in results)
 n=len(data['queries'])-PART
 rng=np.random.default_rng(295661+int(task=='nfcorpus'))
 draw=np.vstack([np.bincount(row,minlength=n) for row in rng.integers(0,n,(2000,n))])/n
 diffs=np.stack([results[a][0]-results[b][0] for a,b in pairs])
 ci=np.quantile(draw@diffs.T,[.025,.975],axis=0)
 comparisons=[]
 for j,(a,b) in enumerate(pairs):
  comparisons.append(dict(task=task,old=old,new=key,method=a,reference=b,queries=n,ndcg=results[a][0].mean(),
                          other=results[b][0].mean(),delta=diffs[j].mean(),lo=ci[0,j],hi=ci[1,j],
                          wins=np.count_nonzero(diffs[j]>1.e-7),losses=np.count_nonzero(diffs[j]<-1.e-7)))
 return records,comparisons
def run():
 rr=[];cc=[]
 for task in ('scifact','nfcorpus'):
  if not (ROOT/f'{task}_mini_trace.npz').exists():continue
  data,_=load_corpus(task,64)
  for key in ('mini','e5'):
   if not (ROOT/f'{task}_{key}_trace.npz').exists():continue
   rows,c=analyze(task,key,data)
   rr.extend(rows);cc.extend(c)
   print(task,key,' '.join(x['feature']+' %.5f'%x['ndcg'] for x in rows if x['policy']=='bridge' and x['regime']=='tuned'),flush=True)
 save(ROOT/'signals.csv',rr);save(ROOT/'signal_pairs.csv',cc)
if __name__=='__main__':run()
