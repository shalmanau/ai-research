"""One-step posterior effects on pairs among the same 32 positions."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from bridge import QueryPrior,bm25
from judge import PART,Judgments,load_corpus
from online import Service,Refresh,select_candidate
from summary import save
import time,sys

def acquisition(score,paid,X,C):
 order=np.argsort(-score,kind='stable')
 ids=order[:32]
 if paid[ids].all():return int(order[~paid[order]][0]),0.
 d=np.zeros(len(ids));d[:10]=1./np.log2(2+np.arange(10))
 K=((X[ids]@C)@X[ids].T+np.eye(len(ids)))*.25
 K[paid[ids],:]=0.;K[:,paid[ids]]=0.
 G=K/np.sqrt(np.maximum(np.diag(K)[None,:],1.e-12))
 j,k=np.triu_indices(len(ids),1)
 pick=d[j]!=d[k];j=j[pick];k=k[pick]
 denom=abs(G[j]-G[k])
 gap=abs(score[ids[j]]-score[ids[k]])
 probability=ndtr(-np.divide(gap[:,None],denom,out=np.full_like(denom,np.inf),where=denom>0))
 gain=abs(d[j]-d[k])@probability
 gain[paid[ids]]=-np.inf
 best=int(np.argmax(gain))
 return int(ids[best]),float(gain[best])

def trial(old,new,queries,bm,truth):
 p=QueryPrior(old,bm);n=len(old);m0,m1=int(np.ceil(n*.02)),int(np.ceil(n*.10))
 stream=np.random.default_rng(917381).permutation(len(queries))
 order=np.random.default_rng(444091).permutation(n)
 engine=Refresh('joint',Service(new),order,m0,m1,p.X)
 scores=np.zeros(bm.shape,dtype='f')
 trace=[];max_error=0.
 for pos,ix in enumerate(stream):
  q=queries[ix].astype('d')
  b=p.b[ix].astype('d');z0=p.z0[1.][ix]
  result=engine.rank(q,b,z0)
  target=m0+(pos+1)*(m1-m0)//len(queries)
  while engine.count<target:
   i,u=acquisition(result,engine.owned,engine.X,engine.C)
   j,h=select_candidate(result,b,engine.owned,'risk',engine.X,engine.C)
   trace.append([pos,ix,i,j,u,h])
   before=result
   # Compare the exact rank-one shift near the top and at the selected coordinate.
   sample=np.r_[np.argsort(-result,kind='stable')[:32],i]
   if len(trace)%15==1:
    v=engine.C@engine.X[i]
    coeff=(engine.X[sample]@v+(sample==i))/(1.+engine.X[i]@v)
    coeff[engine.owned[sample]]=0.
   engine.pay(i)
   result=engine.rank(q,b,z0)
   if len(trace)%15==1:
    move=coeff*(result[i]-before[i])
    err=float(max(abs(result[sample]-before[sample]-move)))
    assert err<1.e-8
    max_error=max(max_error,err)
  engine.spent.append(engine.count)
  scores[ix]=result
 assert len(trace)==m1-m0
 record=engine.finish()
 metrics,top=truth.test(np.pad(scores,((PART,0),(0,0))))
 return dict(metrics=metrics.astype('f'),top10=top.astype('u2'),arrival=stream,choices=np.asarray(trace),
             ids=record['ids'],spent=record['spent'],max_error=max_error)
def run(tasks,limit):
 folder=Path('online')/str(limit)
 for task in tasks:
  data,bank=load_corpus(task,limit)
  judge=Judgments(data['doc_ids'],data['qrels'])
  bm=bm25(data['docs'],data['queries'])[PART:]
  for old,new in (('mini','e5'),('e5','mini')):
   path=folder/f'{task}_{old}_joint.npz'
   if path.exists():continue
   record=trial(bank[old]['docs'],bank[new]['docs'],bank[new]['queries'][PART:],bm,judge)
   choices=record['choices']
   print(task,old,'nDCG',record['metrics'][0].mean(),'different purchases',int(sum(choices[:,2]!=choices[:,3])),
         'of',len(choices),'shift error',record['max_error'],'CPU',round(time.process_time(),2),flush=True)
   np.savez_compressed(path,**record)
if __name__=='__main__':run(sys.argv[2:] or ['scifact','nfcorpus'],int(sys.argv[1]))
