"""Independent prefix checks and paired outcomes for the sequential migration experiments."""
import csv,sys,time
from pathlib import Path
import numpy as np
from bridge import bm25
from judge import PART,load_corpus
from summary import save
from online import MODES

def standardize(v):
 return (v-v.mean())/max(v.std(),1.e-7)
def compare(task,limit,bank,data,bm,old):
 new='mini' if old=='e5' else 'e5'
 folder=Path('online')/str(limit)
 stem=task+'_'+old
 with np.load(folder/(stem+'.npz')) as z:r=dict(z)
 joint=folder/(stem+'_joint.npz')
 choices=None
 if joint.exists():
  with np.load(joint) as z:
   assert float(z['max_error'])<1.e-8 and np.array_equal(z['arrival'],r['arrival'])
   choices=z['choices'];r.update({'joint_'+a:v for a,v in z.items()})
 n=len(data['docs']);q=len(data['query_ids'])-PART
 m0=int(r['m0']);m1=int(r['m1'])
 assert (m0,m1)==(int(np.ceil(n*.02)),int(np.ceil(n*.10)))
 order=np.random.default_rng(444091).permutation(n)
 arrival=np.random.default_rng(917381).permutation(q)
 assert np.array_equal(r['arrival'],arrival)
 ids=order[:m0]
 assert np.array_equal(r['seed'],ids)
 selected=np.linspace(0,q-1,5,dtype=int)
 where={v:i for i,v in enumerate(data['doc_ids'])}
 gain=np.zeros((q,n),dtype='i2');ideal=np.empty(q)
 for i,pairs in enumerate(data['qrels'][PART:]):
  for key,val in pairs.items():gain[i,where[key]]=val
  vals=sorted(pairs.values(),reverse=True)[:10]
  ideal[i]=np.sum(np.asarray(vals)/np.log2(2+np.arange(len(vals))))
 X=bank[old]['docs'].astype('d')
 X-=X.mean(0)
 X/=np.sqrt(np.mean(np.sum(X**2,axis=1)))
 W=X-X[ids].mean(0)
 Y=bank[new]['docs'].astype('d');Q=bank[new]['queries'][PART:].astype('d')
 d=X.shape[1];rho=m0/d
 baseline=np.vstack([standardize(v.astype('d')) for v in bm])
 prior=np.linalg.solve(X.T@X+(n/d)*np.eye(d),X.T@baseline[arrival[selected]].T)
 modes=list(MODES)+(['joint'] if choices is not None else [])
 check_count=0;worst=0.
 for mode in modes:
  paid=r[mode+'_ids'];spent=r[mode+'_spent']
  expected=np.full(q,m1) if mode=='upfront' else m0+np.arange(1,q+1)*(m1-m0)//q
  assert np.array_equal(expected,spent)
  assert len(set(paid))==len(paid)==m1
  assert np.array_equal(paid[:m0],ids)
  if mode in ('upfront','random'):assert np.array_equal(paid,order[:m1])
  if mode!='upfront':
   trace=choices if mode=='joint' else r[mode+'_trace']
   assert np.array_equal(trace[:,2],paid[m0:])
   assert np.array_equal(trace[:,0],np.repeat(np.arange(q),np.diff(np.r_[m0,spent])))
   assert np.array_equal(trace[:,1],arrival[trace[:,0].astype(int)])
  for ridx,pos in enumerate(selected):
   ix=arrival[pos]
   a=paid[:spent[pos]]
   t=Y[a]@Q[ix]
   s=(t-t[:m0].mean())/max(t[:m0].std(),1.e-7)
   b=baseline[ix]
   if mode=='no_old':
    v=b[ids]-b[ids].mean()
    z=(b-b[ids].mean())*((v@s[:m0])/max(1.e-8,v@v))
   else:
    # Fit from scratch on this chronological prefix, without dynamic inverse maintenance.
    u=W[a]
    latent=np.linalg.solve(u.T@u+rho*np.eye(d),u.T@s+rho*prior[:,ridx])
    z=W@latent
   z[a]=s
   scores=b+z
   saved=r[mode+'_top10'][ix]
   maxloss=float(abs(scores[saved]-np.sort(scores)[-1:-11:-1]).max())
   assert maxloss<3.e-4
   worst=max(worst,maxloss);check_count+=1
 methods=modes+['bm','pre','full_seed','full']
 for name in methods:
  z=r[name+'_top10'];m=r[name+'_metrics']
  assert z.shape==(q,10) and m.shape==(3,q) and z.min()>=0 and z.max()<n
  grades=gain[np.arange(q)[:,None],z]
  ndcg=np.sum(grades/np.log2(2+np.arange(10)),1)/ideal
  assert np.allclose(ndcg,m[0],rtol=0,atol=2.e-6)
  mrr=np.max((grades>0)/(1+np.arange(10)),1)
  assert np.allclose(mrr,m[2],rtol=0,atol=2.e-6)
 rng=np.random.default_rng(943861+(task=='nfcorpus'))
 draw=rng.integers(q,size=(2000,q))
 outcomes=[];effects=[]
 base=dict(task=task,old=old,queries=q,documents=n)
 for name in methods:
  metrics=r[name+'_metrics'].astype('d')
  size=n if name in ('full','full_seed') else (0 if name=='bm' else m1)
  outcomes.append(dict(**base,mode=name,updated=size,ndcg=metrics[0].mean(),recall=metrics[1].mean(),mrr=metrics[2].mean()))
 for name in ['risk']+(['joint'] if choices is not None else []):
  for target in methods:
   if name==target or (name=='joint' and target=='pre'):continue
   diff=r[name+'_metrics'][0].astype('d')-r[target+'_metrics'][0].astype('d')
   ci=np.quantile(diff[draw].mean(1),[.025,.975])
   effects.append(dict(**base,mode=name,target=target,mean=diff.mean(),lo=ci[0],hi=ci[1],
                       wins=int(sum(diff>1.e-6)),ties=int(sum(abs(diff)<=1.e-6)),losses=int(sum(diff< -1.e-6))))
 note=dict(**base,checked=check_count,max_error=worst,
           changed_if_diagonal='' if choices is None else int(sum(choices[:,2]!=choices[:,3])),
           dynamic_purchases=m1-m0)
 print(note,'CPU',round(time.process_time(),2),flush=True)
 return outcomes,effects,note
def run(tasks,limit):
 folder=Path('online')/str(limit);a=[];b=[];c=[]
 for task in tasks:
  data,bank=load_corpus(task,limit)
  bm=bm25(data['docs'],data['queries'])[PART:]
  for old in ('mini','e5'):
   out,delta,note=compare(task,limit,bank,data,bm,old)
   a.extend(out);b.extend(delta);c.append(note)
 save(folder/'summary.csv',a);save(folder/'pairs.csv',b);save(folder/'checks.csv',c)
if __name__=='__main__':run(sys.argv[2:] or ['scifact','nfcorpus'],int(sys.argv[1]))
