"""Post-retirement additions to a compressed index using only public TF-IDF rows."""
import gc,time,sys,resource,json
import numpy as np
from pathlib import Path
from scipy.linalg import cho_factor,cho_solve
from dataset import canon,read_text,digest_ids
from reserve import split
from zero import Text
from bridge import unit,Z
from compression import factors,scalar
from judge import Judgments
from experiment import emit_csv
OUT=Path('growth')
SEEDS=(184701,184702,184703)
PERCENT=(20,50)
METHODS=('zero','near','mean','norm','diag','off','complete')
FIELDS=('ndcg','recall','mrr','novel')
KEYS=('mini','e5')
NOW=time.process_time()
def log(*msg):print(*msg,'CPU',round(time.process_time()-NOW,1),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
def components(inputs):
 n=len(inputs[0])
 parent=np.arange(n)
 def root(j):
  while parent[j]!=j:
   parent[j]=parent[parent[j]]
   j=parent[j]
  return j
 for side in inputs:
  seen={}
  for j,word in enumerate(side):
   if not word:continue
   previous=seen.setdefault(word,j)
   a,b=root(previous),root(j)
   if a!=b:parent[max(a,b)]=min(a,b)
 return np.array([root(i) for i in range(n)],dtype='i4')
def new_rows(groups,ratio,seed):
 ids,freq=np.unique(groups,return_counts=True)
 order=np.random.default_rng(seed).permutation(len(ids))
 counts=freq[order].cumsum()
 size=int(np.argmin(abs(counts-len(groups)*ratio/100.)))+1
 mask=np.isin(groups,ids[order[:size]])
 assert len(set(groups[mask])&set(groups[~mask]))==0
 return mask
def input_groups(task,data):
 text=read_text(Path('corpus')/f'{task}_corpus.parquet')
 bodies=[text[i][1] for i in data['doc_ids']]
 arrays=[list(map(canon,a)) for a in (data['docs'],data['titles'],bodies)]
 groups=components(arrays)
 for s in SEEDS:
  for pct in PERCENT:
   mask=new_rows(groups,pct,s)
   for arr in arrays:
    a=np.asarray(arr)
    assert not (set(a[mask])&set(a[~mask]))-{''}
 return groups
def training_rows(task,key,data,rows):
 # The compressed archive is inflated by NumPy. Only masked rows leave this function.
 path=Path('../data/index256')/f'{task}_{key}_256.npz'
 with np.load(path,allow_pickle=False) as z:
  m=json.loads(str(z['meta']))
  assert (m['dataset'],m['key'],m['max_len'])==(task,key,256)
  assert m['doc_hash']==digest_ids(data['doc_ids'])
  selected=z['docs'][rows]
 assert selected.shape==(len(rows),384)
 assert np.max(abs(np.linalg.norm(selected,axis=1)-1))<2.e-5
 return selected
def release(values):
 # All inputs are original rows. This function sees no future texts or positions.
 y=factors(values)[1]
 code=scalar(y[:,:128],4)
 assert len(code.payload)==64*len(values)+256
 return code
class LexicalFit:
 """Operators depend on texts and the old/new mask, never query rows or gold grades."""
 def __init__(self,gram,mask):
  self.old=np.flatnonzero(~mask);self.new=np.flatnonzero(mask);self.n=len(mask)
  oi=self.old;ni=self.new
  before=time.process_time()
  cross=gram[np.ix_(ni,oi)].astype('d')
  old=gram[np.ix_(oi,oi)].astype('d')
  old[np.diag_indices_from(old)]+=.1
  self.factor=cho_factor(old,lower=True,check_finite=False)
  del old
  self.r=cho_solve(self.factor,cross.T,check_finite=False).T
  s=gram[np.ix_(ni,ni)].astype('d')
  s[np.diag_indices_from(s)]+=.1
  s-=self.r@cross.T
  self.asym=float(np.max(abs(s-s.T)))
  assert self.asym<1.e-7
  self.s=(s+s.T)*.5
  assert np.min(np.diag(self.s))>.099
  self.near=np.argsort(-cross,axis=1,kind='stable')[:,:32]
  self.weights=np.take_along_axis(cross,self.near,axis=1)
  self.weights/=np.maximum(1.e-10,self.weights.sum(1,keepdims=True))
  self.elapsed=time.process_time()-before
 def complete(self,received):
  v=received.read().astype('d')
  assert v.shape==(len(self.old),128)
  start=time.process_time()
  scale=np.sum(v*cho_solve(self.factor,v,check_finite=False))/len(v)
  f=np.empty((self.n,128),dtype='d');f[self.old]=v
  f[self.new]=self.r@v
  elapsed=time.process_time()-start
  radius=np.linalg.norm(v)/np.sqrt(len(v))
  norm=f.copy();norm[self.new]=unit(f[self.new])*radius
  zero=f.copy();zero[self.new]=0
  near=f.copy()
  for i in range(0,len(self.new),256):
   sl=slice(i,i+256)
   near[self.new[sl]]=np.einsum('ij,ijk->ik',self.weights[sl],v[self.near[sl]])
  return dict(zero=zero,near=near,mean=f,norm=norm),scale,elapsed
 def outputs(self,b,options,scale):
  # No label or measured embedding of an added document is an argument.
  for key,f in options.items():
   p=(b@f)@f.T
   yield key,p
   if key!='mean':continue
   c=b[:,self.new]
   residual=scale*(c@self.s)
   diagonal=scale*(c*np.diag(self.s)[None,:])
   for name,part in [('diag',diagonal),('off',residual-diagonal),('complete',residual)]:
    z=p.copy();z[:,self.new]+=part
    yield name,z
def evaluate(t,judge,op,options,scale):
 n=len(t.b)
 results=np.zeros((len(METHODS),4,n),dtype='f')
 top=np.empty((n,10),dtype='u2')
 new=np.zeros(t.n,dtype=bool);new[op.new]=True
 total=(judge.G[:,op.new]>0).sum(1)
 for i in range(0,n,128):
  ix=slice(i,min(i+128,n))
  q=np.arange(n)[ix]
  b=Z(t.b[ix].astype('d'));direct=Z(t.b[ix])
  for name,estimated in op.outputs(b,options,scale):
   rank=judge.top(direct+Z(estimated),100)
   grades=judge.G[q[:,None],rank]
   pos=grades>0
   agreements=pos&new[rank]
   novel=np.where(total[ix]>0,agreements.sum(1)/np.maximum(total[ix],1),np.nan)
   results[METHODS.index(name),:,ix]=np.stack(((grades[:,:10]@judge.dc)/judge.ideal[ix],
                     pos.sum(1)/judge.total[ix],np.max(pos[:,:10]/np.arange(1,11),axis=1),novel))
   if name=='complete':top[ix]=rank[:,:10]
 assert np.isfinite(results[:,:3]).all()
 assert np.array_equal(np.isnan(results[:,3]),np.repeat((total==0)[None,:],len(METHODS),axis=0))
 assert np.nanmin(results)>=0 and np.nanmax(results)<=1
 return results,top,total

def run(task):
 OUT.mkdir(exist_ok=True)
 base,q,gold,meta,fields=split(task)
 judge=Judgments(base['doc_ids'],gold)
 groups=input_groups(task,base)
 t=Text(base['docs'],q,True)
 lex=t.tfidf(t.tf)
 gram=(lex@lex.T).toarray()
 assert np.max(abs(gram-gram.T))<1.e-7
 records=[]
 log(task,'grouped',len(groups),'rows',len(np.unique(groups)),'groups')
 for ratio in PERCENT:
  for seed in SEEDS:
   location=OUT/f'{task}_{ratio}_{seed}.npz'
   if location.exists():continue
   new=new_rows(groups,ratio,seed)
   op=LexicalFit(gram,new)
   top=[];results=[];detail=[]
   for key in KEYS:
    # Old-only extraction is the single neural archive operation.
    values=training_rows(task,key,base,op.old)
    code=release(values)
    del values
    options,scale,extra=op.complete(code)
    start=time.process_time()
    scores,rank,novel=evaluate(t,judge,op,options,scale)
    elapsed=time.process_time()-start
    radius=lambda x:np.linalg.norm(x)/np.sqrt(len(x))
    detail.append([len(code.payload),op.s.nbytes,op.elapsed,extra,elapsed,scale,op.asym,
                   radius(options['mean'][op.old]),radius(options['mean'][op.new])])
    results.append(scores);top.append(rank)
    del options,code
    log(task,key,ratio,seed,'n',new.sum(),'novel questions',np.count_nonzero(novel))
   np.savez_compressed(location,task=task,seed=seed,ratio=ratio,keys=KEYS,new=new,groups=groups,
     methods=METHODS,fields=FIELDS,metrics=np.array(results),ranks=np.array(top),novel=novel,
     detail=detail,parameters=('bytes','S_bytes','prepare_cpu','complete_cpu','eval_cpu','tau2','asym','original_rms','predicted_rms'))
   del op,results,top
   gc.collect()
if __name__=='__main__':
 for dataset in sys.argv[1:] or ('nfcorpus','scifact'):run(dataset)
