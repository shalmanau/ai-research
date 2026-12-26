"""English-only selection of one compressed interface, transferred unchanged."""
from compress_dev import *
from scipy.linalg import qr,eigh
import csv
from collections import defaultdict
SCHEMAS=('first','random','variance','qr','variance_greedy','label_greedy','pca')
CANDIDATES=SCHEMAS[2:-1]
SIZES=(32,64,96,128,192,256,320)
MODES=('conditional','mean','refit')
DIR=Path('results/compression')
DIR.mkdir(exist_ok=True,parents=True)
ARCH=Path('../data/e5/massive_e5.npz')
def det_labels(ids,names,split):
 y=[]
 for t,classes in zip(TASKS,names):
  true=label_rows('en',t,split)
  keys={tag:i for i,tag in enumerate(classes)}
  y.append(np.asarray([keys[true[i]] for i in ids],dtype='int16'))
 return np.stack(y)
def encode(y,names):
 return np.hstack([np.eye(len(c),dtype='float32')[s] for c,s in zip(names,y)])
def centered(X):
 return X-X.mean(0)
def covariance(X):
 A=centered(X.astype('d'))
 return A.T@A/len(X)
def greedy(X,Y):
 # At each step, the joint Schur complement updates all remaining
 # feature-target and feature-feature covariances.
 d=X.shape[1];G=covariance(np.column_stack([X,Y]))
 G[np.arange(d),np.arange(d)]+=.1*np.trace(G[:d,:d])/d
 order=[]
 for j in range(d):
  V=G[:d,d:]
  scores=np.sum(V*V,axis=1)/np.diag(G)[:d].clip(min=1e-25)
  scores[order]=-np.inf
  q=int(scores.argmax());order.append(q)
  if j+1<d:
   g=G[q]
   assert g[q]>0
   G-=np.outer(g,g)/g[q]
 return np.asarray(order)
def orders(X,Y):
 C=covariance(X)
 return dict(first=np.arange(D),random=np.random.default_rng(138).permutation(D),
  variance=select(X),qr=qr(centered(X.astype('d')),mode='r',pivoting=True)[1],
  variance_greedy=greedy(X,X),label_greedy=greedy(X,Y),pca=eigh(C)[1][:,::-1].astype('f'))
class Reconstruct:
 def __init__(self,X,channels):
  self.mu=X.mean(0);self.idx=channels
  self.missing=np.setdiff1d(np.arange(D),channels)
  assert len(channels)+len(self.missing)==D
  assert np.array_equal(np.sort(np.r_[channels,self.missing]),np.arange(D))
  C=covariance(X)
  a=C[np.ix_(channels,channels)]
  a[np.diag_indices(len(a))]+=.1*np.trace(C)/D
  self.fit=solve(a,C[np.ix_(channels,self.missing)],assume_a='pos').astype('f')
 def complete(self,Z,mode='conditional'):
  assert mode in ('conditional','mean') and Z.shape[1]==len(self.idx)
  out=np.broadcast_to(self.mu,(len(Z),D)).copy()
  out[:,self.idx]=Z
  if mode=='conditional':
   out[:,self.missing]+=(Z-self.mu[self.idx])@self.fit
  return c.normalize(out)
class Schema:
 def __init__(self,X,Y,order,width):
  self.X=X;self.mu=X.mean(0);self.W=train_head()[0]
  self.pca=order.ndim==2
  if self.pca:self.V=order[:,:width].copy()
  else:
   self.idx=order[:width].copy();self.reconstruct=Reconstruct(X,self.idx)
  self.reduced=c.normalize(self.cut(X))
  self.weight=solve(kernel(self.reduced@self.reduced.T)+.1*np.eye(len(X),dtype='f'),Y,assume_a='pos')
 def cut(self,Z):
  if self.pca:return (Z-self.mu)@self.V
  return Z[:,self.idx].copy()
 def predict(self,T):
  Z=self.cut(T);result={}
  if self.pca:
   R=c.normalize(self.mu+Z@self.V.T)
   result['conditional']=classify(R,self.X,self.W)
  else:
   assert np.array_equal(Z,T[:,self.idx])
   for m in MODES[:2]:result[m]=classify(self.reconstruct.complete(Z,m),self.X,self.W)
  result['refit']=classify(c.normalize(Z),self.reduced,self.weight)
  return result
def load_training(e):
 X=e['en_dose'];j=e['en_dose_ids']
 V=e['en_validation'];ids=e['en_validation_ids']
 assert X.shape==(1536,D) and V.shape==(2033,D) and not set(j)&set(ids)
 W,names=train_head()
 y=det_labels(j,names,'train');Y=encode(y,names)
 q=det_labels(ids,names,'validation')
 return X,Y,V,q
def learn(e):
 X,Y,V,gold=load_training(e)
 orderset=orders(X,Y)
 assert tuple(orderset.keys())==SCHEMAS
 for tag,O in orderset.items():
  if tag=='pca':assert np.allclose(O.T@O,np.eye(D),atol=2e-6)
  else:assert np.array_equal(np.sort(O),np.arange(D))
 record=dict(**orderset,training=e['en_dose_ids'],validation=e['en_validation_ids'],gold=gold,original=classify(V,X,train_head()[0]))
 fits=[];choices=[]
 for k in SIZES:
  scores={}
  for tag,O in orderset.items():
   net=Schema(X,Y,O,k)
   for mode,p in net.predict(V).items():
    record[f'pred_{tag}_{k}_{mode}']=p
    counts=(p==gold).sum(1)
    scores[tag,mode]=int(sum(counts))
    fits.append(dict(order=tag,width=k,mode=mode,n=len(V),scenario=int(counts[0]),intent=int(counts[1]),score=scores[tag,mode]/(2*len(V))))
  for mode in MODES:
   choice=max(CANDIDATES,key=lambda z:scores[z,mode])
   choices.append(dict(width=k,mode=mode,order=choice,correct=scores[choice,mode],n=2*len(V)))
   print('chosen on English validation',choices[-1],flush=True)
 np.savez_compressed(DIR/'english.npz',**record)
 dump('compress_validation',fits);dump('compress_choice',choices)
def chosen():
 path=Path('results/compress_choice.csv')
 rows=list(csv.DictReader(path.open()))
 assert len(rows)==len(SIZES)*len(MODES)
 m={(int(r['width']),r['mode']):r['order'] for r in rows}
 assert set(m.values())<=set(CANDIDATES)
 return m
def target_data(e,l):
 with np.load(DEST/(l+'_full.npz')) as orig:
  test=e[l+'_test_ids'];T=e[l+'_test']
  assert np.array_equal(orig['test'],test)
  assert np.array_equal(orig['training'],e['en_dose_ids'])
  assert not set(test)&set(e['en_validation_ids'])
  return T,test,orig['gold'],orig['original']
def filename(k,tag):return DIR/(f'common_{k}_{tag}.npz')
def evaluate(e,widths=SIZES):
 X,Y,V,q=load_training(e)
 with np.load(DIR/'english.npz') as raw:en=dict(raw)
 assert np.array_equal(en['training'],e['en_dose_ids']) and np.array_equal(q,en['gold'])
 targets={l:target_data(e,l) for l in LANGS}
 for k in widths:
  for tag in SCHEMAS:
   p=filename(k,tag)
   if p.exists():continue
   start=time.process_time()
   net=Schema(X,Y,en[tag],k)
   for m,pr in net.predict(V).items():assert np.array_equal(pr,en[f'pred_{tag}_{k}_{m}'])
   archive=dict(training=en['training'],languages=np.asarray(LANGS))
   for j,l in enumerate(LANGS):
    T,test,gold,original=targets[l]
    if j==0:archive.update(test=test,gold=gold)
    else:assert np.array_equal(test,archive['test']) and np.array_equal(gold,archive['gold'])
    predictions=net.predict(T)
    for code,z in {'original':original,**predictions}.items():
     if j==0:archive[code]=[]
     archive[code].append(z)
   np.savez_compressed(p,**archive)
   print(tag,k,round(time.process_time()-start,1),[round(100*np.mean(np.asarray(archive[m])==archive['gold']),2) for m in predictions],flush=True)
def aggregate():
 choices=chosen()
 rows=[];stats=[];indices=defaultdict(list)
 for k in SIZES:
  for tag in SCHEMAS:
   f=filename(k,tag)
   if not f.exists():continue
   with np.load(f) as z:
    assert list(z['languages'])==LANGS
    before=z['original']==z['gold']
    for mode in MODES:
     if mode not in z:
      assert tag=='pca' and mode=='mean';continue
     pred=z[mode];ok=pred==z['gold'];same=pred==z['original']
     assert pred.shape==(len(LANGS),2,2974)
     for t,name in enumerate(TASKS):
      keys=[tag]+(['chosen'] if choices[k,mode]==tag else [])
      for method in keys:
       for j,l in enumerate(LANGS):
        rows.append(dict(language=l,width=k,task=name,method=method,mode=mode,order=tag,n=2974,correct=int(ok[j,t].sum()),original_correct=int(before[j,t].sum()),same_original=int(same[j,t].sum())))
       for group,langs in [('all16',LANGS),('held14',HELD_LANGS),('dev2',DEV_LANGS)]:
        ix=[LANGS.index(l) for l in langs]
        scores=ok[ix,t];base=before[ix,t];eq=same[ix,t]
        diff=scores.astype('f')-base.astype('f')
        entry=dict(group=group,width=k,task=name,method=method,mode=mode,order=tag,languages=len(ix),n=scores.size,correct=int(scores.sum()),original_correct=int(base.sum()),same_original=int(eq.sum()),accuracy=scores.mean(),base=base.mean(),agreement=eq.mean(),delta=scores.mean()-base.mean(),language_wins=int((diff.sum(1)>0).sum()),language_losses=int((diff.sum(1)<0).sum()))
        stats.append(entry)
        indices[group].append((entry,diff.mean(0)))
 weights=draws(2974)
 for group,values in indices.items():
  for i in range(0,len(values),96):
   b=values[i:i+96]
   lo,hi=np.quantile(weights@np.stack([v for _,v in b]).T,[.025,.975],axis=0)
   for j,(r,_) in enumerate(b):r.update(low=lo[j],high=hi[j])
 dump('compress_shared_rows',rows);dump('compress_shared_summary',stats)
 for mode in MODES:
  print('All 16',mode,flush=True)
  for tag in SCHEMAS+('chosen',):
   scores=[(r['width'],r['task'],r['accuracy']) for r in stats if r['method']==tag and r['mode']==mode and r['group']=='all16']
   if not scores:continue
   print(tag,[(k,[round(a*100,2) for m,t,a in scores if m==k]) for k in SIZES if any(n==k for n,_,_ in scores)],flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['learn','evaluate','aggregate']
 if 'learn' in flags:
  with np.load(ARCH) as e:learn(e)
 if 'evaluate' in flags:
  sizes=[int(x) for x in flags if x.isdigit()]
  with np.load(ARCH) as e:evaluate(e,sizes or SIZES)
 if 'aggregate' in flags:aggregate()
