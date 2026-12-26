"""Partial channel identities and one-vector controls on low-information E5 calibration."""
from channels import *
from channel_edge_eval import EVAL
from channel_select import single
OUT=Path('results/channel_anchor');OUT.mkdir(exist_ok=True,parents=True)
SIZES=(1,2,4,8,16,32)
REGIMES=('small','noise')
def mid(K):
 return list(c.channels(K))[1]
def zscore(z):
 return ((z-z.mean())/z.std().clip(min=1e-8)).clip(-4,4).astype('f')
class Solver:
 def __init__(self,K,H):
  a,b=mid(K),mid(H)
  self.A=c.standardize(a);self.B=c.standardize(b)
  self.v=c.seeds([a],[b])[0]
 def pinned(self,src,dst):
  A,B,v=self.A,self.B,self.v
  assert len(src)==len(dst)==len(set(src))==len(set(dst))
  ii=np.setdiff1d(np.arange(D),src);jj=np.setdiff1d(np.arange(D),dst)
  free=np.ix_(ii,jj)
  P=np.zeros_like(A);P[src,dst]=1
  P[free]=c.sink(v[free])
  for i in range(20):
   u=c.normscore(A@P@B.T)
   P[free]=c.sink((u[free]+.42*v[free])*min(4,2+i*.5))
  pi=np.empty(D,'int64');pi[src]=dst;pi[ii]=jj[c.mapping(P[free])]
  return pi
 def prior(self,L):
  A,B,v=self.A,self.B,self.v
  P=c.sink(v+L)
  for i in range(20):
   u=c.normscore(A@P@B.T)
   P=c.sink((u+.42*v)*min(4,2+i*.5)+L)
  return c.mapping(P)
def vector_maps(solver,X,U,j):
 x=X.mean(0);y=U.mean(0)
 rng=np.random.default_rng(90217+41*j)
 for tag,u,v in [('mean',x,y),('std',X.std(0),U.std(0)),('scrambled',x,rng.permutation(y))]:
  L=-2*(zscore(u)[:,None]-zscore(v)[None,:])**2
  yield tag+'_prior',solver.prior(L)
 L=-2*((x[:,None]>0)!=(y[None,:]>0)).astype('f')
 yield 'sign_prior',solver.prior(L)
def run(raw,l,r):
 path=OUT/(l+'_'+r+'.npz')
 if path.exists():return
 start=time.process_time()
 X,U,ids,cal,perm,meta=matching_inputs(raw,l,r)
 solver=Solver(c.corr(X),c.corr(U))
 j=LANGS.index(l)
 # Marginal-augmented solvers never get the permutation or true anchors.
 maps=dict(vector_maps(solver,X,U,j))
 src=np.random.default_rng(17009+31*j).permutation(D)[:max(SIZES)]
 dst=np.argsort(perm)[src]
 for k in SIZES:maps['known_'+str(k)]=solver.pinned(src[:k],dst[:k])
 # All matching complete. Load the held-out decisions, labels and embeddings.
 with np.load(DEST/path.name) as f:z=dict(f)
 for k,q in [('training',ids),('calibration',cal),('permutation',perm)]:assert np.array_equal(q,z[k])
 if l=='de':
  assert np.array_equal(solver.pinned(np.array([],int),np.array([],int)),z['map_mid'])
  assert np.array_equal(solver.prior(np.zeros((D,D),'f')),z['map_mid'])
 data={k:z[k] for k in ('training','calibration','test','gold','original','permutation')}
 data.update(known_source=src,known_target=dst)
 W=train_head()[0];T=raw[l+'_test']
 memo={tuple(np.arange(D)):z['original'],tuple(perm):z['pred_broken']}
 counts={}
 for m,pi in maps.items():
  actual=perm[pi];key=tuple(actual)
  assert np.array_equal(np.sort(actual),np.arange(D))
  counts[m]=int(sum(actual==np.arange(D)))
  if key not in memo:memo[key]=classify(T[:,actual].copy(),X,W)
  data['map_'+m]=pi.astype('int16');data['pred_'+m]=memo[key]
 np.savez_compressed(path,**data)
 print(l,r,round(time.process_time()-start,1),counts,flush=True)
def aggregate():
 total=[];grouped=[];truth={}
 for r in REGIMES:
  rows=[]
  for l in LANGS:
   name=l+'_'+r+'.npz'
   with np.load(OUT/name) as f:z=dict(f)
   for root,selected in [(DEST,['mid','coarse','fine','marginal_dense','connected','broken']),(EVAL,['mean','mean_and_std'])]:
    with np.load(root/name) as f:
     for field in ('training','calibration','test','permutation','gold','original'):assert np.array_equal(z[field],f[field])
     for key in selected:
      z['map_'+key]=f['map_'+key];z['pred_'+key]=f['pred_'+key]
   perm=z['permutation']
   for key in sorted(k[4:] for k in z if k.startswith('map_')):
    k=int(key.split('_')[1]) if key.startswith('known_') else 0
    pi=z['map_'+key]
    assert np.array_equal(np.sort(pi),np.arange(D))
    assert np.array_equal(pi[z['known_source'][:k]],z['known_target'][:k])
    hit=int(np.sum(perm[pi]==np.arange(D)))
    for i,t in enumerate(TASKS):
     p=z['pred_'+key][i];y=z['gold'][i];eq=p==z['original'][i];correct=p==y
     if hit==D:assert eq.all()
     truth[r,l,key,t]=correct.astype('f')
     rows.append(dict(language=l,condition=r,method=key,task=t,n_known=k,correct_channels=hit,channels=D,unknown_hits=hit-k,unknown_n=D-k,n=len(p),correct=int(sum(correct)),equal_original=int(sum(eq))))
  total.extend(rows)
  for t in TASKS:
   line={}
   for m in sorted(set(x['method'] for x in rows)):
    g=[x for x in rows if x['task']==t and x['method']==m]
    assert len(g)==len(LANGS)
    rec=dict(condition=r,task=t,method=m,languages=len(g),n_known=g[0]['n_known'],perfect_languages=sum(x['correct_channels']==D for x in g))
    for k in ('channels','correct_channels','unknown_n','unknown_hits','n','correct','equal_original'):rec[k]=sum(x[k] for x in g)
    rec.update(channel_fraction=rec['correct_channels']/rec['channels'],unknown_fraction=rec['unknown_hits']/rec['unknown_n'],score=rec['correct']/rec['n'],agreement=rec['equal_original']/rec['n'])
    line[m]=(round(100*rec['unknown_fraction'],2),round(100*rec['score'],2))
    grouped.append(rec)
   print(r,t,line,flush=True)
 dump('channel_anchor_rows',total);dump('channel_anchor_summary',grouped)
 w=draws(2974);ci=[]
 for r in REGIMES:
  for t in TASKS:
   for m in ['mean_prior','std_prior','sign_prior']+['known_'+str(k) for k in SIZES]:
    for base in (['mid','mean','scrambled_prior'] if m=='mean_prior' else ['mid']):
     d=np.stack([truth[r,l,m,t]-truth[r,l,base,t] for l in LANGS])
     lo,hi=np.quantile(w@d.mean(0),[.025,.975])
     ci.append(dict(condition=r,task=t,method=m,control=base,delta=d.mean(dtype='d'),low=lo,high=hi,lang_wins=(d.sum(1)>0).sum(),lang_losses=(d.sum(1)<0).sum(),draws=len(w)))
 dump('channel_anchor_ci',ci)
if __name__=='__main__':
 if 'aggregate' not in sys.argv:
  with np.load('../data/e5/massive_e5.npz') as data:
   for r in REGIMES:
    for l in LANGS:run(data,l,r)
 aggregate()
