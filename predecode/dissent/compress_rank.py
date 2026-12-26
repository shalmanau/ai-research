"""Recover a variance-filtered or random subset without the original ranking order."""
from compress_moment import fit,penalty,diagonal,decomposition,OUT as PREV
from compress_local import Partial,D,Path,np,time,c,train_case,select,rank_cost,mean_cost,target_data,Reconstruct,classify,train_head,ARCH,LANGS,WIDTHS
from channel_moment import moment
OUT=Path('results/compression_rank')
OUT.mkdir(exist_ok=True,parents=True)
def estimate(S,T,uniform):
 a,K,_=decomposition(S);b,H,_=decomposition(T)
 score=(list(c.channels(K)),[c.standardize(y) for y in c.channels(H)])
 solver=Partial(K,H)
 def ranks(X,v):return np.argsort(np.argsort(-(X.diagonal()-v**2),kind='stable'))
 r=ranks(S,a)
 t=ranks(T,b)*(D/len(b) if uniform else 1.)
 prior=(-.5*((r[:,None]-t[None,:])/(.2*D))**2).astype('f')
 out=dict(estimate_source=r,estimate_target=t)
 scores=[]
 for label,sign in [('plus',1),('minus',-1)]:
  pi,zero=solver.infer('mean_mid',penalty(a,sign*b)+prior)
  scores.append(fit(score,pi))
  out[label]=pi;out[label+'_zero']=zero
 label='plus' if scores[0]>=scores[1] else 'minus'
 out.update(fit=np.asarray(scores),bidirectional=out[label],bidirectional_zero=out[label+'_zero'])
 return out
def one(e,l,j,k,random):
 label='random' if random else 'top'
 path=OUT/f'{l}_{k}_{label}.npz'
 if path.exists():return
 start=time.process_time()
 X,Y=train_case(e,l)
 with np.load(PREV/'source.npz') as src:S=src['S']
 assert np.array_equal(S,moment(X))
 V=select(Y)[:k]
 rng=np.random.default_rng(851101+1000*j+k+100000*random)
 if random:actual=rng.permutation(D)[:k]
 else:actual=rng.permutation(V)
 Z=Y[:,actual].copy()
 table=moment(Z)
 out=estimate(S,table,random)
 if not random:
  F=Y[:,V].copy()
  solver=Partial(c.corr(X),c.corr(F))
  p,q=solver.infer('mean_mid',mean_cost(X,F)+rank_cost(select(X),k))
  # Restore the same presentation order as the other experiment.
  row=np.full(D,-1,int);row[V]=np.arange(k)
  assert np.array_equal(V[row[actual]],actual)
  out.update(true_means_ranks=p[row[actual]],true_means_ranks_zero=q[row[actual]])
  with np.load(PREV/f'{l}_{k}.npz') as prev:
   assert np.array_equal(prev['actual'],V)
   assert np.array_equal(prev['target'][np.ix_(row[actual],row[actual])],table)
 test,ids,gold,original=target_data(e,l)
 out.update(oracle=actual,training=e['en_dose_ids'],local=e[l+'_train_ids'],test=ids,target=table)
 cache={}
 for m in ['oracle','bidirectional']+([] if random else ['true_means_ranks']):
  pi=out[m];key=tuple(pi)
  if key not in cache:
   x=Reconstruct(X,pi).complete(test[:,actual].copy())
   cache[key]=classify(x,X,train_head()[0])
  out['pred_'+m]=cache[key]
 np.savez_compressed(path,**out)
 print(l,k,label,round(time.process_time()-start,1),{m:int(sum(out[m]==actual)) for m in out if m in ['bidirectional','bidirectional_zero','true_means_ranks','true_means_ranks_zero']},flush=True)
if __name__=='__main__':
 with np.load(ARCH) as e:
  for j,l in enumerate(LANGS):
   for k in WIDTHS:one(e,l,j,k,False)
   one(e,l,j,192,True)
