"""Partial matching with an uncentered moment instead of a correlation matrix."""
from channel_moment import moment,decomposition,penalty,diagonal
from compress_local import PARTIAL,Partial,WIDTHS,LANGS,D,Reconstruct,rank_cost
from compress_shared import train_head,train_case,select,classify,c,ARCH
from pathlib import Path
import numpy as np
import time,sys
OUT=Path('results/compression_moment')
OUT.mkdir(exist_ok=True,parents=True)
def fit(bank,pi):
 # Compare the selected k×k block at each scale to the local block.
 return float(np.mean([np.sum(c.standardize(x[np.ix_(pi,pi)])*y,dtype='d')/len(pi) for x,y in zip(bank[0],bank[1])]))
def infer(S,T):
 a,K,_=decomposition(S);b,H,_=decomposition(T)
 solver=Partial(K,H)
 bank=(list(c.channels(K)),[c.standardize(t) for t in c.channels(H)])
 order=np.argsort(-(S.diagonal()-a**2),kind='stable')
 maps={};diagnostics={}
 for label,extra in [('peak',0.),('peak_rank',rank_cost(order,len(b)))]:
  scores=[]
  for tag,sign in [('plus',1),('minus',-1)]:
   pi=solver.infer('mean_mid',penalty(a,sign*b)+extra)[0]
   maps[label+'_'+tag]=pi
   scores.append(fit(bank,pi))
  diagnostics[label+'_fit']=np.asarray(scores)
  choose='plus' if scores[0]>=scores[1] else 'minus'
  maps[label]=maps[label+'_'+choose]
 maps['deflated']=solver.infer('mid')[0]
 maps['uncentered']=Partial(diagonal(S),diagonal(T)).infer('mid')[0]
 return maps,diagnostics
def run():
 with np.load(ARCH) as e:
  X=e['en_dose'];W=train_head()[0]
  S=moment(X)
  np.savez_compressed(OUT/'source.npz',S=S,training=e['en_dose_ids'])
  for l in LANGS:
   _,Y=train_case(e,l)
   T=e[l+'_test']
   for k in WIDTHS:
    path=OUT/f'{l}_{k}.npz'
    if path.exists():continue
    start=time.process_time()
    actual=select(Y)[:k]
    target=moment(Y[:,actual].copy())
    maps,diag=infer(S,target)
    # Enter the scoring stage only after receiving predictions.
    with np.load(PARTIAL/path.name) as f:ref=dict(f)
    for old,data in [('training',e['en_dose_ids']),('local',e[l+'_train_ids']),('test',e[l+'_test_ids']),('actual',actual)]:
     assert np.array_equal(ref[old],data)
    record=dict(target=target,actual=actual,training=ref['training'],local=ref['local'],test=ref['test'],**diag)
    hits={}
    for m,pi in maps.items():
     record['map_'+m]=pi.astype('int16');hits[m]=int((pi==actual).sum())
    cache={tuple(ref['map_'+m]):ref['pred_'+m] for m in ['graph','mean_graph','rank_graph','rank','oracle']}
    obs=T[:,actual].copy()
    for m in ('peak','peak_rank','deflated'):
     pi=maps[m];key=tuple(pi)
     if key not in cache:
      x=Reconstruct(X,pi).complete(obs)
      cache[key]=classify(x,X,W)
     record['pred_'+m]=cache[key]
    np.savez_compressed(path,**record)
    print(l,k,round(time.process_time()-start,1),hits,flush=True)
if __name__=='__main__':run()
