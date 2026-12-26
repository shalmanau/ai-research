"""Recompute the spectral-map test decisions and audit repeated texts.

Run after channel_null.py and channel_swap.py. No map solver, test embeddings,
permutations or coordinate order are fitted inside this independent replay.
"""
from channel_audit import raw,canon,replay_head,predict,truth,equal,E5,LANGS,D,TASKS,BASE
from pathlib import Path
import numpy as np
from summarize import dump
from collections import defaultdict
A=Path('results/channel_null')
B=Path('results/channel_swap')
OUT=Path('results/channel_spectral')
OUT.mkdir(exist_ok=True,parents=True)
GRP=('small','second','third')
def texts(l,train,cal,test):
 dup=[];fresh=[]
 for k in ('en',l):
  tr=raw('massive',k,'train');te=raw('massive',k,'test')
  known={canon(tr[i]['text']) for i in train}
  here=[canon(tr[i]['text']) for i in cal]
  dup.append(np.array([s in known for s in here]))
  all_seen=known|set(here)
  fresh.append(np.array([canon(te[i]['text']) not in all_seen for i in test]))
 return dup[0]|dup[1],fresh[0]&fresh[1]
def main():
 rows=[];overlap=[]
 with np.load(E5/'massive_e5.npz') as e:
  train=e['en_dose_ids'];X=e['en_dose']
  labels,W=replay_head(train,X)
  common=None
  for i,l in enumerate(LANGS):
   test=e[l+'_test_ids'];cal=e[l+'_train_ids'];T=e[l+'_test']
   assert len(set(train)|set(test)|set(cal))==1536+2974+1536
   if common is None:common=test
   equal(test,common)
   Y=truth(l,test,labels)
   ref=predict(X,W,T)
   with np.load(BASE/(l+'_small.npz')) as orig:
    equal(orig['test'],test);equal(orig['gold'],Y);equal(orig['original'],ref)
   memo={tuple(np.arange(D)):ref}
   for j,r in enumerate(GRP):
    tag=f'{l}_{r}.npz'
    ids=cal[j*512:(j+1)*512]
    dup,fresh=texts(l,train,ids,test)
    with np.load(A/tag) as f:a=dict(f)
    with np.load(B/tag) as f:b=dict(f)
    for t,k in ((train,a['source']),(ids,a['target']),(train,b['training']),(ids,b['calibration'])):equal(t,k)
    seed=731389+71*i if j==0 else 732914+97*i+j
    p=np.random.default_rng(seed).permutation(D)
    equal(p,a['permutation']);equal(p,b['permutation'])
    overlap.append(dict(language=l,condition=r,n_source=len(train),n_target=len(ids),shared_ids=len(set(train)&set(ids)),shared_spellings=int(dup.sum()),test=len(test),fresh=int(fresh.sum())))
    observed=T[:,p].copy()
    output=dict(test=test,training=train,calibration=ids,permutation=p,gold=Y,original=ref,dup=dup,fresh=fresh)
    for m in ['bottom2','lifted','second','target_exchange','both_exchange','placebo','bottom3_exchange']:
     src=a if m in ['bottom2','lifted'] else b
     pi=src['map_'+m]
     key=tuple(p[pi])
     equal(np.sort(p[pi]),np.arange(D))
     hit=int(sum(p[pi]==np.arange(D)))
     if hit==D:equal(observed[:,pi],T)
     if key not in memo:memo[key]=predict(X,W,observed[:,pi].copy())
     pred=memo[key]
     if j==0 and m not in ('bottom2','lifted'):equal(pred,src['pred_'+m])
     output['map_'+m]=pi;output['pred_'+m]=pred
     for z,task in enumerate(TASKS):
      ok=pred[z]==Y[z];same=pred[z]==ref[z]
      rows.append(dict(language=l,condition=r,task=task,method=m,hits=hit,channels=D,n=len(test),correct=int(ok.sum()),original_correct=int((ref[z]==Y[z]).sum()),same=int(same.sum()),fresh=int(fresh.sum()),fresh_correct=int(ok[fresh].sum()),fresh_same=int(same[fresh].sum())))
    np.savez_compressed(OUT/tag,**output)
   print(l,len(memo),'orders checked',flush=True)
 total=[]
 for task,m in sorted(set((r['task'],r['method']) for r in rows)):
  group=[r for r in rows if r['task']==task and r['method']==m]
  assert len(group)==48
  vals={k:sum(r[k] for r in group) for k in ('hits','channels','n','correct','original_correct','same','fresh','fresh_correct','fresh_same')}
  total.append(dict(task=task,method=m,**vals,accuracy=vals['correct']/vals['n'],agreement=vals['same']/vals['n']))
  print(total[-1],flush=True)
 assert sum(r['shared_spellings'] for r in overlap)==425
 dump('channel_spectral_summary',total);dump('channel_spectral_rows',rows);dump('channel_spectral_splits',overlap)
if __name__=='__main__':main()
