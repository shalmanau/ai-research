"""Read-only, offline verification of all archived E5 intervention decisions.

Only Python and NumPy are required. This checks the archived experimental
bookkeeping, not the source labels, model inference or solver implementation.
For those use channel_audit.py and the raw data specified in REPRODUCE.md.
"""
from pathlib import Path
import numpy as np
import csv
BASE=Path(__file__).resolve().parent/'results'
def table(name,keys):
 rows=list(csv.DictReader((BASE/f'channel_{name}.csv').open()))
 out={tuple(r[k] for k in keys):r for r in rows}
 assert len(out)==len(rows)
 return out
def main():
 if not __debug__:raise SystemExit('Verification uses assertions, rerun without -O')
 tasks=('massive','intents')
 conditions=('full','strict','small','noise')
 languages='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
 methods='initializer coarse raw mid fine scramble degree gw_scaled marginal marginal_dense connected broken'.split()
 details=table('rows',('language','condition','task','method'))
 summary=table('summary',('condition','task','method'))
 assert len(details)==1536 and len(summary)==96
 base_ids=None;count=0;C=np.arange(384)
 for lang in languages:
  calib={}
  for condition in conditions:
   path=BASE/'channels'/f'{lang}_{condition}.npz'
   with np.load(path,allow_pickle=False) as arrays:d=dict(arrays)
   train,test,local=(d[k] for k in ('training','test','calibration'))
   assert len(train)==len(set(train))==1536 and len(test)==len(set(test))==2974
   assert len(local)==len(set(local))
   assert len(set(train)|set(test)|set(local))==len(train)+len(test)+len(local)
   calib[condition]=local
   if base_ids is None:base_ids=(train,test)
   assert np.array_equal(train,base_ids[0]) and np.array_equal(test,base_ids[1])
   p=d['permutation']
   assert np.array_equal(np.sort(p),C)
   assert np.array_equal(p,np.random.default_rng(731389+71*languages.index(lang)).permutation(384))
   gold=d['gold'];orig=d['original']
   assert gold.shape==orig.shape==(2,2974)
   assert np.array_equal(d['map_connected'],np.argsort(p)) and np.array_equal(d['map_broken'],C)
   for method in methods:
    pi=d['map_'+method];pred=d['pred_'+method]
    assert pred.shape==orig.shape and np.array_equal(np.sort(pi),C)
    exact=int((p[pi]==C).sum())
    if exact==len(pi): assert np.array_equal(orig,pred)
    for k,t in enumerate(tasks):
     r=details[lang,condition,t,method];score=pred[k]==gold[k]
     before=orig[k]==gold[k];eq=orig[k]==pred[k]
     assert np.all((0<=pred[k])&(pred[k]<(18 if k==0 else 60)))
     facts=dict(n=len(test),source_n=len(train),target_n=len(local),common_ids=0,channels=len(C),correct_channels=exact,correct=score.sum(),equal_original=eq.sum(),lost=(before&~score).sum(),gained=(score&~before).sum(),wrong_changed=(~eq&~score&~before).sum())
     for key,val in facts.items():assert int(r[key])==val,(path,key)
     count+=len(pred[k])
  assert np.array_equal(calib['small'],calib['full'][:512])
  assert np.array_equal(calib['noise'],calib['full'])
  assert set(calib['strict'])<=set(calib['full'])
 for (cond,task,m),r in summary.items():
  g=[details[l,cond,task,m] for l in languages]
  for k in ('channels','correct_channels','correct','n','equal_original','gained','lost','wrong_changed'):
   assert sum(int(x[k]) for x in g)==int(r[k])
  assert float(r['score'])==int(r['correct'])/int(r['n'])
  assert float(r['channel_fraction'])==int(r['correct_channels'])/int(r['channels'])
  assert float(r['original_agreement'])==int(r['equal_original'])/int(r['n'])
  assert int(r['perfect_languages'])==sum(int(x['correct_channels'])==384 for x in g)
  orig=summary[cond,task,'connected'];bad=summary[cond,task,'broken']
  assert abs(float(r['drop_recovered'])-(int(r['correct'])-int(bad['correct']))/(int(orig['correct'])-int(bad['correct'])))<1.e-12
 print('Archived predictions checked',count)
 for c in conditions:
  for m in ['broken','raw','mid','fine','coarse','connected']:
   a,b=[summary[c,t,m] for t in tasks]
   print(c,m,'channels',a['correct_channels'],'of',a['channels'],'correct',a['correct'],b['correct'],'of',a['n'],'equal',int(a['equal_original'])+int(b['equal_original']))
if __name__=='__main__':main()
