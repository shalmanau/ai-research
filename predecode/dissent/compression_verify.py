"""Verify every compressed prediction archive, English selection, and masked support count offline."""
from pathlib import Path
import numpy as np
import csv
R=Path(__file__).resolve().parent/'results'
LANG='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
DEV=('ru','ko')
N,D=2974,384
T=('massive','intents')
SIZES=(32,64,96,128,192,256,320)
SCHEMAS=('first','random','variance','qr','variance_greedy','label_greedy','pca')
MODES=('conditional','mean','refit')
def table(name,keys):
 rows=list(csv.DictReader((R/f'compress_{name}.csv').open()))
 ind={tuple(x[k] for k in keys):x for x in rows}
 assert len(ind)==len(rows)
 return ind
def equal(p,q):assert np.array_equal(p,q)
def readfile(file):
 with np.load(file,allow_pickle=False) as data:return dict(data)
def shared():
 root=R/'compression'
 en=readfile(root/'english.npz')
 assert len(set(en['training']))==1536 and len(set(en['validation']))==2033
 assert not set(en['training'])&set(en['validation'])
 labels=en['gold'];assert labels.shape==(2,2033)
 checks=table('validation',('width','mode','order'));choices=table('choice',('width','mode'))
 details=table('shared_rows',('width','mode','method','language','task'))
 summary=table('shared_summary',('group','width','mode','method','task'))
 refs={l:readfile(R/'channels'/f'{l}_full.npz') for l in LANG}
 count=0;selected_count=0
 for n in SIZES:
  k=str(n)
  for mode in MODES:
   candidates=SCHEMAS[2:-1]
   winner=max(candidates,key=lambda j:int(np.sum(en[f'pred_{j}_{n}_{mode}']==labels)))
   assert winner==choices[k,mode]['order']
   assert int(choices[k,mode]['correct'])==np.sum(en[f'pred_{winner}_{n}_{mode}']==labels)
  for order in SCHEMAS:
   if order=='pca':assert np.allclose(en[order].T@en[order],np.eye(D),atol=2e-6)
   else:equal(np.sort(en[order]),np.arange(D))
   z=readfile(root/f'common_{k}_{order}.npz');equal(z['languages'],LANG)
   equal(z['training'],en['training'])
   for j,l in enumerate(LANG):
    for field in ('training','test','gold'):equal(z[field],refs[l][field])
    equal(z['original'][j],refs[l]['original'])
   for mode in MODES:
    if order=='pca' and mode=='mean':continue
    en_counts=np.sum(en[f'pred_{order}_{n}_{mode}']==labels,axis=1)
    for i,tag in enumerate(('scenario','intent')):assert en_counts[i]==int(checks[k,mode,order][tag])
    raw=z[mode];assert raw.shape==(16,2,N)
    ok=raw==z['gold'];base=z['original']==z['gold'];same=raw==z['original']
    for method in [order]+(['chosen'] if choices[k,mode]['order']==order else []):
     for i,t in enumerate(T):
      assert ((raw[:,i]>=0)&(raw[:,i]<(18 if i==0 else 60))).all()
      for j,l in enumerate(LANG):
       r=details[k,mode,method,l,t]
       assert r['order']==order
       for key,y in [('correct',ok),('original_correct',base),('same_original',same)]:assert int(r[key])==y[j,i].sum()
      for group in ('all16','dev2','held14'):
       ix=np.array([group=='all16' or ((l in DEV)==(group=='dev2')) for l in LANG])
       r=summary[group,k,mode,method,t]
       assert int(r['languages'])==ix.sum() and int(r['n'])==N*ix.sum()
       for key,y in [('accuracy',ok),('base',base),('agreement',same)]:assert abs(float(r[key])-y[ix,i].mean())<=1.e-12
     if method=='chosen':selected_count+=raw.size
     else:count+=raw.size
 assert count==7*20*16*2*N
 assert selected_count==7*3*16*2*N
 print('All common-interface decisions',count,'independent re-reads of English-selected outputs',selected_count)
 return en,choices,refs
def partial(en,choices,refs):
 stats=table('local_summary',('group','width','method','task'))
 details=table('local_rows',('width','method','language','task'))
 dev=table('dev',('language','width','method'))
 choices_dev={}
 for key,candidates in [('graph',('raw','mid','fine','coarse')),('rank_graph',('rank_mid','rank_coarse'))]:
  choices_dev[key]=max(candidates,key=lambda m:sum(int(r['hits']) for r in dev.values() if r['method']==m))
 count=0
 for n in (320,256,192):
  k=str(n)
  for j,l in enumerate(LANG):
   z=readfile(R/'compression_local'/f'{l}_{n}.npz')
   for field in ('training','test','gold','original'):equal(z[field],refs[l][field])
   equal(z['local'],refs[l]['calibration'])
   assert not set(z['local'])&set(z['training'])
   assert len(set(z['actual']))==n and min(z['actual'])>=0 and max(z['actual'])<D
   for name,m in choices_dev.items():assert str(z['solver_'+name])==m
   for tag in [key[5:] for key in z if key.startswith('pred_')]:
    p=tag.removesuffix('_filler')
    true=z['source_'+p];estimated=z['map_'+p];pred=z['pred_'+tag]
    assert len(set(estimated))==len(set(true))==n
    if tag.startswith('fixed_'):
     order='variance' if tag=='fixed_variance' else choices[k,'conditional']['order']
     equal(estimated,true);equal(estimated,en[order][:n])
     old=readfile(R/'compression'/f'common_{n}_{order}.npz')
     equal(pred,old['conditional'][j])
    else:equal(true,z['actual'])
    if tag=='oracle':equal(true,estimated)
    if l in DEV and tag in choices_dev:assert int(dev[l,k,choices_dev[tag]]['hits'])==sum(true==estimated)
    for i,t in enumerate(T):
     r=details[k,tag,l,t];y=pred[i]
     assert len(y)==N and 0<=min(y)<=max(y)<(18 if i==0 else 60)
     assert int(r['correct'])==sum(y==z['gold'][i])
     assert int(r['same'])==sum(y==z['original'][i])
     assert int(r['hits'])==sum(estimated==true)
     assert int(r['support'])==len(set(estimated)&set(true))
     count+=N
 for (group,k,tag,t),r in stats.items():
  g=[details[k,tag,l,t] for l in LANG if (l in DEV)==(group=='dev2')]
  for key in ('n','slots','hits','support','local_intersection','same','correct'):
   assert sum(int(x[key]) for x in g)==int(r[key])
  for key,num,den in [('exact','hits','slots'),('coverage','support','slots'),('accuracy','correct','n'),('agreement','same','n')]:
   assert abs(float(r[key])-int(r[num])/int(r[den]))<1e-12
 assert count==3*16*13*2*N
 print('All local-interface decisions',count,'dev choices',choices_dev)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 partial(*shared())
