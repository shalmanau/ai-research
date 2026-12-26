"""Re-use packets for larger, matched and pooled calibrations. Same graph solver in every case."""
from channel_pooled import PDEST,MAIN,LANGMAP,TAT,D,LANGS,sentences,cases,train_head,classify,c
from channel_select import load
from channel_boundary import frames,save,digest,encode,decode,Solver,result,graph_accept
from channel_mapbasis import describe
from pathlib import Path
import numpy as np
import json,time,sys

OUTPUT=Path('results/channel_service')
OUTPUT.mkdir(parents=True,exist_ok=True)
def bank(wire,mode):
 K=decode(wire,mode)
 frame,_=frames(K,False)
 if mode=='f16':
  v=np.linalg.eigh(K.astype('d'))[1][:,:3]
  frame['map_plane']=describe(v)[0]['map_plane']
 return K,frame
def solve_only(source,target):
 orders={};tested={}
 for mode in ('f32','f16'):
  K,f=source[mode]
  H,g=bank(target[mode],mode)
  system=Solver(K,H)
  for method in (('old_ratios',) if mode=='f32' else ('old_ratios','moment3','map_plane')):
   code=mode+'_'+method
   order=result(system,f[method],g[method])
   orders[code]=order
   tested[code]=graph_accept(system.A,system.B,order)
 return orders,tested
def packets(K):
 return {mode:encode(K,mode) for mode in ('f32','f16')}
def trial(file,source,W,p,fields,inputs,head):
 start=time.process_time()
 right=packets(c.corr(W))
 orders,diagnostics=solve_only(source,right)
 record=dict(permutation=p,n=len(W),diagnostics=json.dumps(diagnostics),f16=np.frombuffer(right['f16'],dtype='u1'),
             f32_sha=digest(right['f32']),**fields)
 hits={}
 for m,q in orders.items():
  record['map_'+m]=q.astype('int16')
  hits[m]=int((p[q]==np.arange(D)).sum())
 if inputs:
  results={m:[] for m in orders}
  for X,reference in inputs:
   obs=X[:,p].copy()
   cache={tuple(np.arange(D)):reference}
   for m,q in orders.items():
    code=tuple(p[q])
    if hits[m]==D:assert np.array_equal(obs[:,q],X)
    if code not in cache:cache[code]=classify(obs[:,q].copy(),*head)
    results[m].append(cache[code])
  for m,pr in results.items():record['pred_'+m]=np.stack(pr)
 save(file,**record)
 print(file.name,len(W),round(time.process_time()-start,1),hits,flush=True)
def compare_solo(e,source,head):
 for l in LANGMAP:
  for regime in ('matched','tat'):
   file=OUTPUT/(l+'_'+regime+'.npz')
   if file.exists():continue
   previous,X,W=load(e,l,regime)
   assert np.array_equal(X,head[0])
   local='massive_training' if regime=='matched' else 'tat_indices'
   fields=dict(rows=previous[local],training=previous['training'],test=previous['test'])
   assert len(fields['rows'])==len(W)
   inputs=[(e[l+'_test'],previous['original'])]
   trial(file,source,W,previous['permutation'],fields,inputs,head)
def compare_pooled(e,source,head):
 meta=json.loads((TAT/'tatoeba_e5.json').read_text())
 with np.load(TAT/'tatoeba_e5.npz') as z:_,labels,idx,U=sentences(meta,z)
 ids={(l,i):k for k,(l,i) in enumerate(zip(labels,idx))}
 T={l:e[l+'_test'] for l in LANGS}
 vectors=[(x,ref) for l,x,ref,g in cases(e,e['ru_test_ids'],T)]
 files=sorted(PDEST.glob('*.npz'))
 assert files
 for ref in files:
  file=OUTPUT/ref.name
  if file.exists():continue
  with np.load(ref) as f:raw=dict(f)
  info=json.loads(str(raw['metadata']));p=raw['permutation']
  ls=raw['tat_language'];rows=raw['tat_row']
  ix=[ids[k] for k in zip(ls,rows)]
  W=U[ix][:,p].copy()
  assert len(W)==info['n_target']
  if info['preprocessing']=='within':
   for l in np.unique(ls):
    keep=ls==l;W[keep]-=W[keep].mean(0)
  fields=dict(tags=ls,rows=rows,training=e['en_dose_ids'],test=e['ru_test_ids'])
  trial(file,source,W,p,fields,vectors if info['cohort'] in MAIN else None,head)
def run():
 flags=sys.argv[1:] or ['solo','pooled']
 with np.load('../data/e5/massive_e5.npz') as e:
  head=(e['en_dose'],train_head()[0])
  raw=packets(c.corr(head[0]))
  save(OUTPUT/'source.npz',f16=np.frombuffer(raw['f16'],dtype='u1'),f32_sha=digest(raw['f32']),training=e['en_dose_ids'])
  source={k:bank(v,k) for k,v in raw.items()}
  if 'solo' in flags:compare_solo(e,source,head)
  if 'pooled' in flags:compare_pooled(e,source,head)
if __name__=='__main__':run()
