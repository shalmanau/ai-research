"""Fixed no-text reference for all primary and strict Tatoeba packets."""
from channel_synthetic import OUT as SOURCES,SEED,D,generate,read_packet,load_weights
from channel_boundary import PACKETS,LANGUAGES,frames,save,Solver,result,graph_accept,decode,digest
from channel_receiver_tasks import get,digest as vec_sha,TARGET as TASKS,train_head,LANGS,test_predictions,downstream
import numpy as np
from pathlib import Path
import covariance as c
import json,time,sys
OUT=Path('results/channel_synthetic_transfer');OUT.mkdir(exist_ok=True,parents=True)
NAMES=['uniform12','repeat1','repeat2','normal12']
def extra():
 model=load_weights()
 for j in [1,2]:
  target=SOURCES/f'repeat{j}.npz'
  if target.exists():continue
  start=time.process_time()
  save(target,**generate(model,'uniform12',SEED+j))
  print('replicate',j,SEED+j,round(time.process_time()-start,1),flush=True)
def matrix(buf):
 K=decode(buf,'f16')
 return K,frames(K,False)[0]
def infer(refs,wire,main):
 H,g=matrix(wire)
 maps={};test={}
 for name,(K,f) in refs.items():
  if not main and name!='uniform12':continue
  s=Solver(K,H)
  pi={name:result(s,f['moment3'],g['moment3'])}
  if name=='uniform12' and main:
   q=-8*np.sum((f['moment3'][:,:,None]-g['moment3'][:,None,:])**2,axis=0)
   pi.update(graph=s.prior(0.),old=result(s,f['old_ratios'],g['old_ratios']),
             cost=c.mapping(q),initial=c.mapping(c.sink(s.v+q)))
  for k,v in pi.items():
   maps[k]=v
   test[k]=graph_accept(s.A,s.B,v)
 return maps,test
def match():
 buffers={t:get(SOURCES,t+'.npz')['f16'].tobytes() for t in NAMES}
 refs={t:matrix(buf) for t,buf in buffers.items()}
 for mode in ('main','strict'):
  for l in LANGUAGES:
   target=OUT/f'{l}_{mode}.npz'
   if target.exists():continue
   start=time.process_time()
   path=PACKETS/target.name
   with np.load(path) as src:wire=src['f16'].tobytes()
   maps,diag=infer(refs,wire,mode=='main')
   # Ground truth and earlier development answers only become available here.
   with np.load(path) as src:p=src['permutation']
   if mode=='main' and l in ['ru','ko']:
    for n in ('uniform12','normal12'):
     dev=get(SOURCES,n+'_'+l+'.npz')
     assert np.array_equal(dev['moment3'],maps[n]) and np.array_equal(dev['permutation'],p)
     if n=='uniform12':assert np.array_equal(dev['graph'],maps['graph'])
   fields={'map_'+k:v.astype('int16') for k,v in maps.items()}
   save(target,permutation=p,right_sha=digest(wire),left_sha=json.dumps({k:digest(b) for k,b in buffers.items()}),diagnostics=json.dumps(diag),**fields)
   print(mode,l,round(time.process_time()-start,1),{m:int(sum(p[v]==np.arange(D))) for m,v in maps.items()},flush=True)
def predict():
 with np.load('../data/e5/massive_e5.npz') as e:
  train=e['en_dose_ids'];test=e['ru_test_ids']
  head=(e['en_dose'],train_head()[0])
  matrices={l:e[l+'_test'] for l in LANGS}
  data=list(downstream(e,test,matrices))
  assert [record[0] for record in data]==LANGS
  sha=np.asarray([vec_sha(matrices[t]) for t in LANGS])
  for l in LANGUAGES:
   path=OUT/(l+'_answers.npz')
   if path.exists():continue
   start=time.process_time()
   pred=get(OUT,l+'_main.npz')
   p=pred['permutation'];pi=pred['map_uniform12']
   controls=get(TASKS,l+'.npz')
   assert np.array_equal(controls['training'],train) and np.array_equal(controls['test'],test)
   assert np.array_equal(controls['permutation'],p) and np.array_equal(controls['raw_sha'],sha)
   known=np.array_equal(pi,controls['map_moment3'])
   if known:answers=controls['pred_moment3']
   else:answers=np.stack(test_predictions(data,head,p,dict(random=pi))['random'])
   save(path,permutation=p,training=train,test=test,order=pi,pred=answers)
   print(l,round(time.process_time()-start,1),known,int((p[pi]==np.arange(D)).sum()),flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['extra','match','predict']
 if 'extra' in flags:extra()
 if 'match' in flags:match()
 if 'predict' in flags:predict()
