"""Recount all task decisions and calibration maps. Optional moment3 replay needs SciPy."""
from pathlib import Path
import numpy as np
import csv,sys
OUT=Path(__file__).resolve().parent/'results/channel_perturb'
EDITS=('full','skip','odd0','plane10','plane100','orth0','orth1','orth2','orth3','project','project_bias','bias','random_bias','odd_plane','odd_svd','teacher')
def read(name):
 with np.load(OUT/(name+'.npz')) as z:return dict(z)
def write(name,items):
 with (OUT.parent/f'channel_perturb_{name}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def packet(raw):
 x=np.frombuffer(raw,'<f2').astype('f')
 assert len(x)==384*385//2
 i,j=np.tril_indices(384)
 K=np.empty((384,384),'f');K[i,j]=K[j,i]=x
 return K
def audit(e,k,m,v,original,actual,test,task,mask,label):
 a=v[k,mask];b=original[k,mask];c=actual[k,mask];gold=test[k,mask]
 assert len(a)>0 and min(a)>=0 and max(a)<(18,60)[k]
 okay=a==gold;prior=b==gold
 return dict(edit=e,method=m,task=task,subset=label,n=len(a),correct=int(okay.sum()),accuracy=okay.mean(),same_native=int((a==b).sum()),native_agreement=(a==b).mean(),same_direct=int((a==c).sum()),direct_agreement=(a==c).mean(),lost=int((~okay&prior).sum()),gained=int((okay&~prior).sum()))
def run(replay):
 maps=[];summaries=[];targets=[];tasks=[];ref={}
 if replay:
  from moment_order import align
  with np.load(OUT.parent/'channel_synthetic/uniform12.npz') as z:K=packet(z['f16'])
 pos=np.arange(384)
 for e in EDITS:
  rec=read('cal_'+e)
  assert len(set(rec['ids']))==1536 and rec['native_error']<5.e-5
  for i in range(4):
   p=rec['p_'+str(i)]
   q=read(f'map_{e}_{i}')
   assert np.array_equal(p,q['permutation']) and np.array_equal(p,np.random.default_rng(659287+47*i).permutation(384))
   H=packet(rec['f16_'+str(i)])
   if replay:
    replayed=align(K,H)
    assert np.array_equal(replayed['order'],q['map_moment3']) and replayed['passes_assignment']==q['accepted_moment3']
   for m in ['moment3','mid','joint']:
    pred=q['map_'+m];ok=int(q['accepted_'+m])
    assert np.array_equal(np.sort(pred),pos)
    hits=int((p[pred]==pos).sum());ref[e,i,m]=hits
    maps.append(dict(edit=e,block=i,n=1536 if i==3 else 512,method=m,hits=hits,perfect=int(hits==384),accepted=ok,false_accept=int(ok and hits<384),calibration_cos=float(rec['cos'].mean())))
  for m in ['moment3','mid','joint']:
   pool=[r for r in maps if r['edit']==e and r['method']==m and r['n']==512]
   assert len(pool)==3
   summaries.append(dict(edit=e,method=m,**{k:sum(r[k] for r in pool) for k in ('hits','perfect','accepted','false_accept')},total=1152,combined=ref[e,3,m]))
  print(e,[(r['method'],r['hits'],r['combined']) for r in summaries[-3:]])
 seen=None
 for l in ['en','ko']:
  rec=read('queries_'+l)
  assert len(set(rec['ids']))==2974 and len(set(rec['train']))==1536 and not set(rec['ids'])&set(rec['train'])
  if seen is None:seen=rec['ids']
  else:assert set(seen)==set(rec['ids'])
  if l=='ko':assert 0.<=rec['native_error']<5.e-5
  original=rec['direct_full'];test=rec['gold']
  assert original.shape==test.shape==(2,2974)
  for e in EDITS:
   cs=rec['cos_'+e];dist=rec['dist_'+e];actual=rec['direct_'+e]
   assert cs.shape==(2974,) and np.all(abs(cs)<=1.+1.e-5)
   targets.append(dict(language=l,edit=e,cosine_mean=cs.astype('d').mean(),cosine_min=cs.min(),cosine_p01=np.quantile(cs,.01),relative_gram=dist[0],relative_kernel=dist[1],max_gram=dist[2],fresh=int(rec['fresh'].sum())))
   variants=[('direct',-1,384,actual)]
   for i in range(4):
    for m in ['moment3','joint']:
     v=rec[f'{e}_{i}_{m}'];hits=ref[e,i,m]
     if hits==384:assert np.array_equal(actual,v)
     variants.append((m,i,hits,v))
   for m,i,hits,v in variants:
    assert v.shape==(2,2974)
    for k,t in enumerate(('topic','intent')):
     for label,mask in [('all',np.ones(2974,'?')),('fresh',rec['fresh'])]:
      item=audit(e,k,m,v,original,actual,test,t,mask,label)
      tasks.append(dict(language=l,block=i,hits=hits,**item))
 assert len(maps)==192 and len(tasks)==1152
 write('maps',maps);write('summary',summaries);write('vectors',targets);write('tasks',tasks)
 print('Checked 192 maps and',sum(r['n'] for r in tasks if r['subset']=='all'),'decisions including controls. F16 replay:',replay)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
