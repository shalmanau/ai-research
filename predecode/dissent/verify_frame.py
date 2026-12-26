"""Audit signed-channel calibration, preserving failed queries and independent references."""
import numpy as np
from pathlib import Path
import hashlib,csv,sys,time
from collections import defaultdict
from frame_stream import Layer,read
from frame_transfer import ROOT,GROUPS,PRIMARY,ARMS,members,predict_task

def eq(a,b):
 assert np.array_equal(a,b),(np.shape(a),np.shape(b))
def close(a,b,tol=1.e-10):
 assert np.allclose(a,b,rtol=tol,atol=tol),(np.shape(a),np.shape(b),np.max(abs(a-b)))
def load(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def write(name,items):
 keys=list(dict.fromkeys(k for row in items for k in row))
 with open('results/frame_'+name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(items)
def verify_packet(tag,arm,i,base,replay=False):
 path=ROOT/f'{tag}_{arm}_{i}.npz'
 z=load(path)
 d=int(base['dimension']);k,mode,rot,leaky,wire=ARMS[arm]
 layer=Layer(d,k,mode,rot,leaky);n=layer.output_size
 seed=361817+149*GROUPS.index(tag)+18031*i
 fields=dict(source=tag,name=arm,trial=i,k=k,n=n,wire=wire,seed=seed)
 for key,value in fields.items():eq(z[key],value)
 assert z['packet'].dtype=='uint8' and z['packet'].shape==(n*k*2,)
 assert z['eigen'].shape==(k+3,) and np.all(np.diff(z['eigen'])>=0) and z['null']<1.e-10
 if mode=='expand':
  assert max(z['ref_delta'])<1.e-11
  if not leaky:assert float(z['abs_dot_max'])<1.e-11
 rng=np.random.default_rng(seed)
 p=rng.permutation(n);signs=rng.choice([-1,1],size=n);a=np.exp(rng.uniform(-2,2,n))
 eq(z['first_sign'],signs[0])
 failure=str(z.get('failure',''))
 payload=z['packet'].tobytes()
 x=np.frombuffer(payload,dtype='<f2').reshape(n,k)
 assert np.isfinite(x).all()
 if replay:
  try:answer=read(layer,payload)
  except ValueError as e:
   assert failure==str(e) and failure=='zero or nearly zero row'
  else:
   assert not failure
   for name in ('sign','order','initial'):eq(getattr(answer,name),z[name])
   close(answer.relative_gain,z['gain']);close(answer.discrepancy,z['cost'])
 row=dict(tag=tag,arm=arm,trial=i,source_dim=d,width=n,packet_bytes=len(payload),source_precision=wire,
          packet_sha256=hashlib.sha256(payload).hexdigest(),gain_span=a.max()/a.min(),failure=failure,
          accepted=int(z['accepted']),valid=int(not failure),signed=0,perfect=0,order_only=0,initial=0,
          null=float(z['null']),eigen_k=float(z['eigen'][k-1]),eigen_after=float(z['eigen'][k]),
          abs_dot_mean=float(z['abs_dot_mean']),abs_dot_max=float(z['abs_dot_max']))
 if failure:
  assert failure=='zero or nearly zero row' and not bool(z['accepted'])
  assert not np.linalg.norm(x.astype(float),axis=1).min() and 'order' not in z
 else:
  j=z['order']
  for name in ('order','initial'):eq(np.sort(z[name]),np.arange(n))
  eq(z['sign'][np.argmin(j)],1)
  assert (abs(z['sign'])==1).all() and (z['gain']>0).all()
  close(np.log(z['gain']).mean(),0.)
  eq(z['accepted'],float(z['cost'])<1.e-6)
  err=abs(z['gain']/(a[j]/np.exp(np.mean(np.log(a))))-1)
  right=p[j]==np.arange(n)
  oriented=(signs[0]*z['sign']==signs[j])
  row.update(initial=int((p[z['initial']]==np.arange(n)).sum()),order_only=int(right.sum()),
             signed=int((right&oriented).sum()),perfect=int((right&oriented).all()),cost=float(z['cost']),
             gain_median=float(np.median(err)),gain_max=float(err.max()),gain_mean=float(np.mean(err)))
 row['false_accept']=int(row['accepted'] and not row['perfect'])
 row['false_reject']=int(not row['accepted'] and row['perfect'])
 count=len(base['queries'])
 for name in ('ref','oracle','fixed','unit','sensor'):
  if failure and name not in ('ref','oracle'):continue
  err=z[name+'_delta']
  assert err.shape==(count,) and np.isfinite(err).all() and err.min()>=0 and err.max()<=2.00001
  row.update({name+'_median':float(np.median(err)),name+'_max':float(err.max()),name+'_mean':float(err.mean())})
 return row,z

def classification(row,z,b):
 e5='gold' in b
 if e5:panels={'full':np.ones_like(b['fresh']),'fresh':b['fresh']}
 else:panels={'full':np.ones_like(b['bank_overlap']),'fresh':~(b['overlap'][256:]|b['bank_overlap'])}
 alternatives=['ref','oracle']+(['fixed','unit'] if row['valid'] else [])
 task_names=['topic','intent'] if e5 else ['nn']
 old=np.atleast_2d(b['base_pred'])
 targets=np.atleast_2d(b.get('gold',b['base_pred']))
 for kind in alternatives:
  pred=np.atleast_2d(z[kind+'_pred'])
  assert pred.shape==old.shape==targets.shape and pred.min()>=0 and pred.max()<(60 if e5 else 256)
  if e5:assert pred[0].max()<18
  for t,name in enumerate(task_names):
   for mask,u in panels.items():
    record=dict(tag=row['tag'],arm=row['arm'],trial=row['trial'],type=kind,task=name,subset=mask,queries=int(u.sum()),
                same=int((pred[t,u]==old[t,u]).sum()),correct=int((pred[t,u]==targets[t,u]).sum()),
                old_correct=int((old[t,u]==targets[t,u]).sum()),
                ref_same=int((pred[t,u]==np.atleast_2d(z['ref_pred'])[t,u]).sum()),
                oracle_same=int((pred[t,u]==np.atleast_2d(z['oracle_pred'])[t,u]).sum()))
    if e5:record['same_as_original_fp32']=int((pred[t,u]==b['exact_old'][t,u]).sum())
    yield record

def grouped(records,keys):
 out=defaultdict(list)
 for r in records:out[tuple(r[k] for k in keys)].append(r)
 return out.items()
def summarize(rows,metrics):
 stats=[];preds=[]
 for (arm,corpus),q in grouped(rows,['arm','cohort']):
  r={'arm':arm,'cohort':corpus,'attempts':len(q)}
  for key in ('valid','accepted','perfect','false_accept','false_reject','initial','order_only','signed','width'):
   r[key]=sum(x[key] for x in q)
  for key in ('gain_max','fixed_max','fixed_median','sensor_max','sensor_median','oracle_max','unit_median','abs_dot_max','cost'):
   vals=[x[key] for x in q if key in x]
   if vals:r['worst_'+key]=max(vals)
  stats.append(r)
 keys=['arm','cohort','type','task','subset']
 for g,q in grouped(metrics,keys):
  r=dict(zip(keys,g));r['maps']=len(q)
  for key in ('queries','correct','same','old_correct','ref_same','oracle_same','same_as_original_fp32'):
   if key in q[0]:r[key]=sum(x[key] for x in q)
  preds.append(r)
 return stats,preds

def audit():
 started=time.process_time();replay='--replay' in sys.argv
 tags=[t for t in sys.argv if t in GROUPS] or GROUPS
 primary='--primary' in sys.argv;raw='--inputs' in sys.argv
 rows=[];metrics=[];cohorts=[]
 for tag in tags:
  b=load(ROOT/f'{tag}.npz');eq(b['tag'],tag)
  e5=tag.startswith('e5-')
  cohort='e5' if e5 else tag
  a,bq=b['calibration'],b['queries']
  sizes=(1536,2974) if e5 else (2976,1488) if tag in ('sm','q05') else (1024,1024)
  assert (len(set(a)),len(set(bq)))==(len(a),len(bq))==sizes and not set(a)&set(bq)
  if e5:
   assert not set(b['head_train'])&(set(a)|set(bq)) and b['fresh'].dtype.kind=='b'
   assert b['gold'].shape==b['base_pred'].shape==(2,len(bq))
  else:assert b['base_pred'].shape==(len(bq)-256,)
  if raw:
   X,Y,values=members(tag)
   for key,item in values.items():eq(item,b[key])
   eq(predict_task(tag,Y,Y),b['base_pred'])
  cohorts.append(dict(tag=tag,d=int(b['dimension']),calibration=len(a),queries=len(bq),cal_repeats=int(b['cal_duplicates']),
                      test_repeats=int(b['test_duplicates']),common=int(b['overlap'].sum()),common_bank=int(b['bank_overlap'].sum()),
                      reusable=int(b['fresh'].sum()) if e5 else int((~(b['overlap'][256:]|b['bank_overlap'])).sum()),
                      cal_sha256=b['x_sha'][0],query_sha256=b['x_sha'][1],
                      direct_topic_diff=int((b['base_pred'][0]!=b['exact_old'][0]).sum()) if e5 else None,
                      direct_intent_diff=int((b['base_pred'][1]!=b['exact_old'][1]).sum()) if e5 else None))
  n=0
  for trial in range(1 if primary else 3):
   for arm in (PRIMARY if primary or trial else ARMS):
    row,z=verify_packet(tag,arm,trial,b,replay)
    row['cohort']=cohort;rows.append(row)
    for result in classification(row,z,b):
     result['cohort']=cohort;metrics.append(result)
    n+=1
  assert n==(3 if primary else 16)
  print(tag,n,'checked','replayed' if replay else '',round(time.process_time()-started,1),flush=True)
 stats,preds=summarize(rows,metrics)
 name='primary_' if primary or tags!=GROUPS else ''
 for path,items in [('cohorts',cohorts),('receipts',rows),('metrics',metrics),('summary',stats),('tasks',preds)]:write(name+path,items)
 for r in stats:
  if r['arm'] in PRIMARY:print(r['cohort'],r['arm'],'complete',r['perfect'],'of',r['attempts'],'signed',r['signed'],'of',r['width'],'false accepts',r['false_accept'],flush=True)
 print('verified',len(rows),'packets and',len(metrics),'classification scores.',flush=True)
if __name__=='__main__':audit()
