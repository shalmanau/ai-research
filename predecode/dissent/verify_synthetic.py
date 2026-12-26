"""Recount all random-reference assignments and all deployment predictions, without weights."""
from verify_boundary import LANGS as CAL,SERVICE,DEV,hit,raw_packet,sha,load,equal,ROOT
from verify_spectrum import LANG,TASKS
from verify_receiver_tasks import measures,scores
from collections import defaultdict
import csv,json,sys
import numpy as np
SOURCES=('uniform12','repeat1','repeat2','normal12')
def write(name,items):
 with (ROOT/('channel_synthetic_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def groups(lang,n):
 yield 'all'
 if lang in DEV:yield 'dev'
 if n<400:
  yield 'small';return
 yield 'adequate'
 if lang not in DEV:yield 'transfer'
 if lang in SERVICE:yield 'external'
def read(m):
 z=load('channel_synthetic',m)
 assert int(z['n'])==1536 and int(z['seed'])==122317+{'repeat1':1,'repeat2':2}.get(m,0)
 assert str(z['mode'])==('normal12' if m=='normal12' else 'uniform12')
 assert np.array_equal(np.frombuffer(z['f32'],dtype='<f4').astype('<f2').view('u1'),z['f16'])
 return z['f16']
def run(replay):
 inputs={n:read(n) for n in SOURCES}
 digests={k:sha(d) for k,d in inputs.items()}
 assert len(set(digests.values()))==4
 K=raw_packet(inputs['uniform12'],'f16')
 rows=[];summary=[];task_rows=[];task_summary=[]
 g=defaultdict(list);gt=defaultdict(list)
 for cohort in ('main','strict'):
  for l in CAL:
   name=l+'_'+cohort
   z=load('channel_synthetic_transfer',name)
   b=load('channel_packets',name)
   p=z['permutation'];equal(p,b['permutation'])
   n=len(b['rows'])
   assert str(z['right_sha'])==sha(b['f16']) and json.loads(str(z['left_sha']))==digests
   H=raw_packet(b['f16'],'f16')
   tests=json.loads(str(z['diagnostics']))
   if cohort=='main':
    assert set(tests)==set(SOURCES)|{'graph','old','cost','initial'}
    if l in DEV:
     for source in ('uniform12','normal12'):
      dev=load('channel_synthetic',source+'_'+l)
      equal(dev['permutation'],p)
      equal(z['map_'+source],dev['moment3'])
      if source=='uniform12':equal(z['map_graph'],dev['graph'])
   else:assert set(tests)=={'uniform12'}
   if replay:
    from moment_order import align
    trial=align(K,H);equal(trial['order'],z['map_uniform12'])
    assert trial['passes_assignment']==tests['uniform12'][0]
   methods={m:z['map_'+m] for m in tests}
   real=load('channel_boundary',name)
   equal(real['permutation'],p)
   assert str(real['right_sha'])==sha(b['f16'])
   controls=json.loads(str(real['metrics']))
   for m in ['moment3','old_ratios'] if cohort=='main' else ['moment3']:
    methods['real_'+m]=real['map_'+m];tests['real_'+m]=controls[m]
   camps=list(groups(l,n))
   for m,q in methods.items():
    ok,fit=tests[m];pos=hit(p,q)
    rec=dict(cohort=cohort,language=l,n=n,method=m,hits=pos,slots=384,perfect=int(pos==384),accepted=int(ok),false_accept=int(ok and pos!=384),fit=fit)
    rows.append(rec)
    for a in camps:g[cohort,a,m].append(rec)
   if cohort!='main':continue
   ans=load('channel_synthetic_transfer',l+'_answers')
   old=load('channel_receiver_tasks',l)
   for key in ['test','training','permutation']:equal(old[key],ans[key])
   equal(ans['order'],methods['uniform12'])
   ref=old['pred_original'];labels=old['gold'];keep=old['fresh']
   assert ref.shape==labels.shape==(16,2,2974) and keep.shape==(16,2974)
   if np.array_equal(methods['uniform12'],old['map_moment3']):equal(ans['pred'],old['pred_moment3'])
   for m,k in [('uniform12',None),('real_moment3','moment3'),('broken','broken'),('original','original')]:
    pred=ans['pred'] if k is None else old['pred_'+k]
    order=ans['order'] if k is None else old['map_'+k]
    pos=hit(p,order)
    if pos==384:equal(pred,ref)
    for i,t in enumerate(TASKS):
     values=measures(pred[:,i],ref[:,i],labels[:,i],keep)
     task_rows.append(dict(language=l,method=m,task=t,hits=pos,**values,**scores(values)))
     for a in camps:gt[a,m,t].append(values)
 for (h,a,m),pool in g.items():
  values={k:sum(r[k] for r in pool) for k in ('hits','slots','perfect','accepted','false_accept')}
  rec=dict(cohort=h,group=a,method=m,runs=len(pool),**values,rate=values['hits']/values['slots'])
  summary.append(rec)
  if (a=='transfer' or m=='uniform12'):print(h,a,m,values,flush=True)
 for (a,m,t),pool in gt.items():
  values={k:sum(r[k] for r in pool) for k in pool[0]}
  rec=dict(group=a,method=m,task=t,runs=len(pool),**values,**scores(values))
  task_summary.append(rec)
  if a in ('transfer','adequate') and m=='uniform12':print(a,m,t,rec['n'],rec['accuracy'],rec['agreement'])
 assert len(rows)==240 and len(task_rows)==160
 assert len(g['main','transfer','uniform12'])==17 and len(g['strict','transfer','uniform12'])==15
 write('maps',rows);write('summary',summary)
 write('services',task_rows);write('tasks',task_summary)
 print('Checked',len(rows),'maps and',sum(r['n'] for r in task_rows),'decisions. F16 replay:',replay)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
