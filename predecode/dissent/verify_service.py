"""Recount decisions against previous instruments. Optional --replay recomputes F16 moment3."""
import sys,json,csv
from collections import defaultdict
from verify_boundary import raw_packet,load,hit,equal,ROOT,SERVICE,np
from verify_spectrum import TASKS,LANG
from verify_transfer import TARGET
from verify_receiver_tasks import measures,scores
MAIN={'public20','public6','strict20','strict6','matched14'}
CODES=['f32_old_ratios','f16_old_ratios','f16_moment3','f16_map_plane']
def write(name,items):
 with (ROOT/('channel_service_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def runs():
 for l in TARGET:
  for regime in ('matched','tat'):
   name=l+'_'+regime
   old=load('channel_domains',name)
   keep=old['fresh'][None,:]
   answers=old['original'][None,:,:]
   labels=old['gold'][None,:,:]
   rows=old['massive_training' if regime=='matched' else 'tat_indices']
   assert 998<=len(rows)<=1000 and old['test'].shape==(2974,)
   yield name,regime,'single',old,rows,(keep,answers,labels)
 files=sorted((ROOT/'channel_pooled').glob('*.npz'))
 assert files
 required={(name,mode) for mode in ('within','pooled') for name in MAIN}
 seen=set()
 for path in files:
  old=load('channel_pooled',path.stem)
  info=json.loads(str(old['metadata']));cohort=info['cohort'];mode=info['preprocessing']
  rows=old['tat_row'];tags=old['tat_language']
  assert len(set(zip(tags,rows)))==len(rows)==info['n_target']
  if cohort.startswith('strict6'):
   assert set(tags)<=set(SERVICE) and info['shared_test_languages']==0
  if not cohort.startswith('public'):
   assert all(info[k]==0 for k in ['source_repeated','empty_rows','same_as_english','repeated_spellings'])
  ev=None
  if cohort in MAIN:
   seen.add((cohort,mode))
   equal(old['languages'],LANG)
   ev=old['fresh'],old['reference'],old['gold']
  yield path.stem,cohort,mode,old,rows,ev
 assert seen==required
def run(replay):
 maps=[];tasks=[];totals=[];counts=[];grouped=defaultdict(list);task_groups=defaultdict(list)
 initial=load('channel_service','source')
 K=raw_packet(initial['f16'],'f16')
 assert len(initial['training'])==1536
 for name,group,mode,old,rows,ev in runs():
  z=load('channel_service',name)
  assert len(rows)==int(z['n'])
  equal(z['rows'],rows);equal(z['permutation'],old['permutation'])
  if mode!='single':equal(z['tags'],old['tat_language'])
  equal(z['training'],initial['training'])
  assert not set(z['training'])&set(z['test'])
  H=raw_packet(z['f16'],'f16')
  diagnostics=json.loads(str(z['diagnostics']))
  assert set(diagnostics)==set(CODES)
  if replay:
   from moment_order import align
   check=align(K,H);equal(check['order'],z['map_f16_moment3'])
   assert check['passes_assignment']==diagnostics['f16_moment3'][0]
  if ev is not None:
   keep,answers,labels=ev
   assert answers.shape==labels.shape==(1 if mode=='single' else 16,2,2974)
   assert keep.shape==(len(answers),2974)
   for k in ['training','test']:equal(old[k],z[k])
  for method,(ok,sim) in diagnostics.items():
   pos=hit(z['permutation'],z['map_'+method])
   keys=dict(run=name,group=group,mode=mode,method=method)
   entry=dict(**keys,n=len(rows),hits=pos,channels=384,exact=int(pos==384),accepted=int(ok),false_accept=int(ok and pos!=384),fit=sim)
   maps.append(entry);grouped[group,mode,method].append(entry)
   if ev is not None:
    pred=z['pred_'+method]
    assert pred.shape==answers.shape
    if pos==384:equal(pred,answers)
    for j,t in enumerate(TASKS):
     values=measures(pred[:,j],answers[:,j],labels[:,j],keep)
     tasks.append(dict(**keys,task=t,**values,**scores(values)))
     task_groups[group,mode,method,t].append(values)
 for (group,mode,method),pool in grouped.items():
  values={k:sum(r[k] for r in pool) for k in ['hits','channels','exact','accepted','false_accept']}
  counts.append(dict(group=group,mode=mode,method=method,runs=len(pool),**values,rate=values['hits']/values['channels']))
 for (group,mode,method,t),pool in task_groups.items():
  values={k:sum(r[k] for r in pool) for k in pool[0]}
  totals.append(dict(group=group,mode=mode,method=method,task=t,runs=len(pool),**values,**scores(values)))
 assert len(tasks)==(2*14+2*5)*4*2
 write('maps',maps);write('rows',tasks);write('summary',counts);write('tasks',totals)
 print('Checked',len(maps),'orders and',sum(r['n'] for r in tasks),'decisions. F16 replay:',replay)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
