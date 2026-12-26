"""Offline recount and optional F16 primary assignment replay for the external corpus."""
from verify_boundary import hit,raw_packet,sha,load,equal,ROOT
from verify_spectrum import LANG,TASKS
from verify_synthetic import read,SOURCES
from collections import defaultdict
import csv,json,sys
import numpy as np
CODES='afr_Latn amh_Ethi ben_Beng bul_Cyrl ces_Latn fin_Latn kat_Geor khm_Khmr mar_Deva swh_Latn urd_Arab yor_Latn'.split()
SPLITS=('dev','devtest','both')
SHA='b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6'
def write(name,items):
 with (ROOT/('channel_flores_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def run(replay):
 inputs={n:read(n) for n in SOURCES}
 inputs['real']=load('channel_packets','en_train')['f16']
 hashes={k:sha(d) for k,d in inputs.items()}
 K=raw_packet(inputs['uniform12'],'f16')
 rows=[];summary=[];task_rows=[];task_summary=[];audit=[]
 groups=defaultdict(list);tasks=defaultdict(list)
 teacher=load('channel_flores','original')
 equal(teacher['languages'],LANG)
 ref=teacher['answers'];labels=teacher['gold']
 assert ref.shape==labels.shape==(16,2,2974)
 allows={'graph','old','cost','initial'}|set(inputs)
 for k,l in enumerate(LANG):
  base=load('channels',l+'_full')
  for key in ['test','training']:equal(base[key],teacher[key])
  equal(base['original'],ref[k]);equal(base['gold'],labels[k])
 for j,name in enumerate(CODES):
  packets=load('channel_flores_packets',name);info=json.loads(str(packets['meta']))
  assert info['archive']==SHA and info['language']==name
  assert info['weights']['model.safetensors']=='1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'
  for h,split in enumerate(SPLITS):
   key=name+'_'+split
   z=load('channel_flores',key);ans=load('channel_flores',key+'_answers')
   p=packets['permutation_'+split];buf=packets['f16_'+split]
   if h<2:
    stats=info[split]
    idx=np.random.default_rng(417591+113*j+1000000*h).permutation(stats['pool'])[:512]
    equal(packets['rows_'+split],idx)
    assert len(set(idx))==512 and stats['max_length']<=512
    audit.append(dict(language=name,split=split,n=512,**stats,duplicates_combined=info['duplicates'],sha=sha(buf)))
   equal(p,np.random.default_rng(722017+199*j+h).permutation(384))
   equal(p,z['permutation']);equal(p,ans['permutation'])
   for f in ['test','training']:equal(teacher[f],ans[f])
   assert str(z['right_sha'])==sha(buf)==str(packets['sha_'+split]) and json.loads(str(z['left_sha']))==hashes
   H=raw_packet(buf,'f16')
   tests=json.loads(str(z['diagnostics']))
   assert set(tests)==allows
   if replay:
    from moment_order import align
    trial=align(K,H);equal(trial['order'],z['map_uniform12'])
    assert trial['passes_assignment']==tests['uniform12'][0]
   methods={m:z['map_'+m] for m in tests}
   cohorts=[split,'primary'] if h<2 else [split]
   for m,q in methods.items():
    ok,fit=tests[m];pos=hit(p,q)
    row=dict(language=name,split=split,n=512 if h<2 else 1024,method=m,hits=pos,slots=384,perfect=int(pos==384),accepted=int(ok),false_accept=int(ok and pos!=384),fit=fit)
    rows.append(row)
    for a in cohorts:groups[a,m].append(row)
   for m in ('uniform12','real','broken','original'):
    if m=='original':pred=ref;q=np.argsort(p)
    else:
     pred=ans['pred_'+m]
     q=methods[m] if m!='broken' else np.arange(384)
    pos=hit(p,q)
    if pos==384:equal(pred,ref)
    for i,t in enumerate(TASKS):
     keep=pred[:,i]==ref[:,i];ok=pred[:,i]==labels[:,i]
     values=dict(n=keep.size,correct=int(ok.sum()),same=int(keep.sum()),changes=int((~keep).sum()))
     task_rows.append(dict(language=name,split=split,method=m,task=t,hits=pos,**values,accuracy=ok.mean(),agreement=keep.mean()))
     for a in cohorts:tasks[a,m,t].append(values)
 for (h,m),pool in groups.items():
  values={k:sum(r[k] for r in pool) for k in ('hits','slots','perfect','accepted','false_accept')}
  rec=dict(group=h,method=m,runs=len(pool),**values,rate=values['hits']/values['slots'])
  summary.append(rec)
  if h=='primary' or m=='uniform12':print(h,m,values,flush=True)
 for (a,m,t),pool in tasks.items():
  values={k:sum(r[k] for r in pool) for k in pool[0]}
  rec=dict(group=a,method=m,task=t,runs=len(pool),**values,accuracy=values['correct']/values['n'],agreement=values['same']/values['n'])
  task_summary.append(rec)
  if a in ('primary','both') and m=='uniform12':print(a,m,t,rec['n'],rec['accuracy'],rec['agreement'])
 assert len(rows)==36*9 and len(task_rows)==36*4*2
 assert len(groups['primary','uniform12'])==24 and len(groups['both','uniform12'])==12
 write('maps',rows);write('summary',summary);write('audit',audit)
 write('services',task_rows);write('tasks',task_summary)
 print('Checked',len(rows),'maps and',sum(r['n'] for r in task_rows),'decisions. F16 replay:',replay)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
