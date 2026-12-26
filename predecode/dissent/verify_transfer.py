"""Recount all exported service maps and classifier decisions, using saved arrays only."""
import numpy as np
from verify_spectrum import LANG,TASKS,C,ROOT,check,table,data,equal
from collections import defaultdict
import json
SERVICE='tha ell vie ukr bel pes'.split()
TARGET='de es ru fr it pt tr ar ja zh-CN ko hi he id'.split()
def service():
 maps=table('external_maps','calibration','method')
 summary=table('external_summary','method')
 tasks=table('external_tasks','method','task')
 tests=table('external_tests','calibration','method','task')
 examples=table('external_cases','calibration','language','method','task')
 ref=[data('channels/'+lang+'_full.npz') for lang in LANG]
 counts=defaultdict(list);truth=defaultdict(list);n=0
 for j,lang in enumerate(SERVICE):
  z=data('channel_external/'+lang+'.npz')
  assert list(z['languages'])==LANG
  assert len(z['target_rows'])==len(set(z['target_rows']))==512
  meta=json.loads(str(z['meta']))
  assert meta['source_overlap']==0 and meta['distinct']==1024
  p=np.random.default_rng(910117+73*j).permutation(384)
  equal(p,z['permutation'])
  for i,t in enumerate(ref):
   equal(t['training'],z['training']);equal(t['test'],z['test'])
   equal(t['gold'],z['gold'][i]);equal(t['original'],z['pred_original'][i])
  for m in sorted(k[4:] for k in z if k.startswith('map_')):
   pi=z['map_'+m]
   equal(np.sort(pi),C)
   h=(p[pi]==C).sum()
   check(maps[lang,m],hits=h,channels=384)
   counts[m].append(h)
   if h==384 and 'pred_'+m in z:equal(z['pred_'+m],z['pred_original'])
  for m in sorted(k[5:] for k in z if k.startswith('pred_')):
   y=z['pred_'+m]
   n+=y.size;fresh=z['fresh']
   assert y.shape==(16,2,2974)
   for k,t in enumerate(TASKS):
    ok=y[:,k]==z['gold'][:,k]
    same=y[:,k]==z['pred_original'][:,k]
    for i,c in enumerate(LANG):
     check(examples[lang,c,m,t],n=2974,correct=ok[i].sum(),same=same[i].sum(),fresh=fresh[i].sum(),fresh_correct=(ok[i]&fresh[i]).sum())
    vals=dict(n=ok.size,correct=ok.sum(),same=same.sum(),fresh=fresh.sum(),fresh_correct=(ok&fresh).sum(),fresh_same=(same&fresh).sum())
    check(tests[lang,m,t],**vals)
    truth[m,t].append(vals)
 for m,g in counts.items():
  check(summary[m,],maps=6,hits=sum(g),channels=2304,rate=sum(g)/2304,perfect=sum(x==384 for x in g))
 for key,items in truth.items():
  totals={x:sum(w[x] for w in items) for x in items[0]}
  check(tasks[key],**totals,accuracy=totals['correct']/totals['n'],agreement=totals['same']/totals['n'],fresh_accuracy=totals['fresh_correct']/totals['fresh'])
 print('Service replay',len(maps),'candidate orders,',n,'saved decisions.')
def shifts():
 selector=json.loads((ROOT/'channel_shift_choice.json').read_text())
 assert selector['dev']==['ru','ko'] and selector['held']==[l for l in TARGET if l not in selector['dev']]
 dev=table('shift_dev','language','trial')
 counts={}
 for idx in range(18):
  hits=[]
  for l in selector['dev']:
   orders=data('channel_shift/dev_'+l+'.npz')
   z=data('channel_shift/'+l+'_tat.npz')
   h=(z['permutation'][orders[f'map_{idx}']]==C).sum()
   check(dev[l,str(idx)],hits=h,channels=384)
   hits.append(h)
  counts[idx]=sum(hits),min(hits)
 winner=max(range(18),key=counts.get)
 assert winner==selector['trial'] and selector['method']==['abs_ratio',8]
 row=table('shift_rows','language','condition','task','method')
 summary=table('shift_summary','group','condition','task','method')
 stats=defaultdict(list);n=0
 for l in TARGET:
  group='dev2' if l in selector['dev'] else 'held12'
  base=data('channels/'+l+'_small.npz')
  for case in ['matched','tat']:
   z=data('channel_shift/'+l+'_'+case+'.npz')
   old=data('channel_replicate/'+l+'_'+case+'_0.npz')
   assert int(z['selected'])==winner
   for k in ['source','target','test','gold','original','permutation','fresh']:equal(z[k],old[k])
   for k in ['test','gold','original','permutation']:equal(z[k],base[k])
   if group=='dev2' and case=='tat':equal(z['map_proposed'],data('channel_shift/dev_'+l+'.npz')['map_'+str(winner)])
   for m in sorted(x[4:] for x in z if x.startswith('map_')):
    pi=z['map_'+m];equal(np.sort(pi),C)
    h=(z['permutation'][pi]==C).sum()
    y=z['pred_'+m]
    if h==384:equal(y,z['original'])
    n+=y.size
    for i,t in enumerate(TASKS):
     ok=y[i]==z['gold'][i];same=y[i]==z['original'][i];f=z['fresh']
     vals=dict(hits=h,channels=384,n=2974,correct=ok.sum(),same=same.sum(),fresh=f.sum(),fresh_correct=(f&ok).sum())
     check(row[l,case,t,m],**vals)
     stats[group,case,t,m].append(vals)
 for k,v in stats.items():
  totals={q:sum(b[q] for b in v) for q in v[0]}
  check(summary[k],**totals,rate=totals['hits']/totals['channels'],accuracy=totals['correct']/totals['n'],agreement=totals['same']/totals['n'],fresh_accuracy=totals['fresh_correct']/totals['fresh'])
 print('Shift replay',len(row)//2,'candidate orders,',n,'saved decisions.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 shifts()
 service()
