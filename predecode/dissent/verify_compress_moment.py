"""Offline measurements for the partial uncentered-moment experiment."""
from verify_spectrum import ROOT,TASKS,LANG,equal,data
from collections import defaultdict
import numpy as np
import csv,sys
D=384
WIDTHS=(320,256,192)
BASE=('oracle','graph','rank_graph','mean_graph','rank','fixed_variance','fixed_chosen')
SOLVED=('peak','peak_rank','deflated')
def write(name,items):
 with (ROOT/('compress_moment_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def run(samples):
 source=data('compression_moment/source.npz')
 assert source['S'].shape==(D,D)
 details=[];summary=[];g=defaultdict(list)
 for l in LANG:
  dev=l in ['ru','ko'];group='dev2' if dev else 'held14'
  for k in WIDTHS:
   name=f'{l}_{k}.npz'
   ref=data('compression_local/'+name)
   z=data('compression_moment/'+name)
   for key in ['test','training','local','actual']:equal(ref[key],z[key])
   equal(z['training'],source['training'])
   assert len(set(z['training'])|set(z['local'])|set(z['test']))==2*1536+2974
   assert z['target'].shape==(k,k)
   for t in SOLVED[:2]:
    tag='plus' if z[t+'_fit'].argmax()==0 else 'minus'
    equal(z['map_'+t],z['map_'+t+'_'+tag])
   if samples and dev:
    from compress_moment import infer
    maps,diag=infer(source['S'],z['target'])
    for m,p in maps.items():equal(p,z['map_'+m])
   actual=z['actual']
   for method in [x[4:] for x in z if x.startswith('map_')]+list(BASE):
    bank=ref if method in BASE else z
    pi=bank['map_'+method];truth=ref['source_'+method] if method in BASE else actual
    assert len(set(pi))==len(pi)==k and min(pi)>=0 and max(pi)<D
    hits=int((pi==truth).sum());support=len(set(pi)&set(truth))
    assert hits<=support<=k
    entry=dict(group=group,language=l,width=k,method=method,hits=hits,slots=k,support=support,perfect=int(hits==k))
    if 'pred_'+method in bank:
     answers=bank['pred_'+method];reference=ref['original'];gold=ref['gold']
     if hits==k and np.array_equal(truth,actual):equal(answers,ref['pred_oracle'])
     assert answers.shape==(2,2974)
     for i,t in enumerate(TASKS):
      entry[t+'_correct']=int((answers[i]==gold[i]).sum())
      entry[t+'_same']=int((answers[i]==reference[i]).sum())
      entry[t+'_base']=int((reference[i]==gold[i]).sum())
    else:
     for t in TASKS:
      for metric in ('correct','same','base'):entry[t+'_'+metric]=None
    g[group,k,method].append(entry);details.append(entry)
 for (group,k,m),cases in g.items():
  n=len(cases);assert n==(2 if group=='dev2' else 14)
  row=dict(group=group,width=k,method=m,languages=n)
  for key in ('hits','slots','support','perfect'):row[key]=sum(r[key] for r in cases)
  row.update(position_accuracy=row['hits']/row['slots'],coverage=row['support']/row['slots'])
  for t in TASKS:
   for met in ('correct','same','base'):
    key=t+'_'+met
    row[key]=None if cases[0][key] is None else sum(r[key] for r in cases)/(2974*n)
  summary.append(row)
  if group=='held14' and m in SOLVED:print(k,m,row['hits'],row['slots'],row['perfect'],row['massive_correct'],row['intents_correct'])
 assert len(details)==16*3*15 and len(summary)==2*3*15
 write('rows',details);write('summary',summary)
 print('Checked',len(details),'maps and',16*3*10*2*2974,'decisions including reference controls.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--samples' in sys.argv)
