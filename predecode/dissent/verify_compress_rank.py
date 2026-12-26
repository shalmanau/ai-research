"""Recount all partial assignments, first-moment controls and service predictions."""
from verify_spectrum import ROOT,TASKS,LANG,equal,data
from collections import defaultdict
import numpy as np
import csv,sys
D=384
def write(name,items):
 with (ROOT/('compress_rank_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def run(samples):
 source=data('compression_moment/source.npz')
 totals=[];rows=[];cases=defaultdict(list)
 stable=0
 for j,l in enumerate(LANG):
  dev=l in ['ru','ko'];group='dev2' if dev else 'held14'
  for k,policy in [(320,'top'),(256,'top'),(192,'top'),(192,'random')]:
   random=policy=='random';key=f'{l}_{k}'
   ref=data('compression_local/'+key+'.npz')
   z=data('compression_rank/'+key+'_'+policy+'.npz')
   for name in ['test','training','local']:equal(z[name],ref[name])
   equal(z['training'],source['training'])
   assert len(set(z['training'])|set(z['local'])|set(z['test']))==2*1536+2974
   rng=np.random.default_rng(851101+1000*j+k+100000*random)
   truth=rng.permutation(D)[:k] if random else rng.permutation(ref['actual'])
   equal(truth,z['oracle']);assert z['target'].shape==(k,k)
   equal(np.sort(z['estimate_source']),np.arange(D))
   equal(np.sort(z['estimate_target']),np.arange(k)*(D/k if random else 1))
   label='plus' if z['fit'].argmax()==0 else 'minus'
   equal(z['bidirectional'],z[label]);equal(z['bidirectional_zero'],z[label+'_zero'])
   if not random:
    prev=data('compression_moment/'+key+'.npz')
    idx=np.full(D,-1,int);idx[ref['actual']]=np.arange(k)
    x=idx[truth]
    equal(prev['target'][np.ix_(x,x)],z['target'])
    stable+=int(np.sum(z['pred_oracle']==ref['pred_oracle']))
   if samples and dev:
    from compress_rank import estimate
    maps=estimate(source['S'],z['target'],random)
    for name,p in maps.items():
     if name!='fit':equal(z[name],p)
   for method in ['oracle','bidirectional','bidirectional_zero']+([] if random else ['true_means_ranks','true_means_ranks_zero']):
    pi=z[method]
    assert len(set(pi))==len(pi)==k and min(pi)>=0 and max(pi)<D
    rec=dict(language=l,group=group,width=k,policy=policy,method=method,hits=int((pi==truth).sum()),slots=k,support=len(set(pi)&set(truth)),perfect=int(np.array_equal(pi,truth)))
    if 'pred_'+method in z:
     answers=z['pred_'+method];reference=ref['original'];gold=ref['gold']
     if rec['perfect']:equal(answers,z['pred_oracle'])
     assert answers.shape==(2,2974)
     for i,t in enumerate(TASKS):
      rec[t+'_correct']=int((answers[i]==gold[i]).sum())
      rec[t+'_same']=int((answers[i]==reference[i]).sum())
      rec[t+'_oracle']=int((answers[i]==z['pred_oracle'][i]).sum())
    else:
     for t in TASKS:
      for metric in ('correct','same','oracle'):rec[t+'_'+metric]=None
    rows.append(rec)
    for cohort in (group,'all16'):cases[cohort,k,policy,method].append(rec)
 for (group,k,policy,m),batch in cases.items():
  n={'dev2':2,'held14':14,'all16':16}[group];assert len(batch)==n
  row=dict(group=group,width=k,policy=policy,method=m,languages=n)
  for key in ('hits','slots','support','perfect'):row[key]=sum(x[key] for x in batch)
  row.update(position_accuracy=row['hits']/row['slots'],coverage=row['support']/row['slots'])
  for t in TASKS:
   for met in ('correct','same','oracle'):
    key=t+'_'+met
    row[key]=None if batch[0][key] is None else sum(r[key] for r in batch)/(2974*n)
  totals.append(row)
  if group in ('held14','all16'):print(group,k,policy,m,row['hits'],row['slots'],row['perfect'],row['massive_correct'],row['intents_correct'])
 assert len(rows)==16*(3*5+3) and len(totals)==3*(3*5+3)
 write('rows',rows);write('summary',totals)
 print('Checked',len(rows),'maps and',16*(3*3+2)*2*2974,'decisions including reference controls.')
 print('Oracle answers stable under reordering retained inputs:',stable,'/',16*3*2*2974)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--samples' in sys.argv)
