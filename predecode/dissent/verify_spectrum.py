"""Read-only, offline checks of the weak-spectrum reports. Python and NumPy only."""
from pathlib import Path
import numpy as np
from collections import defaultdict
import csv,json
ROOT=Path(__file__).resolve().parent/'results'
LANG='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
TASKS=('massive','intents')
GROUPS=('small','second','third')
C=np.arange(384)
def data(name):
 with np.load(ROOT/name,allow_pickle=False) as f:return dict(f)
def table(name,*keys):
 with (ROOT/f'channel_{name}.csv').open() as f:z=list(csv.DictReader(f))
 rows={tuple(x[k] for k in keys):x for x in z}
 assert len(rows)==len(z)
 return rows
def equal(a,b):
 assert np.array_equal(a,b)
def check(row,**vals):
 for key,value in vals.items():
  if isinstance(value,(int,np.integer)):assert int(row[key])==value,(key,row[key],value)
  else:assert np.isclose(float(row[key]),value,rtol=0.,atol=5.e-10),(key,row[key],value)
def main():
 if not __debug__:raise SystemExit('Run without -O')
 methods=('bottom2','lifted','second','target_exchange','both_exchange','placebo','bottom3_exchange')
 null=table('null_summary','condition','method')
 swap=table('swap_summary','condition','method')
 decisions=table('spectral_summary','method','task')
 details=table('spectral_rows','language','condition','method','task')
 splits=table('spectral_splits','language','condition')
 mechanism=table('swap_mechanism','language','condition')
 counts=defaultdict(list);combined=defaultdict(list)
 shared=None
 removed=0
 for i,l in enumerate(LANG):
  base=data(f'channels/{l}_full.npz')
  if shared is None:shared=base['training'],base['test']
  equal(base['training'],shared[0]);equal(base['test'],shared[1])
  assert len(set(shared[0])|set(shared[1])|set(base['calibration']))==6046
  for j,r in enumerate(GROUPS):
   name=f'{l}_{r}.npz'
   a=data('channel_null/'+name)
   b=data('channel_swap/'+name)
   z=data('channel_spectral/'+name)
   p=z['permutation']
   seed=731389+71*i if j==0 else 732914+97*i+j
   equal(p,np.random.default_rng(seed).permutation(384))
   equal(z['calibration'],base['calibration'][j*512:(j+1)*512])
   for key in ('test','gold','original','training'):equal(z[key],base[key])
   for source in (a,b):
    equal(source['permutation'],p)
    equal(source['target' if source is a else 'calibration'],z['calibration'])
    equal(source['source' if source is a else 'training'],z['training'])
   masks=z['fresh'];dupes=z['dup']
   assert masks.shape==(2974,) and dupes.shape==(512,)
   removed+=int(dupes.sum())
   check(splits[l,r],n_source=1536,n_target=512,shared_ids=0,shared_spellings=dupes.sum(),test=2974,fresh=masks.sum())
   for key,value in json.loads(str(b['diagnostic'])).items():check(mechanism[l,r],**{key:value})
   for source,tag in [(a,'null'),(b,'swap')]:
    for m in [k[4:] for k in source if k.startswith('map_')]:
     pi=source['map_'+m]
     equal(np.sort(pi),C)
     hit=int((p[pi]==C).sum())
     counts[tag,r,m].append(hit)
     if tag!='null' or m not in ('joint','std_prior'):counts[tag,'all512',m].append(hit)
   for method in methods:
    source=a if method in ('bottom2','lifted') else b
    key='map_'+method
    equal(source[key],z[key])
    pi=z[key]
    hit=int((p[pi]==C).sum())
    y=z['pred_'+method]
    assert y.shape==(2,2974)
    if hit==384:equal(y,z['original'])
    if j==0 and source is b:equal(y,b['pred_'+method])
    for n,task in enumerate(TASKS):
     ok=y[n]==z['gold'][n];same=y[n]==z['original'][n]
     values=dict(hits=hit,channels=384,n=2974,correct=ok.sum(),original_correct=(z['original'][n]==z['gold'][n]).sum(),same=same.sum(),fresh=masks.sum(),fresh_correct=ok[masks].sum(),fresh_same=same[masks].sum())
     check(details[l,r,method,task],**values)
     combined[method,task].append(values)
 assert removed==425
 for (tag,r,method),values in counts.items():
  source=null if tag=='null' else swap
  hits=sum(values);total=384*len(values)
  check(source[r,method],hits=hits,channels=total,runs=len(values),fraction=hits/total,perfect=sum(k==384 for k in values))
 for key,items in combined.items():
  assert len(items)==48
  vals={k:sum(z[k] for z in items) for k in items[0]}
  check(decisions[key],**vals,accuracy=vals['correct']/vals['n'],agreement=vals['same']/vals['n'])
 print('Checked 48 calibrations,',sum(len(v) for v in combined.values())*2974,'decisions across',len(methods),'methods,',removed,'repeated calibration rows.')
if __name__=='__main__':main()
