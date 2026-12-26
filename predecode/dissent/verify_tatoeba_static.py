"""Recount all earlier fixed textual and input-table probes and compare aggregate outputs."""
from verify_tatoeba import LANGS,ROOT
from collections import defaultdict
import json,csv,numpy as np

def load(name,*cols):
 with (ROOT/('tatoeba_'+name+'.csv')).open() as f:raw=list(csv.DictReader(f))
 items={tuple(row[c] for c in cols):row for row in raw}
 assert len(items)==len(raw)
 return items
def require(row,**vals):
 for key,value in vals.items():
  if isinstance(value,(int,np.integer)):assert int(row[key])==value,(key,row[key],value)
  else:assert np.isclose(float(row[key]),value,rtol=0.,atol=5.e-10),(key,row[key],value)
def run():
 totals=load('summary','method')
 languages=load('by_language','language')
 trials=load('all','language','method')
 rows=defaultdict(list);count=0
 for l in LANGS:
  with np.load(ROOT/f'tat/{l}.npz') as raw:z=dict(raw)
  n=548 if l=='tha' else 1000
  rng=np.random.default_rng(111)
  x=rng.choice(n,n,replace=False);y=x[rng.permutation(n)]
  assert np.array_equal(x,z['source']) and np.array_equal(y,z['target'])
  events=json.loads((ROOT/f'tat/{l}.json').read_text())
  assert len({r['method'] for r in events})==len(events)==11
  for r in events:
   m=r['method'];a=z[m+'_left'];b=z[m+'_right'];ref=trials[l,m]
   assert ref['sha']==r['sha'] and r['language']==l
   assert a.shape==b.shape==(n,) and min(a.min(),b.min())>=0 and max(a.max(),b.max())<n
   if m.endswith('_opt'):assert np.array_equal(b[a],np.arange(n))
   left=int(sum(x==y[a]));right=int(sum(y==x[b]));score=(left+right)/(2*n)
   for each in [r,ref]:require(each,left=left,right=right,score=score,n=n)
   require(languages[l,],**{m:score})
   rows[m].append((n,left,right,score))
   count+=1
 assert count==220
 for m,data in rows.items():
  assert len(data)==20
  n,left,right,score=np.array(data).T
  require(totals[m,],n_languages=len(data),queries=2*int(n.sum()),left=int(left.sum()),right=int(right.sum()),
    score=score.mean(),median=np.median(score),pooled=(left.sum()+right.sum())/(2*n.sum()),minimum=score.min(),maximum=score.max())
 print('Verified',count,'paired static trials for',len(LANGS),'languages.')
 if (ROOT/'tatoeba_neural_summary.csv').is_file():
  neural=load('neural_summary','method')
  assert len(neural)==27
  for k,r in neural.items():
   require(totals[k],queries=int(r['queries']),score=float(r['score']),median=float(r['median']),pooled=float(r['pooled']))
  print('Verified agreement of all aggregate neural scores.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
