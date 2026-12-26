"""Descriptive paired resampling for the complete two-language direct task comparisons."""
from pathlib import Path
import numpy as np
import csv
BASE=Path('results')
def main():
 rows=list(csv.DictReader((BASE/'channel_perturb_tasks.csv').open()))
 rng=np.random.default_rng(100297);intervals=[]
 for r in rows:
  if r['method']!='direct' or r['subset']!='all':continue
  n=int(r['n']);lost=int(r['lost']);gained=int(r['gained'])
  orig=next(s for s in rows if s['language']==r['language'] and s['task']==r['task'] and s['method']=='direct' and s['subset']=='all' and s['edit']=='full')
  assert n==2974 and int(r['correct'])-int(orig['correct'])==gained-lost
  samples=rng.multinomial(n,[lost/n,gained/n,1.-(gained+lost)/n],size=20000)
  low,high=np.quantile((samples[:,1]-samples[:,0])/n,[.025,.975])
  intervals.append(dict(edit=r['edit'],language=r['language'],task=r['task'],n=n,lost=lost,gained=gained,delta=(gained-lost)/n,low=low,high=high))
 assert len(intervals)==16*2*2
 with (BASE/'channel_perturb_intervals.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=intervals[0]);w.writeheader();w.writerows(intervals)
 for r in intervals:
  if r['edit'] in ['project','teacher','skip'] and r['task']=='intent':print(r)
if __name__=='__main__':main()
