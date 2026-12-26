"""Recover optimal whole-branch gains and an unconstrained two-dimensional lower bound."""
from pathlib import Path
import numpy as np
import csv
ROOT=Path(__file__).resolve().parent/'results'
OUT=ROOT/'channel_scale_control'
MULTI=('e5m','base','para')
def main():
 refs=list(csv.DictReader((ROOT/'channel_lineage_swaps.csv').open()))
 rng=np.random.default_rng(850149)
 with np.load(OUT/'permutations.npz') as z:assert np.array_equal(z['p'],np.stack([rng.permutation(1536) for _ in range(32)]))
 rows=[]
 for d in MULTI:
  with np.load(ROOT/f'channel_lineage/{d}.npz') as raw:ids=raw['idx'];length=raw['length']
  for f in MULTI:
   with np.load(OUT/f'{d}_{f}.npz') as raw:
    assert np.array_equal(ids,raw['ids']) and np.array_equal(length,raw['length'])
    assert len(set(ids))==1536 and length.sum()==20177
    xx=raw['xx'];zz=raw['zz'];xz=raw['xz']
   assert zz.shape==xz.shape==(35 if f=='e5m' else 3,2,2)
   for i,(z,u) in enumerate(zip(zz,xz)):
    second=MULTI[i] if i<3 else 'e5m'
    rot=i-3 if i>=3 else -1
    a,b,c=np.trace(xx),np.trace(z),np.trace(u)
    assert a>0. and b>0.
    alpha=-c/b
    def loss(s):return (a+2*s*c+s*s*b)/a
    free=loss(alpha);pos=loss(max(0.,alpha))
    gain=np.linalg.lstsq(z,-u.T,rcond=None)[0]
    matrix=np.trace(xx+u@gain+gain.T@u.T+gain.T@z@gain)/a
    assert np.isclose(matrix,1+np.trace(u@gain)/a)
    assert np.isclose(free,1-c*c/(a*b))
    assert -1.e-9<=matrix<=free+1.e-9 and free<=pos+1.e-9 and pos<=min(1.,loss(1.))+1.e-9
    ref=''
    if rot==-1 and (d in (f,second) or f==second):
     tgt=second if d==f else f
     mode='both' if f==second else 'first' if second==d else 'second'
     item=next(r for r in refs if r['readout']=='mean' and r['backbone']==d and r['donor']==tgt and r['mode']==mode)
     ref=float(item['suppression_e5']);assert np.isclose(ref,loss(1.),rtol=1.e-8,atol=1.e-9)
    rows.append(dict(recipient=d,first=f,second=second,shuffle=rot,branch_ratio=b/a,correlation=c/np.sqrt(a*b),original=loss(1.),alpha=alpha,free=free,positive=pos,matrix=matrix,prior=ref))
 assert len(rows)==123 and sum(r['prior']!='' for r in rows)==21
 with (ROOT/'channel_scale_control_rows.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 for d in MULTI:
  p=[r for r in rows if r['recipient']==d and r['shuffle']>=0]
  q=[r for r in rows if r['recipient']==d and r['first']==r['second']=='e5m' and r['shuffle']==-1][0]
  print(d,'E5 oracle',q['free'],q['matrix'],'most favorable shuffle',min(r['free'] for r in p),min(r['matrix'] for r in p))
 print('Checked 123 conditions with 21 direct swap reproductions.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 main()
