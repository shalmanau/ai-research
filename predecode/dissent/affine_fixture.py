"""Check eight English MASSIVE examples using only NumPy and two small modules."""
from pathlib import Path
import numpy as np
from affine_update import recover,rewrite
from affine_adjust import encode,brackets
with np.load(Path(__file__).parent/'examples/affine/examples.npz') as res:q=dict(res)
y=q['y'].astype('d')
g=q['gain'].astype('d');b=q['bias'].astype('d')
r=q['radius'].astype('d')
def report(tag,x,limit,edits):
 _,lengths=recover(x,g,b)
 err=abs(lengths/r-1.)
 assert err.max()<limit
 distances=[]
 for target,a,c in [('strip',np.ones_like(g),np.zeros_like(b)),('donor',q['donor_gain'],q['donor_bias'])]:
  edited=rewrite(x,g,b,a,c)
  distances.append(np.linalg.norm(edited-q[target],axis=1).max())
 assert max(distances)<edits
 print(f'{tag:16s}  max. relative length error {err.max():.7g}   max. L2 on both updates {max(distances):.7g}')
report('FP32',y,7.e-5,5.e-5)
for fmt in ('fp16','int8'):
 lo,hi,_,_=brackets(y,fmt)
 for key,radius in [('measured',None),('original',r)]:
  z=encode(y,g,b,fmt,radius)
  if fmt=='fp16':x=z.astype('d')
  else:x=z[0].astype('d')*z[1].astype('d')[:,None]
  assert np.all((x==lo)|(x==hi))
  report(fmt+' '+key,x,9.e-5 if radius is None else (2.e-6 if fmt=='fp16' else 6.e-5),.0004 if fmt=='fp16' else .011)
