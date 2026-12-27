"""Additional cross-audit against the earlier E5 difference constraints."""
from review.e4 import box
from experiments.episodes import bands
from experiments.episodes.quant import extract
import numpy as np
rng=np.random.default_rng(8143)
done=[0,0]
for rep in range(6000):
 n=int(rng.integers(1,35));k=int(rng.integers(1,n+10))
 m=int(rng.integers(1,150))
 if rep%3==0:
  wx,vx=rng.integers(0,m+1,size=(2,n)),rng.integers(0,m+1,size=(2,n-1))
  wl,wu=wx.min(0),wx.max(0);vl,vu=vx.min(0),vx.max(0)
 elif rep%3==1:
  w=rng.integers(0,m+1,size=n)
  v=np.minimum(w[:-1],w[1:])
  wl=w-rng.integers(0,m+1,size=n);wu=w+rng.integers(0,m+1,size=n)
  vl=v-rng.integers(0,m+1,size=n-1);vu=v+rng.integers(0,m+1,size=n-1)
 else:
  x=extract(rng.random((m,n+k-1))<rng.uniform(.5,1),k)
  delta=rng.integers(0,5,size=(2,len(x)))
  wl,wu=(x-delta[0])[:n],(x+delta[1])[:n]
  vl,vu=(x-delta[0])[n:],(x+delta[1])[n:]
 vals=[z.tolist() for z in [wl,wu,vl,vu]]
 candidate=box.sharp(*vals,k,total=m)
 try: truth=bands.Bands(k,*vals,m=m,integer=True).range()
 except ValueError: truth=None
 assert truth==candidate,(rep,n,k,m,vals,truth,candidate)
 done[int(candidate is not None)]+=1
print(sum(done),done)
