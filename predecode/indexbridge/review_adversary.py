"""One fixed dense S8 matrix. Same input histogram and same zero point.
Every output can be the unique channel suffering positive pair saturation.
"""
from pathlib import Path
import math,json
import numpy as np
W=[(127,45),(122,59),(115,72),(106,85)]
W+=list((b,a) for a,b in reversed(W))
X=[(255,28),(224,96),(207,127),(191,150)]
X+=list((b,a) for a,b in reversed(X))
def row(target,pairs=384):
    assert pairs>=15
    a,b=divmod(target,8)
    z=[(v,0) for i,t in enumerate(X) if i!=b for v in t]
    z+=[(160,160)]*(pairs-15)
    z.insert(a,X[b])
    return np.asarray(z,dtype='i4')
def matrix(pairs=384):
    n=8*pairs
    w=np.zeros((pairs,2,n),dtype='i4')
    w[:,0,:]=127;w[:,1,:]=-127
    for i in range(n):
        a,b=divmod(i,8)
        w[a,:,i]=np.negative(W[b])
    return w
def run():
    pairs=384;n=8*pairs
    weights=matrix(pairs)
    assert np.min(np.abs(weights))>0 and np.abs(weights).max()==127
    ref=np.sort(row(0).ravel())
    assert ref[0]==0 and ref[-1]==255
    local=np.asarray(X)@np.asarray(W).T
    assert (local>32768).sum()==8 and (local.diagonal()>32768).all()
    violations=0
    for i in range(n):
        r=row(i)
        assert np.array_equal(np.sort(r.ravel()),ref)
        v=np.maximum(r@np.asarray(W).T-32768,0).ravel()
        assert np.count_nonzero(v)==1 and v.argmax()==i
        violations+=v.size
    full=0
    for i in np.r_[0:8,n//2:n//2+8,n-8:n]:
        r=row(i)
        products=weights[:,0,:]*r[:,0,None]+weights[:,1,:]*r[:,1,None]
        actual=(np.clip(products,-32768,32767)-products).sum(0)
        assert np.count_nonzero(actual)==1 and actual[i]==local[i%8,i%8]-32768
        full+=int(products.size)
    return dict(rows=2*pairs,outputs=n,targets=n,raw_hist_equal=True,minimum=int(np.min(np.abs(weights))),
                maximum=int(np.max(np.abs(weights))),scores=(local.diagonal()-32768).tolist(),
                all_channels_checked=violations,actual_products=full,top16=16/n)
if __name__=='__main__':
    data=run();print(data)
    Path('review_adversary.json').write_text(json.dumps(data,indent=2))
