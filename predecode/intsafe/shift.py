"""Exact weight-independent preparation of U8 activations for a pair-saturating dot product.

The reference vectorization favours readability. choose() returns the optimal
number of nonzero residual cells under a single byte reflection and translation per row.
"""
from pathlib import Path
import numpy as np
CENTRES=np.arange(128,dtype=np.int32)
def counts(a,maxv=255):
    n=len(a)
    addr=(maxv+1)*np.arange(n,dtype=np.int64)[:,None]+a
    return np.bincount(addr.ravel(),minlength=(maxv+1)*n).reshape(n,maxv+1)
def curves(x):
    y=x.astype(np.int16,copy=False)
    s=y[:,::2]+y[:,1::2]
    allh=counts(y);low=allh.cumsum(1)-allh
    hist=counts(s,510)
    upper=s.shape[1]-hist.cumsum(1)[:,256+2*CENTRES]
    return low[:,:128]+upper
def choose(x):
    if x.dtype!=np.uint8 or x.ndim!=2 or x.shape[1]%2:raise ValueError('M by even K uint8 required')
    scores=np.concatenate([curves(x),curves(255-x)],axis=1)
    j=np.argmin(scores,axis=1)
    return j>=128,j%128,scores[np.arange(len(x)),j]
def interval(x):
    """Minimum corrections when every dense input byte lies in the same interval [c,c+128]."""
    h=counts(x.astype(np.int16));s=h.cumsum(axis=1)
    return x.shape[1]-(s[:,128:]-(s-h)[:,:128]).max(1)
def split(x):
    flip,c,minimum=choose(x)
    y=np.where(flip[:,None],255-x,x).astype(np.int32)
    d=np.maximum(0,y-c[:,None])
    excess=np.maximum(0,d[:,::2]+d[:,1::2]-256)
    # Either member can absorb the surplus, since both are at most 255.
    d[:,::2]-=excess
    r=y-c[:,None]-d
    assert (d>=0).all() and (d<=255).all() and np.max(d[:,::2]+d[:,1::2])<=256
    assert np.array_equal((r!=0).sum(1),minimum)
    assert int(max(minimum))<=x.shape[1]//4
    return d.astype('u1'),r,flip,c
def total(x,w,za=0):
    d,r,flip,c=split(x)
    from intsafe.test_packing import saturate
    v=saturate(d,w,0)+r@w.astype(np.int32)
    sign=1-2*flip.astype(np.int32)
    correction=sign*c+255*flip-za
    return sign[:,None]*v+correction[:,None]*w.astype(np.int64).sum(0)
def check():
    from intsafe.test_packing import product_check,saturate
    rng=np.random.default_rng(814279)
    z=np.arange(256)
    ex=np.asarray(np.meshgrid(z,z),dtype=np.int16).reshape(2,-1).T
    corner=np.array([[-128,-128],[-128,127],[127,127],[127,-128]],np.int32)
    raw=ex@corner.T
    assert np.array_equal(ex.sum(1)<=256,((raw>=-32768)&(raw<=32767)).all(axis=1))
    print('all activation pairs',len(ex),'safe',int((ex.sum(1)<=256).sum()),flush=True)
    # Independent optimum for one pair with targets u,v. If they can both stay,
    # cost is zero. Otherwise the best possible number of unchanged bytes is the
    # maximum of {staying left if admissible, staying right if admissible, 0}.
    count=0
    for start in range(0,len(ex),512):
        a=ex[start:start+512];r=curves(a)
        u=a[:,:1].astype(int)-CENTRES;v=a[:,1:].astype(int)-CENTRES
        both=(u>=0)&(v>=0)&(u+v<=256)
        one=(u>=0)|(v>=0)
        direct=np.where(both,0,np.where(one,1,2))
        assert np.array_equal(r,direct);count+=direct.size
    print('pair and offset optima',count,flush=True)
    for k in range(2,258,2):
        a=np.zeros((1,k),np.uint8);a[:,:2*(k//4)]=255
        assert int(choose(a)[2][0])==k//4
    n=diff=0
    for k in range(2,102,2):
        for j in range(3):
            x=rng.integers(0,256,(19,k),dtype='u1')
            w=rng.integers(-128,128,(k,29),dtype='i1')
            za=int(rng.integers(0,256))
            x[0]=255;x[1]=0;w[:,0]=-128;w[:,1]=127
            ref=product_check(x,w,za)
            n+=ref.size;diff+=int(np.sum(ref!=saturate(x,w,za)))
            assert np.array_equal(ref,total(x,w,za))
            assert np.all(choose(x)[2]<=interval(x))
    print('sharp constructions',128,'exact outputs',n,'ordinary differences',diff,'recovered differences 0',flush=True)
if __name__=='__main__':check()
