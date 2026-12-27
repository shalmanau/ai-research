"""Independent simulator tests of the recovery algorithm and the sign-sum counter."""
from intsafe.zero_pairs import decode,digits,probes
import numpy as np
from itertools import combinations

def all_mates(left,out=()):
    if not left:
        yield out;return
    i=left[0]
    for j in left[1:]:
        yield from all_mates([a for a in left[1:] if a!=j],out+(i,j))

def simulate(p,w):
    # Simulate the full operation independently, including compensation.
    t=w[list(p)].astype('i4')*255
    return (np.clip(t[::2]+t[1::2],-32768,32767).sum(0)-t.sum(0))[None,:].astype('i4')
def test(p,n):
    k=len(p)
    got=decode(k,n,lambda w:simulate(p,w))
    expect=np.empty(k,'i4')
    for i,j in zip(p[::2],p[1::2]):expect[i]=j;expect[j]=i
    assert np.array_equal(got,expect)
    assert decode(k,n,lambda w:np.zeros((2,n),'i4')) is None
    return 1
def main():
    small=sum(test(p,n) for k in (2,4,6,8) for p in all_mates(list(range(k))) for n in (1,3,k,2*k+1))
    print('full enumeration K=2..8 even, four widths',small)
    g=np.random.default_rng(41360056)
    large=0
    for k in (16,62,64,66,128,768,1024,3072,4094,4096):
        for r in range(2 if k>1024 else 6):
            large+=test(g.permutation(k),min(768,k+r))
    print('random',large,'up to 4096')
    # Sign sum also at the asymmetric endpoints.
    v=np.arange(-65280,65281,dtype='i4')
    assert np.array_equal(np.clip(v,-32768,32767)+np.clip(-v,-32768,32767),-(abs(v)>=32768).astype('i4'))
    for mode in ('noise','row','mix','self','out','cycle'):
        def wrong(w):
            z=np.repeat(simulate([2,0,3,1],w),2,0)
            if mode=='noise':z[0,0]+=1;z[1,0]+=1
            if mode=='row':z[1,1]=0
            if mode=='mix':z[:,1]=0
            if mode=='self':z[:,0]=127
            if mode=='out':z[:,0]=255*64-128
            if mode=='cycle':z[:]=255*np.array([2,3,4,1])-128
            return z
        try:decode(4,4,wrong)
        except ValueError:pass
        else:raise AssertionError(mode)
    print('signed sums',len(v),'corrupt traces rejected',6)
    # Largest code alphabet with fixed negative sentinel -a, other values -b,
    # x=z=255. Every weak pair must be safe and every probe must be nonzero.
    q=[]
    for a in range(1,129):
        good=[b for b in range(1,129) if 2*b*255<=32768 and (a+b)*255>32768]
        q.append((len(good),a))
    assert max(q)==(64,128)
    print('maximum nonzero alphabet',max(q))
if __name__=='__main__':main()
