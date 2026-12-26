from intsafe.packing import *
from itertools import combinations,product
import sys
def known(forbid):
    """Independent exhaustive optimum on tiny arbitrary graphs, not just interval test graphs."""
    n=forbid.shape[0]
    @lru_cache(maxsize=None)
    def best(mask):
        if not mask:return 0
        i=mask.bit_length()-1
        mask^=1<<i
        ans=1+best(mask)
        for j in range(i):
            if (mask>>j)&1 and not forbid[i,j]:ans=min(ans,best(mask^(1<<j)))
        return ans
    return best((1<<n)-1)
def check(forbid,lib):
    target=known(forbid)
    answer=np.empty(len(forbid),np.int32)
    got=lib.test_matching(forbid.ctypes.data,len(forbid),answer.ctypes.data)
    assert got==target
    for i,j in enumerate(answer):
        if j>=0:assert answer[j]==i and not forbid[i,j]
    return int(got>0)
def product_check(a,w,za=0):
    l=a.astype(np.int32)@w.astype(np.int32)
    assert not np.any(abs(l.astype(np.int64))>=2**31)
    return l-za*w.astype(np.int32).sum(0)
def saturate(a,w,za=0):
    # Every signed contribution is widened to int32 except the first pairwise sum.
    i=a.astype(np.int32);j=w.astype(np.int32)
    q=i[:,:,None]*j[None,:,:]
    if q.shape[1]%2:q=np.pad(q,((0,0),(0,1),(0,0)))
    z=q[:,0::2]+q[:,1::2]
    return np.clip(z,-32768,32767).sum(1)-za*j.sum(0)
def algebra(lib):
    a=np.arange(-128,128,dtype=np.int32)
    pairs0=np.stack(np.meshgrid(a,a),axis=-1).reshape(-1,2)
    endpoints=np.array(list(product([0,255],repeat=2)))
    z=pairs0@endpoints.T
    flag=(np.min(z,1)<-32768)|(np.max(z,1)>32767)
    assert np.array_equal(flag,np.abs(pairs0.sum(1))>128)
    print('full signed-byte pairs',len(flag),'all four corners, dangerous',flag.sum(),flush=True)
    total=bad=0
    rng=np.random.default_rng(12820479)
    for n in range(1,7):
        a,b=np.triu_indices(n,k=1)
        for q in range(2**len(a)):
            f=np.eye(n,dtype='u1')
            f[a,b]=f[b,a]=(q>>np.arange(len(a)))&1
            bad+=check(f,lib);total+=1
    print('exhaustive general graphs, n<=6',total,'no perfect matching',bad,flush=True)
    for i in range(1600):
        n=rng.integers(2,15).item()
        f=np.triu((rng.random((n,n))<rng.random()).astype('u1'),1)
        f=f+f.T+np.eye(n,dtype='u1')
        check(f,lib)
    print('additional general graphs 1600',flush=True)
    count=fail=0
    for i in range(600):
        m=int(rng.integers(1,16));n=int(rng.integers(1,65))
        w=rng.integers(-128,128,size=(m,n),dtype='i1')
        a=rng.integers(0,256,size=(11,m),dtype='u1')
        a[0]=255;a[1]=0
        za=int(rng.integers(0,256))
        perm,e,i0=safe(w,lib)
        wide=w.astype(np.int32)
        forbid=(np.abs(wide[:,None,:]+wide[None,:,:]).max(2)>128)
        np.fill_diagonal(forbid,True)
        assert e==(~forbid).sum()//2 and i0==forbid.all(1).sum()
        assert len(perm)-m==known(forbid)
        expected=product_check(a,w,za)
        corrected=saturate(a[:,perm],matrix(w,perm),za)
        assert np.array_equal(expected,corrected)
        count+=expected.size;fail+=int(np.sum(expected!=saturate(a,w,za)))
    print('matrix tests 600, output cells',count,'differences before',fail,'after 0',flush=True)
if __name__=='__main__':algebra(library(*sys.argv[1:]))
