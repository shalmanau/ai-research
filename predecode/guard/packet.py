"""CT. Explicit fixed-size packets of indices and 1/8-bit log ratios. No absolute q or target needed."""
import numpy as np
from guard import race,race_sparse
SIZES=(8,32,128)
def size(dim):return 2 if dim<=65536 else 3
def encode(q,k,indices=None):
    """Fixed k and dimension known out of band. No special or variable-length words."""
    assert 0<k<=len(q)<=1<<24
    b=size(len(q))
    ids=indices[:k] if indices is not None else race_sparse.small(-q,k)
    values=q[ids]
    a=np.empty((k,b+1),dtype=np.uint8)
    a[:,:b]=ids.astype('<u4').view(np.uint8).reshape(k,4)[:,:b]
    a[:,b]=np.minimum(255,np.rint(8.*(np.log2(values[0])-np.log2(values)))).astype(np.uint8)
    return a.tobytes()
def decode(packet,dim,k):
    b=size(dim)
    if k<1 or k>dim or dim>2**24 or len(packet)!=k*(b+1):raise ValueError('dimension')
    a=np.frombuffer(packet,np.uint8).reshape(k,b+1)
    ids=np.zeros((k,4),dtype=np.uint8)
    ids[:,:b]=a[:,:b]
    known=ids.reshape(-1).view('<u4')
    if known.max()>=dim or len(np.unique(known))!=k or a[0,b]!=0 or np.any(a[1:,b]<a[:-1,b]):
        raise ValueError('word range, order, count or normalization')
    return known,np.exp2(a[:,b].astype(np.float64)/-8.)
def rank(msg,dim,k,e,y):
    ids,relative=decode(msg,dim,k)
    times=e[ids]/relative
    hit=np.flatnonzero(ids==y)
    if len(hit)==0:return 65
    t=times[hit[0]]
    return min(65,1+int(((times<t)|((times==t)&(ids<y))).sum()))
def compare(label,pos,a,b,temp=.8,extra=True):
    y,r=race_sparse.compare(label,pos,a,b,temp,extra)
    q=race.probability(b,temp)
    dim=len(q);e=race.clocks(label,pos,dim)
    keys=race_sparse.small(-q,max(SIZES))
    packets=[encode(q,k,keys) for k in SIZES]
    r['q8']=[rank(m,dim,k,e,y) for m,k in zip(packets,SIZES)]
    # Only the first token of the shifted rule is by relative arrival time.
    winner=int(np.argmin(e/q));dt=e[winner]/q[winner]
    residual=e-dt*q
    residual[winner]=-np.inf
    r['residual']=race.before(residual,y)
    assert (r['residual']==1)==(r['r']==1)
    for k,j in zip(SIZES,r['q8']):
        assert j==65 or j<=k
    return y,r
def test():
    g=np.random.default_rng(945318);cases=0
    for v in (256,49152,65536,65537,151936):
        for i in range(19):
            u=g.uniform(-200,0,v)
            if i%7==0:u.fill(0.)
            if i==6:u[-1]=50.
            q=np.exp(u);q/=q.sum()
            e=g.standard_exponential(v)
            order=np.lexsort((np.arange(v),-q))
            for k in SIZES:
                blob=encode(q,k);ids,prob=decode(blob,v,k)
                assert np.array_equal(ids,order[:k]) and len(blob)==k*(2+(v>65536)+1)
                # Independent byte interpreter.
                b=2+(v>65536);t=b+1
                flat=[(int.from_bytes(blob[j:j+b],'little'),blob[j+b]) for j in range(0,len(blob),t)]
                assert [j for j,c in flat]==list(map(int,order[:k]))
                assert [c for j,c in flat]==[min(255,round(8*np.log2(q[order[0]]/q[j]))) for j,c in flat]
                actual=sorted(flat,key=lambda item:(e[item[0]]*2.**(item[1]/8),item[0]))
                inv={j:n for n,(j,c) in enumerate(actual,1)}
                for y in (ids[0],ids[-1],ids[3],ids[k//2],order[k],order[-1]):
                    assert rank(blob,v,k,e,y)==min(65,inv.get(y,65))
                    cases+=1
                for bad in [blob[:-1],bytes(t)*k,b'\xff'*len(blob)]:
                    try:decode(bad,v,k)
                    except ValueError:pass
                    else:raise AssertionError
    print('fixed-width packets, independent reader and ranks',cases)
if __name__=='__main__':test()
