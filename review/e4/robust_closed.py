"""Exploratory search for fractional robust lower endpoints or a local formula."""
import numpy as np
from reader import series
from robust import query


def blockgraph(query,m,k,d):
    batch=len(query)
    n=(query.shape[1]+1)//2
    distance=np.full((batch,2*n,2*n),1.e6)
    S=np.arange(n)
    E=S+n
    distance[:,S,S]=0
    distance[:,E,E]=0
    distance[:,S,E]=-np.maximum(0,query[:,:n]-d)
    distance[:,E,S]=np.minimum(m,query[:,:n]+d)
    distance[:,S[:-1],E[1:]]=-np.maximum(0,query[:,n:]-d)
    distance[:,E[1:],S[:-1]]=np.minimum(m,query[:,n:]+d)
    distance[:,S[1:],S[:-1]]=0
    distance[:,E[1:],E[:-1]]=0
    for j in range(2*n):
        distance=np.minimum(distance,distance[:,:,j:j+1]+distance[:,j:j+1,:])
    # Negative shortest distances from S_i to E_(j-k) define benefits (j indexes the next special edge).
    matrix=-distance[:,S[:,None],np.maximum(0,S[None,:]-k)+n]
    single=np.diagonal(matrix,axis1=-2,axis2=-1).max(axis=-1)
    # Check that all cycles have nonpositive excess at this bound.
    excess=matrix-single[:,None,None]
    for j in range(n):
        excess=np.maximum(excess,excess[:,:,j:j+1]+excess[:,j:j+1,:])
    fail=np.nonzero(np.diagonal(excess,axis1=-2,axis2=-1).max(axis=1)>0)[0]
    return single,fail

def random():
    rng=np.random.default_rng(57619)
    for h in range(3,22):
        for k in range(1,min(9,h+1)):
            for mode in range(2):
                m=[7,51][mode]
                x=rng.random((512,m,h))<rng.random((512,1,h))
                # Additional correlated plateaux.
                for t in range(1,h):
                    x[:,:,t]=np.where(rng.random((512,m))<0.45,x[:,:,t-1],x[:,:,t])
                qs=query(x,k).astype(np.int16)
                val,bad=blockgraph(qs,m,k,mode+1)
                if len(bad):
                    i=bad[0]
                    print("failure",h,k,m,mode+1,qs[i],val[i])
                    return
        print("checked",h)
if __name__=="__main__":random()
