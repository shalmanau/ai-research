"""Verify first-layer lookahead and left secants against serial causal execution.
Toy RMS decoder in float64 using an ordinary softmax and position rotations.
"""
from fractions import Fraction
import numpy as np
from check_bi_grid import grid


def normalize(h):
    return h/np.sqrt(1.e-6+np.mean(h*h))


def rotated(q,pos):
    x,y=np.split(q,2)
    a=pos*.5**np.arange(len(x))
    return np.r_[x*np.cos(a)-y*np.sin(a),x*np.sin(a)+y*np.cos(a)]


def run(x,weights,counts,parallel,rule,L=6):
    n,d=x.shape
    D=len(weights)
    cache={}
    h=x.copy()
    age=np.zeros(n,dtype=int)
    def project(z,pos,layer):
        q,k,v,o=weights[layer]
        z=normalize(z)
        return rotated(q@z,pos),np.stack((rotated(k@z,pos),v@z))
    def write(i,j,layer):
        assert age[i]==j
        q,kv=project(h[i],i,layer)
        if (i,j,layer) in cache:
            assert np.array_equal(kv,cache[i,j,layer])
        else:
            cache[i,j,layer]=kv
        return q
    def past(i,j,layer,r):
        if j==0:
            return cache[r,0,layer]
        K,R=counts[i],counts[r]
        b,res=divmod((j-1)*(R-1),K-1)
        b+=1
        z=cache[r,b,layer]
        if res==0:
            return z
        if layer==0 and rule in ("first","hybrid") and b+1<R:
            return z+(res/(K-1))*(cache[r,b+1,layer]-z)
        if rule=="hybrid" and b>=2:
            return z+(res/(K-1))*(z-cache[r,b-1,layer])
        return z

    def process(group):
        for d0 in range(D):
            q={i:write(i,j,d0) for i,j in group}
            for i,j in group:
                read=[past(i,j,d0,r) for r in range(i)]+[cache[i,j,d0]]
                z=np.stack(read)
                scores=z[:,0]@q[i]/np.sqrt(d)
                soft=np.exp(scores-scores.max())
                h[i]+=weights[d0,3]@(soft@z[:,1]/soft.sum())
                h[i]+=.01*np.sin(normalize(h[i]))
        for i,j in group:
            assert age[i]==j
            if j==0:
                h[i]*=(counts[i]-1)/(L-1)
            age[i]+=1
            if parallel and rule in ("first","hybrid") and j+1<counts[i]:
                write(i,j+1,0)

    if parallel:
        process([(i,0) for i in range(n)])
        for point in grid(counts):
            group=[]
            for i,K in enumerate(counts):
                t=point*(K-1)
                if t.denominator==1:
                    group.append((i,int(t)+1))
            process(group)
    else:
        for i,K in enumerate(counts):
            for j in range(K):
                process([(i,j)])
    assert np.array_equal(age,counts)
    assert len(cache)==sum(counts)*D
    return h,cache


def tests():
    rng=np.random.default_rng(576028)
    cases=0
    worst=0.
    for D in (1,2,4):
        for counts in [[9,3]*4,[2,6,6,2,4,3,5,8,7],[6]*8,[5,9,4,7,3,8,4,2]]:
            n=len(counts)
            x=rng.normal(size=(n,8))
            w=rng.normal(scale=.25,size=(D,4,8,8))
            ref=None
            for rule in ("floor","first","hybrid"):
                a,ac=run(x,w,counts,False,rule)
                b,bc=run(x,w,counts,True,rule)
                err=max(abs(a-b).max(),max(abs(ac[k]-bc[k]).max() for k in ac))
                worst=max(worst,err)
                assert err<1.e-11
                if len(set(counts))==1 and ref is not None:
                    assert abs(a-ref).max()<1.e-11
                # A changed budget and embedding strictly to the right cannot change this prefix.
                altered=x.copy()
                altered[4:]=rng.normal(size=x[4:].shape)
                z,_=run(altered,w,counts[:4]+[2]*(n-4),True,rule)
                assert abs(a[:4]-z[:4]).max()<1.e-11
                ref=a
                cases+=1
    print("phase compared with serial",cases,"worst error on KV and states",worst)
    print("equal uniform budgets and changed future controls passed")


if __name__=="__main__":
    tests()
