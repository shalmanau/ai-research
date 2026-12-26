"""Synthetic tests of extrapolation, ranking intervals, and partition-preserving readouts."""
import numpy as np


def rms(x):
    return np.sqrt(np.mean(x*x)+1.e-5)


def lnprob(z):
    return z-np.logaddexp.reduce(z)


def choose(z,group):
    return np.array([np.logaddexp.reduce(z[group==g]) for g in range(1+max(group))])


def partition(a,b,group,rate):
    # Every group is nonempty. The default complement uses rate zero.
    delta=(b-a)*rate[group]
    unadjusted=a+delta
    correction=(choose(unadjusted,group)-choose(a,group))[group]
    return np.stack([a,a+delta-correction,a+correction,unadjusted])


def bounds(base,slope,y):
    # Set of alpha at which y weakly beats every competitor.
    margin=base[y]-base
    velocity=slope[y]-slope
    if np.any((velocity==0)&(margin<0)):
        return np.inf,-np.inf
    a=velocity>0
    b=velocity<0
    low=np.max(-margin[a]/velocity[a],initial=-np.inf)
    high=np.min(-margin[b]/velocity[b],initial=np.inf)
    return low,high


def minimal_flip(p,b):
    # Move mass only from the old top a to the new top b.
    a=np.argmax(p)
    r=p.copy()
    if a==b:
        return r,0.
    third=np.max(p[(np.arange(len(p))!=a)&(np.arange(len(p))!=b)],initial=0.)
    h=max(.5*(p[a]-p[b]),third-p[b])
    r[a]-=h;r[b]+=h
    return r,h


def check():
    rng=np.random.default_rng(625189)
    cnt=0
    records=[]
    for d,v in [(3,6),(8,31),(10,517),(64,253)]:
        for i in range(120):
            W=rng.normal(size=(v,d))/np.sqrt(d)
            h8,h9,h10=rng.normal(size=(3,d))
            gain=rng.normal(size=d)
            E=W*gain
            hstar=2*h9-h8
            z8,z9,a,b=[E@h/rms(h) for h in (h8,h9,h10,hstar)]
            factor=rms(h8)/(2*rms(h9))
            raw=z9-factor*z8
            assert np.argmax(raw)==np.argmax(b)
            err=np.max(abs(b-(2*rms(h9)/rms(hstar))*raw))
            y=rng.integers(v)
            base=E@h9
            slope=E@(h9-h8)
            lo,hi=bounds(base,slope,y)
            for s in np.r_[0.,1.,rng.normal(size=7)]:
                assert (lo<=s<=hi)==(np.argmax(base+s*slope)==y)
            g=np.arange(v)%3;rng.shuffle(g)
            rate=np.r_[0.,1.,rng.uniform(-1.,2.)]
            z=partition(a,b,g,rate)
            lp=np.stack([lnprob(q) for q in z])
            group=np.stack([choose(q,g) for q in lp])
            assert np.max(abs(group[0]-group[1]))<1.e-9
            assert np.max(abs(group[2]-group[3]))<1.e-9
            cost=np.max(abs(lp[0]+lp[3]-lp[1]-lp[2]))
            # Add independent constants to each full readout before applying a sparse patch.
            ca,cb=rng.normal(size=2)
            altered=partition(a+ca,b+cb,g,rate)
            same=np.max(abs(lnprob(altered[1])-lp[1]))
            assert np.max(abs(lnprob(a+ca)-lp[0]))<1.e-9
            # A common offset of all unembedding rows changes switched group odds by exp(shift).
            delta=gain*(hstar/rms(hstar)-h10/rms(h10))
            shift=7.5
            v0=shift*delta/(delta@delta)
            Wa=W+v0
            alt=partition(Wa@(gain*h10/rms(h10)),Wa@(gain*hstar/rms(hstar)),g,rate)
            assert np.max(abs(lnprob(alt[1])-lp[1]))<1.e-9
            observed=choose(alt[3],g)-choose(z[3],g)
            assert np.max(abs(observed-observed[0]-shift*rate))<1.e-9
            # Direct sparse assembly, alternative scores evaluated for changed rows only.
            selected=g>0
            sparse=a.copy()
            sparse[selected]=W[selected]@(gain*hstar/rms(hstar))
            local_rate=np.r_[0.,1.,1.]
            change=partition(a,b,g,local_rate)
            assert np.max(abs(sparse-change[3]))<1.e-9
            # Smallest top-two transfer, using a tie in favor of b.
            p=np.exp(lp[0])
            c=np.argmax(b);u=np.argmax(a)
            q,t=minimal_flip(p,c)
            assert abs(q.sum()-1)<1.e-9 and q.min()>0 and q[c]>=q.max()-1.e-9
            if u!=c:
                assert np.log(q[c]/p[c])+1.e-9>=np.log(p[u]/q[u])
                q[u]+=t*1.e-6;q[c]-=t*1.e-6
                assert q[c]<q.max()
            records.append((err,cost,same));cnt+=1
    z=np.max(records,axis=0)
    assert np.max(z)<1.e-9
    print("tests",cnt,"ranking comparisons",9*cnt,"max extrapolation, NLL decomposition, invariance errors",z)


if __name__=="__main__":
    check()
