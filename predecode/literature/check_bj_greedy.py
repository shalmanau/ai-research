"""Sharp worst-case log loss for designated greedy transitions in a response tree.
Synthetic LP checks plus a diagnostic using already recorded per-token BJ scores.
"""
from pathlib import Path
import math
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import itertools
import numpy as np
from scipy.optimize import linprog
import sys


def solve(p,picks):
    v=p.shape[0]
    cost={}
    def rec(k):
        if len(k)==p.ndim:
            val=p[k]
        else:
            a=np.array([rec(k+(i,)) for i in range(v)])
            val=a.sum()
            if k in picks:
                val+=a.max()-a[picks[k]]
        cost[k]=val
        return val
    W=rec(())
    y=np.zeros_like(p)
    def fill(k,mass):
        if len(k)==p.ndim:
            y[k]=mass
            return
        vals=np.array([cost[k+(i,)] for i in range(v)])
        vals[picks.get(k,0)]+=mass-vals.sum()
        for i in range(v):
            fill(k+(i,),vals[i])
    fill((),W)
    return W,y/W


def lp_value(p,picks):
    rows=[]
    for k,i in picks.items():
        for j in range(p.shape[0]):
            if i==j:
                continue
            row=np.zeros_like(p)
            row[k+(j,)]=1.
            row[k+(i,)]=-1.
            rows.append(row.ravel())
    A=np.stack(rows)
    out=linprog(np.ones(p.size),A_ub=A,b_ub=np.zeros(len(A)),bounds=np.c_[p.ravel(),np.full(p.size,np.inf)],method="highs")
    assert out.success
    return out.fun


def summary(p,k):
    total=p[k].sum()
    return total,np.array([p[k+(i,)].sum()/total for i in range(p.shape[0])])


def enforce(p,path,w):
    q=p.copy()
    q[path]+=w
    return q/(1.+w)


def validate(p,q,picks,W):
    assert np.min(q)>0 and abs(q.sum()-1.)<1.e-10
    assert (p<=q*W+1.e-10).all()
    for k,b in picks.items():
        _,z=summary(q,k)
        assert z[b]>=z.max()-1.e-9


def online(p,path,at_first=False):
    """Online equal mixture at first disagreement, or after first transition optimize worst future."""
    q=p.copy()
    active=None
    for i,b in enumerate(path):
        k=path[:i]
        mass,probs=summary(p,k)
        if at_first:
            active=mass
            break
        if b!=int(np.argmax(probs)):
            active=mass
            break
    if active is not None:
        q[k]/=2.
        q[path]+=active/2.
    return q


def replay(v):
    """Input row is (NLL base, correct candidate, agrees-with-base) per target step.
    Returns log probability gain over the base for equal mixing at first disagreement.
    """
    assert v.ndim==2 and v.shape[1]==3
    for j,(nll,hit,agree) in enumerate(v):
        if not agree:
            success=bool(v[j:,1].all())
            N=float(v[j:,0].sum())
            return (np.logaddexp(0.,N) if success else 0.)-np.log(2.),True,success
        if not hit:
            break
    return 0.,False,False


def synthetic():
    rng=np.random.default_rng(815996)
    seen=0
    worst=0.
    gain_err=0.
    total=0
    for v in [2,3,4]:
        for h in range(1,5):
            n=(v,)*h
            for _ in range(5):
                p=rng.lognormal(size=n)
                p=p/p.sum()
                path=tuple(map(int,rng.integers(v,size=h)))
                one={path[:j]:path[j] for j in range(h)}
                allp={k:int(rng.integers(v)) for i in range(h) for k in itertools.product(range(v),repeat=i)}
                allp.update(one)
                sparse={k:u for k,u in allp.items() if k in one or rng.random()<.3}
                for picks in [one,sparse,allp]:
                    W,q=solve(p,picks)
                    validate(p,q,picks,W)
                    exact=lp_value(p,picks)
                    worst=max(worst,abs(W-exact))
                    assert exact<=2**h+1.e-9
                    if picks==one:
                        w=0.
                        for j,b in enumerate(path):
                            t,z=summary(p,path[:j])
                            w=max(w,t*(z.max()-z[b]))
                        assert abs(W-(1.+w))<1.e-10
                        validate(p,enforce(p,path,w),one,W)
                        _,z=summary(p,())
                        bound=max(z.max()-z[path[0]],z[path[0]] if h>1 else 0.)
                        assert w<=bound+1.e-11
                        validate(p,enforce(p,path,bound),one,1.+bound)
                    seen+=1
                q=online(p,path)
                validate(p,q,one,2.)
                for y in itertools.product(range(v),repeat=h):
                    score=[]
                    for j,u in enumerate(y):
                        _,z=summary(p,y[:j])
                        cand=allp[y[:j]]
                        score.append([-math.log(z[u]),int(cand==u),int(cand==z.argmax())])
                    direct=math.log(q[y]/p[y])
                    indirect,active,correct=replay(np.array(score))
                    gain_err=max(gain_err,abs(direct-indirect))
                    assert not correct or (active and y==path)
                    total+=1
    print("tree LPs",seen,"worst error",worst,"teacher-forced strings",total,"worst replay error",gain_err)
    assert worst<1.e-8 and gain_err<1.e-8
    for h in range(1,8):
        p=np.zeros((2,)*h)
        p[(0,)*h]=1.
        wrong={k:1 for i in range(h) for k in itertools.product(range(2),repeat=i)}
        assert solve(p,wrong)[0]==2**h
    print("extreme cases with every prefix up to length seven verified")


def diagnostic(folder):
    with np.load(folder/"lambada-0.npz",allow_pickle=False) as rec:
        names=rec["methods"].tolist()
        u,w=names.index("full"),names.index("repeat-1")
        length=rec["length"]
        token=rec["token"].astype("d")
        all_scores=rec["metrics"].astype("d")
        assert not rec["cut"].any() and np.array_equal(np.sort(rec["index"]),np.arange(5153))
    assert length.sum()==6494 and token.shape==(len(names),6494,4)
    ptr=np.r_[0,np.cumsum(length)]
    got=np.stack([token[u,:,0],token[w,:,1],token[w,:,2]],axis=1)
    assert np.isin(got[:,1:],[0.,1.]).all() and (token[u,:,2]==1).all()
    recovered=np.asarray([replay(got[i:j]) for i,j in zip(ptr,ptr[1:])])
    g,active,corr=recovered.T
    ok=np.minimum.reduceat(got[:,1],ptr[:-1]).astype(bool)
    old=np.minimum.reduceat(token[u,:,1],ptr[:-1]).astype(bool)
    assert np.array_equal(ok,all_scores[:,w,4]) and np.array_equal(old,all_scores[:,u,4])
    assert np.array_equal(corr.astype(bool),ok&~old)
    assert old.sum()==1403 and ok.sum()==1555 and corr.sum()==380
    nll=all_scores[:,u,0]
    print("original OpenAI development only",len(length),"active",int(active.sum()),"active hits",int(corr.sum()))
    print("full and candidate hits",int(old.sum()),int(ok.sum()),"one-bit candidate",int(ok.sum()))
    print("token NLL full/candidate/one-bit",nll.sum()/6494,all_scores[:,w,0].sum()/6494,(nll-g).sum()/6494)
    print("sum gains/losses nats",g[g>0].sum(),g[g<0].sum(),"worst per record",g.min())
    assert g.min()>=-np.log(2.)-1.e-12


if __name__=="__main__":
    synthetic()
    if len(sys.argv)>1:
        diagnostic(Path(sys.argv[1]))
