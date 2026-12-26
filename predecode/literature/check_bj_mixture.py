"""BJ. Compare sequence-level mixtures at fixed greedy trajectory using old scalar scores.
Use check_bj_mixture.py [--output path.csv] file-0.npz [second.npz ...].
"""
from check_bj_greedy import replay
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
import argparse,csv


def gains(p,q,ptr):
    """Columns of p,q are NLL, correct, agreement with P top and KL."""
    size=len(ptr)-1
    a=np.zeros(size)
    b=np.zeros(size)
    changes=np.zeros(size,bool)
    success=np.zeros(size,bool)
    for i,(l,r) in enumerate(zip(ptr,ptr[1:])):
        record=np.c_[p[l:r,0],q[l:r,1:3]]
        gain,active,correct=replay(record)
        if active:
            off=np.flatnonzero(q[l:r,2]==0)[0]
            a[i]=gain
            b[i]=(p[l+off:r,0]-q[l+off:r,0]).sum()
            changes[i]=True
            success[i]=correct
    return a,b,changes,success


def blend(a,b,t):
    """Log likelihood ratio of the soft/anchor mixture against P."""
    if t==0:return a
    if t==1:return b
    return np.logaddexp(np.log1p(-t)+a,np.log(t)+b)


def opt(a,b):
    # Concave mean log likelihood. Only report an oracle for development.
    lo,hi=0.,1.
    for _ in range(60):
        x=(lo+hi)/2.
        z=blend(a,b,x)
        deriv=(np.exp(b-z)-np.exp(a-z)).sum()
        if deriv>=0:lo=x
        else:hi=x
    return (lo+hi)/2.


def synthetic():
    r=np.random.default_rng(945228)
    count=0;worst=0.
    for v,n in [(2,8),(3,5),(4,4)]:
        for i in range(12):
            p=r.dirichlet(np.ones(v**n)).reshape((v,)*n)
            q=r.dirichlet(np.ones(v**n)).reshape(p.shape)
            path=()
            active=None
            A=p.copy()
            B=p.copy()
            prob=lambda q,k:q[k].reshape(v,-1).sum(1)/q[k].sum()
            scores=[]
            for j in range(n):
                b=int(prob(q,path).argmax())
                if b!=int(prob(p,path).argmax()) and active is None:
                    active=path
                path=path+(b,)
            if active is not None:
                A[active]/=2.
                A[path]+=p[active].sum()/2.
                B[active]=q[active]*p[active].sum()/q[active].sum()
            x,z=[],[]
            for y in np.ndindex(p.shape):
                for j,u in enumerate(y):
                    yp=prob(p,y[:j]);yq=prob(q,y[:j])
                    x.append([-np.log(yp[u]),yp.argmax()==u,1,0])
                    z.append([-np.log(yq[u]),yq.argmax()==u,yp.argmax()==yq.argmax(),0])
            ptr=np.arange(p.size+1)*n
            a,b,_,_=gains(np.array(x),np.array(z),ptr)
            for w in [0.,.05,.5,.75,1.]:
                Q=(1.-w)*A+w*B
                other=()
                for j in range(n):
                    other+=(int(prob(Q,other).argmax()),)
                assert path==other
                exact=(np.log(Q)-np.log(p)).ravel()
                ind=blend(a,b,w)
                worst=max(worst,abs(exact-ind).max())
                if w<1:
                    assert ind.min()>=np.log((1.-w)/2.)-1.e-10
                count+=p.size
            best=opt(a,b)
            assert blend(a,b,best).mean()>=blend(a,b,.5).mean()-1.e-10
    print("synthetic paths",count,"max error",worst)
    assert worst<1.e-10


def run(file):
    with np.load(file,allow_pickle=False) as rec:
        lengths=rec["length"]
        methods=rec["methods"].tolist()
        s=rec["score" if "score" in rec else "token"].astype("d")
        if "choice" in rec:
            assert not rec["choice"].any() and not rec["target"].any() and not rec["cut"].any()
    assert len(set(methods))==len(methods) and methods[0]=="full"
    ptr=np.r_[0,np.cumsum(lengths)]
    assert ptr[-1]==s.shape[1] and np.isfinite(s).all()
    assert np.isin(s[:,:,1:3],[0.,1.]).all() and (s[0,:,2]==1).all()
    n=ptr[-1]
    reference=s[0,:,0].sum()
    print(file.name,"words",len(lengths),"ids",n)
    records=[]
    for label,q in zip(methods,s):
        a,b,active,correct=gains(s[0],q,ptr)
        fixed=blend(a,b,.5)
        assert np.min(fixed)>=-np.log(4.)-1.e-8
        hits=np.minimum.reduceat(q[:,1],ptr[:-1])
        old=np.minimum.reduceat(s[0,:,1],ptr[:-1])
        assert int(correct.sum())==int(((hits==1)&(old==0)).sum())
        row=dict(sample=file.stem,method=label,n=len(lengths),n_ID=n,
                 hits=int(hits.sum()),wins=int(correct.sum()),losses=int(((hits==0)&(old==1)).sum()),
                 activated=int(active.sum()),base=reference/n,plain=q[:,0].sum()/n,anchor=(reference-a.sum())/n,
                 soft=(reference-b.sum())/n,fixed=(reference-fixed.sum())/n,fixed_gain=fixed.sum()/n)
        if label=="full":assert not active.any()
        if file.stem=="lambada-0":
            x=opt(a,b)
            row.update(oracle_t=x,oracle_nll=(reference-blend(a,b,x).sum())/n)
        else:
            row.update(oracle_t="",oracle_nll="")
        records.append(row)
        if label in ("repeat-1","extrap9"):
            print("primary",row)
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--output",type=Path)
    p.add_argument("files",type=Path,nargs="*")
    args=p.parse_args()
    if args.self_test:
        synthetic()
    results=[]
    for f in args.files:
        results.extend(run(f))
    if args.output and results:
        with args.output.open("w",encoding="utf-8",newline="") as s:
            w=csv.DictWriter(s,fieldnames=results[0])
            w.writeheader();w.writerows(results)
