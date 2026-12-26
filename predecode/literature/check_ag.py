"""Conditional sign interventions on the existing cached activations in AG. Never downloads weights.
Run from project root, single CPU thread. Saves only aggregates in literature/.
"""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import csv
from pathlib import Path
import sys
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"cortex"))
from anchor_test import case,oriented,spread

SEED=794613
R=32


def energies(w,good):
    n=int(good.sum())
    r=n//2
    b=1-2*r/n
    b2=(n*b*b-1)/(n-1)
    dot=lambda a,b:(a*b).sum(-1)
    total=w.sum(-2)
    coherent=dot(total,total)
    independent=dot(w,w).sum(-1)
    chosen=w[...,good,:]
    u=chosen.sum(-2)
    other=total-u
    diag=dot(chosen,chosen).sum(-1)
    balanced=dot(other,other)+2*b*dot(other,u)+diag+b2*(dot(u,u)-diag)
    return coherent,independent,balanced


def verify_small():
    rng=np.random.default_rng(132)
    for n in (4,5):
        good=np.arange(7)<n
        w=rng.standard_normal((7,9))
        x,y,z=energies(w,good)
        signs=np.array(list(itertools.product([-1,1],repeat=7)))
        vals=((signs@w)**2).sum(1)
        subset=vals[(signs[:,n:]==1).all(1)&((signs[:,:n]<0).sum(1)==n//2)]
        np.testing.assert_allclose([x,y,z],[vals[-1],vals.mean(),subset.mean()],rtol=1e-12)
        gram=w@w.T
        np.testing.assert_allclose(vals.var(),4*(np.triu(gram,1)**2).sum(),rtol=1e-12)
    print("verified exact moments by exhaustive enumeration",flush=True)


def strips(M,S):
    out=[]
    for a in M:
        x=a[:,S].copy()
        x[S,np.arange(len(S))]=0
        x/=np.sqrt((x*x).sum((1,2,3),keepdims=True)).clip(min=1e-8)
        out.append(x.astype("d"))
    return out


def evaluate(tag,k,rng):
    A,B,p,c,perm,q=case(tag,k)
    n=len(p)
    d=q.shape[-1]
    truth=np.argsort(perm)
    I=c.argsort()[-32:]
    J=p[I]
    V,_=oriented(A,B,I,J)
    ref,_=spread(A,B,I,J,V)
    good=perm[J]==I
    outside=np.flatnonzero(~np.isin(np.arange(n),I))
    # Freeze all observed assignments and estimated frames before assigning signs.
    print("anchors",tag,k,int(good.sum()),"outside",len(outside),flush=True)
    X,Y=strips(A,I),strips(B,J)
    total=np.zeros((3,2))
    n_untreated=np.array([len(outside),len(outside)*(n-1)])
    signs=np.ones((1+2*R,len(I)),"f")
    signs[1:1+R]=2*rng.integers(0,2,(R,len(I)))-1
    for s in signs[1+R:]:
        s[rng.choice(np.flatnonzero(good),int(good.sum()//2),replace=False)]=-1.
    scores=np.empty((len(signs),n,n),"f")
    for start in range(0,n,12):
        sl=slice(start,min(n,start+12))
        rows=np.arange(n)[sl]
        w=sum((a[sl]@V[None])[:,None]@b.swapaxes(-1,-2)[None] for a,b in zip(X,Y))/len(X)
        w=w.reshape(len(rows),n,len(I),d*d)
        keep=np.isin(rows,outside)
        actual=truth[rows[keep]]
        for j,v in enumerate(energies(w[keep],good)):
            hit=float(v[np.arange(len(actual)),actual].sum())
            total[j]+=(hit,float(v.sum())-hit)
        # One sign per seed for all candidates. Changing signs after the channel average is exact.
        flat=w.transpose(2,0,1,3).reshape(len(I),-1)
        for begin in range(0,len(signs),8):
            part=signs[begin:begin+8]@flat
            cands=part.reshape(-1,len(rows),n,d,d)
            scores[begin:begin+8,sl]=np.linalg.svd(cands,compute_uv=False).sum(-1)
    error=float(np.max(np.abs(scores[0]-ref)))
    assert error<1e-5
    match=lambda z:linear_sum_assignment(-z)[1]
    np.testing.assert_array_equal(match(scores[0]),match(ref))
    groups=[]
    for j,key in enumerate(("coherent","independent","balanced")):
        mean_hit,mean_other=total[j]/n_untreated
        groups.append(dict(model=tag,k=k,condition=key,total=n,anchors=len(I),correct=int(good.sum()),
                           outside=len(outside),true_mean_fro_sq=mean_hit,false_mean_fro_sq=mean_other,
                           true_false_ratio=mean_hit/mean_other,max_score_difference=error))
        print("moments",tag,k,key,round(mean_hit,6),round(mean_other,6),round(mean_hit/mean_other,3),flush=True)
    scalar=(V[good]*q[J[good]]).sum((1,2))/d
    records=[]
    for r,(s,score) in enumerate(zip(signs,scores)):
        key="coherent" if r==0 else "independent" if r<=R else "balanced"
        hit=match(score)==truth
        records.append(dict(model=tag,k=k,condition=key,draw=(r-1)%R if r else -1,
                            sign_agreement=abs(s[good]@scalar)/len(I),total=n,hits=int(hit.sum()),
                            outside=len(outside),outside_hits=int(hit[outside].sum())))
    for key in ("coherent","independent","balanced"):
        hits=[r["hits"] for r in records if r["condition"]==key]
        print(tag,k,key,"n/min/median/mean/max",len(hits),min(hits),np.median(hits),
              round(float(np.mean(hits)),3),max(hits),flush=True)
    return groups,records


def write(rows,path):
    with (OUT/path).open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    verify_small()
    rng=np.random.default_rng(SEED)
    summary,draws=[],[]
    for tag,k in (("sm",16),("q05",12),("q05",20)):
        u,v=evaluate(tag,k,rng)
        summary.extend(u)
        draws.extend(v)
        write(summary,"ag-moments.csv")
        write(draws,"ag-draws.csv")
