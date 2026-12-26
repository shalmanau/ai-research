"""Independent BJ decomposition using existing per-token scalar metrics only.
No weight files, tokenizer, texts, labels, top token ids or model requests.
"""
import argparse
import ast
import csv
import hashlib
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.special import rel_entr,log_softmax

HERE=Path(__file__).resolve().parent
SEED=814059
EPS=.001


def side(d,c):
    """Probability under unboosted law of the *side* containing the true label.
    d=N_after-N_before. Formula handles both membership labels and both endpoints.
    """
    assert c>0
    d=np.clip(d,-c,c)
    return np.exp(np.minimum(d,0.))*(-np.expm1(np.abs(d)-c))/(-np.expm1(-c))


def side_interval(d,c,err):
    lo=np.minimum(side(d-err,c),side(d+err,c))
    hi=side(np.clip(0.,d-err,d+err),c)
    return lo,hi


def kber(a,b):
    return rel_entr(a,b)+rel_entr(1.-a,1.-b)


def compute(before,after,probe,boost,refs,eps=EPS):
    """Each summary is a [positions, 2] record of NLL and KL versus before.
    after is the treatment. probe is after plus boost on S.
    refs are pairs of (c,summary) for before plus c on S.
    """
    assert np.isfinite(np.stack([before,after,probe])).all()
    n0,k0=before.T
    n1,k1=after.T
    assert np.max(abs(k0))<=eps and np.all(n0>=-eps) and np.all(n1>=-eps)
    d,dk=(probe-after).T
    # a is recoverable even without a single auxiliary probe on before.
    a=1.-abs(dk-d)/boost
    b=side(d,boost)
    amin=np.maximum(a-4.*eps/boost,np.exp(-n0-eps))
    amax=np.minimum(a+4.*eps/boost,1.)
    bmin,bmax=side_interval(d,boost,2.*eps)
    bmin=np.maximum(bmin,np.exp(-n1-eps))
    drift=[]
    for c,summary in refs:
        da,ka=(summary-before).T
        ai=side(da,c)
        drift.append(np.max(abs(ai-a)))
        ai0,ai1=side_interval(da,c,2.*eps)
        ai2=1.-abs(ka-da)/c
        amin=np.maximum.reduce([amin,ai0,ai2-4.*eps/c])
        amax=np.minimum.reduce([amax,ai1,ai2+4.*eps/c])
    finite=(amin<=amax+1.e-12)&(bmin<=bmax+1.e-12)&(amin>0)&(bmin>0)&(np.abs(d)<=boost+2.*eps)
    if not finite.all():
        raise ValueError(f"{(~finite).sum()} rows contradict the numerical tolerance")
    amin=np.minimum(amin,amax)
    bmin=np.minimum(bmin,bmax)
    # Values at FP32 roundoff are clipped only to elementary feasible bounds.
    # Among auxiliary probes use the strongest one, which is informative even at low a.
    ai=side((refs[-1][1]-before)[:,0],refs[-1][0]) if refs else a
    aa=np.clip(ai,np.maximum(amin,np.minimum(amax,np.exp(-n0))),amax)
    bb=np.clip(b,np.maximum(bmin,np.minimum(bmax,np.exp(-n1))),bmax)
    G=n0-n1
    group=np.log(bb)-np.log(aa)
    low=np.log(bmin)-np.log(amax)
    high=np.log(bmax)-np.log(amin)
    # Near an empty complement, rounding just one endpoint to 1 can spuriously
    # produce infinite divergence. This cap is for the descriptive point only.
    binary=np.minimum(np.maximum(k1,0.),kber(np.minimum(aa,1.-1.e-14),np.minimum(bb,1.-1.e-14)))
    binary_lo=np.where(amax<bmin,kber(amax,bmin),np.where(bmax<amin,kber(amin,bmax),0.))
    binary_hi=np.maximum.reduce([kber(a1,b1) for a1 in [amin,amax] for b1 in [bmin,bmax]])
    binary_hi=np.minimum(binary_hi,k1+eps)
    if np.max(binary_lo-binary_hi)>2.e-10:
        raise ValueError("binary KL cannot exceed the full KL")
    binary=np.clip(binary,binary_lo,binary_hi)
    return dict(total=(G,G-2*eps,G+2*eps),group=(group,low,high),
                conditional=(G-group,G-2*eps-high,G+2*eps-low),
                KL=(k1,k1-eps,k1+eps),binary_kl=(binary,binary_lo,binary_hi),
                drift=max(drift,default=0.))


def bootstrap(z,first,length,clusters,nrep):
    """Paired differences of first tokens, stratified by length within each bootstrap draw."""
    val,lo,hi=z
    single=length==1
    multiple=~single
    nc=clusters.max()+1
    assert nc>1
    count=lambda mask:np.bincount(clusters,weights=mask.astype("d"),minlength=nc)
    sums=lambda mask:np.bincount(clusters,weights=mask*val[first],minlength=nc)
    table=np.column_stack([count(single),count(multiple),sums(single),sums(multiple)])
    conf=[np.nan,np.nan]
    if nrep and (table[:,:2]>0).sum(0).min()>=8:
        rng=np.random.default_rng(SEED)
        bs=[]
        for i in range(0,nrep,96):
            N=min(nrep-i,96)
            sample=rng.integers(nc,size=(N,nc),dtype=np.int32)
            ix=(sample+nc*np.arange(N,dtype=np.int64)[:,None]).ravel()
            W=np.bincount(ix,minlength=N*nc).reshape(N,nc).astype("d")
            cnt0,cnt1,v0,v1=(W@table).T
            valid=(cnt0>0)&(cnt1>0)
            bs.append(v0[valid]/cnt0[valid]-v1[valid]/cnt1[valid])
        bs=np.concatenate(bs)
        assert len(bs)>.999*nrep
        conf=np.quantile(bs,[.025,.975])
    sub=lambda x,f:x[first[f]].mean()
    return sub(val,single)-sub(val,multiple),sub(lo,single)-sub(hi,multiple),sub(hi,single)-sub(lo,multiple),*conf


def filter_id(index):
    text=(HERE/"bj-sources.txt").read_text()
    excluded=ast.literal_eval(text.split("zero-based excluded indices ",1)[1].splitlines()[0])
    kept=np.setdiff1d(np.arange(4869),excluded)
    assert len(kept)==4818
    digest=hashlib.sha256("".join(f"{i}\n" for i in kept).encode("ascii")).hexdigest()
    assert digest=="d888af7071c25009fd6cb33dd114b80f11b0bd3c65c97e4ff16955fa68d3aeb3"
    assert np.array_equal(np.sort(index),np.arange(4869))
    return np.isin(index,kept)


def run(file,nrep=20000,filtered=False):
    with np.load(file,allow_pickle=False) as rec:
        methods=rec["methods"].tolist()
        assert len(set(methods))==len(methods)
        score=rec["score"].astype("d")
        assert score.shape[:1]+score.shape[2:]==(len(methods),4)
        length,index,group=(rec[k] for k in ("length","index","group"))
        assert length.sum()==score.shape[1] and np.min(length)>=1
        assert np.allclose(rec["nll"],np.add.reduceat(score[:,:,0],np.r_[0,np.cumsum(length)[:-1]],axis=1),rtol=1.e-6,atol=.00002)
    if filtered:
        assert file.stem=="lambval"
        use=filter_id(index)
        score=score[:,np.repeat(use,length)]
        group,length,index=group[use],length[use],index[use]
    first=np.r_[0,np.cumsum(length)[:-1]]
    nc,clusters=np.unique(group,return_inverse=True)
    tag=file.stem+("-4818" if filtered else "")
    print(tag,"words",len(first),"positions",score.shape[1],"clusters",len(nc))
    sc={k:v[:,[0,3]] for k,v in zip(methods,score)}
    sets=[("seen","extrap9","copy-fast",2.,"copy"),("whole","whole","whole-plus",1.,"complete")]
    answer=[]
    for label,q,boosted,c,family in sets:
        refs=[(d,sc[f"{family}-{j}"]) for j,d in enumerate([1.,2.,4.])]
        result=compute(sc["full"],sc[q],sc[boosted],c,refs)
        print(tag,label,"mass cross-check error",result.pop("drift"))
        if label=="whole" and "whole-mass" in sc:
            for field,key in [("whole-mass","group"),("whole-inside","conditional")]:
                observed=sc["full"][:,0]-sc[field][:,0]
                val,lo,hi=result[key]
                excess=max((lo-observed).max(),(observed-hi).max(),0.)
                print(tag,field,"pointwise discrepancy",abs(observed-val).max(),"excess",excess)
                assert excess<=2.*EPS
        groups=dict(all=np.arange(score.shape[1]),first=first,single=first[length==1],multi_first=first[length>1])
        for key,z in result.items():
            for kind,idx in groups.items():
                if len(idx):
                    val,lo,hi=(w[idx].mean() for w in z)
                    answer.append(dict(sample=tag,contrast=label,subset=kind,quantity=key,
                           n=len(idx),point=val,lo=lo,hi=hi,bs025="",bs975=""))
            if key=="conditional" and np.any(length==1) and np.any(length>1):
                val,lo,hi,p0,p1=bootstrap(z,first,length,clusters,nrep if label=="seen" else 0)
                answer.append(dict(sample=tag,contrast=label,subset="single_minus_multi_first",quantity=key,
                           n=len(first),point=val,lo=lo,hi=hi,bs025=p0,bs975=p1))
                print(tag,label,"single/multi first conditional difference",val,"interval",lo,hi,"bootstrap",p0,p1)
    return answer


def synthetic():
    seen=0
    worst=0.
    rng=np.random.default_rng(SEED)
    for v in [2,3,7,32,513,1000]:
        n=200
        lp=log_softmax(rng.normal(size=(n,v))*1.65,axis=-1)
        p=np.exp(lp)
        lq=log_softmax(rng.normal(size=(n,v))*1.95,axis=-1)
        sel=rng.binomial(1,rng.uniform(.05,.95,(n,1)),(n,v))
        sel[0]=0
        sel[1]=1
        exact=sel==sel[:,:1]
        a=(p*exact).sum(-1)
        b=(np.exp(lq)*exact).sum(-1)
        group=np.log(b)-np.log(a)
        total=lq[:,0]-lp[:,0]
        binary=np.where(exact.all(1),0.,kber(np.clip(a,0.,1.),np.clip(b,0.,1.)))
        def logscore(z):
            out=log_softmax(z,axis=-1)
            return np.stack([-out[:,0],(p*(lp-out)).sum(-1)],axis=-1)
        base=logscore(lp)
        fast=logscore(lq)
        ref=[(d,logscore(lp+sel*d)) for d in [1.,2.,4.]]
        for c in [.45,1.,2.,3.]:
            boosted=logscore(lq+sel*c)
            for err in [1.e-10,EPS]:
                disturb=lambda x:x+rng.uniform(-err,err,x.shape) if err==EPS else x
                rows=compute(disturb(base),disturb(fast),disturb(boosted),c,
                             [(d,disturb(z)) for d,z in ref],err)
                for k,truth in [("total",total),("group",group),("conditional",total-group),
                                ("KL",fast[:,1]),("binary_kl",binary)]:
                    val,lo,hi=rows[k]
                    assert max((lo-truth).max(),(truth-hi).max(),(lo-val).max(),(val-hi).max())<1.e-9
                    if err!=EPS:
                        worst=max(worst,abs(val-truth).max())
                seen+=n
    assert worst<1.e-7
    print("synthetic",seen,"including independent perturbations of +/-.001","max FP64 error",worst)
    keep=filter_id(rng.permutation(np.arange(4869)))
    assert keep.sum()==4818
    length=rng.integers(1,4,size=200)
    first=np.r_[0,np.cumsum(length)[:-1]]
    value=np.linspace(-.15,.22,length.sum())
    est=bootstrap([value,value-.001,value+.001],first,length,np.arange(200),2000)
    assert est[1]<est[0]<est[2] and est[3]<est[0]<est[4]
    print("bootstrap and overlap checks passed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--nrep",type=int,default=20000)
    p.add_argument("files",type=Path,nargs="*")
    args=p.parse_args()
    if args.self_test:
        synthetic()
    results=[]
    for f in args.files:
        results.extend(run(f,args.nrep))
        if f.stem=="lambval":
            results.extend(run(f,args.nrep,True))
    if args.out and results:
        with args.out.open("w",encoding="utf-8",newline="") as out:
            w=csv.DictWriter(out,fieldnames=results[0])
            w.writeheader()
            w.writerows(results)
