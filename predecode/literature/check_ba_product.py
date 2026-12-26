"""Joint SiLU-product certificate with arbitrary attention and shared RMS denominator."""
import csv
from itertools import product
import math
import os
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
from check_ba_box import HERE,SOURCE,FILES,INTERVALS,CACHE,weights,features,write

Q=(1,10,100,1000,10000,100000,1000000)
lo,hi=2.,3.
for _ in range(60):
    m=(lo+hi)/2
    if (m-2)*math.exp(m)<2:lo=m
    else:hi=m
TSTAR=(lo+hi)/2
KAPPA=TSTAR*TSTAR/(1+math.exp(TSTAR))
# Small guard against accidental downward rounding.
GUARDED=KAPPA+1.e-12


def silu(g):
    return g*np.exp(-np.logaddexp(0.,-g))


def rms(z):
    return np.sqrt(np.mean(z**2,-1)+1.e-5)


def maxima(w0,w1,d0,d1,ratio):
    """ratio is f0/(q*kappa) shared across all candidate sites of one sequence."""
    peak=np.full(w0.shape,-np.inf)
    simple=np.maximum.accumulate(d0,axis=-2).sum(-1)+w0
    worst_abs=np.zeros(w0.shape)
    for s in (-1,1):
        writes=ratio*d0+s*d1
        additive=ratio*w0+s*w1
        peak=np.maximum(peak,additive+np.maximum.accumulate(writes,axis=-2).sum(-1))
        worst_abs=np.maximum(worst_abs,s*w1+np.maximum.accumulate(s*d1,axis=-2).sum(-1))
    # Taking separate maxima is also valid, and can never improve the bound.
    separate=worst_abs+ratio*simple
    assert (peak<=separate+1.e-6).all()
    return peak,separate


def one(h,w,chan,a,V,O):
    """Direct first-state equation for the single legal value vector."""
    n=h*a/rms(h)
    values=np.einsum("aud,d->au",V,n)
    expanded=np.repeat(values,O.shape[1]//V.shape[0],axis=0)
    z=h+O.reshape(len(h),-1)@expanded.ravel()
    den=rms(z)
    return z@w/den,z@chan/den


def inputs(h,w,chan,gate_proj,coord_proj):
    denom=rms(h)[:,None]
    return h@w,h@chan,(h@gate_proj.T)/denom,(h@coord_proj.T)/denom


def exhaustive():
    rng=np.random.default_rng(864890)
    probed=0;worst=0.;closed=0
    for _ in range(32):
        d,a,r,n=7,4,3,4
        w,chan,inp,V,O,h=[rng.normal(size=s) for s in ((d,),(d,),(d,),(2,r,d),(d,a,r),(n,d))]
        gate=features(w,inp,V,O)
        coord=features(chan,inp,V,O)
        args=inputs(h,w,chan,gate,coord)
        threshold=rng.lognormal()
        check,_=maxima(*args,threshold/KAPPA)
        vals=(h/rms(h)[:,None]*inp)@V.reshape(2*r,d).T
        vals=vals.reshape(n,2,r)
        for i in range(n):
            sel=np.asarray(list(product(range(i+1),repeat=a)),int)
            picked=vals[sel,np.arange(a)//2].reshape(-1,a*r)
            z=h[i]+picked@O.reshape(d,a*r).T
            G=z@w;X=z@chan
            direct=(abs(X)+threshold*G/KAPPA).max()
            worst=max(abs(direct-check[i]),worst)
            assert abs(direct-check[i])<1.e-9
            probed+=len(z)
            if np.all(G<0):
                den=-G/TSTAR
                optimum=abs((X/den)*silu(G/den)).max()
                assert (check[i]<0)==(optimum<threshold)
                actual=abs((X/rms(z))*silu(G/rms(z))).max()
                assert actual<=optimum+1.e-9
                closed+=1
    print("Cartesian choices",probed,"uniformly negative cases",closed,"max error",worst)
    assert closed>0


def evaluate(name,arrays):
    w,inp,V,O,chan=arrays
    gate=features(w,inp,V,O)
    coord=features(chan,inp,V,O)
    file=CACHE/("path-llama-"+name+"-2-128-10-0.npy")
    with np.load(SOURCE/(name+".npz"),allow_pickle=False) as doc:
        actual=abs(doc["open"].astype("d")*doc["channel"].astype("d"))
        activations=doc["gate"].astype("d")
        channels=doc["channel"].astype("d")
    a=np.load(file,mmap_mode="r")
    assert a.shape==(12,2,128,len(w))
    saves=[]
    for step in range(10):
        for row in range(2):
            h=a[step,row].astype("d")
            g,x=one(h[0],w,chan,inp,V,O)
            np.testing.assert_allclose([g,x],[activations[step,row,0],channels[step,row,0]],atol=.0002,rtol=.0001)
            f0=abs(x*silu(g))
            fp32=actual[step,row,0]
            assert f0>0 and fp32>0
            discrepancy=abs(f0-fp32)/max(f0,fp32)
            args=inputs(h,w,chan,gate,coord)
            previous=None
            relative=actual[step,row,1:]/fp32
            record=dict(data=name,step=step+1,row=row,n=len(relative),f0=f0,discrepancy=discrepancy)
            for q in Q:
                peak,sep=maxima(*args,f0/(q*GUARDED))
                ok=peak[1:]< -1.e-7
                valid=relative<1./q
                apart=sep[1:]< -1.e-7
                assert not (ok&~valid).any()
                assert not (apart&~ok).any()
                if previous is not None:assert not (ok&~previous).any()
                previous=ok
                record["q"+str(q)]=int(ok.sum())
                record["sep"+str(q)]=int(apart.sum())
                record["observed"+str(q)]=int(valid.sum())
            saves.append(record)
    return saves


def summarize(records):
    for name in FILES:
        for st,end in INTERVALS:
            rows=[r for r in records if r["data"]==name and st<=r["step"]<=end]
            count=sum(r["n"] for r in rows)
            discrepancy=max(r["discrepancy"] for r in rows)
            for q in Q:
                total={key:sum(r[key+str(q)] for r in rows) for key in ("q","sep","observed")}
                yield dict(data=name,start=st,end=end,threshold=q,count=count,passed=total["q"],
                           fraction=total["q"]/count,separate=total["sep"],observed=total["observed"],
                           worst_f0_error=discrepancy)


if __name__=="__main__":
    print("t_star",TSTAR,"kappa",KAPPA)
    exhaustive()
    params=weights(extra=True)
    records=[row for key in FILES for row in evaluate(key,params)]
    combined=list(summarize(records))
    write("ba-product",combined)
    write("ba-product-steps",records)
    for r in combined:
        if r["start"]==3 and r["end"]==8:
            print(*(r[k] for k in ("data","threshold","count","passed","separate","observed","worst_f0_error")))
    print("full FP64/FP32 first write worst relative error",max(item["discrepancy"] for item in records))
