"""Exact scalar density at quadrature nodes by independent branch preimage sums."""
import csv
import json
from pathlib import Path
import math
import time

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ndtr

ROOT=Path(__file__).parent
BASE=71741
BUDGETS=(4,8,16,32,64,128)


def gaussian(x):return np.exp(-x*x/2)/np.sqrt(2*np.pi)


def limits():
    def integrand(y):
        u=1+.5/np.cosh(y)**2
        q0=gaussian(y+.5*np.tanh(y))
        v=(u-1)*(2-u)
        return q0*np.array([1.,1/u,np.sqrt(v/(2*np.pi)),.5*v/u])
    vals,err=quad_vec(integrand,-12,12,epsabs=1e-13,epsrel=1e-13)
    return dict(C=vals[0],C2=vals[1],ktv=vals[2],kkl=vals[3],estimated_error=err)


def nodes(b,n):
    g=np.random.default_rng([BASE,1,b,n])
    y=-7+14*(np.arange(n)+g.random(n))/n
    x=y+.5*np.tanh(y)
    q=gaussian(x)*(1+.5/np.cosh(y)**2)
    d=b**-2
    zlo=-.5+.5*np.tanh(y-d/2)/d
    zhi=.5+.5*np.tanh(y+d/2)/d
    return y,x,q,zlo,zhi


def calculate(dithers,data,kind,idx,const):
    b=len(dithers)
    d=b**-2
    y,x,q,zlo,zhi=data
    n=len(y)
    s=np.empty(n)
    move=np.empty(n)
    for i in range(0,n,2048):
        sl=slice(i,i+2048)
        lo=np.ceil(zlo[sl,None]+dithers)
        hi=np.ceil(zhi[sl,None]+dithers)
        count=hi-lo
        assert np.all((count==1)|(count==2))
        source=y[sl,None]+d*(lo-dithers)
        subtotal=gaussian(source)
        second=(count==2)
        subtotal[second]+=gaussian(source[second]+d)
        s[sl]=subtotal.mean(axis=1)
        v=(y[sl]-x[sl])[:,None]/d
        error=np.floor(v-dithers+.5)+dithers-v
        assert np.max(abs(error))<=.5+1e-11
        move[sl]=np.mean(error**2,axis=1)
    integral=lambda z:float(z.mean()*14)
    v=(s-q)/q
    tv=integral(abs(s-q))/2
    fwd=integral(q*((1+v)*np.log1p(v)-v))
    rev=integral(q*(v-np.log1p(v)))
    mse=integral(q*move)*d*d
    if kind=="iid":
        scale_tv=math.sqrt(b)/const["ktv"]
        scale_kl=b/const["kkl"]
    else:
        scale_tv=6*b/const["C"]
        scale_kl=12*b*b/const["C2"]
    return dict(B=b,bank=idx,method=kind,nodes=n,teacher_mass=integral(q),student_mass=integral(s),
                tv=tv,forward=fwd,reverse=rev,mse=mse,tv_ratio=tv*scale_tv,
                fwd_ratio=fwd*scale_kl,rev_ratio=rev*scale_kl,mse_ratio=mse*12/d**2)


def support():
    results=[]
    for b in (2,4,8):
        g=np.random.default_rng([BASE,3,b])
        d=b**-2
        z=.5-.5*math.tanh(d*.5)/d
        shifts=g.random((10000,b))
        uncovered=((np.ceil(z+shifts)-np.ceil(-z+shifts))==0).all(axis=1)
        exact=(1-2*z)**b
        base=np.arange(b)/b
        cover=float((np.ceil(z+base)-np.ceil(-z+base)).sum())
        assert cover>=1
        results.append(dict(B=b,missing=int(uncovered.sum()),trials=len(shifts),
                            probability=exact,equal_count=cover))
    return results


def main():
    start=time.perf_counter()
    const=limits()
    allrows=[]
    means=[]
    for b in BUDGETS:
        data=nodes(b,32768)
        fixed=np.arange(b)/b
        base=calculate(fixed,data,"grid",0,const)
        repeat=calculate(fixed,nodes(b,131072),"grid_repeat",0,const)
        allrows.extend([base,repeat])
        random=[]
        for j in range(32):
            shifts=np.random.default_rng([BASE,2,b,j]).random(b)
            random.append(calculate(shifts,data,"iid",j,const))
        allrows.extend(random)
        for method,group in (("grid",[base]),("grid_repeat",[repeat]),("iid",random)):
            stats=dict(B=b,method=method)
            for k in ("tv","forward","reverse","mse","tv_ratio","fwd_ratio","rev_ratio","mse_ratio"):
                vals=np.array([r[k] for r in group])
                stats[k]=float(np.mean(vals))
                stats[k+"_sd"]=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.
            means.append(stats)
            print(stats,flush=True)
    for name,rows in (("bank_rows.csv",allrows),("bank_means.csv",means)):
        with (ROOT/name).open("w",newline="") as stream:
            out=csv.DictWriter(stream,fieldnames=rows[0].keys())
            out.writeheader()
            out.writerows(rows)
    endgroup=[r for r in means if r["B"] in (64,128)]
    err=max(abs(r[k]-1) for r in endgroup for k in ("tv_ratio","fwd_ratio","rev_ratio","mse_ratio"))
    relative=means[-1]["tv"]/means[-3]["tv"]
    result=dict(constants=const,support=support(),max_error=err,last_tv_ratio=relative,
                max_mass_deviation=max(abs(r["student_mass"]-1) for r in allrows),
                seconds=time.perf_counter()-start,ok=err<=.30 and relative>=3)
    print(result)
    (ROOT/"bank_summary.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":main()
