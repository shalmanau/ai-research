"""Numerical checks of the T6 review. No external model or reader."""
from pathlib import Path
import math
import csv
import json
import platform

import numpy as np
import scipy
from scipy.interpolate import BSpline

HERE=Path(__file__).parent


def integrate_grid(edges,order):
    z,w=np.polynomial.legendre.leggauss(order)
    u=edges[:-1,None]
    length=np.diff(edges)[:,None]
    return (u+.5*length*(z[None,:]+1)).ravel(),(.5*length*w[None,:]).ravel()


def spline_checks(r):
    basis=BSpline.basis_element(np.arange(r+1),extrapolate=False)
    kernel=lambda x:np.nan_to_num(basis(x+r/2),nan=0.)
    codes=np.arange(-r-1,r+4)
    t,w=integrate_grid(np.array([0.,.5,1.]),48)
    first,weights=integrate_grid(np.arange(r+1)-r/2,36)
    errs=codes[None,:]-t[:,None]
    prob=kernel(-errs)
    moment_err=0.
    for k in range(r):
        ref=(weights*kernel(first)*first**k).sum()
        moment_err=max(moment_err,float(np.max(abs((prob*errs**k).sum(axis=1)-ref))))
    kth=(prob*errs**r).sum(axis=1)
    fourier=np.sum(w*kth*np.exp(-2j*np.pi*t))
    target=math.factorial(r)*(-1)**r/(2j*np.pi)**r
    parity=lambda t:np.sum(kernel(t-codes)*(codes-t)**r)
    beta=.25 if r%2 else 0.
    amplitude=float(parity(beta+.5)-parity(beta))
    zz,ww=integrate_grid(np.arange(5)/2,48)
    psi=kernel(zz[:,None]-codes[None,codes%2==1]).sum(axis=1)
    parity_err=abs(np.sum(ww*psi*np.exp(1j*np.pi*zz))/2+.5*(2/np.pi)**r)
    one_step=0.
    for n in (4,16,64):
        rho=.8/(n+.8)
        phase=t[:,None]+rho*errs
        for ell in (1,2,3,4):
            observed=np.sum(prob*w[:,None]*np.exp(-2j*np.pi*ell*phase))
            expected=np.sinc(ell*(1-rho))**r
            one_step=max(one_step,float(abs(observed-expected)))
    out=dict(order=r,moments=moment_err,kth_mode=float(abs(fourier-target)),
             odd_mode=float(parity_err),parity_difference=amplitude,step=one_step)
    out["ok"]=max(moment_err,abs(fourier-target),parity_err,one_step)<1e-9 and abs(amplitude)>1e-10
    return out


def propagate(r,n,k=128):
    rho=.8/(n+.8)
    ell=np.arange(1,k+1)
    freq=ell*(1-rho)
    positive=np.sinc(freq[:,None]-ell[None,:])**r
    negative=np.sinc(freq[:,None]+ell[None,:])**r
    P=positive+negative
    A=abs(positive)+abs(negative)
    tail=2*(abs(np.sin(np.pi*ell*rho))/np.pi)**r*(k-freq)**(1-r)/(r-1)
    tail=np.minimum(tail,1)
    source=(-1.)**(r*(1+ell))*np.sinc(ell*rho)**r/n
    y=np.zeros(k)
    e=np.zeros(k)
    for j in range(n):
        y=P@y+source
        e=A@e+tail*(2*j/n)
    err=max(abs(y[0]-1),abs(y[1]-(-1)**r))
    return dict(order=r,n=n,mode1=float(y[0]),mode2=float(y[1]),
                observed_error=float(err),tail1=float(e[0]),tail2=float(e[1]),
                ok=n!=4096 or max(err,e[0],e[1])<.03)


def finite(m,n):
    a=.005*min(1.,np.sqrt(n)/m)
    rho=a/(n+a)
    edges=np.r_[0.,(np.arange(m)+.5)/m,1.]
    t,w=integrate_grid(edges,24)
    p=lambda t:np.floor(m*t+.5)/m
    F=np.exp(2j*np.pi*m*t)
    saw=np.sum(F*(p(t)-t)*w)
    theta=2*np.pi*m*rho
    update=F*(np.exp(-1j*theta*t)*(1+p(t)*np.expm1(1j*theta))-1)
    forcing=float(np.real(np.sum(update*w)))
    knots=np.unique(np.r_[(1-rho)*edges,rho+(1-rho)*edges])
    y=(knots[:-1]+knots[1:])/2
    g=((1-p(y/(1-rho)))*(y<1-rho)+p((y-rho)/(1-rho))*(y>=rho))/(1-rho)
    div=float(.5*np.sum(abs(g-1)*np.diff(knots)))
    serr=float(abs(saw+1j/(2*np.pi*m)))
    return dict(M=m,n=n,saw_error=serr,forcing_ratio=forcing/rho,
        one_step_tv=div,one_step_limit=rho/(1-rho),
        ok=serr<1e-11 and div<rho/(1-rho)+1e-11 and
        float(np.max(g))<=1/(1-rho)+1e-11 and abs(forcing/rho-1)<.05)


def main():
    groups=dict(splines=[spline_checks(r) for r in range(2,7)],
                phase=[propagate(r,n) for r in range(2,7) for n in (64,256,1024,4096)],
                finite=[finite(1<<j,n) for j in range(9) for n in (64,256)])
    summary=dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__)
    for name,rows in groups.items():
        with (HERE/(name+".csv")).open("w",newline="") as file:
            csvout=csv.DictWriter(file,fieldnames=rows[0].keys())
            csvout.writeheader()
            csvout.writerows(rows)
        summary[name]=dict(passed=sum(bool(r["ok"]) for r in rows),total=len(rows))
    print(summary)
    (HERE/"checks.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    assert all(r["ok"] for rows in groups.values() for r in rows)


if __name__=="__main__":main()
