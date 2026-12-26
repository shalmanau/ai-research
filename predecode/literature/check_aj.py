"""Independent high-accuracy calculation for the autonomous 9-dimensional model of experiment AJ.
Uses the saved matrices only, no original LM weights or model-specific flow implementation."""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np
from pathlib import Path
import json
from scipy.special import expit
from scipy.integrate import solve_ivp
from hashlib import sha256
from csv import DictReader


def model(path='reports/native/reduced/timer.json'):
    data=Path(path).read_bytes()
    print('input',sha256(data).hexdigest())
    z=json.loads(data)
    R,G,B=map(lambda name:np.array(z[name]),['gram','gate','up'])
    d,e=z['D'],z['epsilon']
    # Coordinates Y = H C, with H^T H=R. Its first row uses only c0, which never changes.
    H=np.zeros_like(R)
    H[1:,1:]=np.linalg.cholesky(R[1:,1:]).T
    H[1:,0]=np.linalg.solve(H[1:,1:].T,R[1:,0])
    H[0,0]=np.sqrt(R[0,0]-H[1:,0]@H[1:,0])
    print(f"schur_radius={H[0,0]:.10g} rms_min={H[0,0]/np.sqrt(d):.10g} norm_factor_error_bound={d*e/(2*H[0,0]**2):.7g}")
    np.testing.assert_allclose(H.T@H,R,rtol=1e-12,atol=1e-9)
    P=np.linalg.inv(H)*np.sqrt(d)
    gate=G@P
    up=B@P
    def branch(y,j):
        h=y/np.sqrt(y@y+e*d)
        g=gate[j]@h
        return H[:,1:][:,j]@((up[j]@h)*g*expit(g))
    ref=H[:,0].copy()
    for _ in range(2):
        for j in (slice(4),slice(4,None)):ref+=branch(ref,j)
    radius=np.linalg.norm(ref)
    print(f"fifth_radius={radius:.11g} minimum_relative_radius={H[0,0]/radius:.10g}")
    x=ref/radius
    M=H[:,1:]/radius
    def field(y,eps=e,jac=False):
        den2=y@y+eps*d/radius**2
        a=y/np.sqrt(den2)
        g,v=gate@a,up@a
        s=expit(g)
        out=M@(g*v*s)
        if jac:
            raw=(s*g)[:,None]*up+(v*s*(1+g*(1-s)))[:,None]*gate
            return out, M@raw@(np.eye(len(y))-np.outer(a,a))/np.sqrt(den2)
        return out
    return x,e,field


def solve(y0,field,e,step=.08):
    norm0=np.linalg.norm(y0)
    u0=y0/norm0
    f=lambda t,y:field(y,e)
    def angle(t,y):return (y@u0)/np.linalg.norm(y)-np.sqrt(.5)
    def quarter(t,y):return np.linalg.norm(y)/norm0-.25
    angle.direction=quarter.direction=-1
    angle.terminal=True
    ans=solve_ivp(f,(0.,norm0*5),y0,rtol=2e-13,atol=2e-15*norm0,events=(angle,quarter),method='DOP853',max_step=step*norm0)
    assert ans.success and len(ans.t_events[0])==len(ans.t_events[1])==1
    event=[k[0] for k in ans.t_events]
    rates=[]
    for i,Y in enumerate(ans.y_events):
        y=Y[0]
        u=y/np.linalg.norm(y)
        grad=(u0-(u0@u)*u)/np.linalg.norm(y) if i==0 else u/norm0
        rates.append(float(grad@f(0,y)))
    return np.array(event),np.array(rates),ans


def intrinsic(x,field):
    # Arc-time system with initial radius one and e=0. tau' = exp(log radius).
    def ode(s,y):
        u=y[:-2]
        v=field(u,0.)
        dot=u@v
        return np.r_[v-dot*u,dot,np.exp(y[-2])]
    def angle(t,y):return x@y[:-2]-np.sqrt(.5)
    def quarter(t,y):return y[-2]-np.log(.25)
    angle.direction=quarter.direction=-1
    angle.terminal=True
    ans=solve_ivp(ode,(0.,50.),np.r_[x,0.,0.],rtol=2e-13,atol=2e-15,
                  method='DOP853',max_step=.25,events=(angle,quarter))
    assert ans.success and len(ans.t_events[0])==len(ans.t_events[1])==1
    return np.array([a[0][-1] for a in ans.y_events])


if __name__=='__main__':
    x,e,f=model()
    for epsilon in (0.,e):
        ref,slopes,sol=solve(x,f,epsilon)
        alt=solve(x,f,epsilon,.016)[0]
        print(f"eps={epsilon:.8g} t45={ref[0]:.13g} t25={ref[1]:.13g} "
              f"slope45={slopes[0]:.8f} slope25={slopes[1]:.8f} stepsize_spread={max(abs(ref-alt)):.4g}")
        Js=np.array([f(y,epsilon,jac=True)[1] for y in sol.y.T])
        envelope=np.array([np.linalg.norm(j,np.inf) for j in Js])
        print(f"max_lipschitz_sampled={max(envelope):.5f} integrated_inf={np.dot((envelope[:-1]+envelope[1:])*.5,np.diff(sol.t)):.5f}")
        assert max(abs(ref-alt))<1e-10
        if epsilon==0:
            ti=intrinsic(x,f)
            print(f"intrinsic_vs_direct_difference={max(abs(ti-ref)):.5g}")
            np.testing.assert_allclose(ti,ref,atol=1e-10,rtol=0.)
    for alpha in (.125,.25,.5,1.,2.,4.,8.,16.):
        t1=solve(alpha*x,f,e)[0]/alpha
        t2=solve(x,f,e/alpha**2)[0]
        err=max(abs(t1-t2))
        np.testing.assert_allclose(t1,t2,rtol=0.,atol=1e-10)
        print(f"alpha={alpha:g} t45_normalized={t1[0]:.13g} t25_normalized={t1[1]:.13g} "
              f"deviation_from_unit={max(abs(t1-ref)):.4g} identity_error={err:.4g}")
    path=Path('results/first-flow.csv')
    if path.exists():
        rows=list(DictReader(path.open()))
        for mode in ('ordered','euler','rk4'):
            def err(q):
                r=next(r for r in rows if int(r['q'])==q and r['order']==mode)
                return np.array([float(r['angle45']),float(r['quarter'])])-ref
            print(mode,'errors h=1',err(1),'h=1/256',err(256))
