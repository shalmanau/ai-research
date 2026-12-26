"""Independent offline checks of AF inverse temperature and prompt-scoped TAPS."""
from pathlib import Path
import math
import sys
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import torch as t
import numpy as np
from scipy.special import log_softmax
from scipy.optimize import minimize_scalar
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"native"))
from test_cache import tiny
from temp_control import beta
from scheduler_controls import taps
from schedule_fit import initial,log_table,execute,objective,get_teacher,SCENES


def check_inverse():
    rng=np.random.default_rng(3281)
    z=rng.normal(size=(2,13,137))
    for scale in [-.5,.4,1.3,25.]:
        y=scale*z+.1*rng.normal(size=z.shape)
        lp=log_softmax(y,axis=-1)
        p=np.exp(lp)
        kl=lambda a,b: (np.exp(a)*(a-b)).sum(-1).mean()
        loss=lambda b: kl(lp,log_softmax(b*z,axis=-1))
        inv=beta(t.as_tensor(y),t.as_tensor(z))
        ref=minimize_scalar(loss,method='bounded',bounds=(.01,10.),options={'xatol':1e-12})
        gap=loss(inv)-ref.fun
        assert abs(inv-ref.x)<1e-6 and abs(gap)<1e-6
        q=log_softmax(inv*z,axis=-1)
        grad=((np.exp(q)-p)*z).sum(-1).mean()
        residual=loss(1.)-loss(inv)-kl(q,log_softmax(z,axis=-1))-(1-inv)*grad
        assert abs(residual)<1e-12
        if .01+1e-5<inv<10.-1e-5:
            assert abs(grad)<1e-7
        assert np.array_equal(q.argmax(-1),z.argmax(-1))
        print(f"temperature scale={scale} beta={inv:.7f} independent_beta={ref.x:.7f} objective_gap={gap:.3g} "
              f"identity_error={abs(residual):.3g}")


def full_history(m,u,K,prefix,beta=.8,gamma=1.5,rho=.275):
    """Reference for one unpadded example. Recompute weighted moments from scratch at every step."""
    h=m.enter(u)[0]
    history=[]
    eta=[]
    def pool(value):
        mean=value.double().square().mean(-1)
        return t.cat([mean[:,:prefix].mean(1,keepdim=True).expand(-1,prefix),mean[:,prefix:]],1)
    for k in range(K):
        delta=m.step(h,None,k)-h
        history.append(delta)
        weights=np.asarray([beta**j for j in range(k,-1,-1)])
        weights/=weights.sum()
        mu=sum(float(a)*x.double() for a,x in zip(weights,history))
        P=pool(mu)
        S=sum(float(a)*pool(x-mu) for a,x in zip(weights,history))
        rate=1+rho*(P-gamma*S)/(P+gamma*S+1e-8)
        if k==0:rate=t.ones_like(rate)
        rate=rate.clamp(.8,1.2).float()
        h=h+rate[:,:,None]*delta
        eta.append(rate)
    return h,t.stack(eta)


@t.inference_mode()
def check_prompt(m):
    q=t.randint(0,103,(3,17))
    sizes=t.tensor([3,8,14])
    h=m.enter(q)[0]
    result,path=taps(m,h,8,scope="prompt",sizes=sizes,returnpath=True)
    state_err,eta_err,causal_err=0.,0.,0.
    for i,prefix in enumerate(sizes.tolist()):
        for end in (prefix,prefix+1,17):
            v,weights=full_history(m,q[i:i+1,:end],8,prefix)
            state_err=max(state_err,float((v-result[i:i+1,:end]).abs().max()))
            eta_err=max(eta_err,float((weights-path[:,i:i+1,:end]).abs().max()))
        changed=q[i:i+1].clone()
        changed[:,prefix+1:] = (changed[:,prefix+1:]+49)%103
        mod=taps(m,m.enter(changed)[0],8,scope="prompt",sizes=sizes[i:i+1])
        causal_err=max(causal_err,float((result[i:i+1,:prefix+1]-mod[:,:prefix+1]).abs().max()))
    print(f"TAPS max_state_error={state_err:.5g} max_eta_error={eta_err:.5g} suffix_effect={causal_err:.5g}")
    assert max(state_err,eta_err,causal_err)<2e-5


def check_fit(m):
    q=t.randint(0,103,(1,9))
    x,lp,p=get_teacher(m,q)
    k,cut=8,3
    for mode in SCENES:
        init=initial(m,k,cut,mode)
        param=(init+.02*t.randn_like(init)).requires_grad_(True)
        role=1 if mode=="second" else 0
        value=lambda y: objective(m,x,lp,p,log_table(m,y,cut,mode).exp(),role,mode)
        loss=value(param)
        g=t.autograd.grad(loss,param)[0]
        d=t.randn_like(g)
        d/=d.norm()
        eps=.003
        with t.no_grad():
            numerical=(value(param+d*eps)-value(param-d*eps))/(2*eps)
            analytical=(d*g).sum()
            err=float((numerical-analytical).abs())
        print(f"mode={mode:9s} scalars={param.numel():2d} KL={loss.item():.6f} derivative_abs_error={err:.4g}")
        assert err<2e-4


if __name__=="__main__":
    t.set_num_threads(1)
    t.manual_seed(3588)
    check_inverse()
    m=tiny()
    check_prompt(m)
    check_fit(m)
    print("ok")
