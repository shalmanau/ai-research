"""Optimise source-independent-of-context intercepts. No language-model forward call."""
import numpy as np
from route_model import t,SOURCES

REG=1.e-8

def terms(s,v):
    a=s.detach().reshape(-1,SOURCES).numpy()
    p=(s.detach()*v).reshape(-1,SOURCES).numpy()
    assert np.isfinite(p).all() and (p.sum(-1)>0).all()
    return a,p

def value(a,p,b):
    e=np.exp(np.r_[0.,b])
    return float((np.log(a@e)-np.log(p@e)).mean()+.5*REG*(b@b))

def derivatives(a,p,b):
    e=np.exp(np.r_[0.,b])
    s=(a[:,1:]*e[1:])/(a@e)[:,None]
    q=(p[:,1:]*e[1:])/(p@e)[:,None]
    diff=(s-q).mean(0)
    h=np.diag(diff+REG)-(s.T@s-q.T@q)/len(a)
    return diff+REG*b,h

def fit(s,v):
    a,p=terms(s,v)
    b=np.zeros(SOURCES-1)
    initial=last=value(a,p,b)
    for k in range(24):
        g,h=derivatives(a,p,b)
        if np.max(np.abs(g))<1.e-8:break
        shift=max(0.,1.e-5-np.linalg.eigvalsh(h)[0])
        step=np.linalg.solve(h+np.eye(len(b))*shift,g)
        step/=max(1.,np.linalg.norm(step)/3.)
        for _ in range(22):
            new=np.clip(b-step,-16.,16.)
            updated=value(a,p,new)
            if updated<=last-1.e-4*max(0.,g@(b-new)):
                b=new;last=updated
                break
            step/=2.
        else:break
    assert last<=initial+1.e-12
    g,_=derivatives(a,p,b)
    return dict(bias=[0.,*b.tolist()],iterations=k+1,before=initial,after=last,gradient=float(np.abs(g).max()))

def shifted(s,record):
    w=s*t.tensor(record['bias'],dtype=s.dtype).exp()
    return w/w.sum(-1,keepdim=True)

def check():
    rng=np.random.default_rng(34966)
    s=t.as_tensor(rng.normal(size=(8,9,SOURCES))).softmax(-1)
    v=t.as_tensor(rng.random((8,9,SOURCES)))
    b=t.as_tensor(rng.normal(size=SOURCES-1)).requires_grad_(True)
    def loss(offset):
        weights=s*t.cat((t.zeros(1,dtype=t.double),offset)).exp()
        return -((weights*v).sum(-1)/weights.sum(-1)).log().mean()+.5*REG*offset.square().sum()
    observed=loss(b)
    expected=t.autograd.grad(observed,b)[0]
    h=t.autograd.functional.hessian(loss,b)
    a,p=terms(s,v)
    g,curvature=derivatives(a,p,b.detach().numpy())
    err=max(float((expected-t.from_numpy(g)).abs().max()),float((h-t.from_numpy(curvature)).abs().max()),
             abs(float(observed.detach())-value(a,p,b.detach().numpy())))
    assert err<1.e-11
    rec=fit(s,v)
    actual=float(-(shifted(s,rec)*v).sum(-1).log().mean())
    assert actual<=rec['before']+1.e-12
    return err

if __name__=='__main__':print('analytical check',check())
