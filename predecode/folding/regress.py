"""Feed a calibration batch through a sequence of fitted replacement blocks.

Input has shape [sequence, token, hidden]. A predictor is positionwise and cannot
access the future at inference. The deletion formula uses teacher labels ONLY
during calibration.
"""
import torch as t
import torch.nn.functional as F
import math
def mat(z):return z.flatten(0,1)
def rms(z):return z.square().mean(-1,True).clip(min=1e-10).sqrt()
def features(z,prev,mode='linear'):
    if mode=='linear':return z
    x=z/rms(z)
    if mode=='rms':return x
    if mode=='mixed':return t.cat([z,x],-1)
    if prev is None:raise ValueError('This feature requires a preceding state')
    r=z-prev
    dr=r/rms(r)
    if mode=='velocity':return dr
    if mode=='history':return t.cat([x,dr],-1)
    if mode=='slope':return x+dr
    if mode=='history2':return t.cat([x,dr,(r/rms(z))],-1)
    if mode=='lag':
        p=F.pad(x[:,:-1],(0,0,1,0))
        return t.cat([x,p],-1)
    if mode=='linearhistory':return t.cat([z,r],-1)
    if mode=='causal':
        # Retain prefix information at a fixed decay using a weighted causal scan.
        a=t.arange(x.shape[1],device=x.device)
        lag=(a[:,None]-a[None,:]).float()
        mask=t.where(lag>0,(.8**(lag-1).clamp(min=0)),0.)
        prefix=(mask/mask.sum(1,True).clamp(min=1))@x
        return t.cat([x,dr,prefix],-1)
    raise KeyError(mode)
def ridge(z,y,alpha=.05,exclude=0,precision=None):
    """Fixed λ and unpenalized bias. For exclude=g use disjoint adjacent g-token groups."""
    assert z.shape[:2]==y.shape[:2]
    base_type=z.dtype
    x=mat(z).to(precision or z.dtype);b=mat(y).to(precision or y.dtype)
    N,d=x.shape
    x0=x.mean(0);b0=b.mean(0)
    x=x-x0;b=b-b0
    S=x.T@x
    lam=(alpha*S.diagonal().mean()).clamp(min=1.e-10)
    S.diagonal().add_(lam)
    L=t.linalg.cholesky(S)
    W=t.cholesky_solve(x.T@b,L)
    bias=b0-x0@W
    info=dict(lam=lam,trH=None,maxH=None)
    prediction=x@W+b0
    if exclude:
        assert N%exclude==0 and z.shape[1]%exclude==0
        # The group's leverage is V V^T + 11^T/N with V = X_centered L^{-T}.
        v=t.linalg.solve_triangular(L,x.T,upper=False).T
        hh=v.square().sum(-1)+1./N
        info.update(trH=hh.sum(),maxH=hh.max())
        e=mat(y).to(v.dtype)-prediction
        if exclude==1:
            deleted=e/(1-hh[:,None])
        else:
            g=exclude
            vl=v.reshape(-1,g,d)
            B=t.eye(g,dtype=x.dtype,device=x.device)[None]-1./N-t.bmm(vl,vl.transpose(1,2))
            deleted=t.cholesky_solve(e.reshape(-1,g,e.shape[-1]),t.linalg.cholesky(B)).reshape_as(e)
        prediction=mat(y).to(v.dtype)-deleted
    return {'W':W.to(base_type),'bias':bias.to(base_type)},prediction.reshape_as(y).to(base_type),info
def channelwise(z,y,alpha=.0,constant=False):
    x=mat(z);b=mat(y)
    mx=x.mean(0);my=b.mean(0)
    u=x-mx
    var=u.square().mean(0)
    w=t.zeros_like(mx) if constant else (u*(b-my)).mean(0)/(var+alpha*var.mean()).clip(min=1e-12)
    model={'w':w,'bias':my-mx*w}
    return model,apply(z,model),dict(lam=var.mean()*alpha,trH=None,maxH=None)
def apply(z,model):
    return (z@model['W'] if 'W' in model else z*model['w'])+model['bias']
def fit(z,prev,target,mode='linear',alpha=.05,exclude=0):
    residual=target-z
    if mode in ('bias','diagonal'):
        assert exclude==0
        return channelwise(z,residual,alpha,mode=='bias')
    return ridge(features(z,prev,mode),residual,alpha,exclude)
def forward(z,prev,model,mode):
    x=z if mode in ('bias','diagonal') else features(z,prev,mode)
    return z+apply(x,model)
def check():
    gen=t.Generator().manual_seed(411)
    t.set_num_threads(1)
    count=0;worst=0.
    for d in (3,17,71):
        for size in (1,2,4,8):
            x=t.randn(7,8,d,generator=gen,dtype=t.float64)+1.2
            y=t.randn(7,8,7,generator=gen,dtype=t.float64)-.75
            for scale in (.01,.2,1.):
                model,ylo,info=ridge(x,y,scale,size)
                X=mat(x);Y=mat(y);N=len(X)
                D=t.cat([X,t.ones((N,1),dtype=X.dtype)],1)
                for j in range(0,N,size):
                    keep=t.ones(N,dtype=t.bool);keep[j:j+size]=False
                    A=D[keep]
                    reg=t.diag(t.tensor([float(info['lam'])]*d+[0.],dtype=X.dtype))
                    w=t.linalg.solve(A.T@A+reg,A.T@Y[keep])
                    z=D[~keep]@w
                    err=float((z-mat(ylo)[~keep]).abs().max())
                    assert err<1e-9,err
                    worst=max(worst,err)
                    count+=1
                assert (apply(x,model)-ridge(x,y,scale,0)[1]).abs().max()<1e-10
    print('independent held-out solves',count,'max error',worst,flush=True)
if __name__=='__main__':check()
