"""Dense readout rewrite, using the smaller of the two systems when available."""
import torch as t
from regress import mat
def gram_fit(z,y,alpha=.05,exclude=0,bias=False,force=None,precision=None):
    assert z.shape[:2]==y.shape[:2]
    dtype=precision or z.dtype
    x,b=mat(z).to(dtype),mat(y).to(dtype)
    N,D=x.shape
    if bias:m=x.mean(0);c=b.mean(0);x=x-m;b=b-c
    dual=(D>N) if force is None else bool(force)
    # lambda is fixed between the two systems including when N<D.
    reg=(x.square().sum()/D*alpha).clamp(min=1e-10)
    if alpha<=0:
        assert not exclude
        w=t.linalg.lstsq(x,b,driver='gelsd' if x.device.type=='cpu' else 'gels').solution
        fitted=x@w
    elif dual:
        k=x@x.T
        k.diagonal().add_(reg)
        L=t.linalg.cholesky(k)
        a=t.cholesky_solve(b,L)
        w=x.T@a
        fitted=b-reg*a
    else:
        k=x.T@x
        k.diagonal().add_(reg)
        L=t.linalg.cholesky(k)
        w=t.cholesky_solve(x.T@b,L)
        fitted=x@w
    if exclude:
        assert N%exclude==0 and z.shape[1]%exclude==0 and exclude>=1
        g=exclude
        if dual:
            # I-H = λ(K+λI)^{-1} − (1/N)11^T in the centered case.
            inv=reg*t.cholesky_inverse(L)
            if g>1:
                T=inv.reshape(N//g,g,N//g,g).diagonal(dim1=0,dim2=2).permute(2,0,1).contiguous()
            else:T=inv.diagonal()[:,None,None]
            del inv
        else:
            V=t.linalg.solve_triangular(L,x.T,upper=False).T
            v=V.reshape(-1,g,D)
            T=t.eye(g,device=x.device,dtype=dtype)[None]-t.bmm(v,v.transpose(1,2))
        if bias:T=T-1./N
        err=b-fitted
        if g>1:
            # The batched GPU solve on the full RHS failed on the T4 driver.
            # Keep each group separate, with a CPU FP64 factorization. Only
            # calibration is affected. Forward weights have the original dtype.
            blocks=T.to(device='cpu',dtype=t.float64).contiguous()
            rhs=err.reshape(-1,g,b.shape[-1]).to(device='cpu',dtype=t.float64).contiguous()
            sols=[t.cholesky_solve(y,t.linalg.cholesky(M)) for M,y in zip(blocks,rhs)]
            deleted=t.stack(sols).reshape_as(err).to(device=err.device,dtype=err.dtype)
        else:deleted=err/T[:,0]
        fitted=b-deleted
    parts={'w':w.to(z.dtype)}
    if bias:
        parts['b']=(c-m@w).to(z.dtype)
        fitted=fitted+c
    return parts,fitted.reshape_as(y).to(y.dtype)
def apply(z,model):
    return z@model['w']+model.get('b',0.)
def test():
    t.set_num_threads(1);gen=t.Generator().manual_seed(411)
    worst=0.;runs=0
    for M,D in [(4,9),(9,20),(9,67)]:
        for bias in (False,True):
            x=t.randn((6,M,D),generator=gen,dtype=t.float64)+.6
            y=t.randn((6,M,15),generator=gen,dtype=t.float64)-.5
            for g in (0,1,M):
                for alpha in (.003,.1,1.):
                    v,a=gram_fit(x,y,alpha,g,bias,False)
                    w,b=gram_fit(x,y,alpha,g,bias,True)
                    assert (apply(x,v)-apply(x,w)).abs().max()<1.e-9
                    assert (a-b).abs().max()<1.e-8
                    if g:
                        X,Y=mat(x),mat(y)
                        N=len(X)
                        lam=alpha*((X-X.mean(0) if bias else X)**2).sum()/D
                        if bias:X=t.cat([X,t.ones((N,1),dtype=X.dtype)],1)
                        for j in range(0,N,g):
                            ix=t.ones(N,dtype=t.bool);ix[j:j+g]=False
                            reg=lam*t.eye(D+int(bias),dtype=X.dtype)
                            if bias:reg[-1,-1]=0.
                            exact=X[~ix]@t.linalg.solve(X[ix].T@X[ix]+reg,X[ix].T@Y[ix])
                            err=float((exact-mat(b)[~ix]).abs().max())
                            worst=max(err,worst);runs+=1
                            assert err<1e-8
                    else:assert (apply(x,w)-b).abs().max()<1e-9
    print('primal/dual agreement, direct heldout solves',runs,'max error',worst,flush=True)
if __name__=='__main__':test()
