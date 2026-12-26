"""Blind decoder. Choose two tokens and all four responses from 4 distributions.
No IDs or labels enter. O(B*4^2*V+B*k^2) at fixed shortlist k. No V^2 allocation.
Returns (diag, diameter, certified), where the last value indicates a sufficient bound
for the shortlist result to equal the global optimum on exact inputs.
"""
def blind4(z,k=64):
    import torch as t
    y=z.double()
    n,r,v=y.shape
    assert r==4 and v>=3
    k=min(k,v)
    y=y-y.mean(-1,True)
    h=y@y.transpose(-1,-2)
    inv,info=t.linalg.inv_ex(h)
    u=inv@y
    diag=(u*y).sum(1)
    value,index=diag.topk(min(v,k+1))
    good=(info==0)&t.isfinite(value).all(1)
    def answer(a,b,valid):
        idx=t.arange(n,device=z.device)
        w=u[idx,:,a]-u[idx,:,b]
        q=t.where(w>0,a[:,None],b[:,None])
        return t.where(valid[:,None]&(w!=0),q,-1)
    quick=answer(index[:,0],index[:,1],good&(value[:,1]-value[:,2]>1.e-10))
    cols=index[:,:k].unsqueeze(1).expand(-1,r,-1)
    dot=y.gather(2,cols).transpose(1,2)@u.gather(2,cols)
    j,value=index[:,:k],value.clamp_min(0)
    d=value[:,:k,None]+value[:,None,:k]-2*dot
    off=t.arange(k,device=y.device)
    masked=d.masked_fill(off[:,None]>=off[None,:],-t.inf)
    score,where=masked.flatten(1).topk(2)
    pick=j.gather(1,t.stack([where[:,0]//k,where[:,0]%k],1))
    ok=good&(score[:,0]-score[:,1]>1.e-10)
    report=answer(pick[:,0],pick[:,1],ok)
    # Triangle bound for pairs with at least one endpoint outside the shortlist.
    full=ok if k==v else ok&(score[:,0]>(value[:,0].sqrt()+value[:,k].sqrt()).square()+1.e-10)
    return quick,report,full


def smoke():
    import torch as t
    import numpy as np
    from check_bk_blind import estimate
    g=t.Generator(device="cpu").manual_seed(6130)
    n=72
    for v,k in ((28,28),(132,64),(259,64)):
        z=t.randn((n,4,v),dtype=t.float64,generator=g)
        z[:n//2,:,:2]*=100.
        a,b,ok=blind4(z,k=k)
        for start in range(0,n,2):
            end=start+2
            q,_=estimate(z[start:end].numpy())
            assert np.array_equal(a[start:end],q['diagonal'])
            mask=ok[start:end]
            assert np.array_equal(b[start:end][mask],q['blind'][mask.numpy()])
        print('blind diameter',v,k,'certified',int(ok.sum()),n,flush=True)
    z=t.randn((8,4,128256),dtype=t.float32,generator=g)
    # Large random vectors need not point in different directions. Force
    # two separated endpoints for the known-answer verification.
    z[:,:,0]=1000.*t.tensor([1.05,.6,-1.05,-.6])
    z[:,:,1]=1000.*t.tensor([.4,-1.45,.4,-1.45])
    a,b,ok=blind4(z)
    assert ((a>=0)&(a<=1)).all() and ((b>=0)&(b<=1)).all() and ok.all()
    print('full vocabulary',tuple(z.shape),'certified',int(ok.sum()))


if __name__=="__main__":smoke()
