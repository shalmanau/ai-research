"""Row-permutation equivariant readouts of four unlabeled score vectors.
Only z [batch,4,vocab] is supplied; output indices align with its rows.
A value of -1 indicates abstention. See literature/bm-blind.md.
"""
import torch as t


@t.inference_mode()
def blind(z):
    """Return names and predicted token IDs [batch,len(names),4] on z.device."""
    names=('diam64','cert64','diag','l1','row','split22')
    batch,rows,vocab=z.shape
    assert rows==4 and z.is_floating_point()
    dev=z.device
    if vocab<5 or batch==0:
        return names,t.full((batch,len(names),4),-1,dtype=t.long,device=dev)
    # Work in FP64: all four rows can be very close. Never modify z in place.
    y=z.to(dtype=t.float64)
    y=y-y.mean(-1,True)
    y.div_(y.norm(dim=-1,keepdim=True).clamp_min(1.e-100))
    gram=y@y.transpose(1,2)
    inv,info=t.linalg.inv_ex(gram)
    diag=inv.diagonal(dim1=1,dim2=2)
    valid=(info==0)&(diag>0.).all(1)&(inv.abs().amax((1,2))<1.e12)
    u=inv@y
    leverage=(u*y).sum(1)
    valid=valid&t.isfinite(leverage).all(1)
    n=t.arange(batch,device=dev)
    tol=1.e-10
    k=min(64,vocab)
    value,index=leverage.topk(min(vocab,k+1))
    # Assign all four rows by the signs of the dual-frame coefficients.
    def assign(left,right,ok):
        delta=u[n,:,left]-u[n,:,right]
        ids=t.where(delta>0.,left[:,None],right[:,None])
        return t.where((valid&ok)[:,None]&(delta!=0.),ids,-1)
    quick=assign(index[:,0],index[:,1],value[:,1]-value[:,2]>tol)
    # Work only on k candidate columns. No V-by-V kernel is ever materialized.
    take=index[:,:k].unsqueeze(1).expand(-1,4,-1)
    dot=y.gather(2,take).transpose(1,2)@u.gather(2,take)
    d=value[:,:k,None]+value[:,None,:k]-2.*dot
    j=t.arange(k,device=dev)
    d.masked_fill_(j[:,None]>=j[None,:],-t.inf)
    score,pick=d.flatten(1).topk(2)
    left=index[n,pick[:,0]//k]
    right=index[n,pick[:,0]%k]
    ok=score[:,0]-score[:,1]>tol
    if k<vocab:
        ok=ok&(value[:,k-1]-value[:,k]>tol)
        bound=(value[:,0].clamp_min(0.).sqrt()+value[:,k].clamp_min(0.).sqrt()).square()
        exact=ok&(score[:,0]>bound+tol)
    else:
        exact=ok
    diam=assign(left,right,ok)
    cert=t.where(exact[:,None],diam,-1)
    row_score,row_ids=u.topk(2,dim=2)
    row_pred=t.where(valid[:,None]&(row_score[:,:,0]-row_score[:,:,1]>tol),row_ids[:,:,0],-1)
    # Maximize the range of projections over a small, permutation-symmetric
    # list of sign directions. s and -s give the same oriented predictions.
    signs=y.new_tensor([[1.,-1.,-1., 1.],[1.,-1., 1.,-1.],[1., 1.,-1.,-1.],
                        [1.,-1.,-1.,-1.],[1.,-1., 1., 1.],[1., 1.,-1., 1.],
                        [1., 1., 1.,-1.],[1., 1., 1., 1.]])
    def endpoints(projection):
        hi,a=projection.max(2)
        lo,b=projection.min(2)
        widths,where=(hi-lo).topk(2)
        winner=where[:,0]
        unique=valid&(widths[:,0]-widths[:,1]>tol)
        best=projection[n,winner,:]
        unique=unique&((best>=hi[n,winner,None]-tol).sum(1)==1)
        unique=unique&((best<=lo[n,winner,None]+tol).sum(1)==1)
        return a[n,winner],b[n,winner],winner,unique
    # Each row of u has squared norm (gram^-1)_ii. Hence these eight
    # linear forms yield the exact L1 diameter in unit dual coordinates.
    weights=signs[None,:,:]/diag.clamp_min(1.e-100).sqrt()[:,None,:]
    left,right,_,ok=endpoints(weights@u)
    l1=assign(left,right,ok)
    # Here only, the decoder is told the two responses occur twice each.
    split=signs[:3]
    scale=((split@gram)*split).sum(2).clamp_min(1.e-100).sqrt()
    left,right,chosen,ok=endpoints((split[None,:,:]/scale[:,:,None])@y)
    balanced=t.where(split[chosen]>0.,left[:,None],right[:,None])
    balanced=t.where(ok[:,None],balanced,-1)
    return names,t.stack((diam,cert,quick,l1,row_pred,balanced),dim=1)
