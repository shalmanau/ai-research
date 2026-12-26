"""Proportional probability transfer with a pointwise guarantee and a strict winner test."""
import torch as t
def choose(base,dist,cap=.85,always=False,verify=False):
    p=base.p
    # The source/value decision uses only scores and prefix IDs.
    q=dist[:,:,:-1]
    agg=t.zeros_like(q).scatter_add(2,base.first[:,None].expand_as(q),q)
    candidate=base.x.gather(1,agg.argmax(-1))
    a=p.gather(2,candidate[:,:,None]).squeeze(2)
    U=p.gather(2,base.bg[:,:,None]).squeeze(2)
    V=p[:,:,base.d].amax(-1)
    r=(base.mass-base.d[candidate]*a).clamp_min(0.)
    floor=t.maximum((U-a)/r.clamp_min(1e-100),(V-a)/(r+V).clamp_min(1e-100)).clamp_min(0.)
    needed=(floor<cap)&(candidate!=base.best)
    share=t.where(needed,t.minimum(floor+1.e-7,t.full_like(a,cap)),0.)
    if always:share=t.full_like(a,cap)
    moved=share*base.mass
    py=base.py*(1-share*base.d[base.y])+moved*(base.y==candidate)
    pred=t.where(needed,candidate,base.best)
    if verify or always:
        # The best unchanged rival in each group and the promoted token cover the support.
        topD=p[:,:,base.d].argmax(-1)
        ixD=t.where(base.d)[0][topD]
        cand=t.stack([base.bg,ixD,candidate],dim=-1)
        z=p.gather(2,cand)*(1-share[:,:,None]*base.d[cand])+moved[:,:,None]*(cand==candidate[:,:,None])
        winner=cand.masked_fill(z<z.amax(-1,keepdim=True),p.shape[2]).amin(-1)
        if always:pred=winner
        else:assert t.equal(winner,pred)
    if verify:
        dist0=p*(1-share[:,:,None]*base.d)
        dist0.scatter_add_(2,candidate[:,:,None],moved[:,:,None])
        assert t.equal(dist0.argmax(-1),pred)
        assert (dist0.sum(2)-1).abs().max()<1.e-12
        assert (dist0[:,:,~base.d]>=p[:,:,~base.d]).all()
        assert (dist0.gather(2,base.y[:,:,None]).squeeze(2)-py).abs().max()<1.e-12
    return pred,py,share,moved,candidate
