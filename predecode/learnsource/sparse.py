"""Equivalent top-1 and ground-truth scores for a sparse probability transfer."""
from calibrate import *

class Support:
    """Only tokens in the prefix gain mass. Outside its support the two groups each scale uniformly."""
    def __init__(self,p,x,y,d):
        self.p=p
        self.x=x
        self.y=y
        self.d=d
        self.py=p.gather(2,y[:,:,None]).squeeze(2)
        self.mass=p[:,:,d].sum(-1)
        self.best=p.argmax(-1)
        self.bg=p.masked_fill(d[None,None,:],-1.).argmax(-1)
        # In a selective transfer D gets a discount. Its previous winner can only need
        # inclusion when it was the overall winner; otherwise it stays behind bg.
        self.ids=t.cat([x[:,None].expand(-1,p.shape[1],-1),self.best[:,:,None],self.bg[:,:,None]],-1)
        self.base=p.gather(2,self.ids)
        self.donors=d[self.ids]
        self.first=(x[:,:,None]==x[:,None,:]).long().argmax(-1)
        self.inside=(x[:,None,:]==y[:,:,None])
    def score(self,dist,gate,kind):
        dist=dist.double()
        dist=dist/dist.sum(-1,keepdim=True)
        gate=gate.double()
        slots=dist[:,:,:-1]
        qsum=slots.sum(-1)
        bonus=gate*self.mass if kind in ('target','uniform') else gate
        qy=(self.inside*slots).sum(-1)
        weight=gate*qsum
        if kind=='target':
            py=self.py*(1-weight*self.d[self.y])+bonus*qy
            score=self.base*(1-weight[:,:,None]*self.donors)
        else:
            if kind=='uniform':weight=weight*self.mass
            py=self.py*(1-weight)+bonus*qy
            score=self.base*(1-weight[:,:,None])
        index=self.first[:,None].expand(-1,slots.shape[1],-1)
        score=score.scatter_add(2,index,bonus[:,:,None]*slots)
        pred=self.ids.masked_fill(score<score.amax(-1,keepdim=True),self.p.shape[-1]).amin(-1)
        return pred,py
    def audit(self,dist,gate,kind):
        full,_,_=mixture(self.p,self.x,self.d,kind,dist,gate)
        pred,py=self.score(dist,gate,kind)
        assert t.equal(pred,full.argmax(-1))
        err=float((py-full.gather(2,self.y[:,:,None]).squeeze(2)).abs().max())
        assert err<1e-12
        return err
