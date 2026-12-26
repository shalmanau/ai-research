"""Small independent checks of probability transfer, ties and the attainable upper bound."""
from sparse import *
from project import choose

@t.inference_mode()
def run():
    g=t.Generator().manual_seed(41013)
    tests=0
    worst=0.
    for n in (3,7,23,97):
        for repeat in range(10):
            x=t.randint(n,(5,11),generator=g)
            x[:,3:6]=x[:,:3]
            y=t.randint(n,(5,4),generator=g)
            d=t.rand(n,generator=g)<.4
            d[0]=True;d[1]=False
            p=t.randn(5,4,n,generator=g,dtype=t.double).softmax(-1)
            dist=t.randn(5,4,12,generator=g,dtype=t.double).softmax(-1)
            gate=t.rand(5,4,generator=g,dtype=t.double)*.85
            h=Support(p,x,y,d)
            for tag in ('target','uniform','global'):
                worst=max(worst,h.audit(dist,gate,tag))
                tests+=20
            for always in (False,True):
                pred,py,share,moved,candidate=choose(h,dist,.85,always,True)
                assert ((share>=0)&(share<=.85)).all()
                assert ((py>=h.py)|d[y]).all()
                assert ((py>=.15*h.py-1e-12)).all()
                tests+=20
            # Every prior word is a competing obligation. All copied values become a single
            # fresh output with zero initial mass, correctly predicted exactly when feasible.
            q=F.pad(p,(0,1))
            d2=F.pad(d,(0,1))
            h2=Support(q,t.full_like(x,n),t.full_like(y,n),d2)
            for b in (0.,.1,.5,.85,1.):
                pred,_,share,_,_=choose(h2,dist,b,False,True)
                floor=q*(1-d2.double()*b)
                # When there is one donor and b=.5 the released and retained halves
                # are exactly tied. Subtracting a rounded sum from one can flip this tie.
                released=(q-floor).sum(2)
                assert (released-(1.-floor.sum(2))).abs().max()<1.e-12
                attainable=released>floor.max(2).values
                assert t.equal(pred==n,attainable)
                tests+=20
    # A fully symmetric case where equality does not give a new symbol strict priority.
    x=t.tensor([[2]]);y=x.clone();d=t.tensor([True,False,False])
    p=t.tensor([[[.75,.25,0.]]],dtype=t.double)
    h=Support(p,x,y,d)
    dist=t.tensor([[[1.,0.]]],dtype=t.double)
    assert choose(h,dist,.50,False,True)[0].item()!=2
    assert choose(h,dist,.51,False,True)[0].item()==2
    print('checked',tests+2,'max_dense_diff',worst)
if __name__=='__main__':run()
