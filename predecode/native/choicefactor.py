"""BM. Full-vocabulary anonymous readout. Decoder sees four score vectors, no identities or input data."""
import torch as t
import numpy as np
def cross(z):
    return ((z[:,0]-z[:,1])-(z[:,2]-z[:,3]))*.25
def predictions(z,extra):
    def single(a,positive=True):
        if not positive:a=-a
        x=a.topk(2,-1)
        return t.where(x.values[:,0]>x.values[:,1],x.indices[:,0],-1)
    def pair(a):
        return t.stack((single(a),single(a,False)),1)
    def ordered(a,b):
        return t.stack((single(a),single(b)),1)
    def mean(a):return t.topk(a.mean(1),2,-1).indices
    def prob(a):
        return a.softmax(-1)
    x0,x1,x2,x3=z.unbind(1)
    # First two rows require different continuations.
    yield 'plain',ordered(x0,x1)
    yield 'pair',pair(x0-x1)
    yield 'order',pair(x0+x1-x2-x3)
    yield 'query',pair(x0-x1+x2-x3)
    yield 'both-raw',ordered(x0+x3,x1+x2)
    yield 'raw',pair(cross(z))
    p=prob(z)
    yield 'prob',pair(cross(p))
    yield 'both-prob',ordered(p[:,0]+p[:,3],p[:,1]+p[:,2])
    yield 'mean-z',mean(z)
    yield 'mean-p',mean(p)
    yield 'sd',pair(cross((z-z.mean(-1,True))/z.std(-1,keepdim=True)))
    yield 'prob-pair',pair(p[:,0]-p[:,1])
    if not extra:return
    for power in [.0625,.125,.25,.5,2.]:
        yield f'power{power}',pair(cross(prob(z*power)))
    if z.shape[-1]>=1000:
        high=z.topk(1000,-1)
        for k in (1,10,100,1000):
            ids=high.indices[...,:k];values=high.values[...,:k]
            # Among exposed top-k logits, all hidden values at the k-th score. Uniform ties marked as missing.
            masked=t.zeros_like(z).scatter_(-1,ids,values-values[...,-1:])
            yield f'floor{k}',pair(cross(masked))
            masked=t.zeros_like(z).scatter_(-1,ids,values.softmax(-1))
            yield f'prob{k}',pair(cross(masked))
def decode(z,extra=False):
    names=[];readings=[]
    for name,q in predictions(z,extra):
        names.append(name);readings.append(q)
    return names,t.stack(readings,dim=1)
def measure(z,targets):
    # targets[:,0:2] are the two expected token IDs in the order of the first two queries.
    # This path is independent of the full-vocabulary decoder.
    idx=targets[:,None].expand(-1,4,2)
    u=z.gather(2,idx)
    loss=z.logsumexp(-1,True)-u
    arg=z.argmax(-1)
    ranks=t.stack([(z>v[:,:,None]).sum(-1)+1 for v in u.unbind(2)],-1)
    return t.cat((arg[...,None].float(),ranks.float(),loss,u),-1)
def unit():
    t.manual_seed(33126)
    z=t.randn(8,4,1550,dtype=t.float64)
    e=t.randn(8,1550,dtype=t.float64)*1e3
    a=t.randn_like(e)*500.;b=t.randn_like(e)*300.
    additive=t.stack((e+a+b,e+a-b,e-a+b,e-a-b),1)
    t.testing.assert_close(cross(z),cross(z+additive),atol=1.e-10,rtol=0.)
    assert cross(additive).abs().max()<1.e-10
    labels,y=decode(z,True)
    p=labels.index('raw')
    assert t.equal(y[:,p],decode(z+additive,False)[1][:,p])
    assert t.equal(y[:,p].flip(1),decode(z[:,[1,0,3,2]],True)[1][:,p])
    assert (decode(z[:,[0,0,2,2]],True)[1][:,p]==-1).all()
    assert t.equal(decode(z.log_softmax(-1),True)[1][:,p],y[:,p])
    for scale in [0.,1.]:
        x=z.clone()*scale
        x[:,0,10]+=30.;x[:,1,30]+=30.;x[:,2,30]+=30.;x[:,3,10]+=30.
        a,r=decode(x,True)
        assert (r[:,p]==t.tensor([[10,30]])).all()
        w=measure(x,t.tensor([[10,30]]*len(x)))
        assert (w[:,:,0]==t.tensor([[10,30,30,10]])).all()
    print('anonymous decoder',len(labels),'methods verified',flush=True)
if __name__=='__main__':unit()
