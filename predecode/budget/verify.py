"""Numerical and causal tests on random toy weights precede any language experiment."""
from train import *
def verify():
    t.set_num_threads(1)
    cfg=Config(vocab=128,width=96,heads=3,ff=256,depth=2,T=32)
    a=build(981,cfg);b=build(981,cfg)
    assert digest(a)==digest(b)
    g=t.Generator().manual_seed(844)
    u=t.randint(128,(4,32),generator=g)
    outs=[]
    for mode in ('clock','scale','rest','step','vector','prefix','free','fixed'):
        net=build(981,cfg)
        active=trainable(net,mode)
        base=net(u,6,mode)
        base.mean().backward()
        assert all(p.grad is not None and t.isfinite(p.grad).all() for p in active)
        with t.no_grad():
            x=net(u,6,mode,hint=3)
            z=net(u,6,mode,hint=9)
            # Changing all later tokens cannot change predictions before position 13.
            w=u.clone();w[:,13:]=0
            alt=net(w,6,mode,hint=3)
            assert t.allclose(alt[:,:13],x[:,:13],atol=2e-6)
            gap=(x-z).abs().mean().item()
            assert (gap==0.)==(mode in ('fixed','free'))
            hidden=net(u,6,mode,hint=3,retain=True)
            states=net(u[:,:0],6,mode,hint=3,retain=True)
            assert max(float((a[:,0]-b[:,0]).abs().max()) for a,b in zip(hidden,states))<1e-5
            print(mode,round(gap,6),sum(p.numel() for p in active))
            if mode!='step':outs.append(base.detach())
    assert all(t.equal(outs[0],x) for x in outs)
    ks=curriculum(2048,21713)
    assert all(sorted(ks[i:i+4])==[3,5,7,9] for i in range(0,len(ks),4))
    rng=np.random.default_rng(42);raw=rng.integers(0,128,8193,dtype=np.uint16)
    import tempfile
    with tempfile.TemporaryDirectory() as dest:
        m,name=train(raw,raw,dest,'clock',steps=8,batch=4,cfg=cfg,watch=4)
        b.load_state_dict(t.load(Path(dest,name+'.pt'),weights_only=True))
        assert digest(m)==digest(b)
    print('all checks passed')
if __name__=='__main__':verify()
