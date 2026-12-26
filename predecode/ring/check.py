from model import *
t.set_num_threads(1)
for n in [32,65,66,128]:
    for mode in ('ring','plain','leak','bi','causal'):
        t.manual_seed(47)
        net=RingLM(mode,N=n,V=512,D=32,H=4,L=4)
        delta=invariance(net,'cpu')
        if mode in ('ring','plain'):
            assert (topology(net)==~np.eye(n,dtype=bool)).all()
        if mode=='leak':
            assert topology(net).all() and (delta>1e-6).all()
        else:assert (delta==0).all()
        print(n,mode,'tested',len(delta),'changed',int((delta!=0).sum()),'max',delta.max(),flush=True)
