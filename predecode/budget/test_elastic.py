from elastic import *
from train import Config,build
import numpy as np,sys
def index_test():
    for k in range(2,32):
        for r in range(2,32):
            for rule in ['sync','clip']:
                past=[-1,-1]
                for active in timeline([k,r],rule):
                    for i in active:past[i]+=1
                    if 0 in active:assert read_phase(past[0],k,r,rule)==past[1]
                    if 1 in active:assert read_phase(past[1],r,k,rule)==past[0]
                    if rule=='sync' and 0 in active and past[0]:
                        tau=Fraction(past[0]-1,k-1)
                        assert Fraction(past[1]-1,r-1)<=tau<Fraction(past[1],r-1)
            for i in range(k):
                assert read_phase(i,k,k,'sync')==i
                assert read_phase(i,k,k,'sync-linear')==i
    print('checked 1800 paired clocks through 31',flush=True)
def exact(ad):
    g=np.random.default_rng(5151)
    combos=[[2]*11,[9]*11,[5]+[9]*3+[3]*5+[7]*2,[3,3,7,9,8,2,7,3,4,10,5]]
    combos += [g.integers(2,12,size=11).tolist() for i in range(8)]
    u=t.tensor(g.integers(1,63,(3,10)))
    v=u.clone();v[:,6:]=1
    n=0;worst=0.
    def check(a,b):
        nonlocal n,worst
        t.testing.assert_close(a,b,rtol=3.e-5,atol=5.e-6)
        worst=max(worst,float((a-b).abs().max()));n+=1
    with t.inference_mode():
        for rule in ['sync','clip']:
            for scale in [True,False]:
                for layout in combos:
                    z,tape=parallel(ad,ad.begin(u),layout,rule,scale,True)
                    v2,cache=sequential(ad,ad.begin(u),layout,rule,scale,False,True)
                    check(z,v2)
                    v3,ones=sequential(ad,ad.begin(u),layout,rule,scale,True,True)
                    check(z,v3)
                    check(z[:,:7],parallel(ad,ad.begin(v),layout[:7]+[3]*4,rule,scale)[:,:7])
                    counts=[0]*11
                    for active,b,key,val in tape:
                        for l,p in enumerate(active):
                            c=ones.cache[p].kv[counts[p]][b]
                            check(c[0].squeeze(2),key[:,:,l])
                            check(c[1].squeeze(2),val[:,:,l])
                            if b==ad.depth-1:counts[p]+=1
                    assert counts==layout
                    if len(set(layout))==1:
                        check(ad.logits(z),ad.m(u,layout[0],'scale' if scale else 'free'))
    layers=combos[3]
    losses=[]
    for f in [parallel,sequential]:
        ad.m.zero_grad()
        out=f(ad,ad.begin(u),layers)
        loss=ad.logits(out).square().mean()
        loss.backward()
        losses.append([p.grad.detach().clone() for p in ad.m.parameters() if p.grad is not None])
    for a,b in zip(*losses):check(a,b)
    print('checks',n,'max error',worst,flush=True)
@t.inference_mode()
def actual():
    from llama import Llama
    from localtime import LocalTime
    m=Llama();a=Mu(m);g=np.random.default_rng(4527)
    u=t.tensor(g.integers(1,128000,(2,11)))
    top=0;worst=0.
    def match(z,y):
        nonlocal top,worst
        err=float((z-y).norm()/z.norm());assert err<.0001,err
        assert t.equal(a.logits(z).argmax(-1),a.logits(y).argmax(-1))
        worst=max(err,worst)
        top+=z.shape[1]*z.shape[0]
    for k in [6,10]:
        h=m.enter(u)[0]
        for j in range(k):h=m.step(h,None,j)
        match(h,parallel(a,a.begin(u),[k]*11,'sync',False))
    for scale in [False,True]:
        layout=[6,6,6,6,10,10,10,4,4,4,4]
        z=parallel(a,a.begin(u),layout,'sync',scale)
        y,c=sequential(a,a.begin(u),layout,'sync',scale,collect=True)
        match(z,y)
        z=parallel(a,a.begin(u),layout,'clip',scale)
        y,c=sequential(a,a.begin(u),layout,'clip',scale,collect=True)
        match(z,y)
        if not scale:
            for rule,alt in [('repeat','clip'),('phase','ordinary'),('end','end'),('rescale','rescale')]:
                ref=LocalTime(m,rule=rule)
                chunks=t.cat([ref.consume(u[:,i:j],k) for i,j,k in blocks(layout)],1)
                yy,cache=sequential(a,a.begin(u),layout,alt,False,collect=True)
                match(chunks,yy);assert ref.size()==cache.storage()
    print('real logits agreed',top,'max relative residual',worst,flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    if 'real' in sys.argv:actual()
    else:
        index_test();exact(AD(build(978,Config(width=48,heads=3,vocab=64,ff=96))))
