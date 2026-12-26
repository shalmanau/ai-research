"""Exact probability a coordinate stays maximal under independent dyadic input rescalings."""
from impulse_weighted import *
from fractions import Fraction

def probability(q,best):
    rhs=[]
    for h in range(-3,4):
        bound=math.ldexp(q[best],h);numerator=1
        for c,x in enumerate(q):
            if c==best:continue
            k=sum(math.ldexp(x,j)<bound or (c>best and math.ldexp(x,j)==bound) for j in range(-3,4))
            numerator*=k
        rhs.append(Fraction(numerator,7**(len(q)-1)))
    return sum(rhs)/7,rhs

@t.inference_mode()
def run():
    dest=OUT/'muon'
    with (dest/'weighted-rank.csv').open() as f:raw=list(csv.DictReader(f))
    q=[float(r['q']) for r in raw];Q=[float(r['Q']) for r in raw]
    best=int(np.argmax(q));wbest=int(np.argmax(Q))
    p,rhs=probability(q,best)
    rows=[];rng=np.random.default_rng(719985)
    for i in range(2048):
        scale=2.**rng.integers(-3,4,size=len(q))
        r=int(np.argmax(scale*np.array(q)));w=int(np.argmax(scale*np.array(Q)/scale))
        assert w==wbest
        rows.append((r,w))
    count=sum(x==best for x,w in rows)
    # Disable the original winning column by a deterministic dyadic change after the random control.
    m=Core('muon')
    h=m.enter(np.random.default_rng(711043).choice(m.vmax,6,replace=False))
    probe=m.enter(np.random.default_rng(711804).choice(m.vmax,24,replace=False))
    base,z,_=propose(m,h)
    old={key:path(m,probe,edit(base[key]))[0] for key in ('raw','weighted')}
    layer=m.blocks[base['raw']['j']]
    layer['post'][best]/=8.
    layer['gate'][:,best]*=8.;layer['up'][:,best]*=8.
    alt,z2,_=propose(m,h)
    assert t.equal(z,z2) and edit(base['weighted'])==edit(alt['weighted'])
    assert edit(alt['raw']).col!=best
    relative={}
    for key in ('raw','weighted'):
        new=path(m,probe,edit(alt[key]))[0];prior=old[key]
        relative[key]=float(((new-prior).norm(dim=-1)/prior.norm(dim=-1).clamp_min(1.e-10)).max())
    r=dict(exact=float(p),conditional=[float(u) for u in rhs],q=best,Q=wbest,trials=len(rows),same=count,
           unique=len(set(x for x,w in rows)),success_Q=len(rows),targeted=alt,max_rel=relative)
    dump(r,dest/'invariance.json')
    print(r)
if __name__=='__main__':run()

