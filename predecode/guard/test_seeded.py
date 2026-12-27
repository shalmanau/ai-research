"""Independent enumeration of first omissions, suffix compatibility and arbitrary-tape certificates."""
import itertools
import numpy as np
from guard.seeded import plan,MODES
from guard.price import best,enumerate_limit,prices,certificate
class Tiny:
    def lookup(self,k):
        if k%11==1:return None
        a=[(i,((k//(i+1))%5)+2) for i in range(5)]
        return sum(t for _,t in a),tuple(a)
def direct(x):
    return {(a,) for a in x}|{(a,)+b for a,r in x.items() for b in direct(r)}
def play(h,p,y,g,mode,eos=()):
    t=0;ends=[];r=[]
    while t<len(y):
        arm=plan(mode,h,p+y[:t],g[t:],len(y)-t,eos)
        while True:
            x=y[t];t+=1;r.append(len(ends)+1)
            if t==len(y) or x not in arm:break
            arm=arm[x]
        ends.append(t)
    return ends,r
def test():
    rng=np.random.default_rng(744123)
    total=checks=links=0
    for j in range(350):
        h=Tiny()
        p=list(map(int,rng.integers(0,7,8)))
        n=int(rng.integers(1,37))
        y=list(map(int,rng.integers(0,9,n)))
        g=rng.gumbel(size=(n+4,205)).astype('f4')
        if j%5==1:g*=0
        if j%2==0:
            for t in range(n):
                vals=prices(h,p+y[:t],g[t])
                if rng.random()<.78:y[t]=min(vals,key=vals.get)
        series={}
        for m in MODES:
            e,r=play(h,p,y,g,m)
            series[m]=r
            if m=='margin4':
                doc=certificate(h,p,y,g,e);total+=n
                assert len(e)<=doc['upper']
            checks+=1
        for a,b in [('fixed8','fixed4'),('shared8','shared4'),('shared4','trim'),('plain4','plain_trim')]:
            assert all(i<=z for i,z in zip(series[a],series[b]))
        for budget in range(5):
            x,r=best(h,p,g,budget)
            u,q=enumerate_limit(h,p,g,budget)
            assert x==u and q==r
        if n>1:
            for m in ('plain_chain','shared_chain','fixed4','fixed8','plain4','shared4','shared8','trim','plain_trim','blend4','margin4'):
                x=plan(m,h,p,g,n,())
                for a,c in x.items():
                    z=plan(m,h,p+[a],g[1:],n-1,())
                    assert direct(c)<=direct(z)
                    links+=1
    print('simulations',checks,'verified prefix certificates',total,'retained subtree checks',links)
def exhaustive():
    paths=[s for k in range(1,5) for s in itertools.product((0,1),repeat=k)]
    candidates=[frozenset(c) for size in range(4) for c in itertools.combinations(paths,size) if all(len(w)==1 or w[:-1] in c for w in c)]
    assert len(candidates)==1+2+5+14
    count=0
    for shape in range(512):
        price={():0}
        for i,s in enumerate(paths):price[s]=price[s[:-1]]+1+int(s[-1]==(shape>>(i//2))%2)*((i*3+shape)%7)
        seq=sorted(paths,key=lambda s:(price[s],s))
        for b in range(4):
            missed=price[seq[b]]
            wins=[min(price[s] for s in paths if s not in m) for m in candidates if len(m)==b]
            assert max(wins)==missed
            count+=len(wins)
    print('binary tree budget comparisons',count)
if __name__=='__main__':test();exhaustive()
