from guard.certificate import spine,size,paths,build,verify
from guard.oracle import Closure,timeline,clairvoyant,depth,bound
from itertools import product
from random import Random

def validate(y,bases,limit=None,eos=()):
    if limit is None:limit=len(y)
    m=Closure(bases,limit,eos=eos).run(y)
    expected=clairvoyant(y,bases,eos=eos)
    assert timeline(m.ends)==expected,(y,m.ends,expected)
    hard=clairvoyant(y,bases,eos=eos,truncate=False)
    assert all(a<=b for a,b in zip(expected,hard))
    return len(expected),int(expected[-1]<hard[-1])

def exhaustive():
    # Exhaust every assignment of one length-2-or-empty proposal to three time states.
    trees=[spine(q) for k in range(3) for q in product([0,1],repeat=k)]
    count=pref=better=0
    for table in product(trees,repeat=3):
        base=lambda p:table[len(p)%3]
        for y in product([0,1],repeat=6):
            n,win=validate(y,[base])
            count+=1;pref+=n;better+=win
    print('exhaustive',count,pref,'strict over uncut',better,flush=True)
def random_trees(n=1800):
    rng=Random(882704);pref=better=0
    for i in range(n):
        tables=[];K=rng.randrange(1,5);w=rng.randrange(1,7)
        for k in range(K):
            table=[]
            for j in range(7):
                tree=build([tuple(rng.randrange(3) for _ in range(rng.randrange(1,w+1))) for _ in range(rng.randrange(5))])
                table.append(tree)
            tables.append(table)
        base=[lambda x,tab=tab:tab[(sum(x)+len(x))%7] for tab in tables]
        y=tuple(rng.randrange(3) for i in range(rng.randrange(1,48)))
        e={1} if i%7==0 else set()
        a,b=validate(y,base,len(y)+rng.randrange(8),e)
        pref+=a;better+=b
    print('arbitrary_trees',n,pref,'strict over uncut',better,flush=True)
def adversary():
    count=pref=certs=0
    # At t=W+1 each age and source has its own continuation letter. Require every single edge.
    for W in range(1,13):
        for r in range(1,5):
            def source(i):
                def d(x):
                    j=len(x)
                    if j<=1:return spine([0]*W)
                    if j>W+1:return {}
                    age=W+1-j
                    return spine([0]*age+[1+age*r+i]*(W-age))
                return d
            bases=[source(i) for i in range(r)]
            model=Closure(bases,2*W+2)
            a=model.plan()
            model.commit([0]*(W+1))
            b=model.plan()
            assert size(b)==r*bound(W,W)==r*W*(W+1)//2 and depth(b)==W
            # Verify local necessity. A general missing subtree also omits its first missing edge.
            for path in list(paths(b)):
                y=[0]*(W+1)+list(path)+[10000]
                assert clairvoyant(y,bases)[-1]==2
                cut=b
                for c in path[:-1]:cut=cut[c]
                prev=cut.pop(path[-1])
                assert len(verify(b,y[W+1:]))==len(path)
                cut[path[-1]]=prev;certs+=1
            count+=1;pref+=size(b)
    print('sharp_capacity',count,pref,certs,flush=True)
if __name__=='__main__':exhaustive();random_trees();adversary()
