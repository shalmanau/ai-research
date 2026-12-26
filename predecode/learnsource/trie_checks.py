"""Independent finite-language check: enumerate every four-token continuation."""
from trie_mix import *
from itertools import product

def finite_data(rng,v=4,L=4):
    p={}
    for i in range(L):
        for prefix in product(range(v),repeat=i):p[prefix]=rng.dirichlet(np.ones(v))
    endings=np.asarray(list(product(range(v),repeat=L)))
    boundary={prefix:2+int(np.argmax(row[2:])) for prefix,row in p.items()}
    def dense(word):
        need=[] if word is None else list(word)+[boundary[word]]
        weights=[]
        for path in endings:
            if path[:len(need)].tolist()!=need:weights.append(0.);continue
            val=1.
            for j in range(len(need),L):val*=p[tuple(path[:j])][path[j]]
            weights.append(val)
        prob=np.asarray(weights)
        assert abs(prob.sum()-1)<1.e-12
        return prob
    words=[(0,),(1,),(0,0),(0,1),(1,1),(1,0,1),(1,1,1)]
    old=dense(None)
    branches=np.stack([dense(w) for w in words],1)
    def assess(y,total):
        active=np.ones(len(endings),bool)
        lead=-np.inf
        val=None
        for i,k in enumerate(y+(boundary[y],)):
            scores=np.bincount(endings[active,i],weights=total[active],minlength=v)
            best=np.max(np.delete(scores,k))-scores[k]
            lead=max(lead,best)
            if i==len(y):val=scores[2:].sum()
            active=active&(endings[:,i]==k)
        return lead,val
    def information(y):
        d=dict(path=[],boundary=boundary[y],boundary_path=[],strongest_other=[],competitors=[],
             boundary_mass=p[y][2:].sum())
        for i,k in enumerate(y+(boundary[y],)):
            vector=p[y[:i]]
            d['path'].append((vector[k],max(vector),int(vector.argmax())==k))
            d['boundary_path'].append(boundary[y[:i]])
            d['strongest_other'].append(max(np.delete(vector,k)))
            rivals={w[i] if len(w)>i else boundary[w] for w in words if len(w)>=i and w[:i]==y[:i]}
            d['competitors'].append([(w,vector[w]) for w in sorted(rivals-{k})])
        return d
    return words,old,branches,information,assess

def test():
    rng=np.random.default_rng(864091)
    count=0;limited=0;err=0.
    for _ in range(120):
        words,old,Q,info,assess=finite_data(rng)
        anchor=words[int(rng.integers(len(words)))]
        # Include a case that keeps matching after a word has emitted its boundary.
        for y in words+[(1,0),(1,2,0),(0,3,1)]:
            m,d,p,h=inequalities(y,info(y),words)
            q=rng.dirichlet(np.ones(len(words)))
            for alpha in (0.,.1,.5):
                actual=assess(y,(1.-alpha)*old+alpha*(Q@q))
                expected=((1.-alpha)*m+alpha*(d@q)).max(),(1.-alpha)*p+alpha*(h@q)
                err=max(err,float(np.max(np.abs(np.asarray(expected)-actual))))
                count+=1
        shapes=[[1.,1,.3,.3,1,1,0,.2,0] for w in words]
        row=dict(lex=dict(words=words,stats=shapes),rules={'cache':0},proposals=[anchor],
              paths=[info(anchor)],reference=info(anchor),gold=anchor,
              ledger={'0.003':[[1.]*len(LEDGERS)]},doc=0,group=1)
        b=array([row])
        q=t.tensor(rng.dirichlet(np.ones(len(words)))[None,:],dtype=t.double)
        cost=t.tensor([.5],dtype=t.double)
        got=arm_value(b,q,cost,'forced',True)
        free=float(got['soft'][0])
        def margin(u):
            x=.5*old+u*(Q@q[0].numpy())+(.5-u)*Q[:,words.index(anchor)]
            return assess(anchor,x)[0]
        assert margin(free)<0
        if free<.5-1.e-6:
            assert margin(free+1.e-6)>-1.e-8
            limited+=1
    assert err<1.e-12 and limited>0
    print('full enumeration',count,'max discrepancy',err,'binding caps',limited)
if __name__=='__main__':test()
