"""Pairwise sign-invariant features and gauges for d=1. A calibration-only search."""
from match import *
from coupled import *
from frames import *
def signed_pair(tag,k,lang,n,seed):
    a=preproc(get(tag,'wiki',k,n)); b=preproc(get(tag,lang,k,n))
    D=a.shape[1];r=np.random.default_rng(seed);perm=r.permutation(D)
    direction=np.sign(r.standard_normal(D)).astype('f')
    b=b[:,perm]*direction[None]
    return a,b,perm,direction
def build(a,b):
    A=list(channels(corr(a)));B=list(channels(corr(b)))
    return A,B
def signed_sync(A,B,pi,am,bm):
    h=sum(zerodiag(a)*zerodiag(b[np.ix_(pi,pi)]) for a,b in zip(A,B))
    y=energy(h)
    v=eigsh(y,k=1,which='LA',tol=3e-6,maxiter=300,
        v0=np.random.default_rng(413).normal(size=len(pi)).astype('f'))[1][:,0]
    s=np.sign(v)
    for i in range(10):s=np.sign(np.where(h@s==0,s,h@s))
    if (s*am*bm[pi]).sum()<0:s=-s
    return s
def prepare(A,method,mean):
    if method=='abs':return [abs(a) for a in A]
    if method=='power':return [abs(a)**2 for a in A]
    if method=='prod':return [np.sign(a*b)*np.sqrt(abs(a*b)) for a,b in zip(A,A[-1:]+A[:-1])]
    if method=='anchor':
        # The channel most similar to any other is a weak unsupervised reference.
        x=maxrange(A[0])
        return [a*np.outer(x,x) for a in A]
    if method=='mean':
        x=np.sign(mean)
        return [a*np.outer(x,x) for a in A]
    if method=='eig':
        out=[]
        for a in A:
            x=eigsh(a,k=1,which='LA',tol=1e-4,v0=np.ones(len(a),'f'))[1][:,0]
            x=np.sign(x);out.append(a*np.outer(x,x))
        return out
    raise KeyError(method)
def maxrange(a):
    x=zerodiag(a)
    return np.sign(x[np.argmax((x*x).sum(0))])
def tryphase(A,B,am,bm,method,j,steps=16):
    ap=prepare(A,method,am);bp=prepare(B,method,bm)
    v=seeds(ap,bp)
    a=standardize(ap[j]);b=standardize(bp[j])
    r=v[j]
    p=sink(r)
    for i in range(steps):
        p=sink((normscore(a@p@b.T)+.42*r)*min(4,2+i*.5))
    pi=mapping(p)
    s=signed_sync(A,B,pi,am,bm)
    return pi,s
def repair(A,B,am,bm,pi,s,scales=(1,2),steps=8):
    a,b=[[normalize(zerodiag(K[j])) for j in scales] for K in (A,B)]
    for i in range(steps):
        c=sum((x*s[None,:])@y[:,pi].T for x,y in zip(a,b))
        prop=mapping(abs(c))
        signs=np.sign(c[np.arange(len(pi)),prop])
        if np.array_equal(prop,pi) and np.array_equal(s,signs):break
        pi,s=prop,signs
    if (s*am*bm[pi]).sum()<0:s=-s
    return pi,s
def evaluate(tag,k,lang,n,seed=334991,methods=('abs','power','prod','eig','anchor','mean'),js=(2,1)):
    x,y,perm,direction=signed_pair(tag,k,lang,n,seed)
    am,bm=x.mean(0),y.mean(0)
    A,B=build(x,y)
    for method in methods:
        for j in js:
            t0=time.monotonic()
            pi,s=tryphase(A,B,am,bm,method,j)
            for typ,(p,v) in zip(('first','revised'),[(pi,s),repair(A,B,am,bm,pi,s)]):
                ok=perm[p]==np.arange(len(p))
                sign=v==direction[p]
                c=[zerodiag(t) for t in A]
                h=[zerodiag(t[np.ix_(p,p)]*np.outer(v,v)) for t in B]
                merit=np.mean([(normalize(a)*normalize(b)).sum(1).mean() for a,b in zip(c,h)])
                print(method,j,typ,int(ok.sum()),int((ok&sign).sum()),float(merit),round(time.monotonic()-t0,1),flush=True)
                yield dict(tag=tag,k=k,lang=lang,n=n,seed=seed,method=method,j=j,stage=typ,
                    assigned=int(ok.sum()),complete=int((ok&sign).sum()),channels=len(ok),merit=float(merit))
if __name__=='__main__':
    rows=[]
    for r in evaluate('q05',12,'sber',48):
        rows.append(r)
        with open('results/signdev.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
