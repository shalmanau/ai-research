"""Soft simultaneous search over a signed assignment from correlations alone."""
from correspond import *
from scipy.sparse.linalg import eigsh
def zerodiag(K):
    x=K.copy()
    np.fill_diagonal(x,0.)
    return x
def energy(x,alpha=.5):
    q=np.sum(x*x,1).clip(min=1e-12)**(alpha/2)
    return x/q[:,None]/q[None,:]
def rmsscore(y):
    f=np.mean(y*y,0)
    g=np.mean(y*y,1)
    return y/(f[None,:]*g[:,None]).clip(min=1.e-25)**.25
def spectral_init(a,b,method='eig',ma=None,mb=None):
    if method=='eig':
        def top(x):
            z=eigsh(x,k=1,which='LA',tol=3e-5,return_eigenvectors=True,
                v0=np.random.default_rng(81441).standard_normal(len(x)).astype('f'))
            return z[1][:,0]
        u,v=top(a),top(b)
    elif method=='mean':u,v=ma,mb
    else:raise KeyError(method)
    return np.sign(u[:,None]*v[None,:]).astype('f')
def translate(A,B):
    return [energy(zerodiag(z)) for z in A],[energy(zerodiag(z)) for z in B]
def iteration(K,H,initial='random',phase='mid',seed=19824,ma=None,mb=None,steps=24,coeff=.42,scales=True):
    a,b=list(channels(K)),list(channels(H))
    z=seeds([abs(x) for x in a],[abs(x) for x in b])
    prior=unit(sum(z)) if scales else z[1]
    A,B=translate(a,b)
    p=sink(1.7*prior)
    if initial=='random':
        Y=np.random.default_rng(seed).standard_normal(p.shape).astype('f')
    else:Y=spectral_init(A[1],B[1],initial,ma,mb)
    x=p*np.sign(Y)
    yield 0,p,x
    for i in range(steps):
        if phase=='mid':j=1
        elif phase=='all':j=0 if i<4 else 1 if i<12 else 2
        elif phase=='late':j=1 if i<10 else 2
        elif phase=='fine':j=2
        elif phase=='raw':j=0
        else:raise KeyError(phase)
        y=rmsscore(A[j]@x@B[j].T)
        u=normscore(abs(y))
        temp=min(4,1.3+.38*i)
        p=sink((u+coeff*prior)*temp)
        x=p*np.tanh(temp*y)
        yield i+1,p,x
def sol(p,x,a,b):
    pi=mapping(p)
    s=np.sign(x[np.arange(len(pi)),pi])
    # Resolve global sign using the sign of one dot product computed from two vectors.
    if (s*a*b[pi]).sum()<0:s=-s
    return pi,s
