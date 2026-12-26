"""Aggregate-only alignment of unpaired bundles with independent unknown orthogonal frames."""
from correspond import *
from scipy.sparse.linalg import eigsh
from scipy.linalg import block_diag
def blocks(k,d):
    n=len(k)//d
    return k.reshape(n,d,n,d).transpose(0,2,1,3)
def matrix(b):
    n,_,d,_=b.shape
    return b.transpose(0,2,1,3).reshape(n*d,n*d)
def polar(X):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    return u@v
def rot(n,d,rng):
    return polar(rng.normal(size=(n,d,d))).astype('f')
def change_basis(x,p,o):
    k=len(o);d=o.shape[-1]
    return np.einsum('nia,iab->nib',x.reshape(len(x),k,d)[:,p],o).reshape(len(x),-1)
def moments(x,d):
    n,D=x.shape;g=D//d
    x=x.reshape(n,g,d).astype('f')
    mu=x.mean(0)
    y=x-mu
    scale=(y**2).mean((0,2)).clip(1.e-14)**.5
    y/=scale[None,:,None]
    skew=(y*np.mean(y*y,2,keepdims=True)).mean(0)
    K=y.reshape(n,D).T@y.reshape(n,D)/n
    return K,mu,scale,skew
def kernel(K,d,lam=None,normal=True):
    n=len(K)
    eye=np.eye(n)
    k=K if lam is None else eye-lam*cho_solve(cho_factor(eye*lam+K),eye)
    if normal:
        s=np.diag(k).reshape(-1,d).mean(1).clip(min=1.e-8)**.5
        a=np.repeat(s,d)
        k=k/a[None,:]/a[:,None]
    return blocks(k.astype('f'),d)
def invariant(A,method='fro'):
    if method=='top':return np.linalg.svd(A,compute_uv=False)[:,:,0]
    return np.linalg.norm(A,axis=(2,3))
def transform(K,d,scales=(None,2.,.15)):
    return [kernel(K,d,l) for l in scales]
def permute(A,pi):
    return [a[pi][:,pi] for a in A]
def align(A,B,mode='coarse',steps=20):
    n=len(A[0])
    x=[invariant(a) for a in A];y=[invariant(b) for b in B]
    sx,sy=[standardize(z) for z in x],[standardize(z) for z in y]
    z=seeds(x,y)
    prior=unit(sum(z))
    p=sink(prior)
    for it in range(steps):
        if mode=='coarse':indices=[0] if it<4 else [1] if it<10 else [2]
        elif mode=='joint':indices=[0,1,2]
        elif mode=='both':indices=[0,1] if it<6 else [1,2]
        elif mode=='fine':indices=[2]
        else:raise KeyError(mode)
        sim=sum(normscore(sx[j]@p@sy[j].T) for j in indices)/len(indices)
        p=sink((sim+.42*prior)*min(4,2+it*.5))
    return mapping(p),p
def coordinates(As,Bs,drop_diag=True,weight='global'):
    # C-order vectorization: local coordinate (a,c), edge to (b,d) via A_ab B_cd.
    n,_,d,_=As[0].shape
    g=n*d*d
    G=np.zeros((g,g),'f');left=np.zeros((n,d,d),'f');right=np.zeros_like(left)
    for A,B in zip(As,Bs):
        a,b=A.copy(),B.copy()
        idx=np.arange(n)
        if drop_diag:
            a[idx,idx]=0;b[idx,idx]=0
        if weight=='global':
            a/=np.sqrt((a*a).sum()/len(a));b/=np.sqrt((b*b).sum()/len(b))
        elif weight=='local':
            a/=np.linalg.norm(a,axis=(2,3),keepdims=True).clip(min=1e-4)**.55
            b/=np.linalg.norm(b,axis=(2,3),keepdims=True).clip(min=1e-4)**.55
        G+=np.einsum('ijab,ijcd->iacjbd',a,b,optimize=False).reshape(g,g)
        left+=np.einsum('ijab,ijcb->iac',a,a)
        right+=np.einsum('ijab,ijcb->iac',b,b)
    I=np.eye(d,dtype='f')
    H=.5*(np.einsum('iab,cd->iacbd',left,I)+np.einsum('ab,icd->iacbd',I,right))
    return G,H.reshape(n,d*d,d*d)
def spectral(G,H,seed=810):
    n,d2,_=H.shape
    vals,vec=np.linalg.eigh(H)
    W=(vec*(1/np.sqrt(vals.clip(min=1.e-6)))[:,None,:])@vec.transpose(0,2,1)
    def mul(x):return (W@x.reshape(n,d2,-1)).reshape(n*d2,-1)
    from scipy.sparse.linalg import LinearOperator
    def op(x):return mul(G@mul(x)).reshape(-1)
    eig=eigsh(LinearOperator(G.shape,matvec=op,dtype='f'),k=1,which='LA',tol=3e-6,maxiter=300,
        v0=np.random.default_rng(seed).normal(size=len(G)).astype('f'))
    return mul(eig[1]).reshape(n,d2),float(eig[0][0])
def relay(As,Bs,steps=12,weight='global',drop_diag=True,seed=810):
    n,_,d,_=As[0].shape
    G,H=coordinates(As,Bs,drop_diag,weight)
    z,val=spectral(G,H,seed)
    U=polar(z.reshape(n,d,d))
    U0=U.copy()
    for _ in range(steps):
        u=(G@U.ravel()).reshape(n,d,d)
        U=polar(u)
    return U,val,U0
def project(U,source,target,skew=False):
    a=source[-1] if skew else source[1]
    b=target[-1] if skew else target[1]
    z=(np.einsum('ia,iab->ib',a,U)*b).sum()
    return U*(-1 if z<0 else 1)
def error(U,o1):
    return float(np.mean((U-o1)**2)*U.shape[-1])**.5
