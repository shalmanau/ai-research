"""Frame-level alternatives for independent orthogonal wiring of known-size ports."""
from blocks import *
def local_basis(a,method='diagonal'):
    n=len(a);i=np.arange(n)
    v=a[i,i] if method=='diagonal' else np.einsum('ijab,ijcb->iac',a,a)
    return np.linalg.eigh(v)[1]
def to_frame(A,X):
    return matrix(np.einsum('iab,ijac,jcd->ijbd',X,A,X,optimize=True))
def pcsync(A,B,a,b,method='diagonal',global_sign=True):
    U=local_basis(A[0],method);V=local_basis(B[0],method)
    if global_sign:
        D=sum(to_frame(g,U)*to_frame(h,V) for g,h in zip(A,B))
        np.fill_diagonal(D,0.)
        scale=np.sqrt(abs(D).sum(1)).clip(min=1e-8)
        D=D/scale[:,None]/scale[None,:]
        p=eigsh(D,k=1,which='LA',tol=3e-6,maxiter=300,
            v0=np.random.default_rng(413).normal(size=len(D)).astype('f'))[1][:,0]
        s=np.where(p.reshape(U.shape[:2])>=0,1.,-1.).astype('f')
    else:
        x=np.einsum('ia,iab->ib',a[1],U);y=np.einsum('ia,iab->ib',b[1],V)
        s=np.where(x*y>=0,1.,-1.).astype('f')
    W=(U*s[:,None,:])@V.transpose(0,2,1)
    return project(W,a,b)
def solveframes(A,B,a,b,idxs=(0,1,2),steps=12,controls=True):
    P=[A[j] for j in idxs];Q=[B[j] for j in idxs]
    if controls:
        yield 'orientation_ignored',np.broadcast_to(np.eye(P[0].shape[-1],dtype='f'),(len(P[0]),P[0].shape[-1],P[0].shape[-1]))
        yield 'marginal_frames',pcsync(P,Q,a,b,global_sign=False)
        yield 'pca_signs',pcsync(P,Q,a,b)
        yield 'pca_graph_signs',pcsync(P,Q,a,b,method='graph')
    V,s,V0=relay(P,Q,steps)
    yield 'intertwiner',project(V0,a,b)
    yield 'polar',project(V,a,b)
    yield 'skew',project(V,a,b,True)
def make_pair(x,y,d,seed):
    rng=np.random.default_rng(seed)
    n=x.shape[1]//d
    perm=rng.permutation(n);q=rot(n,d,rng)
    source=moments(x,d)
    target=moments(change_basis(y,perm,q),d)
    A=transform(source[0],d);B=transform(target[0],d)
    return A,B,source,target,perm,q
def hidden_frames(A,B,source,target,idxs=(0,1,2),steps=12,controls=True,oracle=None,mode='coarse'):
    if oracle is None:
        pi,_=align(A,B,mode)
    else:pi=oracle
    B1=permute(B,pi);tb=(None,)+tuple(z[pi] for z in target[1:])
    for name,U in solveframes(A,B1,source,tb,idxs,steps,controls):
        yield name,pi,U
def reconstruct(test,perm,q,pi,U):
    observed=change_basis(test,perm,q)
    return change_basis(observed,pi,U.transpose(0,2,1))
def metrics(pi,U,perm,q):
    hits=(perm[pi]==np.arange(len(pi)))
    d=U.shape[1]
    d_rot=error(U[hits],q[pi[hits]]) if hits.any() else float('nan')
    dist=np.mean(np.where(hits,np.sum((U-q[pi])**2,(1,2))/d,2.))
    return dict(correct=int(hits.sum()),n=len(pi),wiring=round(100*hits.mean(),4),
         frame_error=round(float(d_rot),6),full_error=round(float(np.sqrt(dist)),6))
