"""Global post-solve checks for the fixed-assignment O(d)^p problem.

The proof is in robust.md. The program treats a symmetrized saved numerical G as
the data. The Cholesky residual is measured explicitly, rather than assuming
that all eigenvalues have been scanned by a Krylov method.
"""
from blocks import *
from scipy.linalg import cholesky
def sym(g):return (g+g.swapaxes(-1,-2))*.5
def norm(x):return float(np.linalg.norm(x))
def multiply(G,U):return (G@U.ravel()).reshape(U.shape)
def make_dual(G,U):
    p,d,_=U.shape
    z=multiply(G,U)
    left=sym(z@U.swapaxes(1,2))
    right=sym(U.swapaxes(1,2)@z)
    return left,right
def make_slack(G,L,R):
    p,d,_=L.shape
    eye=np.eye(d)
    s=.5*(np.einsum('iab,cd->iacbd',L,eye)+np.einsum('ab,icd->iacbd',eye,R))
    out=-G.copy()
    for i,b in enumerate(s.reshape(p,d*d,d*d)):
        j=i*d*d;out[j:j+d*d,j:j+d*d]+=b
    return out
def polish(G,U,it=120,tol=2e-12):
    z=U.astype('d')
    for j in range(it):
        x=polar(multiply(G,z))
        change=norm(x-z)/norm(x)
        z=x
        if change<tol:break
    return z,j+1,change
def test_slack(G,Z,check=True,seed=5213):
    p,d,_=Z.shape
    n=p*d;N=n*d
    L,R=make_dual(G,Z)
    C=make_slack(G,L,R)
    # q approximately unit vector. The proof uses the exactly normalized q.
    q=Z.ravel()/np.sqrt(n)
    v=q/norm(q)
    residue=C@v
    F0=float(v@(G@v))
    dual=float((L.trace(axis1=1,axis2=2).sum()+R.trace(axis1=1,axis2=2).sum())/(2*n))
    r=norm(residue)
    a=abs(float(v@residue))
    orth=norm(Z.swapaxes(1,2)@Z-np.eye(d))/np.sqrt(n)
    rho=max(1.,abs(dual))
    H=C+rho*np.outer(q,q)
    val=float(eigsh(H,k=1,which='SA',tol=3e-7,return_eigenvectors=False,
                    v0=np.random.default_rng(seed).standard_normal(N))[0])
    out=dict(unknowns=N,dual=dual,primal=F0,r=r,axial=a,orth=orth,
        shifted_ritz=val,chol_bound=None,chol_error=None,distance_bound=None,dual_gap_bound=None)
    if not check or val<=0:return out
    cut=val*.75
    H[np.diag_indices_from(H)]-=cut
    try:T=cholesky(H,lower=True,check_finite=True)
    except np.linalg.LinAlgError:return out
    dif=norm(H-T@T.T)
    # A numerical safety allowance. No claim of a machine-checked interval proof.
    u=np.finfo('d').eps
    err=4*N*u*norm(T)**2+50*u*(norm(H)+norm(G)+norm(L)+norm(R)+abs(cut)+rho+1)
    gap=cut-dif-err
    out.update(chol_bound=gap,chol_error=dif)
    if gap<=0:return out
    # conservative bounds on the effect of storing non-orthogonal approximations
    eps=u*(16*d**2+32*d+32)
    e=orth+eps
    rr=r+4*N*u*(1+norm(C))
    tiny=a+8*N*u*(1+r+norm(C))
    score_loss=tiny+4*e*norm(G)
    sine=min(1.,(rr+np.sqrt(rr**2+gap*(tiny+score_loss)))/gap)
    dist=np.sqrt(2/(1+np.sqrt(1-sine**2)))*sine+2*e
    out.update(distance_bound=float(dist),dual_gap_bound=score_loss+tiny+rr**2/gap)
    return out
def check_fields(As,Bs,source,target,pi,raw):
    As,Gs=As,permute(Bs,pi)
    G,H=coordinates(As,Gs)
    G=sym(G.astype('d'))
    records=[]
    for steps in [0,120]:
        if not steps:
            U=polar(raw.astype('d'));i=0;change=None
        else:U,i,change=polish(G,raw)
        ans=test_slack(G,U,check=bool(steps))
        records.append(dict(steps=i,change=change,**ans))
    return U,records
def synthetic():
    # Orthogonal, disconnected, and connected with an entire continuous symmetry.
    rng=np.random.default_rng(433611)
    exact=[];counter=[]
    for d in (1,2,3,4):
        for n in (6,9,13):
            for seed in range(4):
                a=rng.normal(size=(n*d,n*d))
                a=sym(a)
                b=blocks(a,d);b[np.arange(n),np.arange(n)]=0
                A=[b.copy()]
                U=polar(rng.normal(size=(n,d,d)))
                B=[U[:,None].transpose(0,1,3,2)@b@U[None]]
                G,H=coordinates([v.astype('f') for v in A],[v.astype('f') for v in B])
                G=sym(G.astype('d'))
                V,l,V0=relay([v.astype('f') for v in A],[v.astype('f') for v in B])
                if (V*U).sum()<0:V=-V
                assert norm(V-U)/np.sqrt(n*d)<1e-4
                W,it,eta=polish(G,V)
                record=test_slack(G,W)
                assert record['chol_bound']>0 and record['distance_bound']<.01
                H=block_diag(*H)
                assert np.linalg.eigvalsh(H-G)[0]>=-2.e-6
                z=rng.normal(size=U.shape)
                X=A[0]/np.sqrt((A[0]**2).sum()/n);Y=B[0]/np.sqrt((B[0]**2).sum()/n)
                e=.5*((X@z[None]-z[:,None]@Y)**2).sum()
                f=float(z.ravel()@((H-G)@z.ravel()))
                assert abs(e-f)<=3e-6*max(1,e)
                exact.append((n,d,float(norm(V-U)/np.sqrt(n*d)),record['distance_bound']))
            # Two ordinary disconnected components in dimension 1. In higher
            # dimension, a connected graph with scalar edge maps.
            g=np.ones((n,n),'f')-np.eye(n,dtype='f')
            if d==1:g[:3,3:]=0;g[3:,:3]=0
            A=[g[:,:,None,None]*np.eye(d,dtype='f')]
            G,H=coordinates(A,A)
            ev=np.linalg.eigvalsh(block_diag(*H).astype('d')-G.astype('d'))
            nz=int((abs(ev)<3e-6).sum())
            assert nz==(2 if d==1 else d*d)
            counter.append((n,d,nz))
    print('exact trials',len(exact),'max solver error',max(z[2] for z in exact),'max radius',max(z[-1] for z in exact))
    print('nonunique cases (ports,dim,dimension of linear space)',counter)
if __name__=='__main__':synthetic()
