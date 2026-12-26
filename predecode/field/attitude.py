"""Simultaneous IMU-role and SO(3) alignment. Average moments over the two populations."""
from measure import *
from scipy.optimize import linear_sum_assignment
import functools
def vector(v):return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(min=1e-8)
def submatrix(v):
    c=v.cc
    s=c[[0,1],[0,1]][:,IDS,IDS].trace(axis1=-2,axis2=-1).clip(min=1e-8)**.5
    return c/s[:,None,:,None,None,None]/s[None,:,None,:,None,None],s
def relation(v):
    z,s=submatrix(v)
    # sum/difference modalities provide independent equivariant graphs
    aa,gg=z[0,0],z[1,1]
    ag=z[0,1];ga=z[1,0]
    return np.stack([aa,gg,ag,ga])
def graph(v):
    a=relation(v)
    return np.linalg.norm(a,axis=(3,4))
@functools.lru_cache(maxsize=1)
def permutations():
    return np.array(list(itertools.permutations(IDS.tolist())),dtype='int8')
def all_scores(k,h,prior=None):
    """Exact QAP scores on invariant graphs up to n=9. No relaxation."""
    g,h=k.reshape(-1,9,9),h.reshape(-1,9,9)
    P=permutations()
    D=np.einsum('tij,tuv->ijuv',g,h).astype('f')
    z=np.zeros(len(P),'f')
    for i in IDS:
        if prior is not None:z+=prior[i,P[:,i]]
        for j in range(i+1):
            t=D[i,j]+D[j,i].T if j!=i else D[i,i]
            z+=t[P[:,i],P[:,j]]
    return z
def scalar_cost(a,b):
    # Unary descriptors available from a single IMU.
    def features(v):
        z,s=submatrix(v)
        gr=vector(v.grav)
        eig=np.linalg.eigvalsh(z[[0,1],[0,1]][:,IDS,IDS]).transpose(1,0,2)
        proj=np.einsum('nia,na->ni',np.concatenate([z[t,t,IDS,IDS]@gr[...,None] for t in (0,1)],axis=-1).transpose(0,2,1),gr)
        return np.c_[np.log(s.T),eig.reshape(9,6),proj]
    x,y=features(a),features(b)
    return ((x[:,None]-y[None])**2).sum(-1)
SIGN=np.array(list(itertools.product([-1,1],repeat=3)))
def frame_cost(a,b):
    """Strong continuous local orientation baseline. Try all 4 proper signs for each of 3 frames."""
    # U transforms target columns to source, or source rows to target.
    def frames(o):
        z,s=submatrix(o)
        a=z[0,0,IDS,IDS];g=z[1,1,IDS,IDS];m=vector(o.grav)
        # three O(3)-covariant frames. Enforce positive parity in final mapping only.
        return np.stack([a,g,a+g,m[:,:,None]*m[:,None]+a+g]),m
    X,u=frames(a);Y,v=frames(b)
    xv=np.linalg.eigh(X)[1];yv=np.linalg.eigh(Y)[1]
    cand=np.einsum('tiab,rb,tjcb->ijtrac',xv,SIGN,yv,optimize=True).reshape(9,9,-1,3,3)
    K=X[:2];H=Y[:2]
    shapes=(9,9,cand.shape[2],3,3)
    mass=np.einsum('ia,ijrab,jb->ijr',u,cand,v)
    score=mass.copy()
    for x,y in zip(K,H):
        norm=np.linalg.norm(x,axis=(1,2))[:,None]*np.linalg.norm(y,axis=(1,2))[None]
        score+=((cand@y[None,:,None])* (x[:,None,None]@cand)).sum((-2,-1))/norm[...,None]
    score[np.linalg.det(cand)<0]=-np.inf
    k=score.argmax(2)
    U=cand[IDS[:,None],IDS[None],k]
    return 3-score.max(2),U
def bundle(vs,off=1.,diag=1.,cross=1.):
    z=np.concatenate([relation(v) for v in vs])
    z=z.copy()
    z[2::4]*=cross;z[3::4]*=cross
    w=np.full((9,9),off)
    np.fill_diagonal(w,diag)
    return z*w[None,:,:,None,None]
def local_solve(As,Bs,Pi,start,mu=1.,steps=24,off=1.,diag=1.,cross=1.,prior=None):
    """Batch descent over independent proper rotations given candidate assignments."""
    A=bundle(As,off,diag,cross)
    B=bundle(Bs,off,diag,cross)
    U=start.copy()
    # Each candidate P induces its own 81 blocks, left multiplication in the vectorized system.
    Br=B[:,Pi[:,:,None],Pi[:,None,:]].transpose(1,0,2,3,4,5)
    G=np.einsum('tijab,ktijcd->kiacjbd',A,Br,optimize=True).reshape(len(Pi),81,81)
    rg=np.einsum('ia,kib->kiab',vector(As[0].grav),vector(Bs[0].grav)[Pi])*mu
    if prior is not None:rg+=prior
    assert np.allclose(G,G.swapaxes(1,2),atol=1.e-6)
    mat=lambda U:(G@U.reshape(len(Pi),81,1)).reshape(U.shape)
    for it in range(steps):
        U=project3(mat(U)+rg)
    tru=(U*(.5*mat(U)+rg)).sum((1,2,3))
    return U,tru
def make_candidates(sa,sb,count=24,extra=0.,cost=None):
    k,h=[np.concatenate([graph(v) for v in X]) for X in (sa,sb)]
    score=all_scores(k,h,prior=-extra*cost if cost is not None else None)
    if count==1:return permutations()[[score.argmax()]]
    idx=np.argpartition(score,-count)[-count:]
    return permutations()[idx[np.argsort(-score[idx])]]
def orders(As,Bs,count=24,known=False):
    a,b=As[0],Bs[0]
    p0=np.array([IDS])
    cost=scalar_cost(a,b)
    cf,U=frame_cost(a,b)
    pr=refit(a,b,False)[0];pf=linear_sum_assignment(cf+cost)[1]
    ps=linear_sum_assignment(cost)[1]
    if known:return p0,U,cost
    P=make_candidates(As,Bs,count)
    return np.unique(np.concatenate([P,np.stack([pr,pf,ps])]),axis=0),U,cost
def fit(As,Bs,count=24,known=False,mu=1.,extra=0.,steps=24,cross=1.,prefix=''):
    p,u,c=orders(As,Bs,count,known)
    v=u[IDS[None],p]
    Z,score=local_solve(As,Bs,p,v,mu,steps,cross=cross)
    penalty=c[IDS[None],p].sum(1)
    j=(score-extra*penalty).argmax()
    return p[j],Z[j]
def devtest(groups=GROUPS[0]):
    A=[references(0,key=k) for k in ('level','diff')]
    for i in groups:
        t0=time.monotonic()
        B=[single(i,'self',key=k) for k in ('level','diff')]
        for scenario in ['hidden','random']:
            p,R=rig(i,scenario)
            T=[b.move(p,R) for b in B]
            meth={}
            meth['refit']=refit(A[0],T[0],False)
            g=scalar_cost(A[0],T[0]);f,U=frame_cost(A[0],T[0])
            ps=linear_sum_assignment(g)[1];pf=linear_sum_assignment(f+g)[1]
            meth['stats']=ps,U[IDS,ps];meth['frames']=pf,U[IDS,pf]
            for n in (1,2):
                P=make_candidates(A[:n],T[:n],24)
                meth['graph'+str(n)]=(P[0],U[IDS,P[0]])
                W,val=local_solve(A[:n],T[:n],P,U[IDS[None],P])
                for e in [0.,1.]:
                    j=(val-e*g[IDS[None],P].sum(1)).argmax()
                    meth['joint'+str(n)+'_'+str(e)]=P[j],W[j]
            print(i,scenario,round(time.monotonic()-t0,1),{name:np.flatnonzero(p[pi]!=IDS).tolist() for name,(pi,z) in meth.items()},flush=True)
if __name__=='__main__':devtest()

def continuous_refit(a,b,known=False,steps=40):
    """Continuous SO(3) extension of the isolated-unit squared REFIT cost.
    Solve every (source,target) pair from 24 box starts plus a spectral one.
    """
    _,frames=frame_cost(a,b)
    U=np.concatenate([np.broadcast_to(Q,(9,9,24,3,3)),frames[:,:,None]],axis=2).copy()
    M=a.grav[:,None,:,None]*b.grav[None,:,None,:]
    M=M/(a.grav**2).sum(1)[:,None,None,None]
    xpose=[(x[:,None,None]/(x**2).sum((1,2))[:,None,None,None,None],y[None,:,None]) for x,y in [(a.aa,b.aa),(a.gg,b.gg)]]
    for _ in range(steps):
        C=M[:,:,None]+2*sum(x@U@y for x,y in xpose)
        U=project3(C)
    dm=((U@b.grav[None,:,None,:,None])[...,0]-a.grav[:,None,None])**2
    cost=dm.sum(-1)/(a.grav**2).sum(-1)[:,None,None]
    for x,y in [(a.aa,b.aa),(a.gg,b.gg)]:
        err=U@y[None,:,None]@U.swapaxes(-1,-2)-x[:,None,None]
        cost+=(err**2).sum((-2,-1))/(x**2).sum((-2,-1))[:,None,None]
    # Convex quadratic linearization is a lower bound for the maximized trace.
    # The minimized cost cannot exceed the discrete reference up to arithmetic error.
    assert (cost.min(2)<=cost24(a,b).min(2)+1e-8).all()
    pi=IDS if known else linear_sum_assignment(cost.min(2))[1]
    return pi,U[IDS,pi,cost[IDS,pi].argmin(1)]
