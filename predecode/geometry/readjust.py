"""Assignment refinement using already oriented neighbors. Inputs are moments only."""
from frames import *
def normalized_blocks(A, how='row'):
    n=len(A[0])
    inds=np.arange(n)
    out=[]
    for a0 in A:
        a=a0.copy()
        a[inds,inds]=0
        if how=='row':a/=np.linalg.norm(a.reshape(n,-1),axis=1).clip(min=1e-10)[:,None,None,None]
        elif how=='global':a/=np.sqrt((a*a).sum()/len(a))
        else:raise KeyError(how)
        out.append(a)
    return out
def support(xs,ys,pi,U,score='sum'):
    # Source U[j] maps coordinates of j to target pi[j]. Cost is invariant under a common sign.
    n,_,d,_=xs[0].shape
    c=np.zeros((n*d,n*d),'f')
    for x,y in zip(xs,ys):
        xx=matrix(x@U[None])
        yy=matrix(y[:,pi])
        c+=xx@yy.T
    z=blocks(c/len(xs),d)
    if score=='sum':return np.linalg.svd(z,compute_uv=False).sum(2)
    if score=='fro':return invariant(z)
    raise KeyError(score)
def refine(A,B,source,target,pi,U,steps=12,rounds=3,score='sum',report=None):
    lx,ly=normalized_blocks(A),normalized_blocks(B)
    for it in range(rounds):
        v=support(lx,ly,pi,U,score)
        alt=mapping(v)
        if report is not None:report.append((pi.copy(),U.copy(),v.copy()))
        if np.array_equal(alt,pi):break
        pi=alt
        raw,_,_=relay(A,permute(B,pi),steps=steps)
        U=project(raw,source,(None,)+tuple(z[pi] for z in target[1:]))
    return pi,U
