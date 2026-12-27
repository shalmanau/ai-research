"""Binary path laws implied by contiguous interval minima and maxima.

q[n,b,i,j] is P(X_i = ... = X_j = b), with inclusive j. Entries with
i > j are unused and zero. We model one threshold at a time.
"""
import numpy as np

def inverse_quantile(q,levels,u):
    """Right-continuous CDF from nondecreasing knots. End masses at extreme knots.
    q has shape (batch, intervals, knots), u has shape (batch, thresholds).
    """
    assert q.ndim==3 and u.ndim==2 and q.shape[0]==u.shape[0]
    out=[]
    for threshold in u.T:
        x=threshold[:,None]
        k=(q<=x[...,None]).sum(-1)
        lo=np.maximum(k-1,0); hi=np.minimum(k,len(levels)-1)
        a=np.take_along_axis(q,lo[...,None],-1)[...,0]
        b=np.take_along_axis(q,hi[...,None],-1)[...,0]
        v=levels[lo]+(levels[hi]-levels[lo])*np.divide(x-a,b-a,out=np.zeros_like(a,dtype=float),where=b>a)
        out.append(np.where(k==0,0.,np.where(k==len(levels),1.,v)))
    return np.stack(out,axis=1)

def from_output(data,thresholds):
    q,ag,grid,ranges=(data[k] for k in ['q','ag','grid','ranges'])
    n,h,_=q.shape
    sing=inverse_quantile(q,grid,thresholds)
    zero=inverse_quantile(ag[:,:,1,:],grid,thresholds)
    one=1-inverse_quantile(ag[:,:,2,:],grid,thresholds)
    out=np.zeros((n,len(thresholds[0]),2,h,h))
    ii=np.arange(h)
    out[:,:,0,ii,ii]=sing
    out[:,:,1,ii,ii]=1-sing
    out[:,:,0,ranges[:,0],ranges[:,1]-1]=zero
    out[:,:,1,ranges[:,0],ranges[:,1]-1]=one
    return out.reshape(-1,2,h,h)

def repair(raw,k=None):
    """Fix singletons, average the two estimates at lag 1, enforce local bounds
    from short to long intervals, then take a maximum entropy continuation.
    k is the maximum interval length observed, k >= 2 unless h=1.
    """
    h=raw.shape[-1]
    if h==1:return raw.copy()
    k=h if k is None else k
    assert 2<=k<=h
    a=raw.copy()
    t=np.arange(h-1)
    p=a[:,1,t,t]; r=a[:,1,t+1,t+1]
    candidate=.5*(a[:,1,t,t+1]+a[:,0,t,t+1]+p+r-1)
    both=np.clip(candidate,np.maximum(p+r-1,0.),np.minimum(p,r))
    a[:,1,t,t+1]=both
    a[:,0,t,t+1]=np.maximum(0.,both+1-p-r)
    for lag in range(2,h):
        i=np.arange(h-lag); j=i+lag
        left=a[:,:,i,j-1]; right=a[:,:,i+1,j]
        inner=a[:,:,i+1,j-1]
        lower=np.maximum(0.,left+right-inner)
        upper=np.minimum(left,right)
        if lag<k:
            value=a[:,:,i,j]
        else:
            # Beyond the last available age, all longer runs have the same continuation.
            value=np.divide(left*right,inner,out=np.zeros_like(left),where=inner>0)
        a[:,:,i,j]=np.clip(value,lower,upper)
    return a

def independence(single):
    """singleton shape n,h is P(X_i = 1)."""
    n,h=single.shape
    q=np.zeros((n,2,h,h))
    p=np.stack([1-single,single],axis=1)
    for i in range(h):q[:,:,i,i:]=np.cumprod(p[:,:,i:],axis=-1)
    return q

def flows(q,check=True):
    """Mass of a maximal constant run [i,j] = second difference on a triangular grid."""
    left=q.copy()
    left[:,:,1:,:]-=q[:,:,:-1,:]
    f=left.copy()
    f[:,:,:,:-1]-=left[:,:,:,1:]
    f=np.triu(f)
    if check:
        assert np.isfinite(f).all() and f.min()>=-1.e-9, f.min()
        outgoing=f.sum(-1)
        incoming=f.sum(-2)
        np.testing.assert_allclose(outgoing[:,:,1:],incoming[:,::-1,:-1],rtol=0,atol=2.e-9)
        np.testing.assert_allclose(outgoing[:,:,0].sum(-1),1.,rtol=0,atol=1.e-9)
    return np.maximum(f,0.)

def law(q):
    """Maximum entropy path law as the initial bit masses and a run-length table."""
    f=flows(q)
    starts=f.sum(-1,keepdims=True)
    return starts[:,:,0,0],np.divide(f,starts,out=np.zeros_like(f),where=starts>0.)

def event_curves(q):
    """Exact tails P(longest one run >= k), P(count >= k), P(first one <= k).
    k=1,...,h. Each tensor is n,h. Uses a run-boundary dynamic program.
    """
    init,probs=law(q)
    n,_,h,_=q.shape
    dist=np.zeros((n,2,h+1,h+1))
    dist[:,:,0,0]=init
    alive=np.zeros((n,2,h+1,h))
    alive[:,:,0]=init[:,:,None]
    for i in range(h):
        for j in range(i,h):
            length=j+1-i
            for b in (0,1):
                trans=probs[:,b,i,j,None]
                shift=b*length
                dist[:,1-b,j+1,shift:shift+i+1]+=trans*dist[:,b,i,:i+1]
                alive[:,1-b,j+1,shift:]+=trans*alive[:,b,i,shift:]
    hist=dist[:,:,h,:].sum(1)
    np.testing.assert_allclose(hist.sum(-1),1.,atol=1e-8)
    longest=1.-alive[:,:,h].sum(1)
    count=1.-np.cumsum(hist[:,:-1],axis=1)
    first=1.-q[:,0,0,:]
    return np.clip(np.stack([longest,count,first],axis=1),0.,1.)

def observed_events(y):
    """Indicators on Boolean arrays (n,h) or (n,simulations,h)."""
    h=y.shape[-1]
    age=np.zeros(y.shape[:-1],dtype=np.int32)
    longest=age.copy()
    for i in range(h):
        age=(age+1)*y[...,i]
        longest=np.maximum(longest,age)
    t=np.arange(1,h+1)
    return np.stack([longest[...,None]>=t,y.sum(-1)[...,None]>=t,
                     np.maximum.accumulate(y,axis=-1)],axis=-2)
