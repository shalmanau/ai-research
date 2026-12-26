"""Preserve one known linear functional with adjacent scalar endpoints.

At encoding the caller chooses a measured target dot or supplies the exact old
length and bias dot. No unnormalized information is recovered from a score
that has already been lost. The decoder only reads ordinary F16 or scaled I8.
"""
import numpy as np


def brackets(y, fmt):
    x=np.asarray(y,dtype='d')
    if x.ndim!=2 or not x.size or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite matrix')
    if fmt in ('fp16','fp32'):
        typ=np.float16 if fmt=='fp16' else np.float32
        q=x.astype(typ)
        lo=np.where(q>x,np.nextafter(q,typ(-np.inf)),q)
        hi=np.where(q<x,np.nextafter(q,typ(np.inf)),q)
        return lo.astype('d'),hi.astype('d'),q.astype('d'),None
    if fmt!='int8':
        raise ValueError('Unknown format')
    mx=np.max(abs(x),1)
    if np.any(mx==0):raise ValueError('Zero row')
    scale=(mx/127.).astype('<f4')
    low=scale.astype('d')*127.<mx
    scale[low]=np.nextafter(scale[low],np.float32(np.inf))
    d=scale.astype('d')[:,None]
    return np.floor(x/d)*d,np.ceil(x/d)*d,np.rint(x/d)*d,scale


def interval(x,w,edges,offset):
    """Offset is target minus the original measured dot, before rounding."""
    lo,hi,qn,_=edges
    assert np.all((lo<=x)&(x<=hi))
    low=np.where(w>=0,lo,hi);high=np.where(w>=0,hi,lo)
    width=abs(w)*(hi-lo)
    idx=np.argsort(-width,axis=1,kind='stable')
    def order(v):return np.take_along_axis(v,idx,axis=1)
    def later(v):
        suffix=np.zeros_like(v)
        suffix[:,:-1]=np.cumsum(v[:,:0:-1],axis=1)[:,::-1]
        return suffix
    a=order(width)
    gap=np.maximum(0.,(a-later(a)).max(1))
    above=order(w*(x-low));below=order(w*(x-high))
    plus=later(above);minus=later(below);nearest=order(qn==low)
    residual=np.asarray(offset,dtype='d').copy()
    excess=np.maximum(0.,np.maximum(residual+below.sum(1),-residual-above.sum(1)))
    decision=np.empty(x.shape,dtype=bool)
    for j in range(x.shape[1]):
        p=residual+above[:,j];q=residual+below[:,j]
        def distance(z):return np.maximum(0.,np.maximum(z+minus[:,j],-z-plus[:,j]))
        dp=distance(p);dq=distance(q)
        choose=(dp<dq)|((dp==dq)&nearest[:,j])
        decision[np.arange(len(x)),idx[:,j]]=choose
        residual=np.where(choose,p,q)
    return np.where(decision,low,high),np.maximum(excess,.5*gap),excess


def step(v,delta,pair):
    """Indices of a best strictly improving one- or two-coordinate switch."""
    err=abs(delta-v)
    i=int(err.argmin());best=min(abs(delta),err[i])
    chosen=[i] if best<abs(delta) else []
    if not pair or best==0:return chosen
    p=np.argsort(v,kind='stable');a=v[p]
    k=np.searchsorted(a,delta-a)
    # The next neighbor may be required if the nearest index is itself.
    j=np.clip(k[:,None]+np.arange(-2,2),0,len(a)-1)
    score=np.abs((delta-a[:,None])-a[j]);score[j==np.arange(len(v))[:,None]]=np.inf
    h,l=divmod(int(score.argmin()),4)
    if score[h,l]<best:
        chosen=[int(p[h]),int(p[j[h,l]])]
    return chosen


def adjust(x,w,edges,start,offset,pair=True,steps=3):
    lo,hi,_,_=edges
    q=start.copy();path=np.zeros((len(x),steps),dtype='u1')
    for row in range(len(x)):
        current=q[row]
        residual=offset[row]+(x[row]-current)@w
        for k in range(steps):
            other=np.where(current==lo[row],hi[row],lo[row])
            selected=step((other-current)*w,residual,pair)
            if not selected:break
            old=current[selected].copy()
            current[selected]=other[selected]
            trial=offset[row]+(x[row]-current)@w
            if abs(trial)>=abs(residual):
                current[selected]=old
                break
            path[row,k]=len(selected)
            residual=trial
    assert np.all((q==lo)|(q==hi))
    return q,path


def encode(y,gain,bias,fmt='fp16',radius=None):
    """Return conventional F16 values, or (I8 values, per-row F32 scales)."""
    x=np.asarray(y,dtype='d');g=np.asarray(gain,dtype='d');b=np.asarray(bias,dtype='d')
    if g.ndim!=1 or g.shape!=b.shape or x.ndim!=2 or x.shape[1]!=len(g) or np.any(g==0) or not np.isfinite(g).all() or not np.isfinite(b).all():
        raise ValueError('Expected matching finite affine parameters with nonzero gains')
    w=1./g;B=w@b
    if B==0:raise ValueError('No scale projection for this bias')
    offset=np.zeros(len(x))
    if radius is not None:
        r=np.asarray(radius,dtype='d')
        if r.shape!=offset.shape or np.any(r<=0.) or not np.isfinite(r).all():raise ValueError('Expected one positive radius per row')
        offset=B/r-x@w
    edges=brackets(x,fmt)
    v=interval(x,w,edges,offset)[0]
    z=adjust(x,w,edges,v,offset)[0]
    if fmt=='int8':
        scale=edges[3]
        return np.rint(z/scale.astype('d')[:,None]).astype('i1'),scale
    return z.astype('<f2' if fmt=='fp16' else '<f4')


def test():
    rng=np.random.default_rng(815219);count=0
    for d in [3,7,9,13,16]:
        for _ in range(80):
            v=rng.normal(size=d)
            delta=rng.normal()
            for pair in (False,True):
                chosen=step(v,delta,pair)
                allvals=[0.]+list(v)
                if pair:
                    allvals+=list((v[:,None]+v)[np.triu_indices(d,1)])
                opt=min(abs(np.asarray(allvals)-delta))
                assert len(set(chosen))==len(chosen)
                assert abs(abs(v[chosen].sum()-delta)-opt)<1.e-12
                count+=1
        w=rng.normal(size=d)
        x=rng.random((64,d));x/=np.linalg.norm(x,axis=1,keepdims=True)
        for k in ['fp16','fp32','int8']:
            edges=brackets(x,k)
            for sigma in [0.,1.e-5,.1]:
                offset=rng.normal(size=64)*sigma
                q,bound,excess=interval(x,w,edges,offset)
                original=abs((x-q)@w+offset)
                assert np.all(original<=bound+1.e-14)
                p,moves=adjust(x,w,edges,q,offset)
                assert np.all(abs((x-p)@w+offset)<=original+1.e-14)
                assert np.all((edges[0]==p)|(edges[1]==p))
    print('Checked',count,'exhaustive local optimizations and 2,880 interval cases.')
if __name__=='__main__':test()
