"""DH. Marginalize an accept/reject sampler even with a proposal-dependent verifier.
No frequency estimation. All probabilities of the verification rows are normalized
over the full vocabulary. The proposal alone is truncated.
"""
import numpy as np
from hashlib import sha256
import base64,zlib
def norm(logits):
    v=np.asarray(logits,dtype='<f8')
    e=np.exp(v-np.max(v,axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)
def tv(x,y):
    return float(np.abs(x-y).sum()*.5)
def marginal(K,tokens,weights):
    K=np.asarray(K,dtype='<f8');q=np.zeros(K.shape[1])
    assert len(set(tokens))==len(weights)==len(K) and len(weights)>0 and min(weights)>0
    q[tokens]=weights
    assert (K>=0).all() and abs(q.sum()-1)<2e-13 and np.max(np.abs(K.sum(1)-1))<2e-13
    accepted=np.minimum(K[np.arange(len(K)),tokens],weights)
    D=np.maximum(0,K-q)
    R=np.zeros_like(q);R[tokens]=accepted
    for j in range(len(K)):
        d=weights[j]-accepted[j]
        if d>0:
            tot=D[j].sum()
            assert tot>0 and d<=tot+3e-13
            R+=D[j]*(d/tot)
    assert min(R)>=0 and abs(R.sum()-1)<2e-12
    return R,accepted
def separator(R,K):
    """Produce a verifiable event, not an assertion that the distance is optimal.

    Minimize TV(R,theta K) approximately on the simplex. Any event encountered
    in the iterations, irrespective of convergence, gives a lower bound. Keep
    the best one, together with a known feasible upper bound from theta K.
    """
    eps=np.max(np.abs(K-K[0]))
    if eps<1e-14:
        e=R>K[0]
        return e,np.ones(len(K))/len(K),tv(R,K[0])
    t=np.ones(len(K))/len(K)
    best=-1.;tight=2.
    # Exponentiated updates with a diminishing learning rate. Since all rows sum
    # to one, row differences suffice for both the updates and the certificate.
    for j in range(72):
        delta=R-t@K
        x=delta>0
        value=delta[x].sum()
        if value<tight:
            tight=value;theta=t.copy()
        gain=K@x.astype('d')
        score=value+(t@gain)-np.max(gain)
        if score>best:
            best=score;ev=x.copy()
        step=(gain.max()-gain.min())
        if step<1e-10:break
        t*=np.exp((gain-gain.max())*(1.8/((1+j)**.68)/step))
        t/=t.sum()
    return ev,theta,float(tight)
def analyze(p,K,idx,w):
    out,a=marginal(K,idx,w)
    clean,ac=marginal(np.repeat(p[None,:],len(w),axis=0),idx,w)
    assert tv(clean,p)<2e-12
    eps=[tv(row,p) for row in K]
    bound=float(np.minimum(eps,w).sum())
    assert tv(out,p)<=bound+1e-11
    # Fit one event to separate the output from all verification rows.
    # Fit another event to separate it even from the canonical one-step row.
    events={'serial':out>p,'greedy':out>K[0],'outside':~np.isin(np.arange(len(p)),idx)}
    family=np.vstack([K,p]);report={}
    for name,t in (('hull',K),('hullplus',family)):
        mask,theta,upper=separator(out,t)
        events[name]=mask
        lower=float(out[mask].sum()-max(x[mask].sum() for x in t))
        assert lower<=upper+1e-11
        report[name]=dict(lower=lower,upper=upper,mix=theta.tolist())
    # Include all masks. They depend on generated distributions, not the source documents.
    # The verifier can recover the contribution on each event from the small K[:,idx]
    # and the full event masses, since q has no support off idx.
    masks={}
    for name,m in events.items():
        b=np.packbits(m,bitorder='little').tobytes()
        masks[name]=dict(size=int(m.sum()),inside=m[idx].astype('i').tolist(),
            bits=base64.b64encode(zlib.compress(b,9)).decode(),digest=sha256(b).hexdigest(),
            K=[float(row[m].sum()) for row in K],p=float(p[m].sum()),R=float(out[m].sum()))
    return dict(tv=tv(out,p),vs_greedy=tv(out,K[0]),mixture=tv(out,w@K),upper=bound,epsilon=eps,
                acceptance=float(a.sum()),nominal=float(ac.sum()),reference=tv(clean,p),
                p=p[idx].tolist(),K=K[:,idx].tolist(),masks=masks,**report)
