"""T8 conditional mass certificates, using only rounded programs for hits."""
import numpy as np
from experiments.transport.rank import (
    F,I,L,back_shifted,deployed,dot,rounded,report)
from experiments.transport.model import gaussian


def bounds(center,fmt):
    """Real bin edges. Infinite cells are omitted from probability comparisons."""
    c = center.astype(float)
    if fmt == 'fixed20':
        lower = np.where(c<=-16.,-np.inf,c-2.**-16)
        upper = np.where(c>=(16.-2.**-15),np.inf,c+2.**-16)
    elif fmt == 'binary16':
        a = c.astype(np.float16)
        with np.errstate(over='ignore'):
            v = np.nextafter(a,np.float16(-np.inf)).astype(float)
            w = np.nextafter(a,np.float16(np.inf)).astype(float)
        lower = .5*(v+c)
        upper = .5*(w+c)
    else:
        raise ValueError(fmt)
    ok = np.isfinite(lower).all(1)&np.isfinite(upper).all(1)
    return lower,upper,ok


def borderline(z):
    return (rounded(z+2.e-13)!=rounded(z-2.e-13)).any(axis=1)


def hit(z,center,fmt):
    return np.all(report(z,fmt)==center,axis=1)


def dither_trial(f,q,caps,y,center,fmt,logqc,rng):
    # Each row has its own independent ranking table. The realized offsets
    # depend on the latent point, so they must also reproduce the direct path.
    ranks = rng.integers(0,L,size=(len(y),q.steps,q.dim),dtype=np.uint16)
    ranks = ranks.swapaxes(0,1)
    z,jac,err,iters = back_shifted(q,y,caps,ranks)
    out,_,shift = deployed(f,z,ranks,trace=True)
    actual = deployed(f,z,offsets=shift)[0]
    np.testing.assert_array_equal(out.view('u4'),actual.view('u4'))
    ok = hit(actual,center,fmt)
    ambiguous = borderline(z)
    log_ratio = gaussian(z)-jac-logqc
    return ok,ambiguous,log_ratio


def smooth_trial(f,q,caps,y,center,fmt,logqc,rng):
    eta = rng.normal(size=y.shape)
    z,jac = q.back(y+.01*eta)
    actual = f.integer(z)[0]
    delta = (y-actual.astype(float))/.01
    ok = hit(y.astype(F),center,fmt)
    log_ratio = gaussian(z)-jac-logqc+gaussian(delta)-gaussian(eta)
    return ok,borderline(z),log_ratio


def thresholds(v,scale,order):
    """Raw code = k, k+1 or k+2 according to exact integer rank thresholds."""
    u = (v/scale).astype(np.float64)
    if order==2:
        base = np.floor(u).astype(I)
        left = L - np.rint(L*(u-base)).astype(I)
        top = np.full_like(left,L)
    elif order==3:
        main = np.floor(u+.5).astype(I)
        frac = u-main
        base = main-1
        left = np.rint((L/2)*(.5-frac)**2).astype(I)
        top = L-np.rint((L/2)*(.5+frac)**2).astype(I)
    else:
        raise KeyError(order)
    return base,left,top


def draw(info,ranks):
    k,a,b = info
    return np.clip(k+(ranks>=a)+(ranks>=b),-127,127)


def rank_interval(info,target):
    """Ranks giving a particular saturated code after corner aggregation."""
    base,a,b = info
    j = target-base
    lo = np.where((target==-127)|(j<=0),0,np.where(j==1,a,np.where(j==2,b,L)))
    hi = np.where((target==127)|(j>=2),L,np.where(j==1,b,np.where(j==0,a,0)))
    return lo,hi


def velocity(f,t,code,hidden,order):
    """Fixed integer-code velocity with the same dequantization order as H8r."""
    a,b,c = f.codes
    sa,sb,sc = f.weight_scales
    step = f.hidden_scale
    width = a.shape[1]
    h = np.tanh(dot(code,a).astype(F)*(f.scales[t]*sa)+f.time[t])
    u = draw(thresholds(h, step,order), hidden[:,:width])
    h = np.tanh(dot(u,b).astype(F)*(step*sb)+f.second)
    u = draw(thresholds(h, step,order), hidden[:,width:])
    return (dot(u,c).astype(F)*(step*sc)+f.last)/F(f.steps)


def solve_step(q,y,t):
    """Backward proposal approximation. Freeze rows individually on convergence."""
    z = y
    done = np.zeros(len(y),bool)
    for _ in range(90):
        trial = y-q.velocity(z,t)
        update = np.where(done[:,None],z,trial)
        done |= np.max(np.abs(trial-z),axis=1)<4.e-14*(1-q.rho)
        z = update
        if done.all():
            return z
    raise ArithmeticError('stalled reverse proposal')


def stochastic_trial(f,q,caps,y,center,fmt,logqc,rng,order):
    n,d = y.shape
    ranks = rng.integers(0,L,size=(n,f.steps,q.dim),dtype=np.uint16)
    state = np.empty((n,f.steps,d),dtype=I)
    increment = np.empty_like(state,dtype=F)
    proposal = np.empty_like(state,dtype=I)
    current = y.copy()
    for t in reversed(range(f.steps)):
        # Reverse proposal can use any deterministic argument, even when the
        # exact smooth inverse lands on a boundary of a binary32 rounding cell.
        approx = rounded(solve_step(q,current,t))
        info = thresholds(approx,f.scales[t],order)
        code = draw(info,ranks[:,t,:d])
        lo,hi = rank_interval(info,code)
        proposal[:,t] = hi-lo
        state[:,t] = code
        inc = velocity(f,t,code,ranks[:,t,d:],order)
        increment[:,t] = inc
        current = current-inc
    if np.min(proposal)<=0:
        raise ArithmeticError('nonpositive proposal probability')
    # Sum separately in the fixed path order so that the mathematical
    # translation depends only on the integer-code path.
    z = y-np.sum(increment,axis=1,dtype=float)
    replay = rounded(z)
    actual = np.empty_like(proposal)
    for t in range(f.steps):
        info = thresholds(replay,f.scales[t],order)
        lo,hi = rank_interval(info,state[:,t])
        actual[:,t] = hi-lo
        if np.any(hi<lo):
            raise ArithmeticError('invalid rank interval')
        replay += increment[:,t]
    good = np.all(actual>0,axis=(1,2))
    hits = hit(replay,center,fmt)&good
    # An explicit possible rank is used on the actual input, not a sampled
    # reverse rank that might imply another activation at the new latent.
    active = np.flatnonzero(hits)
    if len(active):
        trial = rounded(z[active])
        for t in range(f.steps):
            info = thresholds(trial,f.scales[t],order)
            lo,hi = rank_interval(info,state[active,t])
            picked = draw(info,lo.astype(np.uint16))
            np.testing.assert_array_equal(picked,state[active,t])
            inc = velocity(f,t,picked,ranks[active,t,d:],order)
            np.testing.assert_array_equal(inc.view('u4'),increment[active,t].view('u4'))
            trial += inc
        if not hit(trial,center[active],fmt).all():
            raise ArithmeticError('failed direct replay')
    log_ratio = gaussian(z)-logqc+np.log(np.maximum(1,actual)/proposal).sum(axis=(1,2))
    return hits,borderline(z),np.where(good,log_ratio,-np.inf)

