"""Independent implementation of the neural transport audit for T2.

Conventions: row-vector inputs, Jacobians multiply perturbations on the right.
The continuous dither model and actual integer codes are coupled explicitly.
"""
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import ndtr


PILOT = {
    'power': '18120fb0c5381ccc5c962ce306bc4c715498ae5eef88f39d65607ede9b71a870',
    'kin8nm': 'bd24c1bb46ed1bf86714e6c62359f35b56d177896b026daf376a9b4b9dcdc6f3',
    'white': '1228af8f9e8260422319aca393813aef48ece26052579a00fdbb2b59acabdd3c',
}


def checkpoint(root, name, seed=8191, step=16000, pinned=True):
    path = Path(root) / f'{name}-{seed}-{step}.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if pinned and PILOT[name] != digest:
        raise ValueError(f'wrong checkpoint for {name}')
    with np.load(path,allow_pickle=False) as data:
        raw = {k:data[k].astype(float) for k in data.files}
    return raw,digest


def quantize(x, cap, levels=127):
    return np.clip(np.rint(x/(cap/levels)), -levels, levels) * (cap/levels)


def channel(w, levels=127):
    v=np.max(np.abs(w),axis=0)
    return quantize(w,np.where(v>0,v,1.),levels)


def bias_table(weights, steps):
    t = np.arange(steps,dtype=float)[:,None] / steps
    phase = 2*np.pi*t*np.arange(1,5)[None,:]
    cov = np.concatenate([t,np.sin(phase),np.cos(phase)],axis=1)
    return cov @ weights['time'] + weights['b1']


def gaussian(x):
    """Log density of a standard Gaussian up to a shared constant."""
    return -.5*np.einsum('bi,bi->b',x,x)


def hinge(weight, level):
    """H_{level,1}(weight) for a positive weight."""
    t=weight-np.floor(weight)
    if np.any(weight<=0) or not np.isfinite(weight).all():
        raise ValueError('out of numerical range')
    return level - np.minimum(level*t,(1.-level)*(1.-t))/weight


def static_witness(x,reference_logjac,back,back_logjac):
    """No Jacobian factor for piecewise translations in a continuous skip path."""
    target=np.exp(-reference_logjac)
    first=np.exp(gaussian(x)-gaussian(back))
    return hinge(first,1.-np.mod(np.exp(-back_logjac),1.))-hinge(target,1.-np.mod(target,1.))


def additive_loss(x,logjac,back,back_logjac):
    """Exact positive-part integrand for two invertible maps."""
    log_ratio=gaussian(back)-back_logjac+logjac-gaussian(x)
    return -np.expm1(np.minimum(0.,log_ratio))


def gaussian_upper(x,teacher,static,teacher_logjac,plus,minus):
    """TV upper for post-hoc isotropic noise of standard deviation 0.01."""
    sigma=.01
    shift=2*ndtr(np.linalg.norm(teacher-static,axis=-1)/(2*sigma))-1
    logq=gaussian(x)-teacher_logjac
    logavg=np.logaddexp(plus,minus)-np.log(2.)
    return shift-np.expm1(np.minimum(0.,logavg-logq))


def coupled(x,delta,eps,levels,actual):
    """eps~U[-1/2,1/2). Reconstruct a random input shift without drawing a second time."""
    ideal=x+eps*delta
    code=np.rint(x/delta+eps)
    bad=(np.abs(code)>levels).any(axis=-1)
    if actual:
        ideal=ideal+delta*(np.clip(code,-levels,levels)-code)
    return ideal,bad

class NeuralMap:
    def __init__(self, weights, quant_weights=False, steps=24, levels=127):
        self.steps=steps
        self.levels=levels
        self.bias=bias_table(weights,steps)
        matrices=[weights[k] for k in ('a','b','c')]
        self.a,self.b,self.c=([channel(w,levels) for w in matrices] if quant_weights else matrices)
        self.b2,self.b3=weights['b2'],weights['b3']
        self.d,self.width=self.a.shape
        self.dim=self.d+2*self.width
        self.eye=np.eye(self.d)
        self.rho=np.prod([np.linalg.norm(w,2) for w in (self.a,self.b,self.c)])/steps
        if not (self.rho<1):
            raise ValueError('inversion has no spectral certificate')

    def velocity(self,x,t):
        u=np.tanh(x @ self.a+self.bias[t])
        v=np.tanh(u @ self.b+self.b2)
        return (v @ self.c + self.b3)/self.steps

    def advance(self,x,t,mode='real',cap=1.,noise=None,jac=True):
        """One Euler update, and the step log-Jacobian for smooth versions."""
        bad=np.zeros(len(x),dtype=bool)
        def act(v,start,scale):
            if mode=='real':
                return v
            if mode=='nearest':
                return quantize(v,scale,self.levels)
            if mode not in ('additive','coupled'):
                raise ValueError(mode)
            out,over=coupled(v,scale/self.levels,noise[:,start:start+v.shape[1]],
                             self.levels,mode=='coupled')
            bad[:] |= over
            return out
        a1=np.tanh(act(x,0,cap)@self.a + self.bias[t])
        a2=np.tanh(act(a1,self.d,1.)@self.b + self.b2)
        y=x+(act(a2,self.d+self.width,1.)@self.c+self.b3)/self.steps
        ld=None
        if jac:
            if mode not in ('real','additive'):
                raise ValueError('this derivative is for the smooth representation only')
            da=self.a*(1-a1*a1)[:,None,:]
            db=(da @ self.b)*(1-a2*a2)[:,None,:]
            step=self.eye+(db @ self.c)/self.steps
            sign,ld=np.linalg.slogdet(step)
            if not (sign==1).all():
                raise ArithmeticError('Jacobian orientation changed')
        return y,ld,bad

    def run(self,x,mode='real',caps=None,noise=None,jac=True):
        y=x
        logjac=np.zeros(len(x))
        over=np.zeros(len(x),dtype=bool)
        for t in range(self.steps):
            cap=1 if caps is None else caps[t]
            eps=None if noise is None else noise[t]
            y,ld,bad=self.advance(y,t,mode,cap,eps,jac)
            if jac:
                logjac+=ld
            over|=bad
        return y,logjac,over

    def calibrate(self,x):
        caps=[]
        for t in range(self.steps):
            caps.append(1.15*np.abs(x).max())
            x=x+self.velocity(x,t)
        return np.array(caps)

    def back(self,y,tol=4e-14):
        """Banach iteration for each smooth teacher step, checking its residual."""
        current=y
        total=np.zeros(len(y))
        for t in reversed(range(self.steps)):
            x=current
            for _ in range(90):
                nxt=current-self.velocity(x,t)
                if np.max(np.abs(nxt-x)) <= tol*(1-self.rho):
                    x=nxt
                    break
                x=nxt
            else:
                raise RuntimeError('inverse iteration failed')
            verify,ld,_=self.advance(x,t)
            if np.max(np.abs(verify-current))>tol:
                raise ArithmeticError('inverse forward residual')
            total+=ld
            current=x
        return current,total

def audit_draws(teacher,quantized,caps,x,rng=None,smoothing=None):
    """Expose the per-latent contributions so estimates need no score resimulation."""
    target,lj,_=teacher.run(x)
    static,_,_=quantized.run(x,'nearest',caps,jac=False)
    weights,lw,_=quantized.run(x)
    draw=[static,weights]
    if rng is not None:
        eps=rng.random((teacher.steps,len(x),teacher.dim))-.5
        smooth,ls,over=quantized.run(x,'additive',caps,eps)
        actual=smooth.copy()
        if over.any():
            actual[over]=quantized.run(x[over],'coupled',caps,eps[:,over],False)[0]
        draw.append(smooth)
        if smoothing is not None:
            eta=smoothing.normal(size=x.shape)*.01
            draw.extend([target+eta,target-eta])
    back,ld=teacher.back(np.concatenate(draw))
    z=np.split(back,len(draw))
    jac=np.split(ld,len(draw))
    def mse(y):return ((y-target)**2).mean(-1)
    result={'base':(target**2).mean(-1),'w8_mse':mse(weights),'static_mse':mse(static),
            'static_lo':static_witness(x,lj,z[0],jac[0]),'jac':lj,
            'weight_tv':additive_loss(x,lw,z[1],jac[1])}
    if rng is not None:
        soft=additive_loss(x,ls,z[2],jac[2])
        result.update(dither_hi=np.where(over,1.,soft),dither_mse=mse(actual),over=over.astype(float))
        result['gap']=result['static_lo']-result['dither_hi']
        if smoothing is not None:
            result.update(post_hi=gaussian_upper(x,target,static,lj,gaussian(z[3])-jac[3],
                                                gaussian(z[4])-jac[4]),
                          post_mse=mse(static+eta))
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError('invalid contribution')
    return result

