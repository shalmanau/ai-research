"""A public, fixed final embedding layer and a blind calibration reader."""
from dataclasses import dataclass
import numpy as np
from scipy.fft import dct,idct
from frame_factor import code,packet,fit,normalize

@dataclass(frozen=True)
class Layer:
    width:int
    extra:int=2
    mode:str='expand'
    rotate:bool=False
    leaky:bool=False
    seed:int=315971
    @property
    def output_size(self):
        return self.width+(self.extra if self.mode=='expand' else 0)
    def operators(self):
        if self.width<3 or self.mode not in ('expand','project') or not 2<=self.extra<self.width:
            raise ValueError('Expected a positive-width layer and a supported intervention')
        U,enc,dec=code(self.width,self.extra,self.mode,self.seed)
        signs=np.random.default_rng(608141).choice([-1.,1.],size=self.width)
        def forward(X):
            x=np.asarray(X,dtype='d')
            if x.ndim!=2 or x.shape[1]!=self.width or not np.isfinite(x).all():
                raise ValueError('Expected finite rows in the public input basis')
            if self.rotate:x=dct(x*signs,type=2,norm='ortho',axis=1,workers=1)
            if self.leaky:x=x+.125*abs(x)
            return enc(x)
        def inverse(Y):
            y=np.asarray(Y,dtype='d')
            if y.ndim!=2 or y.shape[1]!=len(U) or not np.isfinite(y).all():
                raise ValueError('Expected finite, ordered output rows')
            x=dec(y)
            if self.leaky:x=x/np.where(x>=0.,1.125,.875)
            if self.rotate:x=idct(x,type=2,norm='ortho',axis=1,workers=1)*signs
            return normalize(x)
        return U,forward,inverse

def measure(samples,k):
    """The sender sees only unlabelled observations. Return a compact FP16 basis."""
    X=np.asarray(samples,dtype='d')
    if X.ndim!=2 or len(X)<X.shape[1]-k or not 2<=k<X.shape[1] or not np.isfinite(X).all():
        raise ValueError('Insufficient observations for the known output dimension')
    Q,v=packet(X,k)
    return Q.astype('<f2').tobytes(),v

@dataclass
class Receiver:
    order:np.ndarray
    sign:np.ndarray
    relative_gain:np.ndarray
    initial:np.ndarray
    discrepancy:float
    def restore(self,samples,first_sign=1,use_gain=True):
        """Undo port relabeling. One extra sign and the overall row norm remain external."""
        if first_sign not in (-1,1):raise ValueError('Expected a single sign bit')
        z=np.asarray(samples,dtype='d')
        if z.ndim!=2 or z.shape[1]!=len(self.order):raise ValueError('Wrong number of ports')
        multiplier=self.sign*first_sign
        if use_gain:multiplier=multiplier/self.relative_gain
        return z[:,self.order]*multiplier

def read(spec,payload):
    """No model, raw calibration records, port metadata or held-out rows here."""
    if len(payload)!=2*spec.output_size*spec.extra:
        raise ValueError('Unexpected packet size')
    basis=np.frombuffer(payload,dtype='<f2').reshape(spec.output_size,spec.extra)
    U=spec.operators()[0]
    return Receiver(*fit(U,basis))
