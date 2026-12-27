"""Physics of T5a phase features. The shift table never enters the detector."""
import numpy as np
from experiments.transport.rank import deployed, L, FORMATS, report

SCORES = ('phase','equal','diagonal','raw','latent','rbf025','rbf1','rbf4')
WIDTHS = (.25, 1., 4.)


def offsets(random, steps, rows, width, group=1):
    """Sample direct odd dither codes, optionally reused within a group of rows."""
    if rows%group:
        raise ValueError('incomplete group')
    ids = random.integers(0,L,size=(steps,rows//group,width),dtype=np.uint16)
    return np.repeat(2*ids.astype(np.int32) - (L-1),group,axis=1)


def generate(finite, proxy, idx, arm, n, block=256, group=64):
    x_rng = np.random.default_rng([77101,idx,arm,0])
    d_rng = np.random.default_rng([77101,idx,arm,1])
    if n%block or arm not in (0,1,2):
        raise ValueError('incorrect generation settings')
    raw, clips = [], []
    for _ in range(n//block):
        x = x_rng.normal(size=(block,proxy.d))
        table = offsets(d_rng,proxy.steps,block,proxy.dim,group if arm==2 else 1)
        z,clip,_ = deployed(finite,x,offsets=table)
        raw.append(z)
        clips.append(clip)
    return np.concatenate(raw),np.concatenate(clips)


def step_inverse(y, proxy, t):
    z = y
    for _ in range(90):
        x = y - proxy.velocity(z,t)
        if np.max(np.abs(x-z)) < 4.e-14*(1-proxy.rho):
            return x
        z=x
    raise ArithmeticError('stalled inverse')


def jacobians(proxy, x, t):
    """Column-vector derivatives wrt upstream state, h1 quantizer, h2 quantizer."""
    h1 = np.tanh(x @ proxy.a + proxy.bias[t])
    h2 = np.tanh(h1 @ proxy.b + proxy.b2)
    l2 = proxy.c.T / proxy.steps
    l1 = (l2*(1-h2*h2)[:,None,:]) @ proxy.b.T
    l0 = (l1*(1-h1*h1)[:,None,:]) @ proxy.a.T
    return l0,l1,l2


def transpose(x):
    return x.swapaxes(-1,-2)


def gram(x):
    return x @ transpose(x)


def diag(x):
    return np.diagonal(x,axis1=-2,axis2=-1).copy()


def features(proxy, caps, y, debug=False):
    """Return one vector per observation, independent of all other observations."""
    current = y.astype(float)
    vol = np.zeros((len(y),proxy.d,proxy.d))
    phase, slope, square = [], [], []
    for t in reversed(range(proxy.steps)):
        x = step_inverse(current,proxy,t)
        # Re-evaluating the current step is a diagnostic on numerical inversion.
        if np.max(np.abs(x+proxy.velocity(x,t)-current)) > 2.e-12:
            raise FloatingPointError('excessive residual')
        l0,l1,l2 = jacobians(proxy,x,t)
        step = caps[t]/proxy.levels
        inv = np.linalg.inv(proxy.eye+l0)
        hidden = vol + (gram(l1)+gram(l2))/(proxy.levels**2)
        u = inv @ (proxy.eye + hidden/(step**2)) @ transpose(inv)
        vol = inv @ (hidden + (step**2)*gram(l0)) @ transpose(inv)
        phase.append(np.exp((2.j*np.pi/step)*x))
        slope.append(diag(inv))
        square.append(diag(u))
        current=x
    signal = np.concatenate(phase[::-1],axis=1)
    diag_inv = np.concatenate(slope[::-1],axis=1)
    length = np.concatenate(square[::-1],axis=1)
    if np.min(length-diag_inv**2)<-2.e-12:
        raise ArithmeticError('row norm smaller than diagonal')
    factor = np.sinc(diag_inv)
    attenuate = np.exp(-(np.pi**2/6)*np.maximum(0.,length-diag_inv**2))
    result = dict(phase=factor*attenuate*signal,equal=signal,diagonal=factor*signal,
                  raw=y.astype(float),latent=current)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError('nonfinite feature')
    if debug:
        return result, diag_inv, length
    return result


def mean_kernel(x,y,block=256):
    """Average of k(x_i,y_j) over j for each x_i and each RBF bandwidth."""
    from scipy.spatial.distance import cdist
    scales = -.5/(x.shape[-1]*np.square(WIDTHS))
    out = []
    for i in range(0,len(x),block):
        sq = cdist(x[i:i+block],y,metric='sqeuclidean')
        out.append(np.stack([np.exp(r*sq).mean(axis=1) for r in scales],axis=1))
    return np.concatenate(out)


def calibrated(proxy, caps, y, block=256):
    banks = [features(proxy,caps,y[i:i+block]) for i in range(0,len(y),block)]
    mu = {k:np.concatenate([b[k] for b in banks]).mean(0) for k in banks[0]}
    y = y.astype(float)
    return mu,y,mean_kernel(y,y,block).mean(0)


def score_rows(feat,bank,group=64,sizes=(16,32,64)):
    means,ref,bias = bank
    if len(feat['raw']) % group:
        raise ValueError('incomplete test group')
    raw = feat['raw']
    rbf_cross = mean_kernel(raw,ref).reshape(-1,group,len(WIDTHS))
    rbf_x = raw.reshape(-1,group,raw.shape[-1])
    pair_sq = np.square(rbf_x[:,None,:,:]-rbf_x[:,:,None,:]).sum(axis=-1)
    scores = []
    for b in sizes:
        if b>group:
            raise ValueError('unsupported group size')
        row = {}
        for k,signal in feat.items():
            xi = (signal-means[k]).reshape(-1,group,signal.shape[1])[:,:b]
            total = np.sum(np.abs(xi.sum(axis=1))**2,axis=1)
            own = np.sum(np.abs(xi)**2,axis=(1,2))
            row[k] = (total-own)/(b*(b-1))
        for j,w in enumerate(WIDTHS):
            kernel = np.exp(-.5*pair_sq[:,:b,:b]/(w*w*raw.shape[-1]))
            within = (kernel.sum(axis=(1,2))-b)/(b*(b-1))
            row[SCORES[5+j]] = within-2*rbf_cross[:,:b,j].mean(1)+bias[j]
        scores.append(np.stack([row[k] for k in SCORES],axis=1))
    return np.stack(scores,axis=1)


def collect(proxy,caps,groups,bank,block=256):
    # Intermediate features are never saved or shared across calibration/split boundaries.
    scores=[]
    for i in range(0,len(groups),block):
        f = features(proxy,caps,groups[i:i+block])
        scores.append(score_rows(f,bank))
    return np.concatenate(scores)

