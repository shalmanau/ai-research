"""T3 exact program in specified binary32 order, plus its smooth rank proxy.

Requires the shared H8r finite reference implementation on PYTHONPATH. Calculations
with smooth paths are in binary64, not substitutes for discrete report comparisons.
"""
import numpy as np
from experiments.transport.model import checkpoint, NeuralMap, gaussian
from finite_transport import FiniteSampler, dot, rounded, report
from transport import Flow

L = 1 << 16
F, I = np.float32, np.int32


def grid(x, scale, size=L):
    """round-half-up on the normalized, binary32 quotient"""
    value = np.floor((x / scale).astype(np.float64) * size + .5)
    if not (np.abs(value) < (1 << 30)).all():
        raise OverflowError('rank integer range')
    return value.astype(I)


def permute(g, ranks, size=L):
    """Use one independent rank per coordinate. Return unclipped code, odd offset."""
    a = g + ranks.astype(I)
    m, j = np.divmod(a, I(size))
    return m, I(size - 1) - 2 * j


def direct(g, d, size=L):
    """Direct deployment using independent random offsets."""
    return ((2*g.astype(np.int64) + d + size) // (2*size)).astype(I)


def suite(root, name):
    weights, digest = checkpoint(root, name)
    f = Flow(weights)
    x = np.random.default_rng(8192).normal(size=(4096, f.a.shape[0]))
    cap = 1.15 * f.cap_max(x)
    return FiniteSampler(f, cap), NeuralMap(weights, True), cap, digest


def deployed(finite, x, ranks=None, offsets=None, trace=False):
    """Either independent ranks or independent odd offsets. Never mix the two."""
    if (ranks is None) == (offsets is None):
        raise ValueError('supply exactly one representation of the shifts')
    z = rounded(x)
    n, d = z.shape
    width = finite.codes[0].shape[1]
    recorded = np.empty((finite.steps, n, d+2*width), I) if trace else None
    clipped = np.zeros(n, bool)
    for t in range(finite.steps):
        def layer(v, i, start, scale, bias):
            sl = slice(start, start+v.shape[1])
            g = grid(v, scale)
            if ranks is not None:
                m, shift = permute(g, ranks[t, :, sl])
            else:
                shift = offsets[t, :, sl]
                m = direct(g, shift)
            clipped[:] |= (np.abs(m) > 127).any(axis=1)
            if trace:
                recorded[t, :, sl] = shift
            c = finite.codes[i]
            if c.shape[0]*127*(L-1) >= (1 << 31):
                raise OverflowError('offset matrix product')
            scale_out = scale*finite.weight_scales[i]
            unit = dot(np.clip(m, -127, 127), c)
            effect = dot(shift, c)
            if unit.dtype != I or effect.dtype != I:
                raise TypeError('int32 dot products required')
            corr = bias - effect.astype(F)*scale_out/F(2*L)
            return unit.astype(F)*scale_out + corr
        h = np.tanh(layer(z, 0, 0, finite.scales[t], finite.time[t]))
        h = np.tanh(layer(h, 1, d, finite.hidden_scale, finite.second))
        z = z + layer(h, 2, d+width, finite.hidden_scale, finite.last)/F(finite.steps)
    if z.dtype != F or not np.isfinite(z).all():
        raise ArithmeticError('output arithmetic')
    return z, clipped, recorded

def noise(ranks):
    return (ranks.astype(np.float64) + .5)/L - .5


def back_shifted(proxy, targets, caps, ranks, tol=4.e-15):
    """Contractive inversion at fixed ranks, sharing offsets across report schemes."""
    y = targets
    n = ranks.shape[1]
    copies = len(y)//n
    if len(y) != n*copies:
        raise ValueError('bad rank batch')
    total = np.zeros(len(y))
    worst = 0.
    iterations = 0
    d, w = proxy.d, proxy.width
    for t in reversed(range(proxy.steps)):
        # Additive proxy shifts can be absorbed into the three affine biases.
        r = noise(ranks[t])/proxy.levels
        a = np.tile((r[:, :d]*caps[t]) @ proxy.a + proxy.bias[t], (copies, 1))
        b = np.tile(r[:, d:d+w] @ proxy.b + proxy.b2, (copies, 1))
        c = np.tile(r[:, d+w:] @ proxy.c + proxy.b3, (copies, 1))

        def step(z):
            h = np.tanh(z @ proxy.a + a)
            u = np.tanh(h @ proxy.b + b)
            return (u @ proxy.c + c)/proxy.steps, h, u
        x = y
        for it in range(90):
            nxt = y - step(x)[0]
            change = np.max(np.abs(nxt-x))
            x = nxt
            if change <= tol*(1-proxy.rho):
                break
        else:
            raise RuntimeError('proxy inverse did not converge')
        iterations = max(iterations, it+1)
        inc, h, u = step(x)
        worst = max(worst, float(np.max(np.abs(x+inc-y))))
        a1 = proxy.a * (1.-h*h)[:, None, :]
        a2 = (a1 @ proxy.b) * (1.-u*u)[:, None, :]
        sign, ld = np.linalg.slogdet(proxy.eye + (a2 @ proxy.c)/proxy.steps)
        if not (sign == 1).all():
            raise ArithmeticError('proxy orientation')
        total += ld
        y = x
    if worst > 4.e-14:
        raise ArithmeticError('inverse residual')
    return y, total, worst, iterations


FORMATS = ('fixed20', 'binary16')


def observe(finite, proxy, caps, x, ranks, alpha=.8, lam=.01):
    ref = finite.smooth(x)
    deployed_raw, clipped, _ = deployed(finite, x, ranks)
    teacher, lj = finite.ref.push(x)
    centers = [report(ref, fmt) for fmt in FORMATS]
    targets = np.concatenate([(1.-alpha)*c.astype(float)+alpha*teacher for c in centers])
    z, lz, residual, iters = back_shifted(proxy, targets, caps, ranks)
    raw, _, _ = deployed(finite, z, np.tile(ranks, (1, len(centers), 1)))
    data = {
        'base_ms': np.mean(ref.astype(float)**2, axis=1),
        'dither_mse': np.mean((deployed_raw.astype(float)-ref)**2, axis=1),
        'clip': clipped
    }
    for k, fmt in enumerate(FORMATS):
        s = slice(k*len(x), (k+1)*len(x))
        match = (report(raw[s], fmt) == centers[k]).all(axis=1)
        tie = (rounded(z[s]+2.e-13) != rounded(z[s]-2.e-13)).any(axis=1)
        logratio = gaussian(z[s])-gaussian(x)+lj-lz[s]+x.shape[1]*np.log(alpha)-np.log(lam)
        keep = match & ~tie
        gap = np.where(keep, -np.expm1(np.minimum(0., logratio)), 1.)
        data.update({fmt+'_upper':gap, fmt+'_miss':~match, fmt+'_tie':tie,
                     fmt+'_ratio_below_one':logratio < 0})
    return data, residual, iters

