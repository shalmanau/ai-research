"""Operate on stored unit vectors of a mean-pooled, affine-LayerNorm encoder.

Only changes to the final affine gain and bias are supported. Pooling weights
must sum to one. The inverse needs nonzero gains and sum(bias/gain) != 0.
The algebra is exact over the reals; cancellation and rounding may dominate.
All computations use NumPy float64, except explicitly emitted F16/I8 codes.
"""
import numpy as np


def coefficients(gain, bias):
    g = np.asarray(gain, dtype='d')
    b = np.asarray(bias, dtype='d')
    if g.ndim != 1 or g.shape != b.shape or not len(g):
        raise ValueError('Expected one gain and bias per channel')
    if not np.isfinite(g).all() or not np.isfinite(b).all() or np.any(g == 0):
        raise ValueError('Finite gain and bias and nonzero gains are required')
    w = 1. / g
    B = float(w @ b)
    if not np.isfinite(B) or B == 0.:
        raise ValueError('The affine plane passes through the origin')
    return w, B


def _vectors(x, dim):
    y = np.asarray(x, dtype='d')
    if y.ndim not in (1, 2) or y.shape[-1] != dim or not np.isfinite(y).all():
        raise ValueError('Expected finite vectors with channels on the last axis')
    return y


def normalize(x):
    y = np.asarray(x, dtype='d')
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    if np.any(n == 0) or not np.isfinite(n).all():
        raise ValueError('Cannot normalize a zero or nonfinite vector')
    return y / n


def inverse_radius(x, gain, bias):
    """Estimate 1 / pre-L2 length. Inspect nonpositive or unstable results."""
    w, B = coefficients(gain, bias)
    return _vectors(x, len(w)) @ w / B


def recover(x, gain, bias):
    """Estimate pooled pre-affine hidden states and pre-L2 lengths."""
    y = np.asarray(x, dtype='d')
    h = inverse_radius(y, gain, bias)
    if np.any(h <= 0):
        raise ValueError('A vector is outside its expected hemisphere')
    return (y / h[..., None] - np.asarray(bias)) / np.asarray(gain), 1. / h


def rewrite(x, gain, bias, new_gain, new_bias):
    """Apply a diagonal plus rank-one transform, then restore unit length."""
    w, B = coefficients(gain, bias)
    y = _vectors(x, len(w))
    g = np.asarray(new_gain, dtype='d')
    b = np.asarray(new_bias, dtype='d')
    if g.shape != w.shape or b.shape != w.shape:
        raise ValueError('New gain and bias must match the old dimensions')
    a = g / np.asarray(gain, dtype='d')
    change = b - a * np.asarray(bias, dtype='d')
    return normalize(a * y + ((y @ w) / B)[..., None] * change)


def choose_endpoints(x, w, lo, hi, nearest):
    """Round toward a fixed linear functional, returning rounded values and bounds.

    Each coordinate must use one of its two bracketing endpoints. With positive
    weighted widths sorted descending a_i, unresolved gaps are bounded by
    G = max_i (a_i - sum_{j>i} a_j)_+. The absolute dot error is at most G/2
    in exact arithmetic. Ties are resolved by ordinary nearest rounding.
    """
    x = np.asarray(x, dtype='d')
    w = np.asarray(w, dtype='d')
    if x.ndim != 2 or w.shape != (x.shape[1],) or not x.size:
        raise ValueError('Expected a nonempty matrix and channel weights')
    lo, hi, nearest = (np.asarray(z, dtype='d') for z in (lo, hi, nearest))
    if any(v.shape != x.shape for v in (lo, hi, nearest)):
        raise ValueError('Endpoint shapes must equal the input shape')
    if not all(np.isfinite(v).all() for v in (x, w, lo, hi, nearest)):
        raise ValueError('Finite endpoints and weights required')
    if np.any((lo > x) | (x > hi) | ((nearest != lo) & (nearest != hi))):
        raise ValueError('Invalid brackets')
    lower = np.where(w >= 0, lo, hi)
    upper = np.where(w >= 0, hi, lo)
    width = np.abs(w) * (hi - lo)
    idx = np.argsort(-width, axis=1, kind='stable')
    order = lambda v: np.take_along_axis(v, idx, axis=1)
    def remaining(v):
        suffix = np.zeros_like(v)
        suffix[:, :-1] = np.cumsum(v[:, :0:-1], axis=1)[:, ::-1]
        return suffix
    a = order(width)
    bound = np.maximum(0., (a - remaining(a)).max(axis=1)) * .5
    positive = order(w * (x - lower))
    negative = order(w * (x - upper))
    plus = remaining(positive)
    minus = remaining(negative)
    prefer_lower = order(nearest == lower)
    decision = np.empty(x.shape, dtype=bool)
    e = np.zeros(len(x))
    for j in range(x.shape[1]):
        p = e + positive[:, j]
        q = e + negative[:, j]
        def distance(z):
            return np.maximum(0., np.maximum(z + minus[:, j], -z - plus[:, j]))
        dp = distance(p)
        dq = distance(q)
        choose = (dp < dq) | ((dp == dq) & prefer_lower[:, j])
        decision[np.arange(len(x)), idx[:, j]] = choose
        e = np.where(choose, p, q)
    return np.where(decision, lower, upper), bound


def f16(x, w):
    """Return one ordinary F16 vector per row, with no side channel."""
    x = np.asarray(x, dtype='d')
    if np.max(np.abs(x)) > 1.001:
        raise ValueError('Expected unit vectors')
    nearest = x.astype('<f2')
    lo = np.where(nearest > x, np.nextafter(nearest, np.float16(-np.inf)), nearest)
    hi = np.where(nearest < x, np.nextafter(nearest, np.float16(np.inf)), nearest)
    y, bound = choose_endpoints(x, w, lo, hi, nearest)
    return y.astype('<f2'), bound


def i8(x, w=None):
    """Return signed I8 codes and one float32 scale per row. w=None uses nearest."""
    x = np.asarray(x, dtype='d')
    if x.ndim != 2 or not x.size:
        raise ValueError('Expected nonempty matrix')
    mx = np.max(np.abs(x), axis=1)
    if np.any(mx <= 0) or not np.all(np.isfinite(mx)):
        raise ValueError('Expected nonzero finite vectors')
    scale = (mx / 127.).astype('<f4')
    scale[scale.astype('d') * 127. < mx] = np.nextafter(scale[scale.astype('d') * 127. < mx], np.float32(np.inf))
    d = scale.astype('d')[:, None]
    y = x / d
    q = np.rint(y)
    if w is None:
        return q.astype('i1'), scale
    lo = np.floor(y) * d
    hi = np.ceil(y) * d
    val, bound = choose_endpoints(x, w, lo, hi, q * d)
    code = np.rint(val / d).astype('i1')
    if not np.array_equal(code * d, val):
        raise ArithmeticError('Unrepresentable I8 code')
    return code, scale, bound


def selftest():
    rng = np.random.default_rng(726311)
    n = 0
    for d in (3, 5, 7, 9, 12):
        # Exhaustive subset sums check both the largest gap and our bound.
        S = ((np.arange(2**d)[:, None] >> np.arange(d)) & 1).astype('d')
        for _ in range(10):
            w = rng.standard_normal(d)
            x = rng.random((32, d))
            spacing = np.exp(rng.uniform(-2, 2, size=x.shape))
            z, bound = choose_endpoints(x*spacing, w, x*0, spacing, np.rint(x)*spacing)
            signed = (z - x*spacing) @ w
            assert np.all(abs(signed) <= bound + 1.e-11)
            gaps = np.diff(np.sort(S @ (spacing*w).T, axis=0), axis=0).max(0)
            assert np.allclose(gaps, 2*bound, rtol=1.e-10, atol=1.e-12)
            n += len(x)
            h = normalize(rng.normal(size=x.shape))
            z16, b16 = f16(h, w)
            assert np.all(abs((z16.astype('d')-h) @ w) <= b16 + 1.e-12)
            code, scale, b8 = i8(h, w)
            assert np.all(abs((code*scale.astype('d')[:,None]-h) @ w) <= b8 + 1.e-12)
            assert z16.nbytes == 2*len(h)*d and code.nbytes + scale.nbytes == len(h)*(d+4)
            x -= x.mean(1,keepdims=True)
            g = rng.uniform(.2, 2.,size=d)*rng.choice([-1,1],size=d)
            b = rng.normal(size=d)
            g2 = rng.uniform(.2, 2.,size=d)
            b2 = rng.normal(size=d)
            q = normalize(x*g + b)
            assert np.allclose(recover(q,g,b)[0], x, atol=1.e-10)
            assert np.allclose(rewrite(q,g,b,g2,b2),normalize(x*g2 + b2),atol=1.e-10)
            assert np.allclose(rewrite(q[0],g,b,g2,b2),normalize(x[0]*g2 + b2),atol=1.e-10)
    v = normalize([1.,-1.,0.])
    u = normalize([1.,1.,-2.])
    originals, targets = [], []
    for r in [.25,.75]:
        t = r*v + np.sqrt(1.-r*r)*np.array([u,-u])
        assert np.allclose(t.sum(1),0) and np.allclose(np.linalg.norm(t,axis=1),1)
        originals.append(normalize(t.mean(0)))
        targets.append(normalize(t.mean(0)+1.))
    assert np.allclose(*originals) and not np.allclose(*targets)
    try:recover(originals[0],np.ones(3),np.zeros(3))
    except ValueError:pass
    else:raise AssertionError('Zero-shift ambiguity not detected')
    print('Checked largest gaps, F16 and I8 bounds on',n,'small problems.')
    print('Verified affine identities and an explicit B=0 counterexample.')


if __name__ == '__main__':
    selftest()
