"""Estimate relative polarity in an E5 packet, with no reference and no labels.

For 3D L1-PCA we enumerate the vertex-adjacent cells of a spherical arrangement.
See Markopoulos, Karystinos & Pados, arXiv:1405.6785. Input rows must be in
general position. Only in exact arithmetic does the enumeration prove optimality.
"""
import numpy as np


def signs(x):
    return np.where(x < 0, -1, 1)


def canonical(z):
    return (z * z[0]).astype(np.int8)


def objective(U, z):
    return float(np.square(z @ U).sum())


def three_axes(U):
    """Return a maximizing sign pattern (first sign positive) and runner-up."""
    U = np.asarray(U, dtype=np.float64)
    d, k = U.shape
    if k != 3 or d < 4 or not np.isfinite(U).all():
        raise ValueError("Expected a finite d x 3 matrix with d >= 4")
    if not np.allclose(U.T @ U, np.eye(3), rtol=1.e-9, atol=1.e-9):
        raise ValueError("Columns must be orthonormal")
    scale = np.linalg.norm(U, axis=1)
    if np.min(scale) <= 0.:
        raise ValueError("Zero row in three-axis subspace")
    R = U / scale[:, None]
    ii, jj = np.triu_indices(d, 1)
    rays = np.cross(R[ii], R[jj])
    norm = np.linalg.norm(rays, axis=1)
    if norm.min() <= 1.e-14:
        raise ValueError("Coincident boundaries in the arrangement")
    rays /= norm[:, None]
    pairs = np.array([[-1,-1],[-1,1],[1,-1],[1,1]], dtype='d')
    ans = np.empty((len(ii), 4))
    minimum = float('inf')
    for lo in range(0, len(ii), 1024):
        sl = slice(lo, lo+1024)
        i, j = ii[sl], jj[sl]
        rows = np.arange(len(i))
        x = rays[sl] @ R.T
        x[rows, i] = x[rows, j] = 2.
        minimum = min(minimum, float(abs(x).min()))
        np.sign(x, out=x)
        x[rows, i] = x[rows, j] = 0.
        base = x @ U
        for t, (a,b) in enumerate(pairs):
            val = base + a*U[i] + b*U[j]
            ans[sl, t] = np.einsum('ij,ij->i', val, val)
    if minimum <= 1.e-14:
        raise ValueError("Three or more boundaries near one ray")
    def vertex(index):
        r, c = divmod(int(index), 4)
        z = signs(R @ rays[r])
        z[ii[r]], z[jj[r]] = pairs[c]
        return canonical(z)
    order = np.argsort(-ans.ravel())
    best = vertex(order[0])
    value = objective(U, best)
    if abs(value-ans.max()) > 1.e-7:
        raise ValueError("Candidate enumeration did not reproduce its winner")
    for index in order[1:]:
        runner = vertex(index)
        if not np.array_equal(best,runner):
            break
    # A runner-up outside these cells must abut the winner by a single bit.
    margins = 4*(best*(U @ (best @ U))-np.square(U).sum(1))
    alt = best.copy()
    alt[margins.argmin()] *= -1
    if objective(U, alt) > objective(U, runner):
        runner = canonical(alt)
    second = objective(U, runner)
    gap = value-second
    if gap < -1.e-8 or margins.min() < -1.e-8:
        raise ArithmeticError("Inconsistent sign optimum")
    return dict(l1=best, runner=runner, objective=value, gap=gap,
                operator_radius=max(0.,gap)/(2*d), minimum=minimum,
                pair_minimum=float(norm.min()))


def local_search(U):
    """One deterministic fixed-point run per starting eigenvector."""
    candidates = []
    for col in U.T:
        z = signs(col)
        for _ in range(1000):
            w = signs(U @ (z @ U))
            if np.array_equal(z,w):
                break
            z = w
        else:
            raise ArithmeticError("No fixed point")
        candidates.append(canonical(z))
    return max(candidates, key=lambda x: objective(U,x))


def relative_polarity(K):
    """Only one scrambled correlation is used. Absolute polarity is unknowable."""
    e,U = np.linalg.eigh(np.asarray(K,dtype='d'))
    U = U[:,:3]
    best = three_axes(U)
    local = local_search(U)
    first = canonical(signs(U[:,0]))
    return dict(best, local=local, first=first, gap34=float(e[3]-e[2]),
                local_value=objective(U,local), first_value=objective(U,first))


def check():
    rng = np.random.default_rng(863255)
    count = 0
    for d in (6,9,12,15):
        bits = np.arange(2**(d-1))[:,None] >> np.arange(d)
        S = (1 - 2 * (bits % 2)).astype('d')
        for _ in range(8):
            U = np.linalg.qr(rng.standard_normal((d,3)))[0]
            vals = np.square(S @ U).sum(1)
            truth = np.argsort(-vals)
            a = three_axes(U)
            assert np.array_equal(a['l1'],canonical(S[truth[0]]))
            assert np.array_equal(a['runner'],canonical(S[truth[1]]))
            P = rng.permutation(d)
            p = rng.choice([-1,1],size=d)
            Q = np.linalg.qr(rng.standard_normal((3,3)))[0]
            b = three_axes(p[:,None]*U[P] @ Q)
            for name in ('l1','runner'):
                assert np.array_equal(b[name],canonical(p*a[name][P]))
            assert np.isclose(b['gap'],a['gap'],atol=1.e-10)
            count += 1
    return count


if __name__ == '__main__':
    print("Exact top two patterns and signed orthogonal changes checked:",check())
