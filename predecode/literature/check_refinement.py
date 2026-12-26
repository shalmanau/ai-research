"""Numerical checks for refinement.md. Uses synthetic matrices exclusively."""
import os
for env in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[env] = "1"
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geometry"))
from readjust import normalized_blocks, support


def polar(x):
    u, _, vt = np.linalg.svd(x, full_matrices=False)
    return u @ vt


def wires(pi, orientations):
    p, d, _ = orientations.shape
    result = np.zeros((p, d, p, d))
    result[np.arange(p), :, pi, :] = orientations
    return result.reshape(p*d, p*d)


def random_symmetric(rng, n, d, equal=False):
    blocks = rng.normal(size=(n, n, d, d))
    if equal:
        blocks = polar(blocks)
    for i in range(n):
        blocks[i, :i] = blocks[:i, i].swapaxes(-1, -2)
    return blocks


def rows(blocks):
    # Input has axes (scale, row, column, d, d).
    k, n, _, d, _ = blocks.shape
    return blocks.transpose(1, 3, 0, 2, 4).reshape(n, d, k*n*d) / np.sqrt(k)


def orbit_dist(u, v):
    # Compute actual residuals after rotating one operand. No nuclear norms here.
    q = polar(u @ v.swapaxes(-1, -2))
    return np.linalg.norm(u - q @ v, axis=(-2, -1))


def check(rng, n, d, k, swaps, noise, err, sign, equal=False, blank=False):
    pi = rng.permutation(n)
    U = polar(rng.normal(size=(n, d, d)))
    base = np.array([random_symmetric(rng, n, d, equal) for _ in range(k)])
    if blank:
        base[0, 0] = 0.
        base[0, :, 0] = 0.
    target = np.empty_like(base)
    target[:, pi[:, None], pi[None, :]] = U[:, None].swapaxes(-1, -2) @ base @ U[None, :]
    target += noise * np.array([random_symmetric(rng, n, d) for _ in range(k)])
    a = np.array(normalized_blocks(base))
    b = np.array(normalized_blocks(target))
    u, v = rows(a), rows(b)
    cur = pi.copy()
    idx = rng.permutation(n)[:swaps*2].reshape(-1, 2)
    cur[idx] = cur[idx[:, ::-1]]
    bad = cur != pi
    V = sign * polar(U + err * rng.normal(size=U.shape))
    V[bad] = polar(rng.normal(size=U.shape))[bad]
    w = np.kron(np.eye(k), wires(cur, V))
    w0 = np.kron(np.eye(k), wires(pi, U))
    s = support(a, b, cur, V, score="sum")
    costs = orbit_dist((u @ w)[:, None], v[None, :])
    a2 = (u**2).sum((1, 2))
    b2 = (v**2).sum((1, 2))
    error = np.max(abs(a2[:, None] + b2[None, :] - 2*s - costs**2))
    assert error <= 1e-6
    pred = linear_sum_assignment(s, maximize=True)[1]
    rows_n = np.arange(n)
    loss = (costs[rows_n, pred]**2).sum()
    if n <= 6:
        best = min((costs[rows_n, p]**2).sum() for p in permutations(range(n)))
        assert abs(best - loss) < 1e-5
    eta = orbit_dist(u @ w0, v[pi])
    delta = orbit_dist(v[pi, None], v[None, :])
    delta[rows_n, pi] = np.inf
    delta = delta.min(1)
    weights = (a**2).sum((-2, -1)).mean(0)
    limits = []
    for sigma in (-1, 1):
        e2 = np.linalg.norm(V - sigma*U, ord=2, axis=(-2, -1))**2
        e2[bad] = 4.
        limits.append(np.sqrt(weights @ e2))
    threshold = eta + np.minimum(*limits)
    assert (costs[rows_n, pi] <= threshold + 1e-10).all()
    mismatch = pred != pi
    assert np.sum(delta[mismatch]**2) <= 4*np.sum(threshold[mismatch]**2) + 1e-5
    sufficient = (delta > 2*threshold + 1e-6).all()
    if sufficient:
        assert not mismatch.any()
    return sufficient, int(mismatch.sum()), error, (delta-2*threshold).min()


if __name__ == "__main__":
    rng = np.random.default_rng(411)
    ordinary = [check(rng, n, d, k, trial % (n//2+1), noise, err, sign, blank=trial == 2)
                for n, d, k in [(2, 1, 1), (4, 2, 1), (5, 3, 3), (6, 4, 3), (10, 4, 2)]
                for noise, err in [(0., 0.), (.05, .02), (.5, .4)]
                for sign in (-1, 1) for trial in range(5)]
    controlled = [check(rng, 36, 3, 3, 1, .003, .003, sign, equal=True)
                  for sign in (-1, 1) for _ in range(10)]
    assert all(x[0] and x[1] == 0 for x in controlled)
    assert any(x[1] > 0 for x in ordinary)
    print("General cases", len(ordinary), "sufficient", sum(x[0] for x in ordinary),
          "with residual errors", sum(x[1] > 0 for x in ordinary))
    print("Controlled cases with two incorrect ports initially", len(controlled),
          "all corrected, minimum sufficient margin", min(x[3] for x in controlled))
    print("Worst discrepancy with readjust.support", max(x[2] for x in ordinary+controlled))
