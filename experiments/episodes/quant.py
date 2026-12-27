"""Lossless decision frontiers, quantized releases and sharp subperiod endpoints.

Build the C++ encoder once:
g++ -std=c++17 -O3 -shared -fPIC experiments/episodes/quant.cc -o local/quant.so
"""
import ctypes
from functools import lru_cache
from pathlib import Path
import math
import numpy as np


METHODS = ('half', 'gap', 'entries', 'joint', 'shift_search', 'endpoints')


def extract(x, k):
    """x has shape (..., members, horizon). Returns [..., 2n-1] integer counts."""
    x = np.asarray(x)
    if x.dtype != np.bool_ or x.ndim < 2 or not (1 <= k <= x.shape[-1]):
        raise ValueError('binary members array and valid run length required')
    h = np.lib.stride_tricks.sliding_window_view(x, k, axis=-1).all(-1)
    w = h.sum(-2, dtype=np.int32)
    v = (h[..., 1:] & h[..., :-1]).sum(-2, dtype=np.int32)
    return np.concatenate([w, v], axis=-1)


def potentials(counts):
    """A is cumulative starts. P holds B shifted by one, so P[...,0] is zero."""
    x = np.asarray(counts)
    if x.ndim < 1 or not x.shape[-1] % 2:
        raise ValueError('expected nonempty odd-length table')
    n = (x.shape[-1] + 1) // 2
    w, v = x[..., :n], x[..., n:]
    z = np.zeros_like(w[..., :1])
    a = np.cumsum(w - np.concatenate([z,v], axis=-1), axis=-1)
    p = a - w
    return a, p


def check(counts, k, m):
    """Check all requirements including the separator slot, without tolerance."""
    if k < 1 or m < 1:
        raise ValueError('invalid k or m')
    a, p = potentials(counts)
    n = a.shape[-1]
    d = a - p[..., np.maximum(0, np.arange(n) - k)]
    return ((np.asarray(counts) >= 0).all(-1) &
            (np.diff(a, axis=-1) >= 0).all(-1) &
            (np.diff(p, axis=-1) >= 0).all(-1) & (d.max(-1) <= m))


def _narrow(counts):
    x = np.asarray(counts)
    if (x.ndim != 2 or not x.shape[1] % 2 or
            not np.issubdtype(x.dtype, np.integer) or
            x.size and (x.min() < 0 or x.max() > 100000)):
        raise ValueError('expected a batch of small, nonnegative integer counts')
    return np.ascontiguousarray(x, dtype=np.int32)


@lru_cache(maxsize=1)
def _load():
    lib = ctypes.CDLL(str(Path('local/quant.so').resolve()))
    fn = lib.release_panel
    matrix = np.ctypeslib.ndpointer(np.int32, ndim=2, flags='C_CONTIGUOUS')
    fn.argtypes = [matrix, *([ctypes.c_int]*6), matrix]
    fn.restype = ctypes.c_int
    return fn


def release(counts, k, m, grid, method):
    """All methods except 'nearest' guarantee a valid grid-member law."""
    x = _narrow(counts)
    if not (1 <= k <= 100000 and 1 <= m <= 100000 and 1 <= grid <= 100000):
        raise ValueError('invalid k, m or grid')
    if method == 'nearest':
        return ((x.astype(np.int64)*grid + m//2)//m).astype(np.int32)
    result = np.empty_like(x)
    code = _load()(x, len(x), (x.shape[1]+1)//2, k, m, grid,
                   METHODS.index(method), result)
    if code == -2:
        raise ValueError('infeasible source counts')
    if code != 0:
        raise RuntimeError(f'encoder status {code}')
    return result


@lru_cache(maxsize=32)
def intervals(n, k):
    """Canonical flat ordering of a <= b. Each row for fixed a is contiguous."""
    left, right = np.triu_indices(n)
    return left, right, np.maximum(left, right - k)


def all_bounds(counts, k, m, clip=False):
    """Return all pairs L,U, packed by left then right endpoint."""
    a, p = potentials(counts)
    n = a.shape[-1]
    left, right, short = intervals(n, k)
    u = np.minimum(m, a[..., right] - p[..., left])
    l = a[..., right] - p[..., short]
    # The running maximum resets at the beginning of each row in the triangle.
    first = 0
    for length in range(n, 0, -1):
        block = l[..., first:first+length]
        np.maximum.accumulate(block, axis=-1, out=block)
        first += length
    if clip:
        return np.clip(l, 0, m), np.clip(u, 0, m)
    return l, u


def frontiers(counts, k, threshold):
    """Compute possible and necessary frontiers. Inputs must be feasible.

    threshold is in integer count units. Vectorized monotone merge by sorting.
    """
    a, p = potentials(counts)
    n = a.shape[-1]
    if threshold <= 0:
        raise ValueError('a positive threshold is required')
    # Stable merge, P+threshold must appear before A in case of equality.
    merged = np.concatenate([p + threshold, a], axis=-1)
    order = np.argsort(merged, axis=-1, kind='stable')
    rank = np.argsort(order, axis=-1)
    # Long jobs can also satisfy the numeric comparison for *later* starts.
    # Restrict to valid subperiods whose left endpoint does not exceed the right.
    c = np.minimum(rank[..., n:] - np.arange(n) - 1, np.arange(n))
    h = np.maximum.accumulate(np.where(c >= np.arange(n) - k, c, -1), axis=-1)
    return c, h


def frontier_bits(c):
    """Return a logical 2n-bit stream for each frontier. Pack streams after concatenation."""
    c = np.asarray(c)
    n = c.shape[-1]
    if ((np.diff(c, axis=-1) < 0).any() or (c < -1).any() or
            (c > np.arange(n)).any() or not np.issubdtype(c.dtype, np.integer)):
        raise ValueError('invalid frontier')
    bits = np.ones((*c.shape[:-1], 2*n), dtype=np.uint8)
    np.put_along_axis(bits, c + 1 + np.arange(n), 0, axis=-1)
    return bits


def decode_bits(bits, k):
    x = np.asarray(bits)
    if x.shape[-1] % 2 or not np.isin(x, (0,1)).all():
        raise ValueError('invalid bits')
    n = x.shape[-1]//2
    if (x.sum(axis=-1) != n).any():
        raise ValueError('unbalanced code')
    idx = np.nonzero(x.reshape(-1, 2*n) == 0)[1]
    c = idx.reshape(*x.shape[:-1], n) - np.arange(n) - 1
    if (c > np.arange(n)).any():
        raise ValueError('invalid frontier')
    h = np.maximum.accumulate(np.where(c >= np.arange(n) - k, c, -1), axis=-1)
    return c, h


def optimal_bits(n):
    count = math.comb(2*n+2,n+1)//(n+2)
    return (count - 1).bit_length()

