"""Finite exact reference predictor from block_gap.md.

Symbols and states must be immutable hashables. FORECAST_END is reserved.
predict(u,x) and update(u,x,a) must be deterministic and side-effect free.
Use step(a) only after obtaining the prediction from forecast(). The step method
returns a fresh instance, so verification or branching can restart from a prefix.
This reference prioritizes exact arithmetic over runtime.
"""
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
from math import isqrt

FORECAST_END = object()


def ceil_log2(n):
    assert isinstance(n, int) and n >= 1
    return (n-1).bit_length()


def omega(b):
    """Elias omega bit length for the positive integer b."""
    assert b > 0
    size = 1
    while b > 1:
        b = b.bit_length()-1
        size += b+1
    return size


@lru_cache(maxsize=256)
def _smooth(k):
    if k < 0:
        return F(0)
    return F(3, 4 << omega(1 << k)) + _smooth(k-1)/8


def gap_weight(b):
    assert b > 0
    k = b.bit_length()-1
    base = F(1, (1 << k)*(k+1)*(k+2))
    return (31*base+_smooth(k))/32


@lru_cache(maxsize=128)
def exponent(rate, rho, Q):
    """Least l > 0 with rate**l <= rho**Q, using rationals."""
    lo, hi = 0, Q
    target = rho**Q
    assert rate**hi <= target and Q == 1 << (Q.bit_length()-1)
    while hi-lo > 1:
        mid = (lo+hi)//2
        if rate**mid <= target:
            hi = mid
        else:
            lo = mid
    return hi, Q


def root_floor(u, pair, p):
    """floor(2**p * u**(l/Q)) with Q a power of two."""
    if not u:
        return 0
    l, Q = pair
    v = u**l
    z = (v.numerator << (p*Q)) // v.denominator
    for _ in range(Q.bit_length()-1):
        z = isqrt(z)
    return z


def keep(out, key, w):
    if w > out.get(key, 0):
        out[key] = w


def identity(_, x):
    return x


class Master:
    def __init__(self, x, *, init=None, predict=None, update=None):
        self.x, self.n, self.errors = tuple(x), 0, 0
        self.m = len(self.x)
        self.plain = predict is None
        self.predict = identity if self.plain else predict
        self.update = update
        self.init = init
        if not self.plain and update is None:
            raise ValueError('learner update function required')
        self.z0 = tuple(self.predict(init, t) for t in self.x)
        width = ceil_log2(self.m+2)
        J = ceil_log2(64+3*width)
        self.tags = (0, *range(5, J+1))
        self.A = {j: (1 << j) if j else (13 if self.plain else 20) for j in self.tags}
        self.eps = {j: F(4,self.A[j]) for j in self.tags}
        self.eps[0] = F(3,13) if self.plain else F(3,20)+F(1,19)
        self.rho = (1+self.eps[0])/2
        self.beta = {j: exponent((1+self.eps[j])/2, self.rho, self.A[j])
                     for j in self.tags if j}
        self.gamma = exponent(F(1,2), self.rho, 1 << ceil_log2(64*width))
        self.gaps = (F(0), *(gap_weight(b) for b in range(1, self.m+1)))
        self.experts = {j: {(0,init): F(1)} for j in self.tags}
        self.H = {}
        self._cache = None

    def _vote(self, table):
        votes = defaultdict(F)
        for (i,u), w in table.items():
            if i < self.m:
                votes[self.predict(u, self.x[i])] += w
        return sum(table.values(), F(0)), votes

    def _compute(self):
        if not self.errors:
            return self.z0[self.n] if self.n < self.m else FORECAST_END
        votes = {}
        mass = {}
        choices = {}
        for j in self.tags:
            mass[j], votes[j] = self._vote(self.experts[j])
            choices.update(votes[j])
        h_votes = defaultdict(F)
        for i, w in self.H.items():
            if i < self.m:
                h_votes[self.z0[i]] += w
        choices.update(h_votes)
        if not choices:
            return FORECAST_END
        scale = (self.n+1)*(self.n+2)*(1<<20)
        p = ceil_log2((scale*mass[0].denominator+mass[0].numerator-1)//mass[0].numerator)

        def score(a):
            def U(j):
                return self.eps[j]*mass[j] + (1-self.eps[j])*votes[j].get(a,0)
            s = U(0)
            for j in self.tags[1:]:
                s += F(root_floor(U(j), self.beta[j], p), 1 << (p+j-2))
            s += F(root_floor(h_votes.get(a,0), self.gamma, p), 1 << (p+2))
            return s
        if self.plain:
            # Stable tie order, independent of the order of transition generation.
            choices = [a for a in dict.fromkeys(self.x) if a in choices]
        return max(choices, key=score)

    def forecast(self):
        if self._cache is None:
            self._cache = (self._compute(),)
        return self._cache[0]

    def _advance(self, j, table, a):
        out = {}
        A = self.A[j]
        for (i,u), w in table.items():
            if i < self.m and self.predict(u, self.x[i]) == a:
                keep(out,(i+1,u), w)
                continue
            keep(out,(i,u), w/A)
            if i == self.m:
                continue
            keep(out,(i+1,u), w/A)
            if self.plain and not j:
                try:
                    k = self.x.index(a,i+1)
                except ValueError:
                    continue
                keep(out,(k+1,u),w/(A**(k-i)))
                continue
            for k in range(i+int(self.plain), self.m):
                b = k-i
                if b:
                    skip = (self.gaps[b]/A) if j else F(1,A**b)
                else:
                    skip = F(1)
                if self.predict(u,self.x[k]) == a:
                    keep(out,(k+1,u), w*skip)
                elif not self.plain:
                    keep(out,(k+1,self.update(u,self.x[k],a)), w*skip/A)
        return out

    def step(self, a):
        if a is FORECAST_END:
            raise ValueError('the end sentinel cannot be an observed label')
        miss = self.forecast() != a
        nxt = object.__new__(type(self))
        nxt.__dict__ = self.__dict__.copy()
        nxt._cache = None
        nxt.errors += int(miss)
        nxt.n += 1
        nxt.experts = {j:self._advance(j,table,a) for j,table in self.experts.items()}
        if not self.errors and miss:
            nxt.H = {i+1:self.gaps[i-self.n] for i in range(self.n+1,self.m)
                     if self.z0[i] == a}
        elif self.errors:
            nxt.H = {i+1:w for i,w in self.H.items() if i<self.m and self.z0[i] == a}
        return nxt
