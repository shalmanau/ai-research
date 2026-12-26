"""Verify the dual splitting identities on small synthetic instances of certify.py."""
import os
for env in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[env] = "1"
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geometry"))
from certify import make_dual, make_slack


def transpose(x):
    return x.swapaxes(-1, -2)


def sym(x):
    return .5 * (x + transpose(x))


def lam(h):
    return np.linalg.eigvalsh(sym(h))[0]


def involution(q):
    p, d, _ = q.shape
    identity = np.eye(p*d*d).reshape(-1, p, d, d)
    return (q @ transpose(identity) @ q).reshape(p*d*d, -1).T


def operator(a, b):
    k, p, _, d, _ = a.shape
    return np.einsum("tijab,tijcd->iacjbd", a, b).reshape(p*d*d, -1)


def graph(rng, p, d, k=3):
    raw = rng.normal(size=(k, p, p, d, d)) / np.sqrt(k*p*d)
    raw[:, np.arange(p), np.arange(p)] = 0.
    return raw + raw.transpose(0, 2, 1, 4, 3)


def exercise(rng, p, d, noise):
    n = p*d
    u, _, vt = np.linalg.svd(rng.normal(size=(p, d, d)))
    Q = u @ vt
    q = Q.ravel() / np.sqrt(n)
    J = involution(Q)
    eye = np.eye(len(q))
    assert np.allclose(J, J.T) and np.allclose(J @ J, eye)
    assert np.allclose(J @ q, q)
    a = graph(rng, p, d)
    b = transpose(Q[:, None]) @ a @ Q[None, :] + noise * graph(rng, p, d)
    G = operator(a, b)
    assert np.allclose(G, G.T)
    S, T = make_dual(G, Q)
    assert np.allclose(S @ Q, Q @ T)
    A = make_slack(G, S, T)
    assert np.allclose(q @ A @ q, 0)
    shift = np.outer(q, q)
    H = A + shift
    gamma = lam(H)
    r = np.linalg.norm(A @ q)
    average = (H + J @ H @ J)*.5
    mu = lam(average)
    defect = np.linalg.norm(G - J @ G @ J, 2)*.5
    assert gamma <= mu + 1e-10
    assert mu <= gamma + defect + 1e-10
    if noise == 0:
        assert abs(gamma-mu) < 1e-10 and defect < 1e-10 and r < 1e-10
    for perturb, scale in [(False, .08), (False, 1.), (True, .015), (True, .3)]:
        C = scale * sym(rng.normal(size=Q.shape))
        delta = scale * sym(rng.normal(size=Q.shape)) if perturb else np.zeros_like(Q)
        delta -= np.trace(delta, axis1=1, axis2=2).sum()/n * np.eye(d)
        new_S = S + C + delta
        new_T = T + transpose(Q) @ (delta - C) @ Q
        A1 = make_slack(G, new_S, new_T)
        H1 = A1 + shift
        r1 = np.linalg.norm(A1 @ q)
        gamma1 = lam(H1)
        assert abs(q @ A1 @ q) < 1e-10
        assert abs(r1**2-r**2-np.linalg.norm(delta)**2/n) < 1e-10
        assert gamma1 <= mu + np.linalg.norm(delta) + 1e-10
        if not perturb:
            assert np.allclose((H1+J@H1@J)*.5, average)
            assert np.allclose(A1 @ q, A @ q)
        if gamma1 > 0 and mu > 0:
            assert r1/gamma1 + 1e-10 >= r/np.sqrt(mu**2+n*r**2)
    if gamma > 0:
        gap = 2*r**2/(gamma+np.sqrt(gamma**2+4*r**2))
        assert lam(A + gap*eye) >= -1e-10
    return r, gamma, mu


def counterexample():
    d, p = 2, 2
    a = np.zeros((5, p, p, d, d))
    b = a.copy()
    a[:4, 0, 1] = b[:4, 0, 1] = np.eye(4).reshape(4, 2, 2)/np.sqrt(2)
    a[4, 0, 1, 0, 0] = b[4, 0, 1, 1, 1] = np.sqrt(1.5)
    for x in (a, b):
        x[:, 1, 0] = transpose(x[:, 0, 1])
    G = operator(a, b)
    Q = np.stack([np.eye(d)]*p)
    q = Q.ravel() / np.sqrt(p*d)
    S, T = make_dual(G, Q)
    assert np.allclose(S, Q) and np.allclose(T, Q)
    Z = np.diag([.75, -.75])
    A = make_slack(G, S, T)
    A1 = make_slack(G, S+Z, T-Z)
    H, H1 = (x + np.outer(q, q) for x in (A, A1))
    J = involution(Q)
    mu = lam(.5*(H+J@H@J))
    assert np.allclose(A @ q, 0.) and np.allclose(A1 @ q, 0.)
    assert np.allclose([lam(H), lam(H1), mu], [-.5, .25, .25])
    print("Counterexample", "canonical", lam(H), "alternate", lam(H1), "ceiling", mu)


if __name__ == "__main__":
    rng = np.random.default_rng(945)
    for level in (0., .05, .3):
        results = np.array([exercise(rng, p, d, level)
                            for p,d in [(2, 2), (3, 3), (4, 4)] for _ in range(10)])
        print("Noise", level, "cases", len(results),
              "positive gamma", (results[:, 1] > 0).sum(),
              "largest mu-gamma", np.max(results[:, 2]-results[:, 1]))
    counterexample()
