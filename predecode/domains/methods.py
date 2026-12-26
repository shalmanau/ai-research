"""Blind solvers. No key, object name or raw response enters a graph matcher."""
import os
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
from pathlib import Path
import hashlib
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment, quadratic_assignment
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / sub) for sub in ("dissent", "universal", "geometry")]
import graph
import numpy_net as nx
import correspond as j
from seed import prior
from stabilized import balance as exact_balance

CHECKSUM = "a2ec7f467a89eca202f457a05fe480f89a22fa59652ffa1791cad65684f31453"
TRACK = (0, 4, 6, 8, 16, 24)


def load_weights():
    path = ROOT / "data/random/317/1800.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected checkpoint. See protocol.md")
    state = dict(np.load(path, allow_pickle=False))
    assert sum(x.size for x in state.values()) == 2358
    return state


def untrained(state, seed):
    """Linear.reset_parameters distribution, NumPy random streams."""
    rng = np.random.default_rng(seed)
    init = {key: np.zeros_like(value) for key, value in state.items()}
    if seed is not None:
        for key in ("seed", "update"):
            for layer in (0, 2, 4):
                name = f"{key}.{layer}"
                lim = init[name + ".weight"].shape[1] ** -0.5
                for suffix in (".weight", ".bias"):
                    param = init[name + suffix]
                    param[:] = rng.uniform(-lim, lim, size=param.shape)
    init["temp"][:] = [0.7, 1, 1.7, -0.08]
    return init


def descriptor(g, size):
    """Same as dissent/graph.py, without out-of-bounds indices for small graphs."""
    cols = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128])
    cols = cols[cols < len(g)]
    z = np.sort(g, axis=1)[:, ::-1]
    y = [np.asarray(size, dtype="f")[:, None], z[:, cols], z.mean(1, keepdims=True),
         z.std(1, keepdims=True), z[:, :8].mean(1, keepdims=True)]
    g = graph.norm(graph.center(g))
    a = g.copy()
    for _ in range(2):
        a = g @ a
        z = np.sort(a, axis=1)[:, ::-1]
        y.extend([z[:, cols], z.mean(1, keepdims=True), z.std(1, keepdims=True), np.diag(a)[:, None]])
    return graph.gaussian(np.concatenate(y, 1))


def manual_start(g, h, left, right):
    x, y = descriptor(g, left), descriptor(h, right)
    d = graph.distance(x @ y.T)
    e = graph.distance(graph.norm(x) @ graph.norm(y).T)
    ell = graph.distance(x[:, :1] @ y[:, :1].T)
    f = graph.distance(graph.local(g, x) @ graph.local(h, y).T)
    u = graph.distance(np.sort(g, axis=1) @ np.sort(h, axis=1).T)
    return graph.distance(d + e + u + .5 * f + .5 * ell)


def fixed_rule(start, g, h):
    yield 0, graph.sink(start)
    trace = []
    graph.calc(start, g, h, nit=24, pre=True, power=.75, prior=.5, temp=4, trace=trace)
    for step in TRACK[1:]:
        yield step, trace[step - 1]


def control_schedule(k, h, schedule):
    """Hold the multichannel initial state, temperature and residual constant."""
    a, b = list(j.channels(k)), list(j.channels(h))
    v = j.unit(sum(j.seeds(a, b)))
    left = [j.standardize(z) for z in a]
    right = [j.standardize(z) for z in b]
    p = j.sink(v)
    yield 0, p
    for i, index in enumerate(schedule):
        u = j.normscore(left[index] @ p @ right[index].T)
        p = j.sink((u + .42 * v) * min(4, 2 + i * .5))
    yield len(schedule), p


def project(scores):
    assert np.isfinite(scores).all()
    return linear_sum_assignment(scores, maximize=True)[1]


def consistency(g, h, permutation):
    return float((g * h[np.ix_(permutation, permutation)]).sum())


def dcx(g, h, steps=40):
    """Frank-Wolfe for min ||G P - P H||_F² on the Birkhoff polytope."""
    p = np.ones_like(g) / len(g)
    for _ in range(steps):
        residual = g @ p - p @ h
        gradient = 2 * (g.T @ residual - residual @ h.T)
        q = project(-gradient)
        delta = np.eye(len(g))[q] - p
        fit = g @ delta - delta @ h
        alpha = np.clip(-(residual * fit).sum() / max(1e-28, (fit * fit).sum()), 0., 1.)
        p += alpha * delta
        if alpha < 1e-10:
            break
    return p


def faq(g, h, start):
    fit = quadratic_assignment(g, h, method="faq", options={
        "maximize": True, "P0": start, "maxiter": 40, "tol": .001,
        "shuffle_input": False, "rng": np.random.default_rng(514)})
    return np.eye(len(g))[fit.col_ind], {"steps": int(fit.nit)}


def gw(k, h, start, gamma):
    """Entropic GW with P=n*coupling. diag=1 for normalized input features."""
    n = len(k)
    off = ~np.eye(n, dtype=bool)
    tau = gamma * np.sqrt(n) * k[off].std() * h[off].std()
    if tau <= 0:
        raise ValueError("Degenerate kernel")
    p = start.copy()
    potential = None
    worst = 0.
    for it in range(24):
        scores = k @ p @ h.T / tau
        q, err, potential, _ = exact_balance(scores, potential)
        worst = max(worst, err)
        change = np.linalg.norm(q - p) / np.linalg.norm(q)
        p = q
        if change < 1e-5 and err < 1e-4:
            break
    return p, dict(steps=it + 1, tau=float(tau), margin=float(err),
                   max_margin=float(worst), step_delta=float(change))


def solve(k, r, state):
    """The main method interface accepts just two square matrices and fixed weights."""
    n = len(k)
    assert k.shape == r.shape == (n, n)
    for z in (k, r):
        assert np.allclose(z, z.T) and np.allclose(np.diag(z), 1)
    g, h = k.copy(), r.copy()
    np.fill_diagonal(g, 0)
    np.fill_diagonal(h, 0)
    length = np.ones(n, dtype=np.float32)
    z = (g, h, length, length)
    yield "degree", -cdist(g.sum(1, keepdims=True), h.sum(1, keepdims=True), "sqeuclidean"), {}
    yield "sorted", -cdist(np.sort(g, axis=1), np.sort(h, axis=1), "sqeuclidean"), {}
    yield "umeyama", np.abs(np.linalg.eigh(g)[1]) @ np.abs(np.linalg.eigh(h)[1]).T, {}
    for it, p in enumerate(nx.run(state, *z, it=24)):
        if it in TRACK:
            yield "H" + str(it), p, {}
    for seed in [None, 1729, 1730, 1731]:
        for p in nx.run(untrained(state, seed), *z, it=16):
            pass
        yield "H_zero" if seed is None else f"H_rand{seed}", p, {}
    s = manual_start(*z)
    for name, start in [("hand", s), ("hybrid", graph.distance(prior(state, z)))]:
        for step, p in fixed_rule(start, g, h):
            yield name + str(step), p, {}

    for variant in ["coarse", "raw", "joint", "mid", "fine"]:
        step, p = next(j.algo(k, r, variant=variant, steps=20))
        assert step == 20
        yield "J_" + variant, p, {}
    for name, plan in [("raw20", [0] * 20), ("fine20", [2] * 20),
                       ("reverse", [2] * 10 + [1] * 6 + [0] * 4)]:
        (zero, start), (step, p) = control_schedule(k, r, plan)
        if name == "raw20":
            yield "J_start", start, {}
        yield "J_equal_" + name, p, {}

    g, h = g.astype(np.float64), h.astype(np.float64)
    k, r = k.astype(np.float64), r.astype(np.float64)
    warm, start_error, _, _ = exact_balance(s.astype(np.float64))
    assert start_error < 2e-6
    dc = dcx(g, h)
    yield "DCX", dc, {}
    candidates = []
    for name, start in [("uniform", "barycenter"), ("warm", warm), ("dcx", dc)]:
        p, meta = faq(g, h, start)
        candidates.append((consistency(g, h, project(p)), name, p))
        yield "FAQ_" + name, p, meta
    _, name, p = max(candidates, key=lambda a: a[0])
    yield "FAQ_best", p, {"choice": name}
    candidates.clear()
    for start_name, init in [("uniform", np.full_like(g, 1 / n)), ("warm", warm)]:
        for gamma in (.25, 1., 4.):
            name = f"{start_name}_{gamma:g}"
            p, meta = gw(k, r, init, gamma)
            candidates.append((consistency(g, h, project(p)), name, p))
            yield "GW_" + name, p, meta
    _, name, p = max(candidates, key=lambda a: a[0])
    yield "GW_best", p, {"choice": name}


def marginals(f, t, movies):
    """Extra data controls. No graph information enters this interface."""
    x, y = f / f.sum(1, keepdims=True), t / t.sum(1, keepdims=True)
    average = lambda z: (z @ np.arange(1, 6))[:, None]
    yield "mean", -cdist(average(x), average(y), "sqeuclidean"), {}
    # Bhattacharyya coefficient, equivalent to minimizing squared Hellinger distance.
    yield "hist5", np.sqrt(x) @ np.sqrt(y).T, {}
    if movies:
        left, right = f.sum(1, keepdims=True), t.sum(1, keepdims=True)
        yield "popularity", -cdist(left, right, "sqeuclidean"), {}
        yield "hist6", np.sqrt(np.column_stack((f, 1 - left))) @ np.sqrt(np.column_stack((t, 1 - right))).T, {}
