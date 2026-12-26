"""Random inputs only. No empirical graphs are read here."""
from methods import (load_weights, manual_start, graph, j, nx, control_schedule, solve,
                     project, dcx, prior, marginals)
from run import evaluate
from prepare import movie_features
import time
import numpy as np
from scipy.spatial.distance import cdist


def random_kernel(x):
    a = x - x.mean(0)
    a /= np.linalg.norm(a, axis=0)
    return (a.T @ a).astype(np.float32)


def test_solvers(n, state):
    initial = time.monotonic()
    rng = np.random.default_rng(31233 + n)
    z = rng.normal(size=(n // 3, n))
    a = random_kernel(z)
    b = random_kernel(z + .3 * rng.normal(size=z.shape))
    u, v = rng.permutation(n), rng.permutation(n)
    key = np.argsort(v)[u]
    k, h = a[np.ix_(u, u)], b[np.ix_(v, v)]
    identical = a[np.ix_(v, v)]
    unit_gold = np.eye(n)[key]
    got = evaluate(unit_gold, key)
    assert got["correct"] == got["left"] == got["right"] == n
    assert evaluate(unit_gold.T, key)["correct"] < n
    g, r = k.copy(), h.copy()
    np.fill_diagonal(g, 0)
    np.fill_diagonal(r, 0)
    length = np.ones(n, dtype="f")
    if n >= 129:
        for lengths in (length, rng.uniform(.2, 1, n).astype("f")):
            p = manual_start(g, r, lengths, length)
            q = graph.seeds(g, r, lengths, length)[2]
            assert np.array_equal(p, q)
    pair_costs = cdist(np.sort(k, 1), np.sort(identical, 1), "sqeuclidean")
    assert np.array_equal(project(-pair_costs), key)
    ref = next(j.algo(k, h, variant="coarse", steps=20))[1]
    _, (_, got) = control_schedule(k, h, [0] * 4 + [1] * 6 + [2] * 10)
    assert np.array_equal(ref, got)
    z = g, r, length, length
    p = next(nx.run(state, *z, it=0))
    assert np.allclose(p, nx.balance(prior(state, z)), atol=1e-6)
    vdcx = dcx(g.astype("d"), r.astype("d"), steps=5)
    assert vdcx.min() >= 0 and abs(vdcx.sum(1) - 1).max() < 1e-12
    assert abs(vdcx.sum(0) - 1).max() < 1e-12
    seen = set()
    margins = []
    for name, val, meta in solve(k, h, state):
        assert name not in seen
        seen.add(name)
        assert val.shape == (n, n) and np.isfinite(val).all()
        scores = evaluate(val, key)
        if "margin" in meta:
            margins.append(meta["margin"])
    assert {"J_coarse", "J_equal_fine20", "H16", "H24", "GW_best", "FAQ_best",
            "hand24", "hybrid24"} <= seen
    print("synthetic graphs", n, "methods", len(seen), "worst GW final margin",
          max(margins), "seconds", round(time.monotonic()-initial, 2), flush=True)


def test_aggregation():
    rng = np.random.default_rng(2154)
    rating = rng.integers(0, 6, (200, 80))
    mean = rating.sum(1) / (rating > 0).sum(1)
    a, f = movie_features(rating, mean, np.arange(200), np.arange(80))
    assert np.allclose(a["presence"], np.corrcoef((rating > 0).T), atol=1e-6)
    adjusted = (rating - mean[:, None]) * (rating > 0)
    assert np.allclose(a["residual"], np.corrcoef(adjusted.T), atol=1e-6)
    assert np.allclose(f.sum(1), (rating > 0).mean(0))
    q = rng.permutation(80)
    for name, scores, meta in marginals(f, f[q], True):
        if name in ("hist5", "hist6"):
            assert np.array_equal(project(scores), np.argsort(q))
    print("synthetic aggregation and known marginal assignments passed", flush=True)


if __name__ == "__main__":
    test_aggregation()
    state = load_weights()
    for n in (50, 151, 256, 512):
        test_solvers(n, state)
