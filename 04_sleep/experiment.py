"""Offline self-replay after class-incremental learning. Run: python experiment.py."""
from __future__ import annotations

import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
import copy
import itertools
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import cross_entropy
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

ROOT = Path(__file__).resolve().parent
DOSES = [1, 6, 24]
WAKE_EPOCHS = 24
N_DREAM = 32  # per digit
STEPS = 64
N_PARTITIONS = 16
INITIALIZATIONS = 2


def data():
    x, y = load_digits(return_X_y=True)
    ids = np.arange(len(y))
    tr, rest = train_test_split(ids, test_size=0.4, random_state=314, stratify=y)
    va, te = train_test_split(rest, test_size=0.5, random_state=271, stratify=y[rest])
    assert not set(tr) & set(te) and not set(va) & set(te) and not set(tr) & set(va)
    return [(torch.tensor(x[i] / 16, dtype=torch.float32),
             torch.tensor(y[i], dtype=torch.long)) for i in [tr, va, te]]


def partitions(n=N_PARTITIONS):
    # Distinct unordered splits. Digit 0 anchors the first group.
    candidates = list(itertools.combinations(range(1, 10), 4))
    indices = np.random.default_rng(433).choice(len(candidates), n, replace=False)
    for i in indices:
        a = (0,) + candidates[i]
        b = tuple(k for k in range(10) if k not in a)
        yield torch.tensor([a, b])


def create(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))


def train_trajectory(net, x, y, seed, stops):
    """Same optimizer state across B checkpoints. Reset when a new task starts."""
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, max(stops) + 1):
        for ix in torch.randperm(len(x), generator=rng).split(64):
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(x[ix]), y[ix])
            loss.backward()
            opt.step()
        if epoch in stops:
            yield epoch, copy.deepcopy(net).eval()


def dream(net, noise, target, groups, local):
    """Generate from current weights and class identities, with an image smoothness prior."""
    teacher = copy.deepcopy(net).requires_grad_(False)
    x = noise.clone().requires_grad_()
    opt = torch.optim.Adam([x], lr=0.045)
    group_idx = torch.arange(2).repeat_interleave(5 * N_DREAM)
    columns = groups[group_idx]
    target_in_group = torch.arange(5).repeat_interleave(N_DREAM).repeat(2)
    assert torch.equal(columns.gather(1, target_in_group[:, None]).ravel(), target)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        z = teacher(x)
        if local:
            loss = cross_entropy(z.gather(1, columns), target_in_group)
        else:
            loss = cross_entropy(z, target)
        img = x.view(-1, 8, 8)
        smooth = img.diff(dim=1).square().mean() + img.diff(dim=2).square().mean()
        (loss + 0.18 * smooth + 0.14 * img.square().mean()).backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(0, 1)
    return x.detach()


def replay(net, x, y, seed):
    student = copy.deepcopy(net)
    opt = torch.optim.Adam(student.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(8):
        for ix in torch.randperm(len(x), generator=rng).split(64):
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(student(x[ix]), y[ix])
            loss.backward()
            opt.step()
    return student.eval()


def shuffle_within(labels, seed):
    rng = torch.Generator().manual_seed(seed)
    return torch.cat([chunk[torch.randperm(len(chunk), generator=rng)]
                      for chunk in labels.chunk(2)])


@torch.no_grad()
def offset(z, y, groups):
    """Choose one scalar by maximizing balanced ten-way accuracy on the supplied data.

    Larger gap = more evidence for B. Add t to A, choose A for gap < t.
    Group columns are sorted, so argmax within each group uses smallest digit on ties.
    """
    a, b = groups
    za, zb = z[:, a], z[:, b]
    gap = zb.amax(1) - za.amax(1)
    in_a = torch.isin(y, a)
    gain = (a[za.argmax(1)] == y).double() / in_a.sum()
    gain -= (b[zb.argmax(1)] == y).double() / (~in_a).sum()
    uniq, ids = gap.double().unique(sorted=True, return_inverse=True)
    delta = torch.zeros_like(uniq).scatter_add_(0, ids, gain)
    mids = torch.cat([uniq[:1] - 1, (uniq[1:] + uniq[:-1]) / 2, uniq[-1:] + 1])
    scores = torch.cat([torch.zeros(1, dtype=torch.double), delta.cumsum(0)])
    best = mids[torch.isclose(scores, scores.max(), atol=1e-10, rtol=0)]
    return float(best[best.abs().argmin()])


@torch.no_grad()
def shift(net, groups, value):
    out = copy.deepcopy(net)
    out[-1].bias[groups[0]] += value
    return out


@torch.no_grad()
def metrics(net, groups, val, test):
    x, y = test
    z = net(x)
    t = offset(net(val[0]), val[1], groups)
    corrected = z.clone()
    corrected[:, groups[0]] += t
    row = {"val_shift": t}
    for group, name in zip(groups, ("A", "B")):
        ix = torch.isin(y, group)
        row[name] = (z[ix].argmax(1) == y[ix]).double().mean().item()
        row["within_" + name] = (group[z[ix][:, group].argmax(1)] == y[ix]).double().mean().item()
        row["cal_" + name] = (corrected[ix].argmax(1) == y[ix]).double().mean().item()
    row["balanced"] = (row["A"] + row["B"]) / 2
    row["calibrated"] = (row["cal_A"] + row["cal_B"]) / 2
    return row


def conditions(net, groups, seed):
    """No training, validation or test objects are arguments of the offline phase."""
    rng = torch.Generator().manual_seed(7_000_000 + seed)
    targets = groups.flatten().repeat_interleave(N_DREAM)
    x0 = torch.rand(len(targets), 64, generator=rng) * 0.6
    loc = dream(net, x0, targets, groups, True)
    glob = dream(net, x0, targets, groups, False)
    boost = offset(net(loc).detach(), targets, groups)
    methods = {
        "no_sleep": net,
        "global": replay(net, glob, targets, seed),
        "local": replay(net, loc, targets, seed),
        "offset": shift(net, groups, boost),
        "shuffled": replay(net, loc, shuffle_within(targets, seed + 1), seed),
        "noise": replay(net, x0, targets, seed)
    }
    return methods, {"local": loc, "global": glob, "noise": x0}, targets, boost


def real_controls(x, y, groups, seed):
    # Additional controls with data access. Excluded from offline self-replay.
    rng = torch.Generator().manual_seed(seed + 23456)
    pieces = []
    for c in groups.flatten():
        xs = x[y == c]
        pieces.append(xs[torch.randperm(len(xs), generator=rng)[:N_DREAM]])
    return torch.cat(pieces)


def run(n=N_PARTITIONS, repeats=INITIALIZATIONS, save=True):
    start = time.perf_counter()
    train, val, test = data()
    x, y = train
    records, checks, samples = [], [], {}
    with threadpool_limits(limits=1):
        for pid, pair in enumerate(partitions(n)):
            for rep in range(repeats):
                seed = 10_000 + pid * 10 + rep
                _, joint = next(train_trajectory(create(seed + 50_000), x, y, seed + 32, [WAKE_EPOCHS]))
                for rev in (0, 1):
                    groups = pair.flip(0) if rev else pair
                    tag = dict(split=pid, reverse=rev, seed=seed,
                               old_digits="A" + "".join(map(str, groups[0].tolist())))
                    mask = torch.isin(y, groups[0])
                    _, old = next(train_trajectory(create(seed), x[mask], y[mask], seed, [WAKE_EPOCHS]))
                    pre_b = copy.deepcopy(old)
                    real = real_controls(x, y, groups, seed)
                    for dose, net in train_trajectory(old, x[~mask], y[~mask], seed + 1, DOSES):
                        methods, dreams, tgt, boost = conditions(net, groups, seed)
                        methods["real"] = replay(net, real, tgt, seed)
                        for kind, images in dreams.items():
                            with torch.no_grad():
                                good = joint(images).argmax(1) == tgt
                            checks.append(dict(**tag, dose=dose, kind=kind,
                                               probe_A=good.chunk(2)[0].double().mean().item(),
                                               probe_B=good.chunk(2)[1].double().mean().item()))
                            if (pid, rev, rep, dose) == (0, 0, 0, 6):
                                samples[kind] = images[::N_DREAM].numpy()
                                samples["labels"] = groups.flatten().numpy()
                        for kind, model in methods.items():
                            records.append(dict(**tag, dose=dose, method=kind,
                                                dream_shift=boost if kind == "offset" else 0,
                                                **metrics(model, groups, val, test)))
                    for kind, model in (("after_A", pre_b), ("joint", joint)):
                        records.append(dict(**tag, dose=0, method=kind, dream_shift=0,
                                            **metrics(model, groups, val, test)))
            print(f"{pid+1:2d}/{n} splits in {time.perf_counter()-start:.1f} s", flush=True)
    results, probes = pd.DataFrame(records), pd.DataFrame(checks)
    assert len(results) == n * repeats * 2 * (len(DOSES) * 7 + 2)
    assert not results.isna().any().any()
    if save:
        results.to_csv(ROOT / "runs.csv", index=False)
        probes.to_csv(ROOT / "probes.csv", index=False)
        np.savez_compressed(ROOT / "samples.npz", **samples)
    return results, probes, samples


if __name__ == "__main__":
    run()
