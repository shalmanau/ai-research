"""Exploratory experiment on disjoint class partitions, after the main study."""
from experiment import (data, partitions, create, train_trajectory, metrics, dream, replay,
                        ROOT, N_DREAM, WAKE_EPOCHS, threadpool_limits)
import copy
import itertools
import time
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy


def fresh_groups():
    blocked = {tuple(p[0].tolist()) for p in partitions()}
    choices = [(0,) + k for k in itertools.combinations(range(1,10),4) if (0,) + k not in blocked]
    for idx in np.random.default_rng(744).choice(len(choices),16,replace=False):
        a = choices[idx]
        assert a not in blocked
        yield torch.tensor([a,tuple(i for i in range(10) if i not in a)])


def uniform(net, x, seed, mode):
    student = copy.deepcopy(net)
    if mode in ('head', 'bias'):
        student[0].requires_grad_(False)
    if mode == 'bias':
        student[2].weight.requires_grad_(False)
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=0.002)
    rng = torch.Generator().manual_seed(seed)
    y = torch.full((len(x),10), 0.1)
    for _ in range(8):
        for ix in torch.randperm(len(x), generator=rng).split(64):
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(student(x[ix]), y[ix])
            loss.backward()
            opt.step()
    return student.eval()


def compare(n=16):
    start = time.perf_counter()
    (x,y), val, test = data()
    rows = []
    with threadpool_limits(limits=1):
        for pid, pair in enumerate(itertools.islice(fresh_groups(),n)):
            for rep in range(2):
                seed = 20_000 + pid * 10 + rep
                for rev in (0, 1):
                    groups = pair.flip(0) if rev else pair
                    tag = dict(split=pid, reverse=rev, seed=seed,
                               old_digits="A" + "".join(map(str, groups[0].tolist())))
                    mask = torch.isin(y, groups[0])
                    _, old = next(train_trajectory(create(seed), x[mask], y[mask], seed, [WAKE_EPOCHS]))
                    for dose, net in train_trajectory(old, x[~mask], y[~mask], seed+1, [6,24]):
                        gen = torch.Generator().manual_seed(7_000_000 + seed)
                        targets = groups.flatten().repeat_interleave(N_DREAM)
                        x0 = torch.rand(len(targets),64,generator=gen)*0.6
                        loc = dream(net, x0, targets, groups, True)
                        methods = {'no_sleep':net, 'local':replay(net,loc,targets,seed),
                                   'noise':replay(net,x0,targets,seed)}
                        for mode in ('full','head','bias','constant'):
                            noise = torch.full_like(x0,0.3) if mode=='constant' else x0
                            methods[mode] = uniform(net,noise,seed,mode)
                        for kind, model in methods.items():
                            rows.append(dict(**tag,dose=dose,method=kind,
                                             **metrics(model,groups,val,test)))
            print(f"{pid+1:2d}/{n} splits in {time.perf_counter()-start:.1f} s", flush=True)
    results = pd.DataFrame(rows)
    assert len(results) == n*2*2*2*7 and not results.isna().any().any()
    if n==16:
        results.to_csv(ROOT/'extra_runs.csv',index=False)
    return results


if __name__ == '__main__':
    compare()
