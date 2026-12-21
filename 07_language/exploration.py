"""Полный журнал разработки. Не включается в сводку 12 независимых инициализаций."""
import pandas as pd
import torch
from game import X, N, D, V, WEIGHTS, train, F

LAM = {
    1: [0, .2, .5, 1, 1.5],   # ограничение среднего числа правок
    2: [0, .05, .2, .5, 1],   # ожидаемый квадрат отклонения от 1
    3: [0, .15, .5, 1, 2],    # сумма всех вариаций кроме максимальной
    4: [0, .2, .5, 1],        # контраст близких и далёких
    5: [0, .2, .5, 1],        # 1 с бонусом за маргинальную энтропию
    6: [0, .2, .5, 1],        # локальная ось, разогрев
    7: [.5, 2, 5],            # локальная ось без разогрева
    8: [.5, 1, 2],            # ось общая для класса
}


def probe(variant, seed, lam, shuffle):
    far = torch.where((D[:N, :N] == 3).triu(1))

    def reg(p, mode, edges, step):
        nonlocal far
        if step == 0 and shuffle and variant == 4:
            # В этой серии матрица далёких пар переставляется синхронно.
            from game import net
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                net(), net()
                perm = torch.randperm(N)
            far = tuple(perm[v] for v in far)
        y = p.softmax(-1)
        u = (y[edges[0]] * y[edges[1]]).sum(-1)
        d = (1 - u).sum(-1)
        alpha = min(step/150, 1) if variant < 7 else 1
        if variant == 1:
            val = torch.relu(d-1).mean()
        elif variant == 2:
            val = ((d-1)**2 + (u * (1-u)).sum(-1)).mean()
        elif variant == 3:
            tv = (y[edges[0]]-y[edges[1]]).abs().sum(-1)*.5
            val = (tv.sum(-1)-tv.amax(-1)).mean()
        elif variant == 4:
            fd = (1-(y[far[0]]*y[far[1]]).sum(-1)).sum(-1)
            val = d.mean()-fd.mean()
        elif variant == 5:
            marg = y.mean(0)
            val = torch.relu(d-1).mean() + (marg*marg.log()).sum()
        else:
            z = p-p.mean(-1, keepdim=True)
            z = z-z.mean(0)
            z = z/(z.square().sum(-1).mean(0)*2.5+1e-6).sqrt()[:, None]
            sd = (z[edges[0]]-z[edges[1]]).square().sum(-1)+1e-8
            if variant == 8:
                # На этапе прототипа классы были известны из значений признаков.
                group = (X[edges[0]] != X[edges[1]]).float().T / 150
                assert torch.equal(group.sort(0).values, WEIGHTS.sort(0).values)
                peak = (group @ sd.sqrt()).amax(1).mean()
            else:
                peak = sd.amax(1).sqrt()
            val = (sd.sum(1)+1-2*peak).mean()
        return lam*val*alpha

    steps = 800 if variant < 7 else 450
    a, b = train(seed, 'placebo' if shuffle else 'base', steps, reg)
    with torch.no_grad():
        m = a(V).argmax(-1)
        out = (b(F.one_hot(m, 5).flatten(1).float()).argmax(-1) == X).all(1).float()
        return dict(variant=variant, seed=seed, lam=lam, shuffle=shuffle, steps=steps,
                    train=float(out[:N].mean()), test=float(out[N:].mean()),
                    distinct=len(torch.unique(m[:N], dim=0)))


if __name__ == "__main__":
    rows = []
    for v, lambdas in LAM.items():
        for seed in [909, 910, 911]:
            rows.extend(probe(v, seed, l, 0) for l in lambdas)
            if v < 7:
                rows.append(probe(v, seed, .5, 1))
        print(v, len(rows), flush=True)
    pd.DataFrame(rows).to_csv('exploration.csv', index=False)
