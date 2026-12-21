"""Игра «Одна правка». На вход дополнительного штрафа подаётся граф соседства."""
from itertools import product, permutations, combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.sparse.csgraph import connected_components
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
N = 100
X = torch.tensor(list(product(range(5), repeat=3)))
X = X[torch.argsort((X.sum(1) % 5 == 0).int(), stable=True)]
V = F.one_hot(X, 5).float().flatten(1)
D = (X[:, None] != X).sum(2)
ADJ = D[:N, :N] == 1
PAIRS = torch.triu_indices(125, 125, 1)
MODES = ["base", "budget", "local", "parallel", "placebo"]
SEEDS = list(range(12))
STEPS = 600


def recover(adj):
    """Восстановить классы параллельных рёбер исключительно из матрицы смежности."""
    mat = adj.numpy()
    edges = np.argwhere(np.triu(mat, 1))
    # Общие соседи концов ребра вместе с концами образуют четверку.
    lines = [tuple(sorted([int(i), int(j), *np.where(mat[i] & mat[j])[0]]))
             for i, j in edges]
    cliques = sorted(set(lines))
    assert len(cliques) == 75 and all(len(c) == 4 for c in cliques)
    # У двух непересекающихся четверок ищем три попарно непересекающихся связи.
    link = np.zeros((len(cliques), len(cliques)), dtype=bool)
    triples = np.array(list(permutations(range(4), 3)))
    for i, j in combinations(range(len(cliques)), 2):
        a, b = cliques[i], cliques[j]
        if set(a).isdisjoint(b):
            block = mat[np.ix_(a, b)]
            if block.sum() >= 3:
                link[i, j] = link[j, i] = block[triples[:, None, :],
                                                   triples[None, :, :]].all(2).any()
    cnt, labels = connected_components(link, directed=False)
    assert cnt == 3
    group = torch.tensor([labels[cliques.index(c)] for c in lines], dtype=torch.long)
    weights = F.one_hot(group, cnt).T.float()
    assert (weights.sum(1) == 150).all()
    return torch.tensor(edges.T), weights / 150


EDGES, WEIGHTS = recover(ADJ)


def intervention_set():
    """Все тройки из тестовой цели, получателя и донора из обучающей части."""
    cases = []
    for t in range(N, 125):
        for k in range(3):
            same = X[:N, k] == X[t, k]
            rcpt = torch.where((D[t, :N] == 1) & ~same)[0].tolist()
            donor = torch.where((D[t, :N] == 2) & same)[0].tolist()
            cases.extend(product([t], [k], rcpt, donor))
    return torch.tensor(cases).T


TEST_EDITS = intervention_set()


def net():
    return nn.Sequential(nn.Linear(15, 96), nn.ReLU(), nn.Linear(96, 15),
                         nn.Unflatten(1, (3, 5)))


def normalized_distance(logits, edges):
    # Удаляем произвольное смещение логитов, нормируем амплитуду на позицию.
    z = logits - logits.mean(-1, keepdim=True)
    z = z - z.mean(0)
    z = z / (2.5 * z.square().sum(-1).mean(0) + 1e-6).sqrt()[:, None]
    return ((z[edges[0]] - z[edges[1]]).square().sum(-1) + 1e-8).sqrt()


def penalty(logits, mode, edges, step):
    if mode == "base":
        return 0.
    if mode == "budget":
        probs = logits.softmax(-1)
        expected = (1 - (probs[edges[0]] * probs[edges[1]]).sum(-1)).sum(-1)
        return .5 * min(step / 150, 1) * torch.relu(expected - 1).mean()
    dist = normalized_distance(logits, edges)
    # Ближайшая единичная ось отдельно для ребра или общая для его класса.
    best = dist if mode == "local" else WEIGHTS @ dist
    return 2 * (dist.square().sum(1).mean() + 1 - 2 * best.amax(1).mean())


def corrupted_edges(seed, count):
    """Циклический сдвиг меток у count случайных вершин без неподвижных точек."""
    rng = np.random.default_rng(10_000 + seed)
    subset = rng.permutation(N)[:count]
    perm = np.arange(N)
    perm[subset] = np.roll(subset, 1)
    assert (perm != np.arange(N)).sum() == count
    # Переносим рёбра целиком с классами. Алгоритм recover инвариантен
    # к перенумерации вершин с точностью до перестановки самих классов.
    return torch.tensor(perm)[EDGES]


def train(seed, mode, steps=STEPS, custom_penalty=None, corruption=0):
    torch.manual_seed(seed)
    send, listen = net(), net()
    opt = torch.optim.Adam([*send.parameters(), *listen.parameters()], lr=.01)
    perm = torch.randperm(N)  # одинаковый расход генератора во всех условиях
    edges = perm[EDGES] if mode == "placebo" else EDGES
    if corruption:
        edges = corrupted_edges(seed, corruption)
    for step in range(steps):
        logits = send(V[:N])
        p = (logits - torch.empty_like(logits).exponential_().log()).softmax(-1)
        message = F.one_hot(p.argmax(-1), 5).float() - p.detach() + p
        ce = F.cross_entropy(listen(message.flatten(1)).flatten(0, 1), X[:N].flatten())
        reg = (custom_penalty or penalty)(logits, mode, edges, step)
        opt.zero_grad()
        (ce + reg).backward()
        opt.step()
    return send.eval(), listen.eval()


def entropy(x):
    p = torch.unique(x, return_counts=True)[1].double() / len(x)
    return float(-(p * torch.log2(p)).sum())


def align(m):
    # Максимальная суммарная взаимная информация, рассчитанная на обучении.
    mi = np.array([[entropy(X[:N, k]) + entropy(m[:N, j]) -
                    entropy(5 * X[:N, k] + m[:N, j]) for j in range(3)]
                   for k in range(3)])
    axes = max(permutations(range(3)), key=lambda a: sum(mi[k, a[k]] for k in range(3)))
    return torch.tensor(axes)


@torch.no_grad()
def evaluate(send, listen, seed, mode):
    def decode(m):
        return listen(F.one_hot(m, 5).flatten(1).float()).argmax(-1)
    m = send(V).argmax(-1)
    out = decode(m)
    exact = (out == X).all(1).double()
    dm = (m[:, None] != m).sum(2)
    axes = align(m)
    t, k, a, b = TEST_EDITS
    def swap(offset):
        after = m[a].clone()
        slot = (axes[k] + offset) % 3
        idx = torch.arange(len(k))
        after[idx, slot] = m[b, slot]
        return float((decode(after) == X[t]).all(1).double().mean())
    same_code = torch.unique(m[:N], dim=0).size(0)
    topsim = spearmanr(D[tuple(PAIRS)].numpy(), dm[tuple(PAIRS)].numpy()).statistic
    row = dict(seed=seed, mode=mode, train=float(exact[:N].mean()),
               test=float(exact[N:].mean()), distinct=same_code,
               one_edit=float((dm[tuple(EDGES)] == 1).double().mean()),
               swap=swap(0), wrong=(swap(1) + swap(2))/2, topsim=topsim,
               bits=entropy(m @ torch.tensor([25, 5, 1])),
               axes=''.join(str(int(v)+1) for v in axes))
    codes = pd.DataFrame(torch.cat([X, m, out], dim=1).numpy(),
                         columns=list("abc") + list("ijk") + ["a_pred", "b_pred", "c_pred"])
    codes.insert(0, "split", ["train"]*N + ["test"]*25)
    codes.insert(0, "mode", mode)
    codes.insert(0, "seed", seed)
    return row, codes


def fit_all(folder="."):
    rows, books = [], []
    path = Path(folder)
    for seed in SEEDS:
        for mode in MODES:
            results, book = evaluate(*train(seed, mode), seed, mode)
            rows.append(results)
            books.append(book)
        print(f"seed {seed:2}: " + " / ".join(f"{r['test']:.0%}" for r in rows[-5:]),
              flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(path / 'results.csv', index=False)
    pd.concat(books).to_csv(path / 'codes.csv', index=False)
    return data


def robustness(folder="."):
    rows = []
    for seed in SEEDS:
        for count in (5, 20, 50):
            u, v = corrupted_edges(seed, count)
            rec, _ = evaluate(*train(seed, "parallel", corruption=count), seed, "parallel")
            rec.update(changed_nodes=count, false_edges=float((~ADJ[u, v]).double().mean()))
            rows.append(rec)
        print(f"seed {seed:2}: " + " / ".join(f"{r['test']:.0%}" for r in rows[-3:]),
              flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(Path(folder)/"robustness.csv", index=False)
    return data


if __name__ == "__main__":
    fit_all()
    robustness()
