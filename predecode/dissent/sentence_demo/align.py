"""Find row correspondence using only two within-language cosine tables."""
from pathlib import Path
import argparse
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from scipy.optimize import linear_sum_assignment


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)


def center(x):
    y = x - x.mean(1, keepdims=True) - x.mean(0) + x.mean()
    np.fill_diagonal(y, 0)
    return y


def preprocess(table):
    x = table.astype('float32')
    y = x - x.mean(1, keepdims=True) - x.mean(0) + x.mean()
    scale = np.sqrt(y.diagonal().clip(min=1e-5))
    y = y / scale[:, None] / scale
    np.fill_diagonal(y, 0)
    return y.clip(min=0) ** 2


def gaussian(x):
    return ndtri(((rankdata(x, axis=0) - .5) / len(x)).astype('float32'))


def indicators(x):
    """Use row order statistics and statistics of walks. No utterance lengths."""
    cols = [0, 1, 2, 4, 8, 16, 32, 64, 128]
    z = np.sort(x, axis=1)[:, ::-1]
    # The original structural descriptor had a length column. Set all
    # lengths equal so this column becomes zero after rank transformation.
    descriptors = [
        np.ones((len(x), 1), dtype='float32'), z[:, cols],
        z.mean(1, keepdims=True), z.std(1, keepdims=True),
        z[:, :8].mean(1, keepdims=True),
    ]
    edges = normalize(center(x))
    walks = edges.copy()
    for _ in range(2):
        walks = edges @ walks
        z = np.sort(walks, axis=1)[:, ::-1]
        descriptors += [
            z[:, cols], z.mean(1, keepdims=True), z.std(1, keepdims=True),
            walks.diagonal()[:, None],
        ]
    raw = gaussian(np.concatenate(descriptors, axis=1))
    top = np.partition(edges, -12, axis=1)[:, [-12]]
    aggregate = gaussian(np.where(edges >= top, edges, 0) @ raw)
    return raw, aggregate


def scaled(x, global_std):
    y = x - x.mean(0) - x.mean(1)[:, None] + x.mean()
    if global_std:
        return y / y.std().clip(min=1e-8)
    return y / np.sqrt((y.std(0) + 1e-8) * (y.std(1, keepdims=True) + 1e-8))


def initial(a, b):
    x, u = indicators(a)
    y, v = indicators(b)
    result = scaled(x @ y.T, True)
    result += scaled(normalize(x) @ normalize(y).T, True)
    result += scaled(np.sort(a, axis=1) @ np.sort(b, axis=1).T, True)
    result += .5 * scaled(u @ v.T, True)
    return scaled(result, True)


def balance(logits, beta=1):
    p = np.exp(((logits - logits.max(1, keepdims=True)) * beta).clip(-50, 0))
    for _ in range(12):
        p /= p.sum(0, keepdims=True)
        p /= p.sum(1, keepdims=True)
    return p


def walk(x):
    y = center(x)
    return normalize(np.sign(y) * np.abs(y) ** .75)


def solve(left, right):
    """Rows index two inventories, each thought to contain the same set."""
    if left.ndim != 2 or left.shape != right.shape or left.shape[0] != left.shape[1]:
        raise ValueError('Two square matrices of identical dimensions required')
    if len(left) < 129 or not all(np.isfinite(v).all() for v in [left, right]):
        raise ValueError('At least 129 sentences and finite similarities required')
    a, b = preprocess(left), preprocess(right)
    seed = initial(a, b)
    g, h = walk(a), walk(b)
    p = balance(seed)
    for _ in range(24):
        p = balance(scaled(g @ p @ h.T, False) + .5 * seed, 4)
    assignment = linear_sum_assignment(-p)[1]
    return assignment, p.argmax(1), p.argmax(0)


def replay(path, shuffle=None):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'left', 'right'}:
            raise ValueError('Use a graph file with only left and right arrays')
        g, h = data['left'], data['right']
    a = b = np.arange(len(g))
    if shuffle is not None:
        rng = np.random.default_rng(shuffle)
        a, b = rng.permutation(len(g)), rng.permutation(len(h))
        g, h = g[a][:, a], h[b][:, b]
    match, forward, reverse = solve(g, h)
    return dict(order=b[match][np.argsort(a)], left=b[forward][np.argsort(a)],
                right=a[reverse][np.argsort(b)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('graphs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--shuffle', type=int)
    args = parser.parse_args()
    result = replay(args.graphs, args.shuffle)
    with args.output.open('xb') as f:
        np.savez_compressed(f, **result)
    print('Rows:', len(result['order']))
    print('First ten right positions in left order:', result['order'][:10].tolist())
