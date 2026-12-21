"""Целевые абляции, пересадка и восстановление модельных ответов. CPU."""
import os

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

torch.set_num_threads(1)
NSEEDS = 20
DOSES = [8, 16, 24]
WIDTH = 96
N_CLASSES = 10
N_ANCHORS = 90
MAIN = 16


def split(seed, external):
    """Два независимых подмножества для обучения, локализатор и тест."""
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float32) / 16
    rest, test = train_test_split(np.arange(len(y)), test_size=360,
                                  stratify=y, random_state=seed)
    xt, yt = X[test], y[test]
    if external:
        train = np.load(Path(__file__).with_name('uci_train.npz'))['data']
        xt, yt = X, y
        X = train[:, :-1].astype(np.float32) / 16
        y = train[:, -1].astype(np.int64)
        rest = np.arange(len(y))
    rng = np.random.default_rng(seed + 500)
    probe = np.stack([rng.choice(rest[y[rest] == c], 12, replace=False)
                      for c in range(N_CLASSES)])
    rest = np.setdiff1d(rest, probe)
    first, second = train_test_split(rest, train_size=(len(rest)+1)//2, random_state=seed + 100,
                                     stratify=y[rest])
    combined = np.r_[first, second, probe.ravel()]
    if not external:
        combined = np.r_[combined, test]
    assert len(np.unique(combined)) == len(y)
    return ((X[first], y[first]), (X[second], y[second]), X[probe], xt, yt)


@dataclass
class Net:
    W: np.ndarray  # 64 x ширина
    b: np.ndarray
    V: np.ndarray  # ширина x 10
    a: np.ndarray

    def hidden(self, x):
        return np.maximum(x @ self.W + self.b, 0.)

    def __call__(self, x):
        return self.hidden(x) @ self.V + self.a

    def take(self, idx):
        # Копируются только уцелевшие входные и выходные связи.
        return Net(self.W[:, idx], self.b[idx], self.V[idx], self.a.copy())


def fit(data, seed, deep):
    torch.manual_seed(seed)
    x, y = map(torch.from_numpy, data)
    stem = [torch.nn.Linear(64, 64), torch.nn.ReLU()] if deep else []
    net = torch.nn.Sequential(*stem, torch.nn.Linear(64, WIDTH), torch.nn.ReLU(),
                              torch.nn.Linear(WIDTH, N_CLASSES))
    opt = torch.optim.AdamW(net.parameters(), lr=.005, weight_decay=.01)
    for _ in range(60):
        for ids in torch.randperm(len(x)).split(64):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(net(x[ids]), y[ids])
            loss.backward()
            opt.step()
    params = [p.detach().numpy().astype(np.float64) for p in net.parameters()]
    W, b, V, a = params[-4:]
    def transform(x):
        return np.maximum(x @ params[0].T + params[1], 0.) if deep else x
    return Net(W.T, b, V.T, a), transform


def rank(net, probe):
    # Вклад в разность между логитом класса и средним логитом остальных.
    effect = net.hidden(probe).mean(1) * (net.V - net.V.mean(1, keepdims=True)).T
    return np.argsort(-effect, axis=1)


def centered(z):
    return z - z.mean(axis=1, keepdims=True)


def probes(key):
    return (np.random.default_rng(key).random((N_ANCHORS, 64)) < .30).astype(float)


def encode_logits(z):
    centered_z = centered(z)
    scale = np.float32(np.abs(centered_z).max() / 127)
    quantized = np.clip(np.rint(centered_z / scale), -127, 127).astype(np.int8)
    return struct.pack('<f', scale) + quantized.tobytes()


def decode_logits(blob):
    return np.frombuffer(blob, dtype=np.int8, offset=4).reshape(-1, N_CLASSES).astype(
        float) * struct.unpack('<f', blob[:4])[0]


def save_random(net, key, transform):
    return struct.pack('<I', key) + encode_logits(net(transform(probes(key))))


def open_random(blob):
    return probes(struct.unpack('<I', blob[:4])[0]), decode_logits(blob[4:])


def encode_sign(net):
    # Масштабы квантования для входных весов, смещений и выходных весов.
    params = net.W, net.b, net.V
    scales = [np.abs(p).mean() for p in params]
    signs = np.concatenate([(p >= 0).ravel() for p in params])
    return struct.pack('<fff', *scales) + np.packbits(signs).tobytes()


def open_sign(blob):
    scales = struct.unpack('<fff', blob[:12])
    flat = np.unpackbits(np.frombuffer(blob, dtype=np.uint8, offset=12)) * 2. - 1
    w, b, v = np.split(flat, [64 * WIDTH, 65 * WIDTH])
    # Выходное смещение не повреждается и не входит в резервную копию.
    return Net(w.reshape(64, WIDTH) * scales[0], b * scales[1],
               v.reshape(WIDTH, N_CLASSES) * scales[2], np.zeros(N_CLASSES))


def recover(survivor, x, z, bias_only=False):
    """Используем только уцелевшую сеть и распакованные входы и логиты."""
    h = survivor.hidden(x)
    residual = centered(z - survivor(x))
    if bias_only:
        return Net(survivor.W, survivor.b, survivor.V, survivor.a + residual.mean(0))
    gram = h.T @ h
    # Регуляризация в долях средней диагонали H'Н.
    ridge = .01 * gram.trace() / len(gram)
    delta = np.linalg.solve(gram + ridge * np.eye(len(gram)), h.T @ residual)
    return Net(survivor.W, survivor.b, survivor.V + delta, survivor.a)


def align(x, y):
    """Переносим первый скрытый слой реципиента в базис донора."""
    x = x.reshape(-1, 64)
    gram = x.T @ x
    ridge = .01 * gram.trace() / len(gram)
    return np.linalg.solve(gram + ridge * np.eye(len(gram)), x.T @ y.reshape(-1, 64))


def simulate(seed, variant):
    external = variant != 'pilot'
    deep = variant == 'deep'
    data1, data2, raw_probe, raw_xt, yt = split(seed, external)
    own, transform = fit(data1, 2000 + seed, deep)
    donor, transform2 = fit(data2, 3000 + seed, deep)
    probe, donor_probe = transform(raw_probe), transform2(raw_probe)
    xt = transform(raw_xt)
    order, other_order = rank(own, probe), rank(donor, donor_probe)
    if deep:
        bridge = align(probe, donor_probe)
        # Постоянная матрица моста поглощается входными весами трансплантата.
        adapted = Net(bridge @ donor.W, donor.b, donor.V, donor.a)
    rng = np.random.default_rng(9000 + seed)
    # Обе копии создаются один раз и до выбора каких-либо повреждений.
    blob, sign = save_random(own, 6000 + seed, transform), encode_sign(own)
    assert len(blob) == 908 and len(sign) == 912
    noise_x, noise_z = open_random(blob)
    noise_x = transform(noise_x)
    scrambled = noise_z[rng.permutation(N_ANCHORS)]
    sign_net = open_sign(sign)
    real_x = probe[:, :9].reshape(-1, 64)
    real_z = decode_logits(encode_logits(own(real_x)))
    reference = own(xt)
    truth = reference.argmax(1)
    results = []
    for c in range(N_CLASSES):
        mask = yt == c
        another = (c + 1) % N_CLASSES
        rand_own, rand_donor = rng.permutation(WIDTH), rng.permutation(WIDTH)
        # Специальный контроль с доступом к данным и известным целевым классом.
        absent_x = probe[np.arange(10) != c, :10].reshape(-1, 64)
        absent_z = decode_logits(encode_logits(own(absent_x)))
        for k in ([MAIN] if external else DOSES):
            removed = order[c, :k]
            survivor = own.take(order[c, k:])
            damaged = survivor(xt)

            def graft(net, slots):
                donor_piece = net.take(slots)
                return damaged + donor_piece.hidden(xt) @ donor_piece.V

            assert np.allclose(graft(own, removed), reference)

            def score(method, z):
                pred = z.argmax(1)
                ok = pred == yt
                results.append(dict(variant=variant, seed=seed, target=c, k=k, method=method,
                                    target_recall=ok[mask].mean(),
                                    other_acc=ok[~mask].mean(),
                                    target_fpr=(pred[~mask] == c).mean(),
                                    accuracy=ok.mean(),
                                    agreement=(pred == truth).mean(),
                                    rmse=np.sqrt(np.mean(centered(z - reference)**2))))

            score('intact', reference)
            score('donor', donor(transform2(raw_xt)))
            score('random_lesion', own.take(rand_own[k:])(xt))
            score('other_lesion', own.take(order[another, k:])(xt))
            score('lesion', damaged)
            score('graft_random', graft(donor, rand_donor[:k]))
            score('graft_other', graft(donor, other_order[another, :k]))
            score('graft_target', graft(donor, other_order[c, :k]))
            if deep:
                score('aligned_target', graft(adapted, other_order[c, :k]))
                score('aligned_random', graft(adapted, rand_donor[:k]))
            score('sign_backup', graft(sign_net, removed))
            score('bias', recover(survivor, noise_x, noise_z, True)(xt))
            score('shuffled', recover(survivor, noise_x, scrambled)(xt))
            score('noise', recover(survivor, noise_x, noise_z)(xt))
            score('real', recover(survivor, real_x, real_z)(xt))
            score('absent', recover(survivor, absent_x, absent_z)(xt))
    return results


def run(folder='.', variant='pilot', nseeds=None):
    assert variant in ('pilot', 'uci', 'deep')
    if nseeds is None:
        nseeds = NSEEDS if variant == 'pilot' else 10
    rows = []
    with threadpool_limits(limits=1):
        for seed in range(nseeds):
            rows.extend(simulate(seed, variant))
            if (seed + 1) % 5 == 0:
                print(f'Обработано {seed+1} из {nseeds} пар моделей.', flush=True)
    df = pd.DataFrame.from_records(rows)
    assert len(df) == nseeds * N_CLASSES * {'pilot': len(DOSES)*14, 'uci': 14, 'deep': 16}[variant]
    assert not df.isna().any().any()
    assert not df.duplicated(['seed', 'target', 'k', 'method']).any()
    name = 'runs.csv' if variant == 'pilot' else f'{variant}.csv'
    df.to_csv(Path(folder)/name, index=False)
    return df


if __name__ == '__main__':
    for version in ('pilot', 'uci', 'deep'):
        run(variant=version)
