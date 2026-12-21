"""Small-scale denoising with a learned re-masking head. CPU, deterministic."""
import os
for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[env] = "1"

import csv
import hashlib
import math
from pathlib import Path
import re
import time
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

ROOT = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
LETTERS = " abcdefghijklmnopqrstuvwxyz'"
V = MASK = len(LETTERS)
SEEDS = (13, 37, 61, 89)
LENGTH, BATCH, WIDTH, STEPS = 48, 32, 32, 2000
WINDOWS, N_MASK, K = 512, 24, 4


def data():
    file = ROOT / "corpus.txt"
    raw = file.read_bytes() if file.exists() else urlopen(URL, timeout=30).read()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "Checksum mismatch"
    text = re.sub("[^a-z']+", " ", raw.decode().lower()).strip()
    ids = torch.tensor([LETTERS.index(c) for c in text])
    train = ids[:int(.9 * len(ids))]
    # Equal spacing across the tail avoids consecutive excerpts at evaluation.
    tail = ids[int(.9 * len(ids)):]
    indices = torch.linspace(0, len(tail) - LENGTH, WINDOWS).long()
    assert (indices.diff() >= LENGTH).all()
    return train, tail[indices[:, None] + torch.arange(LENGTH)]


class Denoiser(nn.Module):
    """Residual 1D convolutions, bilateral context, same parameter count for both arms."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V + 1, WIDTH)
        self.layers = nn.ModuleList(
            nn.Conv1d(WIDTH, WIDTH, 5, padding=2*d, dilation=d) for d in [1, 1, 2, 2]
        )
        self.final = nn.Linear(WIDTH, V + 1)

    def forward(self, x):
        z = self.emb(x).transpose(1, 2)
        for layer in self.layers:
            z = z + F.gelu(layer(z))
        out = self.final(z.transpose(1, 2))
        return out[..., :V], out[..., V]


def train_model(train, seed, variant, history):
    torch.manual_seed(seed)
    model = Denoiser()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.0003)
    # Dedicated RNG so the two variants see identical windows and masks.
    draw = torch.Generator().manual_seed(seed + 100)
    for step in range(1, STEPS + 1):
        idx = torch.randint(len(train) - LENGTH + 1, (BATCH, 1), generator=draw)
        gold = train[idx + torch.arange(LENGTH)]
        rate = torch.rand(BATCH, 1, generator=draw)
        mask = torch.rand(gold.shape, generator=draw) < rate
        if not mask.any():
            mask[0, 0] = True
        edits = (torch.rand(gold.shape, generator=draw) < .15) & ~mask
        noise = train[torch.randint(len(train), gold.shape, generator=draw)]
        corrupted = torch.where(edits, noise, gold) if variant == "joint" else gold
        tokens, judge = model(corrupted.masked_fill(mask, MASK))
        ce = F.cross_entropy(tokens[mask], gold[mask])
        loss = ce
        if variant == "joint" and (~mask).any():
            target = (corrupted != gold).float()
            loss = loss + F.binary_cross_entropy_with_logits(
                judge[~mask], target[~mask], pos_weight=judge.new_tensor(3.)
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        if step == 1 or step % 100 == 0:
            history.append(dict(seed=seed, variant=variant, step=step,
                                batch_ce=ce.item(), batch_loss=loss.item()))
    return model.eval()


def select(scores, allowed, n):
    assert (allowed.sum(1) >= n).all()
    idx = scores.masked_fill(~allowed, -torch.inf).topk(n, dim=1).indices
    return torch.zeros_like(allowed).scatter_(1, idx, True)


@torch.no_grad()
def fill(model, x, steps, policy, seed, sample=False):
    """Predict all still masked sites, commit a subset. Frozen until explicit repair."""
    count = int((x[0] == MASK).sum())
    assert count % steps == 0
    rng = torch.Generator().manual_seed(seed)
    confidence = torch.zeros_like(x, dtype=torch.float)
    for _ in range(steps):
        probs = model(x)[0].softmax(-1)
        conf, predicted = probs.max(-1)
        if sample:
            predicted = torch.multinomial(probs.reshape(-1, V), 1, generator=rng).view_as(x)
        rank = conf if policy == "conf" else torch.rand(x.shape, generator=rng)
        lock = select(rank, x == MASK, count // steps)
        x = torch.where(lock, predicted, x)
        confidence = torch.where(lock, conf, confidence)
    assert (x != MASK).all()
    return x, confidence


def save(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as fp:
        out = csv.DictWriter(fp, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def as_text(x):
    return "".join((LETTERS + "·")[i] for i in x.tolist())


def random_substitute(train, gold, error, rng):
    """Replace exactly the sites in error by non-gold characters from train."""
    x = gold.clone()
    left = error.clone()
    while left.any():
        x[left] = train[torch.randint(len(train), (int(left.sum()),), generator=rng)]
        left = error & (x == gold)
    assert torch.equal((x != gold), error)
    return x


@torch.no_grad()
def evaluate(model, train, gold, seed, variant, results, examples):
    rng = torch.Generator().manual_seed(9000 + seed)
    hidden = select(torch.rand(gold.shape, generator=rng), torch.ones_like(gold, dtype=torch.bool), N_MASK)
    start = gold.masked_fill(hidden, MASK)
    letters = hidden & (gold != 0)

    def measure(case, method, calls, text, base=None, chosen=None, score=None):
        assert torch.equal(text[~hidden], gold[~hidden])
        correct = text == gold
        row = dict(seed=seed, variant=variant, case=case, method=method, calls=calls,
                   acc=correct[hidden].float().mean().item(),
                   acc_nonspace=correct[letters].float().mean().item(),
                   exact=correct.all(1).float().mean().item(),
                   precision_k="", fixed="", harmed="", auc="", delta="")
        if base is not None:
            err = base != gold
            row["precision_k"] = err[chosen].float().mean().item()
            row["fixed"] = int((err & correct).sum())
            row["harmed"] = int((~err & ~correct).sum())
            row["delta"] = (row["fixed"] - row["harmed"]) / int(hidden.sum())
            row["auc"] = float(roc_auc_score(err[hidden].numpy(), score[hidden].numpy()))
        results.append(row)

    for steps in [1, 2, 4, 6, 8, 24]:
        for policy in (["conf"] if steps == 1 else ["random", "conf"]):
            text, conf = fill(model, start, steps, policy, seed + 1000)
            measure("restore", policy, steps, text)
            if steps == 6 and policy == "conf":
                own, initial_conf = text, conf

    artificial = random_substitute(train, gold, own != gold, rng)
    for case, base in [("self", own), ("synthetic", artificial)]:
        measure(case, "unchanged", 6, base)
        # Match retokenization count and restrict choices to originally masked sites.
        policies = {"random":torch.rand(gold.shape, generator=rng)}
        if case == "self":
            policies["uncertain"] = -initial_conf
        if variant == "joint":
            policies["critic"] = model(base)[1]
        policies["oracle"] = (base != gold).float() + .01*policies["random"]
        for method, score in policies.items():
            chosen = select(score, hidden, K)
            proposal = model(base.masked_fill(chosen, MASK))[0].argmax(-1)
            revised = torch.where(chosen, proposal, base)
            calls = 8 if method == "critic" else 7
            measure(case, method, calls, revised, base, chosen, score)
            if case == "self" and method == "critic":
                for i in range(12):
                    examples.append(dict(seed=seed, kind="revision", gold=as_text(gold[i]),
                                         input=as_text(start[i]), before=as_text(base[i]),
                                         output=as_text(revised[i])))
    # Unconditional reverse process from pure mask noise (qualitative demonstration).
    noise = torch.full((8, LENGTH), MASK)
    samples, _ = fill(model, noise, 12, "random", seed+500, sample=True)
    for row in samples:
        examples.append(dict(seed=seed, kind="generate_"+variant, gold="", input=as_text(noise[0]),
                             before="", output=as_text(row)))


def run():
    t0 = time.process_time()
    train, gold = data()
    print(f"Train: {len(train)}, test: {gold.shape}, parameters: {sum(p.numel() for p in Denoiser().parameters())}")
    history, results, examples = [], [], []
    for seed in SEEDS:
        for variant in ("mask", "joint"):
            model = train_model(train, seed, variant, history)
            evaluate(model, train, gold, seed, variant, results, examples)
            print(f"{seed} {variant} complete", flush=True)
            save("training.csv", history)
            save("results.csv", results)
            save("examples.csv", examples)
    print(f"CPU seconds: {time.process_time()-t0:.1f}")


if __name__ == "__main__":
    run()
