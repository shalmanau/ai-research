"""Exploratory paired permutation control for the critic. Run after experiment.py."""
from experiment import (data, train_model, select, fill, save, ROOT, N_MASK,
                        V, MASK, K, SEEDS, torch, roc_auc_score)
import csv
import time

REPEATS = 8
FRACTIONS = (0., .25, .50, .75, 1.)


def shuffle_errors(gold, own, fraction, rng):
    """Preserve every error location and the full exact confusion matrix."""
    x = own.clone().flatten()
    y = gold.flatten()
    errors = x != y
    counts = torch.bincount(y * V + x, minlength=V * V)
    for symbol in range(V):
        positions = torch.where(errors & (y == symbol))[0]
        take = round(fraction * len(positions))
        pos = positions[torch.randperm(len(positions), generator=rng)[:take]]
        x[pos] = x[pos[torch.randperm(take, generator=rng)]]
    assert torch.equal(x != y, errors)
    assert torch.equal(counts, torch.bincount(y * V + x, minlength=V * V))
    return x.view_as(own)


@torch.no_grad()
def probe(seed, gold, model, records):
    masks = torch.Generator().manual_seed(9000 + seed)
    hidden = select(torch.rand(gold.shape, generator=masks),
                    torch.ones_like(gold, dtype=torch.bool), N_MASK)
    own, _ = fill(model, gold.masked_fill(hidden, MASK), 6, "conf", seed + 1000)
    err = own != gold
    for fraction in FRACTIONS:
        for rep in range(REPEATS if fraction else 1):
            rng = torch.Generator().manual_seed(10000 * seed + 100 * int(100*fraction) + rep)
            base = shuffle_errors(gold, own, fraction, rng)
            score = model(base)[1]
            chosen = select(score, hidden, K)
            revised = torch.where(chosen, model(base.masked_fill(chosen, MASK))[0].argmax(-1), base)
            fixed = int((err & (revised == gold)).sum())
            harmed = int((~err & (revised != gold)).sum())
            records.append(dict(
                seed=seed, fraction=fraction, rep=rep, actual=int((own != base).sum())/int(err.sum()),
                auc=float(roc_auc_score(err[hidden].numpy(), score[hidden].numpy())),
                precision_k=err[chosen].float().mean().item(), fixed=fixed, harmed=harmed,
                delta=(fixed-harmed)/int(hidden.sum())
            ))


def context_run():
    t0 = time.process_time()
    train, gold = data()
    with (ROOT / 'results.csv').open(encoding='utf-8') as fp:
        reference = {int(r['seed']):r for r in csv.DictReader(fp)
                     if (r['method'], r['case']) == ('critic', 'self')}
    records = []
    for seed in SEEDS:
        model = train_model(train, seed, "joint", [])
        start = len(records)
        probe(seed, gold, model, records)
        for key in ["auc", "precision_k", "delta", "harmed", "fixed"]:
            assert abs(float(reference[seed][key]) - records[start][key]) < 1e-8
        print(f"{seed}: original scores reproduced, confusion counts preserved", flush=True)
        save("context.csv", records)
    print(f"CPU seconds: {time.process_time()-t0:.1f}")


if __name__ == "__main__":
    context_run()
