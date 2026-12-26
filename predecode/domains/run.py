"""Use the hidden permutation strictly after graph matching. Retain only aggregate scores."""
from methods import HERE, load_weights, project, solve, marginals
from itertools import chain
import csv
import argparse
import hashlib
import platform
import time
import numpy as np
import scipy


def evaluate(scores, key):
    n = len(key)
    assert scores.shape == (n, n) and np.isfinite(scores).all()
    pred = project(scores)
    exact = int((pred == key).sum())
    left = int((np.argmax(scores, 1) == key).sum())
    right = int((np.argmax(scores, 0) == np.argsort(key)).sum())
    return dict(correct=exact, left=left, right=right,
                accuracy=exact / n, top1=(left + right) / (2 * n))


def run_one(path, weights):
    dataset, cohort, representation = path.stem.split("-")
    with np.load(path, allow_pickle=False) as data:
        k, h = data["A"], data["B"]
        f, t, gold = data["left_freq"], data["right_freq"], data["gold"]
    n = len(k)
    assert sorted(gold) == list(range(n))
    before = k.copy(), h.copy()
    # Solvers receive the two feature matrices only. Selection of best FAQ and GW
    # starts is internal to solve(), with no access to the matching key.
    streams = chain(solve(k, h, weights), marginals(f, t, dataset == "ml1m"))
    rows = []
    start = time.monotonic()
    for method, scores, meta in streams:
        stats = evaluate(scores, gold)
        if method.startswith(("H", "J", "GW", "FAQ", "hand", "hybrid", "DCX")):
            stats["row_err"] = float(abs(scores.sum(1) - 1).max())
            stats["col_err"] = float(abs(scores.sum(0) - 1).max())
        rows.append(dict(dataset=dataset, cohort=cohort, representation=representation,
                         n=n, method=method, **stats, **meta))
    assert len(set(r["method"] for r in rows)) == len(rows)
    assert np.array_equal(before[0], k) and np.array_equal(before[1], h)
    subset = {"H16", "hand24", "hybrid24", "J_coarse", "J_raw", "FAQ_best", "GW_best"}
    print(path.stem, f"{time.monotonic()-start:.2f} sec", " ".join(
        f"{r['method']}={r['correct']}/{n}" for r in rows if r["method"] in subset), flush=True)
    return rows


def check_lock():
    for name in ("protocol", "preparation", "experiment"):
        for line in (HERE / f"{name}.sha256").read_text().splitlines():
            digest, file = line.split(maxsplit=1)
            actual = hashlib.sha256((HERE / file).read_bytes()).hexdigest()
            if digest != actual:
                raise ValueError(f"{file} changed since the experiment was locked")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="Write to replay.csv")
    args = parser.parse_args()
    check_lock()
    weights = load_weights()
    print("versions", platform.python_version(), np.__version__, scipy.__version__, flush=True)
    def order(file):
        # Report the two primary tasks first. All methods run on every task.
        first = ["big5-all-pearson", "ml1m-pool256-presence"]
        return (first.index(file.stem) if file.stem in first else 2, file.stem)
    files = sorted((HERE / "cache").glob("*.npz"), key=order)
    assert len(files) == 28 and len([f for f in files if f.name.startswith("big5-")]) == 7
    output = HERE / ("replay.csv" if args.replay else "metrics.csv")
    fields = ("dataset", "cohort", "representation", "n", "method", "correct", "left", "right",
              "accuracy", "top1", "row_err", "col_err", "steps", "tau", "margin",
              "max_margin", "step_delta", "choice")
    with output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for path in files:
            writer.writerows(run_one(path, weights))
            out.flush()
    print(output.name, hashlib.sha256(output.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
