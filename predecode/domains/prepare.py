"""Build anonymized graph pairs. Source ZIPs and individual rows stay in process RAM."""
import os
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
import hashlib
import io
import json
from pathlib import Path
import re
import time
import zipfile

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
COUNTRIES = ("all", "US", "GB", "IN", "AU", "CA", "PH")
OLD = "https://openpsychometrics.org/_rawdata/BIG5.zip"
NEW = "https://openpsychometrics.org/_rawdata/IPIP-FFM-data-8Nov2018.zip"
MOVIES = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download_archive(url):
    """Keep the received bytes in memory, never extract files to the filesystem."""
    for attempt in range(3):
        try:
            with requests.get(url, timeout=(15, 150)) as response:
                response.raise_for_status()
                data = response.content
            checksum = hashlib.sha256(data).hexdigest()
            return zipfile.ZipFile(io.BytesIO(data)), dict(url=url, sha256=checksum, bytes=len(data))
        except (requests.RequestException, zipfile.BadZipFile):
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def finalize_gram(gram):
    assert np.isfinite(gram).all()
    diag = np.diag(gram)
    if float(diag.min()) <= 0:
        raise ValueError("Constant or empty column")
    norm = np.sqrt(diag)
    kernel = gram / np.outer(norm, norm)
    assert abs(kernel).max() < 1 + 1e-8
    kernel = (kernel + kernel.T) / 2
    np.fill_diagonal(kernel, 1)
    return kernel.astype(np.float32)


def survey(url, prefixes):
    columns = [f"{base}{j}" for base in prefixes for j in range(1, 11)]
    tables = {c: [0, np.zeros((50, 50)), np.zeros((50, 5))] for c in COUNTRIES}
    archive, details = download_archive(url)
    with archive:
        code = next(k for k in archive.namelist() if k.endswith("/codebook.txt"))
        csv = next(k for k in archive.namelist() if k.endswith("/data.csv") or k.endswith("/data-final.csv"))
        text = archive.read(code).decode("latin-1")
        questions = {line.split()[0]: re.sub(r"[^a-z]", "", " ".join(line.split()[1:]).lower())
                     for line in text.splitlines() if re.match(r"^[A-Z]+[0-9]+\b", line)}
        mapping = [questions[col] for col in columns]
        assert len(set(mapping)) == 50
        details["rows"] = 0
        with archive.open(csv) as f:
            for block in pd.read_csv(f, sep="\t", usecols=columns + ["country"],
                                     chunksize=40_000, low_memory=False,
                                     dtype={col: "float32" for col in columns}):
                details["rows"] += len(block)
                raw = block[columns].to_numpy(dtype=np.float64)
                valid = np.isin(raw, [1, 2, 3, 4, 5]).all(1)
                country = block["country"].fillna("").to_numpy()
                for key, agg in tables.items():
                    x = raw[valid if key == "all" else valid & (country == key)]
                    agg[0] += len(x)
                    agg[1] += x.T @ x
                    for j in range(5):
                        agg[2][:, j] += (x == j + 1).sum(axis=0)
    result = {}
    details["complete"] = {}
    for key, (count, gram, freqs) in tables.items():
        assert np.all(freqs.sum(1) == count)
        details["complete"][key] = count
        totals = freqs @ np.arange(1, 6)
        kernel = finalize_gram(gram - np.outer(totals, totals) / count)
        result[key] = (kernel, freqs / count)
    return result, mapping, details


def movie_features(ratings, user_average, ix, columns):
    vals = ratings[np.ix_(ix, columns)]
    present = (vals > 0).astype(np.float64)
    centered = present - present.mean(0)
    adjusted = (vals - user_average[ix, None]) * present
    adjusted -= adjusted.mean(0)
    kernels = dict(presence=finalize_gram(centered.T @ centered),
                   residual=finalize_gram(adjusted.T @ adjusted),
                   cosine=finalize_gram(present.T @ present))
    freqs = np.stack([(vals == level).sum(0) for level in range(1, 6)], axis=1)
    assert np.all(freqs.sum(1) > 0)
    return kernels, freqs / len(ix)


def movie_data():
    archive, details = download_archive(MOVIES)
    with archive:
        with archive.open("ml-1m/ratings.dat") as f:
            # A single-byte delimiter suffices because the even fields are populated.
            rows = pd.read_csv(f, sep=":", header=None, usecols=[0, 2, 4], dtype="int32")
    users, user_index = np.unique(rows[0], return_inverse=True)
    movies, movie_index = np.unique(rows[2], return_inverse=True)
    ratings = np.zeros((len(users), len(movies)), dtype=np.int8)
    ratings[user_index, movie_index] = rows[4].to_numpy()
    assert len(rows) == np.count_nonzero(ratings) == 1_000_209
    assert len(users) == 6040 and ratings.min() == 0 and ratings.max() == 5
    user_average = ratings.sum(1) / (ratings > 0).sum(1)
    order = np.random.default_rng(902130).permutation(len(users))
    discovery, u, v = np.split(order, (512, 512 + 2764))
    assert len(set(discovery) | set(u) | set(v)) == 6040
    assert not set(u) & set(v)
    freq = (ratings[discovery] > 0).sum(0)
    top = np.lexsort((movies, -freq))[:512]
    details.update(rows=len(rows), users=len(users), movies=len(movies), discovery=len(discovery),
                   min_discovery_count={n: int(freq[top[n - 1]]) for n in (128, 256, 512)})
    print("MovieLens aggregated", details, flush=True)
    subsets = [(f"pool{n}", u, v, n) for n in (128, 256, 512)]
    subsets += [(f"block{i + 1}", a, b, 256)
                for i, (a, b) in enumerate(zip(np.split(u, 4), np.split(v, 4)))]
    for j, (cohort, a, b, n) in enumerate(subsets, start=len(COUNTRIES)):
        ka, fa = movie_features(ratings, user_average, a, top[:n])
        kb, fb = movie_features(ratings, user_average, b, top[:n])
        for variant in ka:
            save_graph("ml1m", cohort, variant, j, ka[variant], kb[variant], fa, fb)
    return details


def save_graph(dataset, cohort, variant, j, a, b, fa, fb):
    """Persist only item-level aggregates, with each side independently permuted."""
    n = len(a)
    assert a.shape == b.shape == (n, n) and fa.shape == fb.shape == (n, 5)
    rng = np.random.default_rng(62000 + j)
    u, v = rng.permutation(n), rng.permutation(n)
    # Only the true mapping between random indices is retained for evaluation.
    gold = np.argsort(v)[u]
    assert np.all(v[gold] == u) and len(np.unique(gold)) == n
    np.savez_compressed(CACHE / f"{dataset}-{cohort}-{variant}.npz",
                        A=a[np.ix_(u, u)], B=b[np.ix_(v, v)], gold=gold,
                        left_freq=fa[u], right_freq=fb[v])


def main():
    CACHE.mkdir(exist_ok=True)
    first, key1, old_info = survey(OLD, ("E", "N", "A", "C", "O"))
    print("BIG5 old", old_info, flush=True)
    second, key2, new_info = survey(NEW, ("EXT", "EST", "AGR", "CSN", "OPN"))
    print("BIG5 new", new_info, flush=True)
    assert key1 == key2
    for j, key in enumerate(COUNTRIES):
        a, fa = first[key]
        b, fb = second[key]
        save_graph("big5", key, "pearson", j, a, b, fa, fb)
    sources = {"first": old_info, "second": new_info, "matched_questions": len(key1),
               "movie": movie_data()}
    (HERE / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print("Number of graph pairs", len(list(CACHE.glob("*.npz"))), flush=True)


if __name__ == "__main__":
    main()
