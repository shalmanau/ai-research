def main():
    if KAGGLE:
        smoke = False
        workers = min(3, len(os.sched_getaffinity(0)))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument(
            "--smoke", action="store_true", help="verify graph construction without retaining logits"
        )
        smoke = p.parse_args().smoke
        workers = 1
    assert BUNDLE and PINS
    TEMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="factor_") as folder:
        folder = Path(folder)
        env = prepare(folder)
        if smoke:
            run(folder, env, "smoke")
            return
        print("Workers", workers, flush=True)
        run(folder, env, "setup")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(run, folder, env, "work", k, workers) for k in range(workers)]
            for job in jobs:
                job.result()
        run(folder, env, "collect", workers)
        data = json.loads((folder / "result.json").read_text())
        assert data["host"]["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
        data["wall_seconds"] = time.monotonic() - start
        dest = OUT / "cpu_factor.json.gz"
        with gzip.open(dest, "wt", encoding="utf-8", compresslevel=5) as f:
            json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        print(
            "Finished",
            dest.name,
            digest(dest.read_bytes()),
            round(data["wall_seconds"], 1),
            "s",
            flush=True,
        )


if __name__ == "__main__":
    main()
