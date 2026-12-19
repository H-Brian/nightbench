"""Generate the independent demonstrations and test four data filters in MuJoCo."""

from experiment import (
    layouts,
    rollout,
    MuJoCo,
    basis,
    np,
    ProcessPoolExecutor,
    Path,
    math,
    json,
    csv,
    argparse,
    hashlib,
)

SEEDS = (73, 74, 75)
ARMS = ("all", "top", "random", "close", "matched")


def write(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def demonstrate(group):
    sim = MuJoCo(240)
    demos = []
    for start in group:
        examples = []
        record = rollout(start, "reference", None, 240, sim, examples)
        assert len(examples) == 40
        demos.append(
            (
                dict(
                    **start,
                    goal_distance=math.hypot(start["goal_x"], start["goal_y"]),
                    final_distance=record["distance"],
                ),
                examples,
            )
        )
    return demos


def match_distance(summary, top, seed):
    rng = np.random.default_rng(52000 + seed)
    order = np.argsort([r["goal_distance"] for r in summary], kind="stable")
    bins = order.reshape(16, 40)
    ids = np.concatenate(
        [rng.choice(b, int(np.isin(b, top).sum()), replace=False) for b in bins]
    )
    assert len(ids) == len(set(ids)) == 160
    return ids


def test(job):
    (name, seed, folder, idx, x) = job
    w = np.random.default_rng(seed + 10000).standard_normal((4, 96)) * 1.4
    rows = np.tile(idx, 640 // len(idx))
    z = x[rows].reshape(-1, 5)
    assert z.shape == (25600, 5)
    features = basis(z[:, :3], w)
    coeff = np.linalg.solve(
        features.T @ features + 0.01 * np.eye(features.shape[1]), features.T @ z[:, 3:]
    )
    model = {
        "w": w.tolist(),
        "v": coeff.tolist(),
        "seed": seed,
        "arm": name,
        "episodes": list(map(int, idx)),
    }
    data = (json.dumps(model) + "\n").encode()
    (folder / f"{name}-{seed}.json").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    sim = MuJoCo(240)
    results = []
    for start in layouts():
        r = rollout(start, name, (w, coeff), 240, sim)
        results.append(dict(arm=name, seed=seed, fit_id=digest, **start, **r))
    print(name, seed, sum(r["hit"] for r in results), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Use Python without -O.")
    dest = args.folder
    dest.mkdir(parents=True, exist_ok=False)
    train = layouts(84019, 640)
    assert not set(tuple(z.values())[1:] for z in train) & set(
        tuple(z.values())[1:] for z in layouts()
    )
    with ProcessPoolExecutor(args.jobs) as pool:
        demos = [
            e
            for group in pool.map(
                demonstrate, [train[i : i + 80] for i in range(0, 640, 80)]
            )
            for e in group
        ]
        summary = [d for d, _ in demos]
        write(dest / "demonstrations.csv", summary)
        X = np.array([x for _, x in demos])
        print("Demonstrations complete.", flush=True)
        top = np.argsort([r["final_distance"] for r in summary], kind="stable")[:160]
        close = np.argsort([r["goal_distance"] for r in summary], kind="stable")[:160]
        jobs = []
        for seed in SEEDS:
            rnd = np.random.default_rng(42000 + seed).choice(640, 160, replace=False)
            jobs.extend(
                (a, seed, dest, idx, X)
                for a, idx in zip(
                    ARMS,
                    [
                        np.arange(640),
                        top,
                        rnd,
                        close,
                        match_distance(summary, top, seed),
                    ],
                )
            )
        write(dest / "outcomes.csv", [r for rows in pool.map(test, jobs) for r in rows])
