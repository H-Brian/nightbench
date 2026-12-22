"""Exploratory early-switch ablation using the same paired test starts."""

from run import (
    setup,
    rollout,
    valid,
    train,
    digest,
    fit,
    source,
    np,
    json,
    Path,
    argparse,
    ProcessPoolExecutor,
)


def extra(task):
    path, dest = task
    e, bank, other = setup()
    b = json.loads(path.read_text())
    first = fit(bank, b["teacher_ids"])
    base = {(r["seed"], r["method"]): r for r in b["train"] if r["switch"] == 96}
    seeds = sorted({s for s, _ in base})
    selected = np.array([base[s, "keep"]["selected"] for s in seeds])
    placebo = np.isin(seeds, b["placebo_seeds"])
    recordings = []
    controls = []
    for i, s in enumerate(seeds):
        demo = rollout(
            e,
            s,
            first,
            teacher=True,
            other=other if selected[i] else None,
            cut=96 if selected[i] else 999,
        )
        sham = rollout(e, s, first, teacher=True) if selected[i] else demo
        for label, r in [("keep", demo), ("sham", sham)]:
            assert r[0]["command_digest"] == base[s, label]["command_digest"]
            assert r[0]["hits"] == base[s, label]["hits"]
        recordings.append(demo)
        controls.append(sham)
    x = np.stack([r[1] for r in recordings])
    y = np.stack([r[2] for r in recordings])
    allowed = valid(selected, placebo, 96, "keep")
    old = train(x, y, allowed)
    assert (
        digest(old)
        == next(
            r for r in b["coverage"] if r["switch"] == 96 and r["method"] == "keep"
        )["model_digest"]
    )
    all_rows = np.ones_like(allowed)
    equal = all_rows.copy()
    equal[placebo, 3] = False
    models = {"restore": train(x, y, all_rows), "replace": train(x, y, equal)}
    # Keep the first three heads exactly as in early keep and replace only the last fit.
    last = train(
        np.stack([r[1] for r in controls]), np.stack([r[2] for r in controls]), all_rows
    )[126]
    models["original"] = {**old, 126: last}
    rows = []
    for label, m in models.items():
        assert digest({**m, 126: old[126]}) == digest(old)
        for row in b["test"]:
            if row["method"] == "keep" and row["switch"] == 96:
                r, _, _ = rollout(e, row["seed"], m)
                assert r["pose"] == row["pose"] and r["hits"][:126] == row["hits"][:126]
                rows.append(dict(r, method=label))
    out = dict(
        block=b["block"], models={k: digest(m) for k, m in models.items()}, test=rows
    )
    (dest / path.name).write_text(
        json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n"
    )
    return b["block"]


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Use ordinary Python without -O")
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("out"))
    p.add_argument("--out", type=Path, default=Path("extra"))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    source()
    a.out.mkdir(exist_ok=True)
    jobs = [(a.input / f"block-{i:02d}.json", a.out) for i in range(16)]
    with ProcessPoolExecutor(a.workers) as pool:
        for b in pool.map(extra, jobs):
            print("Finished block", b, flush=True)
