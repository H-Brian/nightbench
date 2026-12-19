"""Rebuild the no-score choices and score all results offline. Only NumPy is needed."""

from pathlib import Path
import argparse, csv, io, json, hashlib
import numpy as np
from recommend import plan

M = ("before", "gap", "fixed", "random")
B, N = 24, 80
BASE = 0.0388353


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def radius(xy):
    return 100 * np.hypot(xy[..., 0] - BASE, xy[..., 1])


def check_choices():
    c = json.loads(Path("choices.json").read_text())
    xy = np.array(json.loads(Path("archive_xy.json").read_text()))
    assert xy.shape == (50, 2)
    bank = np.load("bank.npy", allow_pickle=False).reshape(B, 600, 4)
    assert np.array_equal(bank[:, :, 0].ravel(), np.arange(210000, 224400))
    assert np.allclose(bank[:, :, 3], radius(bank[:, :, 1:3]), atol=1e-9, rtol=0)
    rng = np.random.default_rng(736211)
    offsets = {}
    for name in ["new", "archive"]:
        err = {"gap": [], "fixed": []}
        assert len(c[name]) == B
        for i, t in enumerate(c[name]):
            if name == "new":
                dist = {int(k): float(r) for k, x, y, r in bank[i] if 16 <= r <= 39.5}
                keys = sorted(dist)
            else:
                dist = dict(enumerate(radius(xy)))
                keys = rng.permutation(50).tolist()
            assert t["before"] == keys[:8] and t["random"] == keys[:12]
            assert set(map(int, t["cm"])) == {k for m in M for k in t[m]}
            for k, r in t["cm"].items():
                assert abs(r - dist[int(k)]) < 1e-9
            for m in ("gap", "fixed"):
                goals = [
                    p["target_cm"]
                    for p in plan([dist[k] for k in keys[:8]], 16, 39.5, 4, m)
                ]
                assert t["targets"][m] == goals
                chosen = keys[:8]
                for x in goals:
                    difference, k = min(
                        (abs(x - dist[k]), k) for k in keys[8:] if k not in chosen
                    )
                    err[m].append(float(difference) * 10)
                    chosen.append(k)
                assert chosen == t[m] and len(set(chosen)) == 12
        offsets[name] = {
            m: dict(
                median_mm=round(float(np.median(e)), 4),
                max_mm=round(max(e), 4),
                mean_mm=round(float(np.mean(e)), 4),
            )
            for m, e in err.items()
        }
    return c, offsets, xy


def score(height, grip):
    assert height.shape == grip.shape and height.ndim == 2 and height.shape[1] == 226
    assert np.isfinite(height).all() and np.isin(grip, [0, 1]).all()
    assert np.all(height[grip == 1] > 0.05)
    y = (height > 0.05) & (grip == 1)
    window = np.lib.stride_tricks.sliding_window_view(y, 10, axis=1).all(axis=2)
    return np.stack([y.any(1), window.any(1), y[:, -1], window[:, -1]], axis=1).astype(
        int
    )


def training(c):
    good = {}
    failures = {m: 0 for m in M}
    points = []
    for i, t in enumerate(c["new"]):
        v = read(Path("results") / f"demo-{i:02d}.npz")
        keys = v["seeds"].tolist()
        assert keys == sorted(map(int, t["cm"]))
        n = len(keys)
        assert v["commands"].shape == (n, 211, 6) and np.isfinite(v["commands"]).all()
        assert v["initial"].shape == (n, 7) and np.isfinite(v["initial"]).all()
        assert v["trace"].shape == (n, 226, 2)
        out = score(v["trace"][:, :, 0], v["trace"][:, :, 1])[:, 0].tolist()
        for k, p, h in zip(keys, v["initial"], out, strict=True):
            assert abs(t["cm"][str(k)] - radius(p)) < 1e-9 and k not in good
            good[k] = h
            points.append(p[:2])
        for m in M:
            failures[m] += sum(
                1 - good[k] for k in (t[m] if m == "before" else t[m][8:])
            )
    return (
        dict(
            demos=len(good),
            failed=len(good) - sum(good.values()),
            failed_by_method=failures,
        ),
        points,
        good,
    )


def compare(a, b, draw):
    d = (a - b).sum(axis=1)
    bs = draw @ d * (100 / (B * N))

    def rnd(x):
        return np.round(x, 6).tolist()

    return dict(
        delta=rnd(100 * d.mean(0) / N),
        interval=rnd(np.quantile(bs, [0.025, 0.975], axis=0).T),
        median=rnd(100 * np.median(d, axis=0) / N),
        wins=(d > 0).sum(0).tolist(),
        ties=(d == 0).sum(0).tolist(),
        losses=(d < 0).sum(0).tolist(),
        gains=((a - b) > 0).sum((0, 1)).tolist(),
        lost=((a - b) < 0).sum((0, 1)).tolist(),
    )


def analyze(phase, c, save_layouts, writer):
    all_y = {m: [] for m in M}
    archive = phase == "archive"
    start = 251000 if archive else 241000
    for i, t in enumerate(c["archive" if archive else "new"]):
        expected_seeds = list(range(start + N * i, start + N * (i + 1)))
        for m in M:
            z = read(Path("results") / f"{phase}-{i:02d}-{m}.npz")
            assert z["seeds"].tolist() == expected_seeds
            assert z["ids"].tolist() == t[m]
            assert float(z["sigma"]) == (0.005 if phase == "noise" else 0.0)
            poses = z["initial"]
            assert poses.shape == (N, 7) and np.isfinite(poses).all()
            if start + i * N not in save_layouts:
                save_layouts[start + i * N] = poses
            else:
                assert np.array_equal(poses, save_layouts[start + i * N])
            y = score(z["height"], z["grip"])
            assert y.shape == (N, 4)
            all_y[m].append(y)
            for s, r, row in zip(expected_seeds, radius(poses), y, strict=True):
                writer.writerow([phase, i + 1, m, s, round(float(r), 5), *row])
    y = {m: np.stack(arr) for m, arr in all_y.items()}
    draw = np.random.default_rng(802711).multinomial(B, np.ones(B) / B, size=20000)
    pairs = {
        f"{a}-{b}": compare(y[a], y[b], draw)
        for a, b in [
            ("gap", "random"),
            ("gap", "before"),
            ("gap", "fixed"),
            ("fixed", "random"),
            ("fixed", "before"),
            ("random", "before"),
        ]
    }
    hits = {m: a.sum((0, 1)).tolist() for m, a in y.items()}
    counts = {m: a.sum(1).tolist() for m, a in y.items()}
    cm = np.concatenate([radius(save_layouts[start + i * N]) for i in range(B)])
    strata = []
    for ix in np.split(np.argsort(cm), 4):
        strata.append(
            dict(
                low=round(float(min(cm[ix])), 4),
                high=round(float(max(cm[ix])), 4),
                hits={m: a.reshape(B * N, 4)[ix].sum(0).tolist() for m, a in y.items()},
            )
        )
    return dict(
        hits=hits,
        blocks=counts,
        pairs=pairs,
        quartiles=strata,
        outside=int(((cm < 16) | (cm > 39.5)).sum()),
    )


def make_report(phases):
    c, offset, old = check_choices()
    demo, pts, good = training(c)
    report = dict(
        starters=B,
        per_starter=N,
        training=demo,
        placement=offset,
        tests=["any", "sustained", "finish", "last10"],
    )
    a = io.StringIO()
    w = csv.writer(a, lineterminator="\n")
    w.writerow(
        [
            "source",
            "starter",
            "plan",
            "sequence",
            "scene_or_episode",
            "target_cm",
            "recorded_cm",
            "teacher_hit",
        ]
    )
    for name, plans in c.items():
        for i, t in enumerate(plans):
            for m in M:
                for j, k in enumerate(t[m] if m == "before" else t[m][8:]):
                    w.writerow(
                        [
                            name,
                            i + 1,
                            m,
                            j + 1,
                            k,
                            t["targets"][m][j] if m in t["targets"] else "",
                            round(t["cm"][str(k)], 6),
                            good[k] if name == "new" else "",
                        ]
                    )
    b = io.StringIO()
    w = csv.writer(b, lineterminator="\n")
    w.writerow(["test", "starter", "plan", "scene", "distance_cm", *report["tests"]])
    layouts = {}
    for phase in phases:
        report[phase] = analyze(phase, c, layouts, w)
    if layouts:
        combined = np.concatenate(
            [np.stack(pts), old] + [q[:, :2] for q in layouts.values()]
        ).astype("f")
        assert len(np.unique(combined, axis=0)) == len(combined)
    return {
        "summary.json": json.dumps(report, indent=1, allow_nan=False) + "\n",
        "collection.csv": a.getvalue(),
        "trials.csv": b.getvalue(),
    }


def check(file):
    for row in Path(file).read_text().splitlines():
        sha, p = row.split("  ", 1)
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != sha:
            raise ValueError("Mismatch in " + p)


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run without Python optimizations")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--write", action="store_true", help="Generate tables in a fresh run"
    )
    args = ap.parse_args()
    check("LOCK")
    if Path("SHA256SUMS").exists():
        check("SHA256SUMS")
    report = make_report(["exact", "archive", "noise"])
    for file, content in report.items():
        p = Path(file)
        if args.write and not p.exists():
            p.write_text(content)
        if p.read_text() != content:
            raise ValueError("Output differs in " + file)
    res = json.loads(report["summary.json"])
    print("Verified all choices, teacher logs, trial scores and paired intervals.")
    for phase in ("exact", "archive", "noise"):
        print(phase, {k: v[0] for k, v in res[phase]["hits"].items()})
