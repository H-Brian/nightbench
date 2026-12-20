"""Paired comparisons. A fit and a starting layout are each resampling units."""

import csv
import json
from pathlib import Path

import numpy as np

from train import CONDITIONS, SEEDS, split


def stats(d):
    return {
        "avg": float(d.mean()),
        "central_95_percent_of_starts": [
            float(x) for x in np.quantile(d, [0.025, 0.975])
        ],
    }


def effect(d, wr, wc):
    resampled = np.sum((wr @ d) * wc, axis=1)
    return {
        "delta": float(d.mean()),
        "ci95": np.quantile(resampled, [0.025, 0.975]).tolist(),
        "by_fit": d.mean(axis=1).tolist(),
    }


def counts(data):
    return [int(x) for x in np.sum(data, axis=1)]


def analyze():
    metrics = [json.loads(Path(f"fits/metrics-{i}.json").read_text()) for i in SEEDS]
    out = {}
    for seed, metric in zip(SEEDS, metrics):
        metric.update(json.loads(Path(f"fits/order-{seed}.json").read_text()))
        metric["random_quarter"] = json.loads(
            Path(f"fits/control-{seed}.json").read_text()
        )
        b, a, c, u = split(seed)
        assert len(set(b) | set(a) | set(c) | set(u)) == 800
        assert len(set(np.r_[b, a]) & set(np.r_[a, u])) == 132
        assert len(set(np.r_[b, a]) & set(np.r_[c, u])) == 0
        with np.load(f"fits/errors-{seed}.npz") as e:
            clean = np.mean([e["once"][np.r_[c, u]], e["swapped"][np.r_[a, u]]])
            leaky = np.mean([e["once"][np.r_[a, u]], e["swapped"][np.r_[c, u]]])
            assert clean == metric["exam"]["clean"] and leaky == metric["exam"]["leaky"]
    exam = np.array([[f["exam"][n] for n in ["clean", "leaky"]] for f in metrics])
    out["offline_exam"] = {
        "independent_mae": exam[:, 0].mean(),
        "copied_mae": exam[:, 1].mean(),
        "pct_lower": 100 * (1 - exam[:, 1].mean() / exam[:, 0].mean()),
        "pct_lower_by_pair": (100 * (1 - exam[:, 1] / exam[:, 0])).tolist(),
    }
    a = {}
    out["second_half_in_top_per_fit"] = [m["top_second_half"] for m in metrics]
    names = CONDITIONS + ["random_quarter", "last_160", "block_random"]
    for name in names:
        block = []
        for seed in SEEDS:
            p = Path(f"trials/{name}-{seed}.csv")
            with p.open() as stream:
                rows = list(csv.DictReader(stream))
            assert [int(r["start"]) for r in rows] == list(range(10100, 10200))
            block.append(rows)
        a[name] = {
            k: np.array([[float(r[k]) for r in rows] for rows in block])
            for k in block[0][0]
        }
    rng = np.random.default_rng(200792)

    def weights(n):
        return rng.multinomial(n, np.ones(n) / n, size=30000) / n

    wr = weights(len(SEEDS))
    wc = weights(100)
    base = a["once"]
    out["sim"] = {}
    order = np.argsort(base["initial_m"][0])
    for name, d in a.items():
        for key in (
            "initial_m",
            "grip_x",
            "grip_y",
            "grip_z",
            "knuckle",
            "start_goal_err_m",
            "start_block_err_m",
        ):
            assert np.allclose(d[key], base[key][0], atol=1e-12, rtol=0, equal_nan=True)
        assert np.array_equal(d["success"], d["best_m"] <= 0.05)
        assert np.array_equal(d["end_success"], d["end_m"] <= 0.05)
        assert np.all(d["best_m"] <= d["end_m"])
        win, ref = d["success"], base["success"]
        res = {
            "attempts": int(win.size),
            "hits": int(win.sum()),
            "rate_pct": 100 * win.mean(),
            "hits_by_fit": counts(win),
            "near_half_hits_of_400": int(win[:, order[:50]].sum()),
            "far_half_hits_of_400": int(win[:, order[50:]].sum()),
            "end_hits": int(d["end_success"].sum()),
            "end_rate_pct": 100 * d["end_success"].mean(),
            "mean_best_cm": 100 * d["best_m"].mean(),
            "mean_end_cm": 100 * d["end_m"].mean(),
            "mean_return": d["return"].mean(),
            "offline_mae": np.mean([f[name]["unseen_mae"] for f in metrics]),
            "entries_per_fit": [f[name]["entries"] for f in metrics],
            "missing_cube_frames": int(d["miss_block"].sum()),
        }
        if name != "once":
            res.update(
                gains=int((win > ref).sum()),
                losses=int((win < ref).sum()),
                hit_diff_pp=effect((win - ref) * 100, wr, wc),
                end_diff_pp=effect(
                    (d["end_success"] - base["end_success"]) * 100, wr, wc
                ),
                final_cm_diff=effect(100 * (d["end_m"] - base["end_m"]), wr, wc),
            )
        out["sim"][name] = res
    out["top_vs_random_pp"] = effect(
        100 * (a["top_quarter"]["success"] - a["random_quarter"]["success"]), wr, wc
    )
    out["top_vs_random_end_pp"] = effect(
        100 * (a["top_quarter"]["end_success"] - a["random_quarter"]["end_success"]),
        wr,
        wc,
    )
    for name in ("last_160", "block_random"):
        out[f"top_vs_{name}_pp"] = effect(
            100 * (a["top_quarter"]["success"] - a[name]["success"]), wr, wc
        )
        out["sim"][name]["top_overlap"] = [m[name]["top_overlap"] for m in metrics]
    out["layout_checks"] = {
        "median_initial_cm": 100 * np.median(base["initial_m"][0]),
        "initial_cm": stats(100 * base["initial_m"][0]),
        "initial_within_goal": int(np.sum(base["initial_m"][0] <= 0.05)),
        "start_cube_median_cm": np.nanmedian(base["start_block_err_m"][0]) * 100,
        "start_goal_median_cm": np.nanmedian(base["start_goal_err_m"][0]) * 100,
    }
    dest = Path("rerun")
    dest.mkdir(exist_ok=True)
    with (dest / "outcomes.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        cols = [(n, k) for n in names for k in ["success", "end_success"]]
        writer.writerow(["fit", "layout"] + [f"{n}_{k}" for n, k in cols])
        for i, seed in enumerate(SEEDS):
            for j in range(100):
                writer.writerow(
                    [seed, 10100 + j] + [int(a[n][k][i, j]) for n, k in cols]
                )
    (dest / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    analyze()
