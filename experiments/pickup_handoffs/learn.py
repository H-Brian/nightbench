"""Offline demo selection. No reward, success or post-start cube positions."""

from pathlib import Path
import numpy as np
import duckdb
import hashlib

SQL = """SELECT episode_index AS ep, frame_index AS f, action AS a, "observation.state" AS s,
list_slice("observation.environment_state", 13, 15) AS hand,
CASE WHEN frame_index=0 THEN list_slice("observation.environment_state",22,23) END AS xy
FROM read_parquet(?) ORDER BY ep,f"""
BASE = 0.0388353


def polar(xy):
    x, y = xy
    return np.hypot(x - BASE, y), np.arctan2(y, x - BASE)


def demos(path="original.parquet"):
    raw = duckdb.connect(config={"threads": 1}).execute(SQL, [path]).fetchnumpy()
    for i in range(50):
        ix = raw["ep"] == i
        a = np.stack(raw["a"][ix]).astype(float)
        ee = np.stack(raw["hand"][ix]).astype(float)
        xy = raw["xy"][ix][0].astype(float)
        assert np.array_equal(raw["f"][ix], np.arange(len(a)))
        r, ang = polar(xy)
        # Anchor all movements to the last closing command.
        cl = np.flatnonzero((a[:-1, -1] >= 20) & (a[1:, -1] < 20)) + 1
        c = cl[-1] if len(cl) else len(a) - 65
        yield dict(
            ep=i,
            s=np.stack(raw["s"][ix]).astype(float),
            a=a,
            hand=ee,
            xy=xy,
            r=r,
            ang=ang,
            c=c,
            cl=cl,
        )


def select(d, plan):
    vals = []
    for t in d:
        c = t["c"]
        s, a = t["s"], t["a"]
        offset = np.linalg.norm(
            t["hand"][c - 4 : c + 1] - np.r_[t["xy"], 0.0125], axis=1
        )
        gap = s[-15:, 5] - a[-15:, 5]
        held = (a[-15:, 5] <= 1.5) & (gap >= 2)
        vals.append(
            dict(
                id=t["ep"],
                n=len(a),
                radius_m=t["r"],
                center_m=offset.mean(),
                grip_frames=int(held.sum()),
                median_gap=float(np.median(gap)),
                smoothness=float(np.abs(np.diff(s, n=2, axis=0)).mean()),
            )
        )
    ids = list(range(len(d)))
    bands = [
        list(map(int, ar))
        for ar in np.array_split(sorted(ids, key=lambda i: d[i]["r"]), plan["bands"])
    ]
    k = plan["n"]
    key = lambda i: vals[i]["center_m"]
    groups = {
        "all": ids,
        "center_bands": sorted(i for b in bands for i in sorted(b, key=key)[:2]),
        "center": sorted(sorted(ids, key=key)[:k]),
        "shortest": sorted(sorted(ids, key=lambda i: vals[i]["n"])[:k]),
        "smoothest": sorted(sorted(ids, key=lambda i: vals[i]["smoothness"])[:k]),
        "grip": sorted(
            sorted(
                ids, key=lambda i: (-vals[i]["grip_frames"], -vals[i]["median_gap"])
            )[:k]
        ),
    }
    rng = np.random.default_rng(plan["seed"])
    for j in range(plan["draws"]):
        groups[f"random{j:02d}"] = sorted(map(int, rng.choice(ids, k, replace=False)))
        groups[f"bands{j:02d}"] = sorted(
            int(i) for b in bands for i in rng.choice(b, 2, replace=False)
        )
    return dict(groups=groups, bands=bands, metrics=vals)
