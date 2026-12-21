"""All labels are file keys. No physical camera identity is inferred."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import av
import numpy as np

from alignment import ranges, rows
from build import VIEWS, LeRobotDataset
from merge import validate


def h(rgb):
    return hashlib.sha256(rgb.tobytes()).digest()


def get(path, backend):
    return LeRobotDataset(
        "audit/" + path.name,
        root=path,
        video_backend=backend,
        tolerance_s=1e-4,
        return_uint8=True,
    )


def audit(p, b, chosen, ref, command):
    ds = get(p, b)
    r = dict(
        n=len(ds),
        tested=ranges(chosen),
        errors={},
        views={k: dict(equal=0, different={}, unlocated=[]) for k in VIEWS},
    )
    positions = {k: defaultdict(list) for k in VIEWS}
    for i, x in ref.items():
        for k in VIEWS:
            positions[k][x[k]].append(i)
    errs = defaultdict(list)
    for i in sorted(chosen):
        try:
            row = ds[i]
        except Exception as e:
            errs[type(e).__name__].append(i)
            continue
        assert row["index"].item() == i and np.array_equal(
            row["action"].numpy(), command[i]
        )
        for k in VIEWS:
            out = r["views"][k]
            obs = h(row[k].permute(1, 2, 0).numpy())
            if obs == ref[i][k]:
                out["equal"] += 1
            elif len(hits := positions[k].get(obs, [])) == 1:
                out["different"][str(i)] = hits[0]
            else:
                out["unlocated"].append(i)
    r["errors"] = {e: ranges(ids) for e, ids in errs.items()}
    return r


def source(work, backend):
    p = work / "raw"
    actions = {
        x["index"]: np.array(x["action"], dtype="float32")
        for x in rows(p, "data", ["action", "index"])
    }
    episodes = list(rows(p, "meta/episodes", None))
    where = {}
    for ix in (17, 18, 35, 36, 41, 42):
        e = episodes[ix]
        for k in VIEWS:
            start = round(e["videos/" + k + "/from_timestamp"] * 10)
            for i in range(e["length"]):
                if ix in (17, 35, 41) or i in (0, 1, e["length"] - 1):
                    where.setdefault(e["dataset_from_index"] + i, {})[k] = start + i
    ref = defaultdict(dict)
    for k in VIEWS:
        back = {v[k]: i for i, v in where.items()}
        with av.open(str(next((p / "videos" / k).rglob("*.mp4")))) as f:
            s = f.streams.video[0]
            s.thread_count = 1
            for j, x in enumerate(f.decode(s)):
                assert abs(float(x.time) - j / 10) < 1e-6
                if j in back:
                    ref[back[j]][k] = h(x.to_ndarray(format="rgb24"))
    assert len(ref) == len(where)
    return audit(p, backend, where, ref, actions)


def merged(w, d):
    refs = {}
    acts = {}

    def build(name):
        p = w / name
        src = get(p, "torchcodec")
        for i in range(len(src)):
            row = src[i]
            assert row["index"].item() == i
            refs[name, i] = {k: h(row[k].permute(1, 2, 0).numpy()) for k in VIEWS}
            acts[name, i] = row["action"].numpy().copy()
        print("saved references in memory", name, flush=True)

    results = {}
    for label in ["release", "fix5461", "fix5579", "base5461", "base5579", "main"]:
        for k, v in json.loads((d / (label + ".json")).read_text())["merges"].items():
            if not v.get("built") or not k.startswith(("recorded", "same")):
                continue
            ind = []
            for name, n in zip(v["inputs"], v["lengths"], strict=True):
                if (name, 0) not in refs:
                    build(name)
                ind.extend((name, i) for i in range(n))
            n = len(ind)
            cut = v["lengths"][0]
            chosen = (
                list(range(n))
                if (label == "release" and k == "recorded")
                else sorted(
                    set(range(3))
                    | set(range(cut - 3, cut + 4))
                    | set(range(n - 3, n))
                    | set(range(0, n, 40))
                    | {753, 1265, 1777, 2289}
                )
            )
            r = audit(
                w / label / k,
                "torchcodec",
                chosen,
                {i: refs[x] for i, x in enumerate(ind)},
                {i: acts[x] for i, x in enumerate(ind)},
            )
            print(label, k, len(chosen), r["views"][VIEWS[0]]["equal"], flush=True)
            results[label + "/" + k] = r
    return results


if __name__ == "__main__":
    w, d, mode = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
    validate(w / "raw")
    result = merged(w, d) if mode == "joined" else source(w, mode)
    with (d / ("public-" + mode + ".json")).open("x") as f:
        json.dump(result, f, indent=1)
