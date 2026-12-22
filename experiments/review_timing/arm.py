"""Pin and join the published RoboJev SO-101 panel to original ArmNet front views."""

import hashlib
import json
import time
import urllib.request
from collections import Counter
from concurrent import futures
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache" / "arm"
SOURCE = ROOT / "arm_source.json"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def get(name, spec):
    p = CACHE / name
    if not p.exists():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(spec["url"], timeout=45) as r:
                    b = r.read()
                if digest(b) != spec["sha256"]:
                    raise ValueError("source changed " + name)
                p.write_bytes(b)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    if digest(p.read_bytes()) != spec["sha256"]:
        raise ValueError("bad local bytes " + name)
    return p


def train_selection(a, labels):
    # All held-out front views, additional calibration from entirely different recordings.
    shots = [x for x in a if x["suite"] == "so101"]
    assert len(shots) == 268
    test = {r["id"]: r for r in shots}
    assert len(test) == len(shots)
    rows = []
    for r in labels:
        if "/teleoperated/" in r["frames"] or not r["frames"].endswith("_front.mp4"):
            continue
        key = r["id"].removeprefix("armnetbench/").removesuffix("/front")
        task, policy, session, ep = key.split("/")
        if r["quality_label"] not in ["successful", "failure"]:
            continue
        y = int(r["quality_label"] == "successful")
        assert r["frames"] == f"videos/{task}/{policy}/{session}_{ep}_front.mp4"
        if key in test:
            x = test[key]
            assert (
                x["scored"]
                and x["group"] == task
                and x["episode"] == ep
                and int(x["label"] == "success") == y
            )
        rows.append(
            dict(
                key=key,
                task=task,
                policy=policy,
                session=session,
                y=y,
                path=r["frames"],
            )
        )
    out = [dict(r, split="test") for r in rows if r["key"] in test]
    assert len(out) == len(test)
    seen = {(r["task"], r["session"]) for r in out}
    for t in sorted({r["task"] for r in out}):
        groups = [
            [
                r
                for r in rows
                if (t, r["session"]) not in seen and r["task"] == t and r["y"] == y
            ]
            for y in [0, 1]
        ]
        if min(map(len, groups)) < 6:
            continue
        for group in groups:
            group.sort(key=lambda r: digest(("nb22|" + r["key"]).encode()))
            out.extend(dict(r, split="ref") for r in group[:6])
    out.sort(key=lambda r: r["key"])
    return out


def decode(args):
    idx, r, source = args
    p = get(f"{idx}.mp4", source)
    with av.open(str(p)) as c:
        s = c.streams.video[0]
        s.thread_count = 1
        n = s.frames
        assert n >= 3
        pick = {0, n // 2, n - 1}
        images = []
        stamps = []
        for j, frame in enumerate(c.decode(s)):
            if j in pick:
                images.append(frame.to_ndarray(format="rgb24"))
                stamps.append(float(frame.time))
        if j + 1 != n or len(images) != 3 or stamps[2] <= stamps[1]:
            raise ValueError(idx)
        imgs = np.stack(images)
        np.save(CACHE / f"{idx}.npy", imgs)
        return dict(
            r,
            idx=idx,
            n=n,
            pts=stamps,
            shape=list(imgs.shape),
            hashes=[digest(i.tobytes()) for i in images],
        )


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    docs = json.loads(SOURCE.read_text())
    bench = [
        json.loads(x) for x in get("eval.jsonl", docs["eval"]).read_text().splitlines()
    ]
    meta = pq.read_table(
        get("arm.parquet", docs["arm"]),
        columns=["id", "frames", "quality_label", "task"],
    ).to_pylist()
    samples = train_selection(bench, meta)
    assert set(docs["media"]) == {s["path"] for s in samples}
    print(Counter((s["split"], s["task"]) for s in samples), flush=True)
    tasks = [(idx, r, docs["media"][r["path"]]) for idx, r in enumerate(samples)]
    with futures.ThreadPoolExecutor(8) as pool:
        out = []
        for r in pool.map(decode, tasks):
            out.append(r)
            if len(out) % 40 == 0:
                print(len(out), r["shape"], flush=True)
    (CACHE / "panel.json").write_text(json.dumps(out, indent=1) + "\n")
    print("panel", len(out))


if __name__ == "__main__":
    main()
