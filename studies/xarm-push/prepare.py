"""Verify both current image releases and the earlier uneven duplication, then extract policy inputs."""

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import cv2
import duckdb
import numpy as np

from features import Tracker


def fetch(path, url, digest):
    if not path.exists():
        with urllib.request.urlopen(url, timeout=180) as response:
            data = response.read(130_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(url)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(path)


def files():
    Path("data").mkdir(exist_ok=True)
    manifest = json.loads(Path("manifest.json").read_text())
    for f in manifest["files"]:
        path = Path("data") / f["local"]
        fetch(path, f["url"], f["sha256"])
    pin = manifest["sim"]
    fetch(Path("pin.zip"), pin["url"], pin["sha256"])
    with zipfile.ZipFile("pin.zip") as z:
        for member in z.namelist():
            rel = Path(*Path(member).parts[1:])
            if not str(rel).startswith(
                "benchmarks/simxarm/simxarm/task/assets/"
            ) or member.endswith("/"):
                continue
            if ".." in rel.parts:
                raise ValueError(member)
            p = Path("fowm-main") / rel
            p.parent.mkdir(exist_ok=True, parents=True)
            if p.exists():
                assert p.read_bytes() == z.read(member)
            else:
                p.write_bytes(z.read(member))


def main():
    files()
    con = duckdb.connect(config={"threads": 2})
    p = "data/lerobot_xarm_push_medium_replay_image_file-000.parquet"
    tbl = con.execute(
        """SELECT episode_index AS ep,frame_index as fr, "observation.state" as s,action as a,"next.reward" as r,"observation.image".bytes as im FROM read_parquet(?) order by 1,2""",
        [p],
    ).fetchnumpy()
    assert np.array_equal(tbl["ep"], np.arange(20000) // 25)
    assert np.array_equal(tbl["fr"], np.arange(20000) % 25)
    actions = np.stack(tbl["a"]).reshape(800, 25, 3)
    states = np.stack(tbl["s"]).reshape(800, 25, 4)
    returns = tbl["r"].reshape(800, 25).sum(axis=1)
    assert len(np.unique(np.concatenate([states, actions], axis=2), axis=0)) == 800
    h = con.execute(
        """SELECT episode_index AS ep,frame_index as fr,"observation.state" as s,action as a,"next.reward" as r,sha256("observation.image".bytes) as imhash FROM read_parquet(?) order by 1,2""",
        [[f"data/pre_file-{k:03}.parquet" for k in range(4)]],
    ).fetchnumpy()
    ind = h["ep"] * 25 + h["fr"]
    counts = np.bincount(ind).reshape(800, 25)
    assert np.all(counts[:213] == 1) and np.all(counts[213:] == 2)
    for k in ["s", "a", "r"]:
        assert np.array_equal(np.stack(h[k]), np.stack(tbl[k])[ind])
    assert np.array_equal(
        np.array([hashlib.sha256(b).hexdigest() for b in tbl["im"]])[ind], h["imhash"]
    )
    x = []
    miss = []
    for i, by in enumerate(tbl["im"]):
        if i % 25 == 0:
            tr = Tracker()
        im = cv2.imdecode(np.frombuffer(by, dtype="u1"), cv2.IMREAD_COLOR)[:, :, ::-1]
        s = states[i // 25, i % 25].astype(float)
        x.append(tr.extract(s, im, i % 25))
        if i % 25 == 24:
            miss.append(tr.misses)
    x = np.array(x).reshape(800, 25, -1)
    print(
        x.shape,
        np.sum(miss, axis=0),
        returns.mean(),
        returns[:213].mean(),
        returns[213:].mean(),
        np.median(x[:, 0], axis=0),
    )
    np.savez(
        "features.npz",
        x=x,
        y=actions.astype(float),
        ret=returns,
        reps=counts[:, 0],
        missing=miss,
    )


if __name__ == "__main__":
    main()
