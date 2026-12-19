"""Recreate the paired SO-101 normalization experiment."""

import os

for v in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[v] = "1"
import argparse
import csv
import hashlib
import json
from pathlib import Path
import urllib.request
import duckdb
import numpy as np
from learn import predict

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
X = "observation.state"
Y = "action"


def load_data(name, base, download):
    meta = SOURCES[name]
    p = base / name
    for fn, digest in meta["files"].items():
        f = p / fn
        if not f.exists() and download:
            f.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/{fn}"
            with urllib.request.urlopen(url, timeout=120) as response:
                body = response.read()
            if hashlib.sha256(body).hexdigest() != digest:
                raise ValueError(f"Unexpected digest from {url}")
            f.write_bytes(body)
        if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong source bytes in {f}")
    with duckdb.connect(config={"threads": 1}) as conn:
        frame = conn.execute(
            'select episode_index,frame_index,"observation.state",action from read_parquet(?) order by 1,2',
            [str(p / "data/chunk-000/file-000.parquet")],
        ).fetchnumpy()
    info = json.loads((p / "meta/info.json").read_text())
    stats = json.loads((p / "meta/stats.json").read_text())
    assert info["features"][X]["names"] == info["features"][Y]["names"]
    episodes = frame["episode_index"]
    frames = frame["frame_index"]
    assert len(episodes) == meta["total_frames"] and np.array_equal(
        np.unique(episodes), np.arange(meta["total_episodes"])
    )
    cols = [np.stack(frame[c]).astype(np.float64) for c in [X, Y]]
    both = np.concatenate(cols, axis=1)
    assert both.shape == (len(episodes), 12) and np.isfinite(both).all()
    keys = set()
    for block in np.split(
        np.arange(len(episodes)), np.flatnonzero(np.diff(episodes)) + 1
    ):
        assert np.array_equal(frames[block], np.arange(len(block)))
        keys.add(hashlib.sha256(both[block].tobytes()).digest())
    assert len(keys) == meta["total_episodes"]
    for values, key in zip(cols, [X, Y]):
        assert np.allclose(values.min(0), stats[key]["min"], rtol=1e-6, atol=1e-6)
        assert np.allclose(values.max(0), stats[key]["max"], rtol=1e-6, atol=1e-6)
    return episodes, both


def transform(data, kind):
    if kind == "minmax":
        lo, hi = data.min(0), data.max(0)
        center = (hi + lo) * 0.5
        span = (hi - lo) * 0.5
    else:
        center = data.mean(0)
        span = data.std(0)
    assert (span > 0).all()
    return center, span


def score(groups, pred, y):
    val = np.abs(pred - y).mean(axis=1)
    assert np.isfinite(val).all()
    return np.bincount(groups, weights=val) / np.bincount(groups)


def run(name, episodes, raw, results, checks):
    for fold in [4, 0, 1, 2, 3]:
        held = np.array_split(np.unique(episodes), 5)[fold]
        mask = np.isin(episodes, held)
        train = raw[~mask]
        test = raw[mask]
        idx = episodes[mask] - held.min()
        copy = score(idx, test[:, :6], test[:, 6:])
        lo, hi = raw.min(0), raw.max(0)
        l, h = train.min(0), train.max(0)
        chg = ~(
            np.isclose(l, lo, atol=1e-6, rtol=1e-6)
            & np.isclose(h, hi, atol=1e-6, rtol=1e-6)
        )
        ratio = (h - l) / (hi - lo)
        for kind in ["minmax", "zscore"]:
            fits = []
            predictions = []
            for subset in (train, raw):
                center, span = transform(subset, kind)
                tr = (train - center) / span
                tx = (test[:, :6] - center[:6]) / span[:6]
                reg = np.c_[np.ones(len(tr)), tr[:, :6]]
                beta, _, rank, _ = np.linalg.lstsq(reg, tr[:, 6:], rcond=None)
                assert rank == 7
                predictions.append(
                    (np.c_[np.ones(len(tx)), tx] @ beta) * span[6:] + center[6:]
                )
                fits.append((tr, tx, center, span))
            diff = np.max(np.abs(predictions[0] - predictions[1]))
            ols = score(idx, predictions[0], test[:, 6:])
            checks.writerow(
                [
                    name,
                    fold,
                    kind,
                    len(train),
                    len(test),
                    len(held),
                    chg[:6].sum(),
                    chg[6:].sum(),
                    ratio[:6].min(),
                    ratio[6:].min(),
                    copy.mean(),
                    ols.mean(),
                    diff,
                ]
            )
            group = []
            for seed in range(31, 36):
                scores = []
                for tr, tx, center, span in fits:
                    pred = (
                        predict(tr[:, :6], tr[:, 6:], tx, seed) * span[6:] + center[6:]
                    )
                    scores.append(score(idx, pred, test[:, 6:]))
                for ep, a, b in zip(held, *scores):
                    results.writerow([name, fold, kind, seed, ep, a, b])
                group.append([s.mean() for s in scores])
            print(
                name,
                fold,
                kind,
                "MAEs",
                np.mean(group, axis=0),
                "copy",
                copy.mean(),
                "ols",
                ols.mean(),
                "invariant",
                diff,
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing files from the four pinned datasets",
    )
    p.add_argument("--inputs", type=Path, default=Path("inputs"))
    p.add_argument("--out", type=Path, default=Path("rebuild"))
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("Enable assertions")
    args.out.mkdir(exist_ok=False, parents=True)
    with (
        (args.out / "errors.csv").open("w", newline="") as y,
        (args.out / "checks.csv").open("w", newline="") as z,
    ):
        results = csv.writer(y, lineterminator="\n")
        checks = csv.writer(z, lineterminator="\n")
        results.writerow(
            ["dataset", "fold", "scale", "seed", "episode", "mae_train", "mae_full"]
        )
        checks.writerow(
            [
                "dataset",
                "fold",
                "scale",
                "train_frames",
                "test_frames",
                "test_episodes",
                "state_ranges_extended",
                "action_ranges_extended",
                "narrowest_state_ratio",
                "narrowest_action_ratio",
                "copy_mae",
                "ols_mae",
                "max_ols_prediction_change",
            ]
        )
        for name in SOURCES:
            episodes, raw = load_data(name, args.inputs, args.download)
            run(name, episodes, raw, results, checks)
            y.flush()
            z.flush()


if __name__ == "__main__":
    main()
