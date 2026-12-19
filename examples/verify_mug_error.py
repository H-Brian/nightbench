"""Compare held-out action errors on the same mug frames, with and without sibling clips."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import duckdb
    import numpy as np
    from verify_continuity import fetch
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing {exc.name}. Run python -m pip install . from the project root."
    ) from exc


def load(root):
    data, cuts = fetch(root, "10.parquet"), fetch(root, "10.map")
    with cuts.open(encoding="utf-8-sig") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["sub_episode"]))
    with duckdb.connect() as db:
        raw = db.execute(
            'SELECT episode_index, frame_index, task_index, "observation.state", action '
            "FROM read_parquet(?) ORDER BY episode_index, frame_index",
            [str(data)],
        ).fetchnumpy()
    episode, frame, task = (
        raw[k] for k in ("episode_index", "frame_index", "task_index")
    )
    x, y = (np.stack(raw[k]).astype(float) for k in ("observation.state", "action"))
    source, start, end, holds = (
        np.array([int(r[k]) for r in rows])
        for k in ("source_episode", "source_start", "source_end", "hold_frames")
    )
    assert np.array_equal(np.bincount(episode), end - start + holds)
    assert np.array_equal(np.unique(np.c_[episode, task], axis=0)[:, 0], np.arange(300))
    assert len(np.unique(np.c_[source[episode], task], axis=0)) == 300
    source = source[episode]
    length = (end - start)[episode]
    # Remove all appended holds, then every appearance of shared source frames.
    keep = frame < length
    idx = np.flatnonzero(keep)
    key = np.c_[source[idx], start[episode[idx]] + frame[idx]]
    _, ids, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    keep[idx] &= counts[ids.ravel()] == 1
    # Also remove states occurring in different clips, even at distinct source times.
    idx = np.flatnonzero(keep)
    ids = np.unique(x[idx], axis=0, return_inverse=True)[1].ravel()
    clips = np.unique(np.c_[ids, episode[idx]], axis=0)
    keep[idx] &= np.bincount(clips[:, 0])[ids] == 1
    edge = np.minimum(frame, length - 1 - frame)
    return x[keep], (y - x)[keep], source[keep], task[keep], edge[keep]


def predict_errors(x, delta, train, test):
    # Predict command minus current joint position. Fit scales on training rows only.
    loc, scale = x[train].mean(0), x[train].std(0)
    a, b = ((x[i] - loc) / scale for i in (train, test))
    mu = delta[train].mean(0)
    w = np.linalg.solve(a.T @ a + 100 * np.eye(a.shape[1]), a.T @ (delta[train] - mu))
    ridge = mu + b @ w
    # Squared distances up to an additive constant for each query.
    norm = (a * a).sum(1)
    nearest = []
    for i in range(0, len(b), 128):
        distance = norm - 2 * np.einsum("ij,kj->ik", b[i : i + 128], a)
        nearest.append(distance.round(10).argmin(1))
    nn = delta[train[np.concatenate(nearest)]]
    return np.array([np.abs(pred - delta[test]).mean(1) for pred in (ridge, nn)])


def compare(x, delta, source, task, seed):
    # Divide 50 recordings into two sets. Pair recordings across the two sets.
    pairs = np.random.default_rng(seed).permutation(np.unique(source)).reshape(-1, 2)
    clips = {
        (s, t): np.flatnonzero((source == s) & (task == t))
        for s in np.unique(source)
        for t in range(6)
    }
    assert len(clips) == 300 and all(len(v) for v in clips.values())
    errors = np.full((2, 2, len(x)), np.nan)
    sizes = []
    for turn in range(6):
        train = [[], []]
        test = []
        for i, pair in enumerate(pairs):
            for t in range(6):
                a, b = (clips[s, t] for s in pair)
                if t == (turn + i) % 6:
                    test.extend((a, b))
                else:
                    # Equalize the training row count for each pair and subtask.
                    n = min(len(a), len(b))
                    for side, rows in enumerate((a, b)):
                        train[side].append(
                            rows[((2 * np.arange(n) + 1) * len(rows)) // (2 * n)]
                        )
        train = [np.concatenate(v) for v in train]
        test = np.concatenate(test)
        assert np.array_equal(np.bincount(task[train[0]]), np.bincount(task[train[1]]))
        sizes.append(len(train[0]))
        for side, tr in enumerate(train):
            assert not np.intersect1d(tr, test).size
            assert set(source[tr]) == set(pairs[:, side])
            seen = np.isin(source[test], pairs[:, side])
            loss = predict_errors(x, delta, tr, test)
            for j, mask in enumerate((seen, ~seen)):
                assert np.isnan(errors[j][:, test[mask]]).all()
                errors[j][:, test[mask]] = loss[:, mask]
    assert np.isfinite(errors).all()
    return errors, sizes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        help="Reuse pinned files from this folder (default: temporary)",
    )
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        root = args.cache or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        x, delta, source, task, edge = load(root)
    print(
        "seed,model,subset,n_test,min_train,max_train,sibling_mae,unseen_mae,lower_pct"
    )
    for seed in (101, 202, 303):
        errors, sizes = compare(x, delta, source, task, seed)
        for k, model in enumerate(("ridge", "nearest")):
            for label, mask in (
                ("all", edge >= 0),
                ("edge", edge < 30),
                ("interior", edge >= 30),
            ):
                sibling, unseen = errors[:, k, mask].mean(axis=1)
                print(
                    f"{seed},{model},{label},{mask.sum()},{min(sizes)},{max(sizes)},"
                    f"{sibling:.6f},{unseen:.6f},{100 * (1 - sibling / unseen):.3f}"
                )


if __name__ == "__main__":
    main()
