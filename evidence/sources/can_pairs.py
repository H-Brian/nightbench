"""Recount inferred starting-scene pairs in a local copy of the Can Paired file."""
import hashlib
import json
from pathlib import Path
import sys
import h5py
import numpy as np

URL = "https://downloads.cs.stanford.edu/downloads/rt_benchmark/can/paired/low_dim_v141.hdf5"
SHA = "8ce694cf6f7439b2c726779108dfbf1c613050705818dcaaf50531fb072614cb"


def check(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Expected Can Paired, low_dim_v141, with the documented SHA-256.")
    with h5py.File(path, "r") as f:
        groups = [f[f"data/demo_{i}"] for i in range(len(f["data"]))]
        states = np.stack([g["states"][0] for g in groups])
        won = np.array([g["rewards"][:].sum() > 0 for g in groups])
        train, valid = [{v.decode() for v in f["mask"][s][:]} for s in ("train", "valid")]
        assert not train & valid and train | valid == set(f["data"])
        assert states.shape == (200, 71) and np.isfinite(states).all()
        assert np.all(won[::2] != won[1::2])
    # Adjacent IDs are a candidate reference. Check every possible pair of starts.
    i, j = np.triu_indices(len(states), k=1)
    dist = np.abs(states[i] - states[j]).max(axis=1)
    paired = (i // 2 == j // 2)
    report = dict(source=URL, sha256=SHA, episodes=len(states), train=len(train), valid=len(valid),
                  pairs=int(paired.sum()), pairs_with_opposite_outcomes=int((won[::2] != won[1::2]).sum()),
                  cross_split=sum((f"demo_{k}" in train) != (f"demo_{k+1}" in train) for k in range(0, 200, 2)),
                  largest_paired_distance=float(dist[paired].max()), smallest_other_distance=float(dist[~paired].min()),
                  all_candidate_pairs=len(i), thresholds=[])
    for tol in (0, 1e-12):
        report["thresholds"].append(dict(absolute_tolerance=tol,
            matched_pairs=int((paired & (dist <= tol)).sum()), other_links=int((~paired & (dist <= tol)).sum())))
    return report


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
