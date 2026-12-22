"""Compare pen pickup success vs failure using only fixed visual features."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from visual_embeddings import records


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def contrast(x, y, ref, test):
    """Compare two training centroids in the same way as Nightbench review_timing."""
    z = unit(x)
    c = [unit(z[ref & (y == cls)].mean(axis=0)) for cls in [0, 1]]
    return z[test] @ (c[1] - c[0])


def metrics(score, labels):
    score = np.asarray(score)
    labels = np.asarray(labels, dtype=bool)
    assert score.shape == labels.shape and np.isfinite(score).all()
    d = score[labels, None] - score[None, ~labels]
    return {
        "correct": int(np.sum(((score > 0) == labels) & (score != 0))),
        "false_success": int(np.sum((score > 0) & ~labels)),
        "false_failure": int(np.sum((score < 0) & labels)),
        "tied": int(np.sum(score == 0)),
        "pairwise_auc": round(float(((d > 0) + 0.5 * (d == 0)).mean()), 6),
    }


def to_sparse_matrix(ids, weights):
    items, cols = np.unique(ids, return_inverse=True)
    matrix = np.zeros((len(ids), len(items)), dtype=np.float32)
    matrix[np.arange(len(ids))[:, None], cols.reshape(ids.shape)] = weights
    return matrix, items


def read_visual(frames, rows, point):
    fingerprints, rgb = [], []
    for r in rows:
        img = np.load(frames / f"{r['episode_index']}.npy", allow_pickle=False)[
            -1 if point == "end" else 0
        ]
        fingerprints.append(hashlib.sha256(img.tobytes()).hexdigest())
        rgb.append(cv2.resize(img, (24, 24), interpolation=cv2.INTER_AREA).flatten())
    return np.array(rgb), np.array(fingerprints)


def tag_rates(ids, active, toy_ids, toy_active, y, test):
    def tag(ids, active, targets):
        return np.any(np.isin(ids, targets) & active, axis=1)

    results = {}
    for tags in ([42289], [42289, 10520]):
        mask = tag(ids, active, tags)
        toy_mask = tag(toy_ids, toy_active, tags)
        results["_".join(map(str, tags))] = {
            "success_21": int(mask[y & test].sum()),
            "failure_23": int(mask[~y & test].sum()),
            "toy_8": int(toy_mask.sum()),
        }
    return results


def collision_summary(binary, y):
    """Measure how often the same binary code covers both published outcomes."""
    _, group = np.unique(binary, axis=0, return_inverse=True)
    counts = np.zeros((int(group.max()) + 1, 2), dtype=int)
    np.add.at(counts, (group, y.astype(int)), 1)
    mixed = counts.min(axis=1) > 0
    return {
        "unique_binary_vectors": len(counts),
        "vectors_with_both_outcomes": int(mixed.sum()),
        "episodes_with_both_outcomes": int(counts[mixed].sum()),
        "minimum_misses_using_binary_only": int(counts.min(axis=1).sum()),
    }


def analyze(frames, model_path, vectors, anchors, out):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows = records(frames)
    y = np.array([r["success"] for r in rows])
    ref = np.array([r["file_index"] <= 5 for r in rows])
    test = ~ref
    assert ref.sum() == test.sum() == 44 and y[ref].sum() == 23 and y[test].sum() == 21
    sys.path.insert(0, str(model_path.resolve()))
    from uce_gemma import UCEGemmaEncoder

    head = UCEGemmaEncoder.from_pretrained(
        model_path, device="cpu", local_files_only=True, include_fidelity=False
    )
    result = {
        "reference_n": 44,
        "reference_successes": 23,
        "test_n": 44,
        "test_successes": 21,
        "views": {},
    }
    for point in anchors:
        x = np.load(vectors / (point + ".npy"), allow_pickle=False)
        assert x.shape == (88, 768)
        rgb, fingerprints = read_visual(frames, rows, point)
        assert not set(fingerprints[test]) & set(fingerprints[ref])
        ids, values = head(x, binary=False)
        ids_default, active = head(x)
        assert torch.equal(ids, ids_default)
        toy = np.load(vectors / ("toy_" + point + ".npy"), allow_pickle=False)
        assert toy.shape == (8, 768)
        toy_ids, toy_active = head(toy)
        tags = tag_rates(
            ids.numpy(), active.numpy(), toy_ids.numpy(), toy_active.numpy(), y, test
        )
        compressed, keys = to_sparse_matrix(ids.numpy(), values.numpy())
        binary, _ = to_sparse_matrix(ids.numpy(), active.numpy())
        features = {
            "rgb24": rgb,
            "dense": x,
            "uce_binary": binary,
            "uce_continuous": compressed,
        }
        scores = {k: contrast(v, y, ref, test) for k, v in features.items()}
        support = binary.sum(axis=0)
        detail = {
            "unique_images": len(set(fingerprints)),
            "active_ids": int((support > 0).sum()),
            "always_active_ids": int((support == 88).sum()),
            "blank_count": int((binary.sum(axis=1) == 0).sum()),
            "unique_binary_vectors": len(np.unique(binary, axis=0)),
            "median_count": float(np.median(binary.sum(axis=1))),
            "frequent_ids": [
                (int(keys[i]), int(support[i]))
                for i in np.argsort(-support, kind="stable")[:10]
                if support[i] > 0
            ],
        }
        summary = {k: metrics(s, y[test]) for k, s in scores.items()}
        print(point, detail, summary, tags, flush=True)
        collisions = collision_summary(binary[test], y[test])
        print(point, collisions, flush=True)
        examples = []
        for j, i in enumerate(np.flatnonzero(test)):
            examples.append(
                {
                    "episode": rows[i]["episode_index"],
                    "success": int(y[i]),
                    "active_ids": [int(k) for k in keys[binary[i] > 0]],
                    "scores": {k: round(float(s[j]), 12) for k, s in scores.items()},
                }
            )
        result["views"][point] = {
            "binary_detail": detail,
            "held_out_binary_collisions": collisions,
            "performance": summary,
            "exploratory_tag_counts": tags,
            "held_out": examples,
        }
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("../model"))
    parser.add_argument("--frames", type=Path, default=Path("bowlsprep/cache/pens"))
    parser.add_argument("--vectors", type=Path, default=Path("."))
    parser.add_argument(
        "--anchors", nargs="+", choices=["end", "start"], default=["end", "start"]
    )
    parser.add_argument("--out", type=Path, default=Path("image_results.json"))
    args = parser.parse_args()
    analyze(args.frames, args.model, args.vectors, args.anchors, args.out)
