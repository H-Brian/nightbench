"""Recheck the twelve low-budget collisions at Google's default image budget."""

import argparse
import collections
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

from score_images import collision_summary, to_sparse_matrix
from visual_embeddings import compute


def mixed_examples(data):
    bycode = collections.defaultdict(list)
    for row in data["views"]["end"]["held_out"]:
        bycode[tuple(row["active_ids"])].append(row)
    result = [
        (r["episode"], r["success"])
        for group in bycode.values()
        if len({r["success"] for r in group}) > 1
        for r in group
    ]
    return sorted(result)


def run(f, vectors, rerun):
    data = json.loads(f.read_text())
    rows = mixed_examples(data)
    selected = [r[0] for r in rows]
    y = np.array([r[1] for r in rows], dtype=int)
    assert selected == [58, 59, 60, 68, 71, 74, 78, 80, 84, 91, 96, 97]
    if rerun:
        compute(
            Path("google"),
            Path("bowlsprep/cache/pens"),
            vectors,
            anchors=["end"],
            threads=3,
            budget=280,
            selected=selected,
        )
        gc.collect()
    sys.path.insert(0, str(Path("../model").resolve()))
    from uce_gemma import UCEGemmaEncoder

    torch.set_num_threads(1)
    head = UCEGemmaEncoder.from_pretrained(
        "../model", device="cpu", local_files_only=True, include_fidelity=False
    )
    x = np.load(vectors / "end.npy", allow_pickle=False)
    assert x.shape == (len(rows), 768)
    ids, flags = head(x)
    binary, keys = to_sparse_matrix(ids.numpy(), flags.numpy())
    collisions = collision_summary(binary, y)
    print(collisions, flush=True)
    out = {
        "held_out_binary_collisions": collisions,
        "active_ids_280_by_episode": {
            str(e): [int(k) for k in keys[binary[i] > 0]]
            for i, e in enumerate(selected)
        },
    }
    Path("sensitivity.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("image_results.json"))
    parser.add_argument("--use-cache", action="store_true")
    args = parser.parse_args()
    run(args.source, Path("sensitivity_cache"), not args.use_cache)
