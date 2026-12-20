"""Advance only the top image by one sample in a paired offline replay."""

import argparse
import json
from pathlib import Path

import duckdb
import torch

from fetch import stage
from policy import Policy
from recorded import VIEWS, frame_for, rgb, samples
from recorded_summary import check_recorded
from recount import read
from replay import distance, noise


def top_after(root, episode, frame):
    file = root / "meta/episodes/chunk-000/file-000.parquet"
    with duckdb.connect(config={"threads": 1}) as db:
        cursor = db.execute(
            "select * from read_parquet(?) where episode_index=?", [str(file), episode]
        )
        (row,) = cursor.fetchall()
        meta = dict(zip([c[0] for c in cursor.description], row, strict=True))
    name, pos = frame_for(meta, VIEWS[0], frame + 1)
    if (name, pos - 1) != frame_for(meta, VIEWS[0], frame):
        raise ValueError("Expected adjacent top frames from one recording")
    return rgb(root / name, pos)


def run(root, base, saved):
    stage(root, base, manifest=Path(__file__).with_name("recorded_sources.json"))
    rows = read(saved)
    check_recorded(rows)
    torch.set_num_threads(4)
    policy = Policy(root, base, recorded=True)
    scale = policy.stats["action.std"].numpy()
    for (key, obs, labels), old in zip(samples(root), rows, strict=True):
        ep, f, seed = key
        if (
            key != (old["episode"], old["frame"], old["seed"])
            or scale.tolist() != old["scale"]
        ):
            raise ValueError("Reference frame, seed or action scales changed")
        fixed = noise(seed)

        def predict(views, fixed=fixed, labels=labels):
            pred = policy.infer([views], "reference", fixed)[0][0]
            err = distance(pred, labels, scale)
            return pred, {k: err[k] for k in ("arm", "gripper")}

        ref, aligned = predict(obs)
        if aligned != old["agreement"]["reference"]:
            raise ValueError(
                f"Baseline mismatch at {key}: {aligned} vs {old['agreement']['reference']}"
            )
        state, _, gripper = obs
        top = top_after(root, ep, f)
        shifted, advanced = predict((state, top, gripper))
        print(ep, f, aligned, advanced, flush=True)
        yield {
            "episode": ep,
            "frame": f,
            "seed": seed,
            "top_frame": f + 1,
            "reference": aligned,
            "advanced": advanced,
            "shift": distance(shifted, ref, scale),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--saved",
        type=Path,
        default=Path(__file__).with_name("evidence") / "recorded.jsonl",
    )
    a = p.parse_args()
    data = list(run(a.recordings, a.base, a.saved))
    with a.output.open("x") as out:
        for row in data:
            print(json.dumps(row, allow_nan=False), file=out)
