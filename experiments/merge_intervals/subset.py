"""Compare two read-only episode selections to the original (TorchCodec)."""

import json
import sys
from pathlib import Path

from alignment import ranges, rows
from build import VIEWS, LeRobotDataset
from merge import validate


def run(p, keep):
    def ds(episodes):
        return LeRobotDataset(
            "audit/raw",
            root=p,
            episodes=episodes,
            return_uint8=True,
            video_backend="torchcodec",
            tolerance_s=1e-4,
        )

    original = ds(None)
    selected = ds(keep)
    e = list(rows(p, "meta/episodes", None))
    ids = [
        i
        for ix in keep
        for i in range(e[ix]["dataset_from_index"], e[ix]["dataset_to_index"])
    ]
    assert len(selected) == len(ids)
    pick = (
        range(len(ids))
        if len(ids) < 1000
        else [
            j
            for j, i in enumerate(ids)
            if any(
                i in (e[k]["dataset_from_index"], e[k]["dataset_to_index"] - 1)
                for k in keep
            )
        ]
    )
    for j in pick:
        item = selected[j]
        ref = original[ids[j]]
        assert item["index"].item() == ids[j]
        for key in ["action", "episode_index", *VIEWS]:
            assert item[key].equal(ref[key])
    return dict(
        included=ranges(keep),
        length=len(ids),
        compared=ranges([ids[j] for j in pick]),
        n_compared=len(pick),
    )


if __name__ == "__main__":
    p = Path(sys.argv[1]).resolve() / "raw"
    validate(p)
    out = [run(p, k) for k in [[17, 35, 41], list(range(1, 50))]]
    validate(p)
    with (Path(sys.argv[2]) / "subset.json").open("x") as f:
        json.dump(out, f, indent=1)
