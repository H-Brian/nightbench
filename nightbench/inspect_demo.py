"""Create a disposable example. No downloads, no video decoding and no robot."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .inspector import inspect_dataset


CASES = ("combined", "baseline", "short-video", "duplicate", "constant")


def example(root, case="combined"):
    """Two episodes with the same marginal statistics across all cases."""
    if case not in CASES:
        raise ValueError("Unknown demo case")
    short = case in {"combined", "short-video"}
    duplicate = case in {"combined", "duplicate"}
    spread = 1e-6 if case in {"combined", "constant"} else 0.0
    # Switch episode 1's action order. Reversing keeps its distribution intact.
    spans = "(0,0,39),(1,39,79)" if short else "(0,0,40),(1,40,80)"
    action = "j+1" if duplicate else "CASE WHEN i=0 THEN j+1 ELSE 40-j END"
    meta = root / "meta"
    (meta / "episodes").mkdir(parents=True)
    (root / "data").mkdir()
    info = {
        "codebase_version": "v3.0",
        "total_episodes": 2,
        "total_frames": 80,
        "fps": 30,
        "features": {
            "observation.images.front": {"dtype": "video"},
            "observation.state": {"dtype": "float32", "shape": [2]},
            "action": {"dtype": "float32", "shape": [1]},
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    stats = {
        "observation.state": {"std": [11.543396, spread], "count": [80]},
        "action": {"std": [11.543396], "count": [80]},
    }
    (meta / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    (root / "split.json").write_text(
        json.dumps({"train": [0], "evaluation": [1]}), encoding="utf-8"
    )
    with duckdb.connect() as db:
        db.sql(f"""SELECT i AS episode_index,40 AS length,40*i AS dataset_from_index,40*(i+1) AS dataset_to_index,
        0 AS "videos/observation.images.front/chunk_index", 0 AS "videos/observation.images.front/file_index",
        lo/30.0 AS "videos/observation.images.front/from_timestamp",
        hi/30.0 AS "videos/observation.images.front/to_timestamp"
        FROM (VALUES {spans}) AS rows(i,lo,hi)""").write_parquet(
            str(meta / "episodes/demo.parquet")
        )
        db.sql(f"""SELECT i AS episode_index, j AS frame_index,
        [j::FLOAT, 1::FLOAT] AS "observation.state", [({action})::FLOAT] AS action
        FROM range(2) AS ep(i) CROSS JOIN range(40) AS frame(j)""").write_parquet(
            str(root / "data/demo.parquet")
        )


def synthetic(case="combined"):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        example(root, case)
        return dict(
            synthetic=True,
            case=case,
            **inspect_dataset(root, split=root / "split.json"),
        )
