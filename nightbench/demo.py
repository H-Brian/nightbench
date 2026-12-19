"""Build a synthetic three-clip dataset using the same format the real scan reads."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .checks import check, scan


def demo():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "meta/episodes").mkdir(parents=True)
        (root / "data").mkdir()
        (root / "meta/info.json").write_text(
            json.dumps({"fps": 30, "total_episodes": 3, "total_frames": 90}),
            encoding="utf-8",
        )
        with duckdb.connect() as db:
            db.execute("""CREATE TABLE clips AS SELECT id AS episode_index, 0 AS "videos/front/chunk_index",
                        0 AS "videos/front/file_index", first_frame/30.0 AS "videos/front/from_timestamp",
                        (first_frame+30)/30.0 AS "videos/front/to_timestamp"
                        FROM (VALUES (0,0),(1,20),(2,60)) AS v(id,first_frame)""")
            db.table("clips").write_parquet(str(root / "meta/episodes/demo.parquet"))
            db.sql("""SELECT episode_index, j AS frame_index, [t::FLOAT] AS "observation.state",
                    [(t+1)::FLOAT] AS action FROM
                    (SELECT episode_index,j,round("videos/front/from_timestamp"*30)+j AS t
                    FROM clips CROSS JOIN range(30) AS f(j))""").write_parquet(
                str(root / "data/demo.parquet")
            )
        result = scan(root, "both")
        result["assessment"] = check(result, {"train": [0, 2], "evaluation": [1]})
        return result
