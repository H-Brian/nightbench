"""Optional check using the original dataset without any score columns."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import duckdb
from design import source, design
from experiment import student, verify_lock
from dataset_distances import distances
from audit import read


def main():
    verify_lock()
    data = source()
    choices = json.loads(Path("choices.json").read_text())
    assert design() == choices
    assert np.array_equal(
        [t["xy"] for t in data], json.loads(Path("archive_xy.json").read_text())
    )
    with TemporaryDirectory() as d:
        root = Path(d)
        folder = root / "data"
        folder.mkdir()
        (root / "meta").mkdir()
        # Only the fields used by the distance extractor, including names at indices 21 and 22.
        (root / "meta/info.json").write_text(
            json.dumps(
                {
                    "total_episodes": 50,
                    "features": {
                        "observation.environment_state": {
                            "shape": [31],
                            "names": ["unused"] * 21
                            + ["object_pose_0", "object_pose_1"]
                            + ["unused"] * 8,
                        }
                    },
                }
            )
        )
        con = duckdb.connect(config={"threads": 1})
        con.execute(
            """COPY (SELECT episode_index,frame_index,"observation.environment_state"
                        FROM read_parquet('original.parquet') ORDER BY episode_index DESC,frame_index DESC)
                        TO ? (FORMAT PARQUET)""",
            [str(folder / "only_positions.parquet")],
        )
        con.close()
        out = distances(root)
        assert len(out) == 50
        for i, r in out:
            assert abs(data[i]["r"] * 100 - r) < 1e-8
    for i, t in enumerate(choices["new"]):
        full = read(f"results/demo-{i:02d}.npz")
        raw = {k: full[k] for k in ["seeds", "commands", "initial"]}
        for key in ["before", "fixed", "gap", "random"]:
            model1 = student(full, t[key])
            model2 = student(raw, t[key])
            assert all(
                np.array_equal(u, v) for u, v in zip(model1, model2, strict=True)
            )
    print(
        "Rebuilt all choices. All 50 distances matched and 96 fitted controllers were unchanged without outcome traces."
    )


if __name__ == "__main__":
    main()
