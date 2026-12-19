"""Recount the public, per-trial tables without running physics or downloading data."""

import csv
import json
from pathlib import Path
import numpy as np
from audit import B, N, M, check, check_choices, compare


def check_collection(choices):
    good = {}
    expected = {}
    for source, blocks in choices.items():
        for i, block in enumerate(blocks, 1):
            for method in M:
                ids = block[method] if method == "before" else block[method][8:]
                for step, scene in enumerate(ids, 1):
                    goals = block["targets"].get(method)
                    expected[(source, i, method, step)] = (
                        scene,
                        block["cm"][str(scene)],
                        goals[step - 1] if goals else None,
                    )
    with Path("collection.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (r["source"], int(r["starter"]), r["plan"], int(r["sequence"]))
            scene, cm, goal = expected.pop(key)
            assert scene == int(r["scene_or_episode"])
            assert abs(cm - float(r["recorded_cm"])) < 0.000001
            assert (float(r["target_cm"]) if r["target_cm"] else None) == goal
            if r["source"] == "new":
                assert r["teacher_hit"] in ("0", "1")
                ok = int(r["teacher_hit"])
                assert good.setdefault(scene, ok) == ok
            else:
                assert r["teacher_hit"] == ""
    assert not expected
    return good


def main():
    if not __debug__:
        raise ValueError("Run without Python optimizations")
    check("LOCK")
    choices, placement, _ = check_choices()
    good = check_collection(choices)
    result = json.loads(Path("summary.json").read_text())
    assert placement == result["placement"]
    training = result["training"]
    assert len(good) == training["demos"] == 440
    assert len(good) - sum(good.values()) == training["failed"] == 9
    for name in M:
        ids = [
            s
            for b in choices["new"]
            for s in (b[name] if name == "before" else b[name][8:])
        ]
        assert sum(1 - good[s] for s in ids) == training["failed_by_method"][name]
    start = {"exact": 241000, "archive": 251000, "noise": 241000}
    y = {p: {m: np.full((B, N, 4), -1, dtype=int) for m in M} for p in start}
    scenes = {}
    with Path("trials.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            phase = row["test"]
            seed = int(row["scene"])
            block, j = divmod(seed - start[phase], N)
            assert block + 1 == int(row["starter"]) and 0 <= block < B
            cm = float(row["distance_cm"])
            assert 0 < cm < 100 and scenes.setdefault(seed, cm) == cm
            dest = y[phase][row["plan"]][block, j]
            assert (dest == -1).all()
            dest[:] = [int(row[k]) for k in ["any", "sustained", "finish", "last10"]]
            hit, held, last, held_last = dest
            assert (
                np.isin(dest, [0, 1]).all()
                and hit >= held >= held_last
                and hit >= last >= held_last
            )
    assert len(scenes) == B * N * 2
    draw = np.random.default_rng(802711).multinomial(B, np.ones(B) / B, size=20000)
    for phase, by_method in y.items():
        expected = result[phase]
        for method, arr in by_method.items():
            assert (arr >= 0).all()
            assert arr.sum(1).tolist() == expected["blocks"][method]
            assert arr.sum((0, 1)).tolist() == expected["hits"][method]
        for contrast, stats in expected["pairs"].items():
            a, b = contrast.split("-")
            assert compare(by_method[a], by_method[b], draw) == stats
        distances = np.array([scenes[start[phase] + k] for k in range(B * N)])
        for ix, q in zip(
            np.split(np.argsort(distances), 4), expected["quartiles"], strict=True
        ):
            for m, a in by_method.items():
                assert a.reshape(-1, 4)[ix].sum(0).tolist() == q["hits"][m]
        print(phase, {m: int(a[:, :, 0].sum()) for m, a in by_method.items()})
    print(
        "All 23,040 rows and paired intervals match. Raw physics requires a separate rerun."
    )


if __name__ == "__main__":
    main()
