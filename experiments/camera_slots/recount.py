"""Validate the saved summaries and reproduce the tables. Standard library only."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from design import MODES, SCREEN, TOL, TRIAL, xy


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def seq(rows, seeds):
    assert [r["seed"] for r in rows] == list(seeds)
    for r in rows:
        assert tuple(r["xy"]) == xy(r["seed"])


def deltas(test):
    assert len(test["peak"]) == len(test["first"]) == 6
    assert all(0 <= a <= b < 7 for a, b in zip(test["first"], test["peak"]))
    assert 0 <= test["changed_steps"] <= 50
    assert (max(test["peak"]) > TOL) == (test["changed_steps"] > 0)
    assert max(test["first"]) <= TOL or test["changed_steps"] >= 1


def check_screen(rows):
    seq(rows, SCREEN)
    for r in rows:
        assert set(r["tests"]) == set(MODES[1:]) and set(r["trace"]) == set(MODES)
        for mode in MODES:
            t = r["trace"][mode]
            image = mode in ("black", "masked", "zero")
            assert t["available"] == [True, True] + (
                [mode != "masked"] if image else []
            )
            assert t["last_constant"] == (
                {"black": -1.0, "masked": -1.0, "zero": 0.0}.get(mode)
            )
            if mode != "reference":
                d = r["tests"][mode]
                deltas(d)
                if mode in ("repeat", "removed"):
                    assert max(d["peak"]) == 0
    summaries = {}
    for mode in MODES[1:]:
        tests = [r["tests"][mode] for r in rows]
        data = dict(changed=sum(t["changed_steps"] > 0 for t in tests))
        for field in ("first", "peak"):
            arm = [math.degrees(max(d[field][:5])) for d in tests]
            grip = [math.degrees(d[field][5]) for d in tests]
            data[field] = dict(
                median=median(arm), low=min(arm), high=max(arm), gripper=median(grip)
            )
        summaries[mode] = data
    return summaries


def check_audit(rows, screen):
    output = {}
    assert len(rows) == 6
    for i, label in enumerate(("default", "float32")):
        part = rows[3 * i : 3 * i + 3]
        assert [r["seed"] for r in part] == list(SCREEN[:3])
        for r, original in zip(part, screen[:3]):
            assert r["precision"] == label
            assert sum(r["params"].values()) == 500
            if label == "float32":
                assert r["params"] == {"torch.float32": 500}
            else:
                assert r["params"] == {"torch.float32": 225, "torch.bfloat16": 275}
                assert r["absent_vs_masked"] == original["tests"]["masked"]
            for k in ("absent_vs_masked", "masked_black_vs_white"):
                deltas(r[k])
            assert 0 <= r["max_raw_color_difference"] < math.inf
        output[label] = dict(
            max_masked_pixel_effect=max(r["max_raw_color_difference"] for r in part),
            peak_masked_vs_omitted_deg=math.degrees(
                max(max(r["absent_vs_masked"]["peak"]) for r in part)
            ),
        )
    return output


def check_run(r, paired=True):
    assert r["steps"] == 600
    assert 0 <= r["n_clipped"] <= 600
    assert 0 <= r["longest_hold_steps"] <= 600
    assert 0 <= r["max_height_while_grasped"] <= r["max_height"] < math.inf
    assert r["success"] == (r["grasped"] and r["max_height"] >= 0.03)
    assert r["held_200ms"] == (r["longest_hold_steps"] >= 10)
    assert (
        (r["first_lift_step"] is not None)
        == (r["max_height_while_grasped"] >= 0.03)
        == (r["longest_hold_steps"] > 0)
    )
    if r["first_lift_step"] is not None:
        assert (
            r["grasped"] and 1 <= r["first_lift_step"] <= 601 - r["longest_hold_steps"]
        )
    if paired:
        assert 0 <= r["final_hold_steps"] <= r["longest_hold_steps"]
        assert r["final_grasped_above_3cm"] == (r["final_hold_steps"] > 0)


def paired_counts(rows, key):
    counts = dict(reference_only=0, black_only=0, both=0, neither=0)
    for r in rows:
        a, b = r["reference"][key], r["black"][key]
        counts[
            ("neither", "black_only", "reference_only", "both")[int(a) * 2 + int(b)]
        ] += 1
    return counts


def check_pairs(rows):
    assert 0 < len(rows) <= len(TRIAL)
    seq(rows, TRIAL[: len(rows)])
    for row in rows:
        assert row["identical_reset"] is True
        for k in ("reference", "black"):
            check_run(row[k])
    return dict(
        pilot=paired_counts(rows[:4], "held_200ms"),
        additional=paired_counts(rows[4:], "held_200ms"),
        up_at_end=paired_counts(rows, "final_grasped_above_3cm"),
        pairs=len(rows),
        planned=len(TRIAL),
        held_200ms=paired_counts(rows, "held_200ms"),
        brief_grasp=paired_counts(rows, "grasped"),
        incomplete_at_limit={
            k: sum(
                0 < r[k]["final_hold_steps"] < 10 and not r[k]["held_200ms"]
                for r in rows
            )
            for k in ("reference", "black")
        },
    )


def recount(directory):
    screen = read(directory / "screen.jsonl")
    control = read(directory / "control.jsonl")
    seq(control, TRIAL)
    for row in control:
        check_run(row["control"], False)
    report = dict(
        degrees=check_screen(screen),
        scenes=len(screen),
        audit=check_audit(read(directory / "audit.jsonl"), screen),
        scripted_holds=sum(r["control"]["held_200ms"] for r in control),
    )
    if (directory / "paired.jsonl").exists():
        report["simulation"] = check_pairs(read(directory / "paired.jsonl"))
    if (directory / "recorded.jsonl").exists():
        from recorded_summary import check_recorded

        report["recorded"] = check_recorded(read(directory / "recorded.jsonl"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).with_name("evidence")
    )
    if not __debug__:
        raise SystemExit("Run without Python optimization flags")
    print(json.dumps(recount(parser.parse_args().directory), indent=2, allow_nan=False))
