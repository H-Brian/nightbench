"""Check saved paired error summaries. No model or network required."""

import math
from statistics import mean, median
from design import MODES
from recorded import EPISODES, plan


def check_recorded(rows):
    """Require every declared window and two exact controls before comparing changes."""
    assert [(r["episode"], r["frame"], r["seed"]) for r in rows] == list(plan())
    tests = (*MODES[1:], "redraw")
    for r in rows:
        scale = r["scale"]
        assert (
            len(scale) == 6
            and scale == rows[0]["scale"]
            and all(0 < v < math.inf for v in scale)
        )
        assert set(r["tests"]) == set(tests) and set(r["agreement"]) == set(tests) | {
            "reference"
        }
        for score in r["agreement"].values():
            assert set(score) == {"arm", "gripper"} and all(
                0 <= v < math.inf for v in score.values()
            )
        for mode, t in r["tests"].items():
            assert len(t["first"]) == len(t["peak"]) == 6
            assert all(0 <= a <= b < math.inf for a, b in zip(t["first"], t["peak"]))
            for k, indices in [("arm", range(5)), ("gripper", [5])]:
                # A channel's maximum occurs at least once in the 50 samples.
                upper = mean(t["peak"][j] / scale[j] for j in indices)
                assert upper / 50 - 1e-10 <= t[k] <= upper + 1e-10 and math.isfinite(
                    t[k]
                )
                a = r["agreement"]["reference"][k]
                b = r["agreement"][mode][k]
                assert abs(a - b) - 1e-10 <= t[k] <= a + b + 1e-10
            if mode in ("repeat", "removed"):
                assert max(t["peak"]) == 0 and t["arm"] == t["gripper"] == 0
                assert r["agreement"][mode] == r["agreement"]["reference"]
    output = {}
    for group in ("arm", "gripper"):
        result = {}
        for mode in (*MODES, "redraw"):
            err = [r["agreement"][mode][group] for r in rows]
            result[mode] = dict(
                mean_error=mean(err),
                higher_error_windows=sum(
                    x > r["agreement"]["reference"][group]
                    for x, r in zip(err, rows, strict=True)
                ),
            )
            if mode != "reference":
                changes = [r["tests"][mode][group] for r in rows]
                result[mode].update(
                    median_change=median(changes),
                    changed=sum(x > 0 for x in changes),
                    larger_than_redraw=sum(
                        x > r["tests"]["redraw"][group] for x, r in zip(changes, rows)
                    ),
                )
        shifts = {}
        for ep in EPISODES:
            a = [r["agreement"] for r in rows if r["episode"] == ep]
            shifts[ep] = mean(r["black"][group] - r["reference"][group] for r in a)
        output[group] = dict(comparison=result, black_error_change_by_episode=shifts)
    output["median_first_black_shift_by_channel"] = [
        median(r["tests"]["black"]["first"][k] for r in rows) for k in range(6)
    ]
    output["windows"] = len(rows)
    return output
