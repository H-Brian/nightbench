"""Check result consistency without loading models or contacting the Hub."""

from pathlib import Path
import json, sys
from math import isclose
from statistics import fmean

root = Path(__file__).resolve().parent


def verify(folder):
    def get(key):
        return json.loads((folder / (key + ".json")).read_text())

    c = get("commands")["counts"]
    a = get("loader")
    assert c["valid_slots"] == a["valid_slots"] == 1501150
    assert c["human_slots"] == a["human_slots"] == 109800
    assert c["policy_start_human_slots"] == a["human_after_robot_start"] == 24750
    assert c["policy_starts_with_help"] == a["crossovers"] == 495
    assert c["distinct_human_from_policy_starts"] == 495
    assert c["distinct_human_commands"] == a["human_starts"] == 1098
    assert c["starts"] == a["starts"] == 17437
    assert get("scales")["action"]["saved_mean_std_match_dataset_float32"]
    s = get("probe")
    assert not s["flag_survives_processor"]
    for group in ("fixed_checkpoint_stats", "fixed_dataset_stats"):
        v = s[group]
        assert v["ordinary"]["mean_heldout_change_after_one_update"] > 0
        assert v["both"]["original"]["nonzero_changed_positions"] == 0
        assert v["both"]["mean_heldout_change_after_one_update"] < 1e-6
        assert v["both"]["relative_grad_change"] < 1e-6
    assert s["padding_control"]["mean_heldout_change_after_one_update"] < 1e-6
    m = get("head")
    assert len(m["runs"]) == 5 and len(m["paired_by_episode"]) == 29 and m["train_episodes"] == 20
    assert m["methods"]["mask"]["human"] == m["methods"]["discard"]["human"] == 0
    assert m["methods"]["mask"]["valid"] == m["methods"]["placebo"]["valid"]
    assert m["methods"]["mask"]["examples"] == m["methods"]["start"]["examples"]
    assert m["methods"]["mask"]["steps_per_seed"] == m["methods"]["start"]["steps_per_seed"] == 70
    assert [run["seed"] for run in m["runs"]] == list(range(101, 106))
    assert m["methods"]["start"]["human"] == 807
    assert m["methods"]["start"]["examples"] == 205
    deltas = []
    for run in m["runs"]:
        values = run["results"]
        for scores in values.values():
            assert set(scores["episode"]) == set(m["paired_by_episode"])
            assert isclose(fmean(scores["episode"].values()), scores["mae"])
        deltas.append(100 * (values["mask"]["mae"] / values["start"]["mae"] - 1))
    for label, method in m["methods"].items():
        for metric in ("mae", "first"):
            actual = fmean(run["results"][label][metric] for run in m["runs"])
            assert isclose(method[metric]["mean"], actual)
    summary = m["masked_vs_start"]["relative_pct"]
    for key, fn in [("mean", fmean), ("min", min), ("max", max)]:
        assert isclose(summary[key], fn(deltas), abs_tol=1e-12)
    assert len(get("secondary")) == 2
    stress = get("stress")
    assert sum(x["human"] for x in stress["include"]["batches"]) == 750
    assert sum(x["human"] for x in stress["exclude"]["batches"]) == 0
    assert set(stress["include"]["by_episode"]) == set(m["paired_by_episode"])
    rev = get("reverse")
    for study in (stress, rev):
        delta = 100 * (study["exclude"]["mae"] / study["include"]["mae"] - 1)
        assert isclose(delta, study["relative_error_pct"], abs_tol=1e-12)
        for conditions in ("include", "exclude"):
            errors = study[conditions]["by_episode"]
            assert set(errors) == set(m["paired_by_episode"])
            assert isclose(fmean(errors.values()), study[conditions]["mae"], rel_tol=1e-6)
    assert sum(x["human"] for x in rev["front"]["batches"]) == 500
    assert rev["seed"] == 1003 and len(rev["front"]["batches"]) == 3
    assert (
        sum(z["valid"] for z in rev["front"]["batches"])
        == sum(z["valid"] for z in rev["exclude"]["batches"])
        == 750
    )
    assert abs(rev["unchanged"]["mae"] - stress["unchanged"]["mae"]) < 1e-6
    print("Reverse order effect on MAE, percent", rev["relative_error_pct"])
    print("Primary masked vs start change in MAE, percent", m["masked_vs_start"]["relative_pct"])
    print("Stress test change in MAE, percent", stress["relative_error_pct"])
    print("Consistency checks passed. Compare these changes with the saved run for numerical drift.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results")
