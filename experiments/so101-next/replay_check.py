"""Regenerate all teacher commands and replay a fixed sample through Gymnasium.

Run in the project directory after installing requirements. Reads the saved
physics traces and the pinned public source. The shared model and simulator
are intentional. This checks the fast stepping route and the training data
used for each method, not whether the chosen learner is realistic.
"""

import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "LP_NUM_THREADS",
):
    os.environ[var] = "1"

import argparse
import json
from pathlib import Path

import numpy as np

from bank import BLOCKS, REPLAY, TEST, N
from bench import fit, make, predict
from design import METHODS, source
from experiment import verify_lock
from learn import BASE

RESULTS = Path("results")
SAMPLE = ((0, 0), (BLOCKS // 2, N // 2), (BLOCKS - 1, N - 1))


def check_trial(env, actions, heights, hits, seed):
    """Test all 226 control steps, including the final 15 held commands."""
    assert actions.shape == (226, 6) and np.isfinite(actions).all()
    assert heights.shape == hits.shape == (226,) and np.isfinite(heights).all()
    assert np.all((hits == 0) | (hits == 1))
    actual_h = []
    actual_ok = []
    for action in actions:
        _, _, end, truncated, info = env.step(action)
        assert not (end or truncated), seed
        actual_h.append(info["lift_height"])
        actual_ok.append(info["success"])
    np.testing.assert_allclose(actual_h, heights, rtol=0, atol=1e-10, err_msg=str(seed))
    np.testing.assert_array_equal(actual_ok, hits, err_msg=str(seed))


def teacher_examples(env, teacher, choices, block):
    """Use positions regenerated from reset seeds, never logged scores."""
    plan = choices["new"][block]
    keys = sorted(map(int, plan["cm"]))
    with np.load(RESULTS / f"demo-{block:02d}.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["seeds"], keys)
        initial, recorded, traces = data["initial"], data["commands"], data["trace"]
    assert recorded.shape == (len(keys), 211, 6)
    assert traces.shape == (len(keys), 226, 2)
    sample = {plan[name][-1] for name in METHODS} if block in dict(SAMPLE) else set()
    examples = {}
    for j, seed in enumerate(keys):
        env.reset(seed=seed)
        pose = env._get_target_pose()
        np.testing.assert_array_equal(initial[j], pose)
        action = np.clip(
            predict(teacher, pose[:2]), env.action_space.low, env.action_space.high
        )
        np.testing.assert_array_equal(recorded[j], action[:211], err_msg=str(seed))
        if seed in sample:
            check_trial(env, action, traces[j, :, 0], traces[j, :, 1], seed)
        # Independently normalize the base angle of newly generated examples.
        x, y = pose[0] - BASE, pose[1]
        radius = np.hypot(x, y)
        assert abs(radius * 100 - plan["cm"][str(seed)]) < 1e-9
        joint = action[:211].copy()
        joint[:, 0] += np.arctan2(y, x) * np.minimum(np.arange(211) / 90, 1)
        examples[seed] = (radius, joint)
    return examples, len(sample)


def check_students(env, examples, choices, archived, block, row, partial):
    n = 0
    for phase in ("exact", "noise", "archive"):
        old = phase == "archive"
        start = (REPLAY if old else TEST) + block * N
        sigma = 0.005 if phase == "noise" else 0.0
        for name in METHODS:
            p = RESULTS / f"{phase}-{block:02d}-{name}.npz"
            if partial and not p.is_file():
                continue
            ids = choices["archive" if old else "new"][block][name]
            if old:
                model = fit(archived, ids)
            else:
                reach, joints = zip(*(examples[i] for i in ids))
                model = np.array(reach), np.stack(joints), 0.047
            with np.load(p, allow_pickle=False) as data:
                np.testing.assert_array_equal(
                    data["seeds"], np.arange(start, start + N)
                )
                np.testing.assert_array_equal(data["ids"], ids)
                assert float(data["sigma"]) == sigma
                seed = start + row
                env.reset(seed=seed)
                pose = env._get_target_pose()
                np.testing.assert_array_equal(data["initial"][row], pose)
                error = np.random.default_rng(seed + 739000).normal(0, sigma, 2)
                action = predict(model, pose[:2] + error)
                check_trial(env, action, data["height"][row], data["grip"][row], seed)
                n += 1
    return n


def check(partial=False):
    verify_lock()
    archived = source()
    assert len(archived) == 50
    teacher = fit(archived, range(50))
    choices = json.loads(Path("choices.json").read_text())
    env = make()
    env.config.terminate_on_success = False
    n_clips = n_teacher = n_students = 0
    try:
        for block in range(BLOCKS):
            examples, count = teacher_examples(env, teacher, choices, block)
            n_clips += len(examples)
            n_teacher += count
            if block in dict(SAMPLE):
                n_students += check_students(
                    env,
                    examples,
                    choices,
                    archived,
                    block,
                    dict(SAMPLE)[block],
                    partial,
                )
    finally:
        env.close()
    expected = 3 * len(SAMPLE) * len(METHODS)
    print(
        f"Verified {n_clips} teacher recordings against the pinned source, each with 211 command vectors."
    )
    print(
        f"Public simulator agreed on {n_teacher} teacher trials and {n_students}/{expected} sampled student trials."
    )
    print(f"Matched {(n_students + n_teacher) * 226} step outcomes and lift heights.")
    if n_students != expected:
        if not partial:
            raise ValueError("Incomplete replay sample")
        print(
            "Partial check only. Rerun without --partial once all student traces exist."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Skip missing student files during an active run.",
    )
    check(parser.parse_args().partial)
