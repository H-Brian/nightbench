"""Paired MuJoCo rollouts for a scripted change of control. No hardware path."""

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "LP_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco
from bench import make, fit, predict
from learn import polar
from source import source

ANCHORS = (0, 26, 76, 126)
LENGTH = 226
HORIZON = 100
INDEX = np.array(ANCHORS)[:, None] + np.arange(HORIZON)
ROT = np.clip(np.arange(LENGTH) / 90, 0, 1)
RULES = ("keep", "mask", "placebo", "sham")


@lru_cache(maxsize=1)
def setup():
    bank = source()
    if len(bank) != 50 or mujoco.__version__ != "3.17.0":
        raise ValueError("Wrong inputs or physics version")
    e = make()
    assert e.model.opt.timestep * e._N_SUBSTEPS == 0.02
    return e, bank, fit(bank, range(50))


def clip(e, y):
    return np.clip(y, e.action_space.low, e.action_space.high)


def valid(selected, placebo, cut, rule):
    """Choose starts first. Next, decide which of their individual labels count."""
    if rule not in RULES:
        raise ValueError(rule)
    if np.any(selected & placebo) or selected.sum() != placebo.sum():
        raise ValueError("Invalid matched rows")
    starts = ~(selected[:, None] & (np.array(ANCHORS) >= cut))
    keep = np.broadcast_to(
        starts[:, :, None], (len(selected), len(ANCHORS), HORIZON)
    ).copy()
    if rule in ("mask", "placebo"):
        remove = selected if rule == "mask" else placebo
        crossing = (INDEX >= cut) & (np.array(ANCHORS)[:, None] < cut)
        keep &= ~(remove[:, None, None] & crossing)
    return keep


def train(obs, y, allowed):
    """Store local regression inputs by phase. Group offsets with the same allowed examples."""
    m = {}
    for k, a in enumerate(ANCHORS):
        p = np.array([polar(pt) for pt in obs[:, k]])
        m[a] = []
        for good in np.unique(allowed[:, k, :].T, axis=0):
            if not good.any():
                raise ValueError("No examples for a target")
            offsets = np.flatnonzero((allowed[:, k, :].T == good).all(axis=1))
            iy = a + offsets
            v = y[good][:, iy].copy()
            v[:, :, 0] += p[good, 1, None] * ROT[iy]
            if not np.isfinite(v).all():
                raise ValueError("Invalid command")
            m[a].append((offsets, p[good, 0], v))
    return m


def student(m, xy, a):
    r, theta = polar(xy)
    out = np.full((HORIZON, 6), np.nan)
    for off, radii, values in m[a]:
        u = (radii - r) / 0.047
        z = np.column_stack([np.ones_like(u), u, u * u])
        w = np.exp(-0.5 * (u * u - np.min(u * u)))
        coefs = np.linalg.solve((z.T * w) @ z + np.diag([0, 0.025, 0.18]), z.T * w)[0]
        out[off] = (coefs @ values.reshape(len(u), -1)).reshape(len(off), 6)
    out[:, 0] -= theta * ROT[a : a + HORIZON]
    if not np.isfinite(out).all():
        raise RuntimeError("Nonfinite prediction")
    return out


def digest(model):
    h = hashlib.sha256()
    for a in ANCHORS:
        for group in model[a]:
            for arr in group:
                h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def rollout(
    e, seed, model, *, teacher=False, other=None, cut=999, probe=None, public=False
):
    """At each chunk boundary, look again. Students receive no supervisor."""
    if other is not None and not teacher:
        raise ValueError("Evaluation must be unassisted")
    e.reset(seed=int(seed))
    initial = e._get_target_pose()
    obs = []
    issued = np.empty((LENGTH, 6))
    flags = np.zeros(LENGTH, dtype=bool)
    heights = np.empty(LENGTH)
    for j in range(LENGTH):
        if j == 60 and probe:
            # Disturbance probe only. Displace sideways in the table plane.
            addr = e._slots[e._target_slot_idx].qpos_addr
            e.data.qpos[addr + 1] += 0.020
            mujoco.mj_forward(e.model, e.data)
        if j in ANCHORS:
            xy = (initial if probe == "frozen" else e._get_target_pose())[:2].copy()
            obs.append(xy)
            a = j
            if not teacher:
                seq = student(model, xy, a)
        if teacher and (j in ANCHORS or j == cut):
            actor = other if other is not None and j >= cut else model
            seq = predict(actor, xy)[a : a + HORIZON]
        cmd = clip(e, seq[j - a])
        issued[j] = cmd
        if public:
            e.step(cmd)
        else:
            e.data.ctrl[e._actuator_ids] = cmd
            e._advance_physics()
        heights[j] = e._get_target_pose()[2] - initial[2]
        flags[j] = heights[j] > 0.05 and e._is_grasping() > 0.5
    if not np.isfinite(heights).all() or any(w.number for w in e.data.warning):
        raise RuntimeError("Invalid simulation")
    rec = dict(
        seed=int(seed),
        pose=initial.tolist(),
        hits="".join("1" if x else "0" for x in flags),
        max_mm=round(float(heights.max() * 1000), 4),
        final_mm=round(float(heights[-1] * 1000), 4),
        command_digest=hashlib.sha256(issued.tobytes()).hexdigest(),
    )
    return rec, np.stack(obs), issued


def run(b, checks=False):
    e, bank, other = setup()
    rng = np.random.default_rng(613000 + b)
    ids = rng.choice(50, 6, replace=False)
    first = fit(bank, ids)
    seeds = np.arange(710000 + 100 * b, 710018 + 100 * b)
    testseeds = np.arange(810000 + 100 * b, 810032 + 100 * b)
    sham = [rollout(e, s, first, teacher=True) for s in seeds]
    disagreement = []
    for _, obs, _ in sham:
        q0, q1 = [clip(e, predict(actor, obs[0]))[136:] for actor in (first, other)]
        disagreement.append(float(np.abs(q0 - q1).mean()))
    selected = np.zeros(len(seeds), bool)
    selected[np.argsort(-np.array(disagreement), kind="stable")[:6]] = True
    placebo = np.zeros_like(selected)
    placebo[rng.choice(np.flatnonzero(~selected), 6, replace=False)] = True
    result = dict(
        block=b,
        teacher_ids=ids.tolist(),
        train=[],
        test=[],
        probe=[],
        coverage=[],
        disagreement=disagreement,
        placebo_seeds=seeds[placebo].tolist(),
        public_checks=[],
    )
    for cut in (136, 96):
        real = [
            rollout(e, s, first, teacher=True, other=other, cut=cut)
            if selected[i]
            else sham[i]
            for i, s in enumerate(seeds)
        ]
        for i, (base, intervened) in enumerate(zip(sham, real)):
            assert np.array_equal(base[2][:cut], intervened[2][:cut])
            for label, example in [("keep", intervened), ("sham", base)]:
                result["train"].append(
                    dict(
                        example[0], switch=cut, method=label, selected=bool(selected[i])
                    )
                )
        masks = {r: valid(selected, placebo, cut, r) for r in RULES}
        assert np.array_equal(masks["mask"].sum(axis=0), masks["placebo"].sum(axis=0))
        models = {}
        for rule in RULES:
            examples = sham if rule == "sham" else real
            x = np.stack([d[1] for d in examples])
            y = np.stack([d[2] for d in examples])
            m = train(x, y, masks[rule])
            models[rule] = m
            if rule == "mask":
                # Change the masked commands and the later observed states to a different rollout.
                assert digest(m) == digest(
                    train(
                        np.stack([d[1] for d in sham]),
                        np.stack([d[2] for d in sham]),
                        masks[rule],
                    )
                )
            result["coverage"].append(
                dict(
                    method=rule,
                    switch=cut,
                    targets=int(masks[rule].sum()),
                    examples=int(masks[rule].any(2).sum()),
                    model_digest=digest(m),
                    takeover_targets=0
                    if rule == "sham"
                    else int(
                        (masks[rule] & selected[:, None, None] & (INDEX >= cut)).sum()
                    ),
                )
            )
        for i, s in enumerate(testseeds):
            for rule, m in models.items():
                rec, _, _ = rollout(e, s, m)
                result["test"].append(
                    dict(rec, method=rule, switch=cut, selected=False)
                )
                if checks and i == 0:
                    again = rollout(e, s, m, public=True)[0]
                    assert again == rec, (again, rec)
                    result["public_checks"].append([cut, int(s), rule])
            if cut == 136 and i < 8:
                for mode in ("live", "frozen"):
                    rec, _, _ = rollout(e, s, models["keep"], probe=mode)
                    result["probe"].append(
                        dict(rec, method=mode, switch=cut, selected=False)
                    )
    return result


def job(task):
    b, out = task
    res = run(b, checks=(b in [0, 1]))
    dst = out / f"block-{b:02}.json"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(dst)
    return b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--blocks", type=int, nargs="+", default=list(range(16)))
    parser.add_argument("--out", type=Path, default=Path("out"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use ordinary Python without -O")
    source()
    args.out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for b in pool.map(job, [(n, args.out) for n in args.blocks]):
            print("Finished block", b, flush=True)
