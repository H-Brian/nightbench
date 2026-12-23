"""SO-101 Nexus pickup followed by a turn, descent, release and retreat."""

import sys

sys.path.insert(0, "../pickup_handoffs")
import bench, source
import so101_nexus as sn
import numpy as np
from learn import BASE, polar

T = 400


def make():
    return bench.PickLiftEnv(
        sn.PickConfig(
            objects=[sn.CubeObject(color="red")],
            robot_colors=("black",),
            ground_colors=("gray",),
            spawn_min_radius=0.18,
            spawn_max_radius=0.225,
            spawn_angle_half_range_deg=20.0,
            reset_settle_frames=5,
        )
    )


def reset(env, seed):
    env.reset(seed=int(seed))
    start = env._get_target_pose()[:3].copy()
    r, a = polar(start[:2])
    turn = np.random.default_rng(seed + 999).uniform(0.48, 0.68)
    target = np.array([BASE + r * np.cos(a + turn), r * np.sin(a + turn)])
    assert np.linalg.norm(target - start[:2]) > 0.065
    return start, target, np.array([r, a, turn])


def expert(env, model, start, context):
    y = bench.predict(model, start[:2])[:211]
    turn = context[2]
    t = np.clip(np.arange(1, 71) / 70, 0, 1)
    arc = np.tile(y[-1], (70, 1))
    arc[:, 0] -= turn * t * t * (3 - 2 * t)
    down = y[209:158:-1].copy()
    down[:, 0] -= turn
    down[:, -1] = y[-1, -1]
    release = np.tile(down[-1], (25, 1))
    release[:, -1] = np.linspace(y[-1, -1], 0.65, 25)
    up = down[::-1].copy()[:43]
    up[:, -1] = 0.65
    return np.vstack([y, arc, down, release, up]).clip(
        env.action_space.low, env.action_space.high
    )


def step(env, u):
    env.data.ctrl[env._actuator_ids] = u.clip(
        env.action_space.low, env.action_space.high
    )
    env._advance_physics()


def score(env, start, target):
    p = env._get_target_pose()[:3]
    return (
        p[2] - start[2],
        np.linalg.norm(p[:2] - target),
        env._is_grasping() > 0.5,
        env.data.qpos[env._qpos_addrs[-1]],
    )


def result(env, trace):
    x = np.array(trace)
    assert np.isfinite(x).all() and not any(w.number for w in env.data.warning)
    lifted = ((x[:, 0] > 0.04) & (x[:, 2] > 0)).any()
    near = ((x[:, 0] > 0.02) & (x[:, 1] <= 0.04) & (x[:, 2] > 0)).any()
    last = x[-15:]
    placed = (
        lifted
        and near
        and (
            (last[:, 1] <= 0.03)
            & (abs(last[:, 0]) < 0.005)
            & (last[:, 2] == 0)
            & (last[:, 3] > 0.35)
        ).all()
    )
    return int(lifted), int(near), int(placed), round(1000 * x[-1, 1], 4)


def demonstrate(env, model, seed):
    start, target, c = reset(env, seed)
    y = expert(env, model, start, c)
    assert y.shape == (T, 6)
    trace = []
    q = []
    for u in y:
        q.append(env.data.qpos[env._qpos_addrs])
        step(env, u)
        trace.append(score(env, start, target))
    return np.array(q), y, c, result(env, trace)


if __name__ == "__main__":
    env = make()
    model = bench.fit(source.source(), range(50))
    bank = []
    results = []
    for seed in range(5100, 5250):
        q, y, c, r = demonstrate(env, model, seed)
        results.append(r)
        if r[2]:
            bank.append((q, y, c))
        if len(bank) == 90:
            break
    print(len(results), len(bank), np.mean(results, axis=0), flush=True)
    assert len(bank) == 90
    np.savez(
        "demos.npz",
        q=[b[0] for b in bank],
        y=[b[1] for b in bank],
        c=[b[2] for b in bank],
    )
    env.close()
