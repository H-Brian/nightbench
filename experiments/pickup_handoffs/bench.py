import numpy as np
import mujoco as mj
import so101_nexus as sn
from so101_nexus.mujoco.pick_env import PickLiftEnv


def make():
    colors = ["red", "orange", "yellow", "green", "blue", "purple", "black", "white"]
    return PickLiftEnv(
        sn.PickConfig(
            objects=[sn.CubeObject(color=c) for c in colors],
            robot_colors=("black",),
            ground_colors=("gray",),
            spawn_min_radius=0.1,
            spawn_max_radius=0.3,
            spawn_angle_half_range_deg=90.0,
            reset_settle_frames=5,
        )
    )


from learn import polar
from so101_nexus.lerobot_dataset import dataset_row_to_sim_qpos


def aligned(item):
    c = item["c"]
    a = dataset_row_to_sim_qpos(item["a"])
    after = len(a) - 1 - c
    idx = np.concatenate(
        [
            np.linspace(0, c - 50, 101)[:-1],
            np.arange(c - 50, c + 1),
            np.linspace(c, c + after, 61)[1:],
        ]
    )
    y = np.column_stack([np.interp(idx, np.arange(len(a)), q) for q in a.T])
    p = np.clip(np.arange(len(y)) / 90, 0, 1)
    y[:, 0] += item["ang"] * p
    return y


def fit(data, ids, band=0.047):
    x = np.array([data[i]["r"] for i in ids])
    y = np.stack([aligned(data[i]) for i in ids])
    return x, y, band


def predict(model, xy):
    x, y, band = model
    r, theta = polar(xy)
    u = (x - r) / band
    z = np.column_stack([np.ones_like(u), u, u * u])
    w = np.exp(-0.5 * (u**2 - np.min(u**2)))
    coefs = np.linalg.solve((z.T * w) @ z + np.diag([0, 0.025, 0.18]), (z.T * w))[0]
    pred = (coefs @ y.reshape(len(x), -1)).reshape(y.shape[1:])
    p = np.clip(np.arange(len(pred)) / 90, 0, 1)
    pred[:, 0] -= theta * p
    return np.vstack([pred, np.repeat(pred[[-1]], 15, axis=0)])


def play(env, model, start, watch=None, noise=0.0):
    v, _ = env.reset(seed=int(start))
    initial = env._get_target_pose()
    # Joint-position control. Evaluate contact after each four-substep action.
    offset = noise * np.random.default_rng(int(start) + 739000).standard_normal(2)
    y = predict(model, initial[:2] + offset)
    cmds = np.clip(y, env.action_space.low, env.action_space.high)
    trace = []
    for j, cmd in enumerate(cmds):
        env.data.ctrl[env._actuator_ids] = cmd
        env._advance_physics()
        h = env._get_target_pose()[2] - initial[2]
        g = env._is_grasping() > 0.5 if h > 0.05 else False
        trace.append((h, g))
        if watch:
            watch(env, j, h, g)
    if not np.isfinite(trace).all() or any(w.number for w in env.data.warning):
        raise RuntimeError("Bad simulation")
    return initial, np.array(trace)
