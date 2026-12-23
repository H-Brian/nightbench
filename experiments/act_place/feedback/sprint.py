"""Run from experiments/act_place with PYTHONPATH=. and MUJOCO_GL=egl."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from camera import Camera

import policy
import task

SEEDS = [101, 202, 303]
CASES = [("both", m) for m in ("0", "mix", "fix_mix", "5", "fix_5", "12", "fix_12")] + [
    ("history", "0"),
    ("vision", "0"),
]
base_training = policy.training


def inputs(q, short, long, image, kind):
    a = (q - short) / np.array([0.16, 0.27, 0.26, 0.10, 0.22, 0.35])
    b = (q - long)[..., [0, 1, 5]] / np.array([0.45, 0.6, 0.6])
    v = image * np.array([1, 1, 0.4, 0.3])
    if kind == "vision":
        a, b = np.zeros_like(a), np.zeros_like(b)
    if kind == "history":
        v = np.zeros_like(v)
    return np.concatenate([a, b, v], axis=-1)


def training(name):
    kind, mode = name.split(".", 1)
    (x, e, y), stats = base_training(mode)
    q = np.load("demos.npz")["q"][10:]
    visual = np.load("feedback/visual.npy")
    t = np.arange(400)
    extra = inputs(
        q, q[:, np.maximum(0, t - 20)], q[:, np.maximum(0, t - 60)], visual, kind
    )
    e[:, :, 3:] = torch.tensor(extra, dtype=e.dtype)
    return (x, e, y), stats


@torch.no_grad()
def evaluate(kind, mode, seed, probe=None, fresh=False, audit=False):
    path = f"{kind}.{mode}_{seed}.pt"
    if kind == "clock":
        path = f"{mode}_{seed}.pt"
    if kind == "joints":
        path = f"no_clock/{mode}_{seed}.pt"
    params, stats = torch.load(path, weights_only=True)
    net = policy.model()
    net.load_state_dict(params)
    net.eval()
    xm, xs, ym, ys, cm, cs = [v.numpy() for v in stats]
    e = task.make()
    first = (8000 if fresh else 7000) + 100 * SEEDS.index(seed)
    task.reset(e, first)
    cam = Camera(e) if kind in ("both", "vision") else None
    rows = []
    traces = {}
    for scene in range(first, first + 32):
        start, target, c = task.reset(e, scene)
        trace = []
        states = []
        visible = 0
        first_image = cam.read() if probe == "frozen" else None
        for chunk in range(40):
            q = e.data.qpos[e._qpos_addrs].copy()
            states.append(q)
            image = (
                first_image
                if probe == "frozen"
                else (cam.read() if cam else np.zeros(4))
            )
            visible += int(image[3])
            features = inputs(
                q,
                states[max(0, len(states) - 3)],
                states[max(0, len(states) - 7)],
                image,
                kind,
            )
            if kind == "clock":
                features = policy.PHASE[chunk * 10]
            if kind == "joints":
                features.fill(0)
            if probe == "static":
                features[:9] = 0
            env = np.r_[(c - cm) / cs, features]
            a = net(
                {
                    "s": torch.Tensor(((q - xm) / xs)[None]),
                    "env": torch.Tensor(env[None]),
                }
            )[0][0].numpy()
            for cmd in a * ys + ym:
                task.step(e, cmd)
                trace.append(task.score(e, start, target))
        if audit:
            traces[scene] = np.array(trace)
        r = task.result(e, trace)
        last = np.array(trace[-15:])
        rows.append(
            [
                probe or kind,
                mode,
                seed,
                scene,
                *r,
                visible,
                int(last[:, 2].any()),
                int((last[:, 3] > 0.35).all()),
            ]
        )
    if cam:
        cam.close()
    e.close()
    if audit:
        return rows, traces
    label = ("fresh_" if fresh else "") + (probe or kind)
    print(
        "done",
        label,
        mode,
        seed,
        np.array(rows)[:, 4:7].astype(int).sum(axis=0),
        flush=True,
    )
    with open(f"feedback/{label}.{mode}_{seed}.csv", "w") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def run(job):
    kind, mode, seed = job
    policy.PHASE.fill(0)
    policy.training = training
    policy.train(kind + "." + mode, seed, 1500)
    evaluate(kind, mode, seed)


if __name__ == "__main__":
    jobs = [(kind, m, s) for kind, m in CASES for s in SEEDS]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(run, jobs))
