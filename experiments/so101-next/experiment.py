"""Generate actual teacher recordings and run fixed-budget matched controller tests."""

import os

for k in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "LP_NUM_THREADS",
]:
    os.environ[k] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import argparse, json, time, hashlib
import numpy as np
from bench import make, fit, play, predict
from learn import polar
from design import source, METHODS
from bank import BLOCKS, N, TEST, REPLAY


def verify_lock():
    if not __debug__:
        raise ValueError("Use ordinary Python without -O")
    for line in Path("LOCK").read_text().splitlines():
        sha, name = line.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != sha:
            raise ValueError("Unexpected change to " + name)


@lru_cache(1)
def inputs():
    records = source()
    return (
        make(),
        records,
        fit(records, range(50)),
        json.loads(Path("choices.json").read_text()),
    )


def save(path, **kw):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **kw)
    tmp.replace(path)


def collect(i, dest):
    env, ds, teacher, choices = inputs()
    block = choices["new"][i]
    keys = sorted(map(int, block["cm"]))
    demos = []
    states = []
    logs = []
    for seed in keys:
        initial, trace = play(env, teacher, seed)
        r, ang = polar(initial[:2])
        assert abs(100 * r - block["cm"][str(seed)]) < 1e-9
        commands = np.clip(
            predict(teacher, initial[:2]), env.action_space.low, env.action_space.high
        )
        demos.append(commands[:211])
        states.append(initial)
        logs.append(trace)
    save(dest, seeds=keys, initial=states, commands=demos, trace=logs)


def student(data, ids):
    idx = [data["seeds"].tolist().index(i) for i in ids]
    xy = data["initial"][idx, :2]
    y = data["commands"][idx].copy()
    ra = np.array([polar(p) for p in xy])
    y[:, :, 0] += ra[:, 1, None] * np.clip(np.arange(211) / 90, 0, 1)
    return (ra[:, 0], y, 0.047)


def job(task):
    phase, i, m = task
    if phase == "collect":
        path = Path("results") / f"demo-{i:02d}.npz"
    else:
        path = Path("results") / f"{phase}-{i:02d}-{m}.npz"
    if path.exists():
        return
    if phase == "collect":
        collect(i, path)
        return
    env, ds, _, choices = inputs()
    arch = phase == "archive"
    seeds = np.arange(N) + (REPLAY if arch else TEST) + N * i
    ids = choices["archive" if arch else "new"][i][m]
    if arch:
        model = fit(ds, ids)
    else:
        with np.load(Path("results") / f"demo-{i:02d}.npz") as data:
            model = student(data, ids)
    sigma = 0.005 if phase == "noise" else 0.0
    init, logs = map(np.stack, zip(*[play(env, model, s, noise=sigma) for s in seeds]))
    save(
        path,
        seeds=seeds,
        ids=ids,
        sigma=sigma,
        initial=init,
        height=logs[:, :, 0],
        grip=logs[:, :, 1].astype("uint8"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip complete result files in a partially completed run.",
    )
    args = parser.parse_args()
    verify_lock()
    dest = Path("results")
    dest.mkdir(exist_ok=True)
    if list(dest.glob("*.npz")) and not args.resume:
        raise ValueError("Use a clean result directory or explicitly resume")
    tic = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for phase in ("collect", "exact", "archive", "noise"):
            tasks = [
                (phase, i, m)
                for i in range(BLOCKS)
                for m in ([""] if phase == "collect" else METHODS)
            ]
            pending = [pool.submit(job, t) for t in tasks]
            for n, f in enumerate(as_completed(pending), 1):
                f.result()
                if n % 8 == 0:
                    print(
                        phase,
                        n,
                        len(tasks),
                        round(time.monotonic() - tic, 1),
                        flush=True,
                    )
