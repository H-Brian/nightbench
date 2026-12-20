"""Paired MuJoCo camera timing experiment. Uses a simple fitted image localizer."""
import argparse
import csv
import hashlib
from pathlib import Path

import mujoco as mj
import numpy as np

from recount import SCHEDULES, cases, summarize

HERE = Path(__file__).resolve().parent
N = 128


def centroid(image):
    mask = (image[:, :, 0] > 140) & (image[:, :, 1] < 90) & (image[:, :, 2] < 90)
    x = np.nonzero(mask)[1]
    if len(x) < 20:
        raise ValueError("Cube occluded")
    return (x.mean() + 0.5 - N / 2) / (N / 2)


def features(views):
    u, v = map(centroid, views)
    return np.array([1.0, u, v, u * u, v * v, u * v])


def scene(m, xy):
    d = mj.MjData(m)
    d.joint("cube_free").qpos[:2] = xy
    mj.mj_forward(m, d)
    mj.mj_step(m, d, nstep=60)
    mj.mj_forward(m, d)
    return d


def cameras(r, d):
    frames = []
    for name in ("front", "side"):
        r.update_scene(d, camera=name)
        frames.append(r.render().copy())
    return frames


def fit(m, r):
    design = []
    labels = []
    grid = np.linspace(-0.09, 0.09, 7)
    for x in grid:
        for y in grid:
            views = cameras(r, scene(m, [x, y]))
            design.append(features(views))
            labels.append([x, y])
    w, _, rank, _ = np.linalg.lstsq(design, labels, rcond=None)
    assert rank == 6
    return w


def contacts(m, d):
    """Both pads must touch. Also record the smaller of their summed normal forces."""
    cube = m.geom("red").id
    pads = {m.geom("pad_l").id, m.geom("pad_r").id}
    seen = set()
    forces = {p: 0.0 for p in pads}
    for i, contact in enumerate(d.contact):
        if contact.dist <= 0 and cube in contact.geom:
            seen.update(contact.geom)
            force = np.zeros(6)
            mj.mj_contactForce(m, d, i, force)
            for pad in pads:
                if pad in contact.geom:
                    forces[pad] += force[0]
    return pads <= seen, min(forces.values())


def ramp(t, start, duration):
    return min(1.0, max(0.0, (t - start) / duration))


def trial(m, r, weights, xy, looks, onset):
    d = scene(m, xy)
    z0 = d.body("cube").xpos[2]
    initial = hashlib.sha256(d.qpos.tobytes() + d.qvel.tobytes()).hexdigest()[:16]
    cube = m.body("cube").id
    held = []
    target = np.zeros(2)
    for k in range(950):
        t = k * 0.002
        ms = 2 * k
        if ms in looks:
            mj.mj_forward(m, d)
            target = features(cameras(r, d)) @ weights
        if k == 300:
            # Refresh physics for every schedule at 600 ms, including ones
            # without a look. The controller gets no extra images here.
            mj.mj_forward(m, d)
        d.ctrl[:2] = target
        d.ctrl[2] = -0.132 * ramp(t, 0.45, 0.4) + 0.125 * ramp(t, 1.15, 0.4)
        d.ctrl[3:] = 0.031 * ramp(t, 0.88, 0.16)
        d.xfrc_applied[cube, 1] = float(onset >= 0 and onset <= ms < onset + 30)
        mj.mj_step(m, d)
        if k == 400:
            # Diagnostic read at 800 ms. The controller never receives it.
            shifted = d.body("cube").xpos[1]
        if k >= 825:
            held.append((d.body("cube").xpos[2] - z0, *contacts(m, d)))

    z, contact, normal = zip(*held)
    return dict(
        start=initial,
        success=int(min(z) >= 0.05 and all(contact)),
        contact_ticks=sum(contact),
        min_lift_mm=f"{min(z) * 1000:.6f}",
        min_force_N=f"{min(normal):.6f}",
        shift_mm=f"{(shifted - xy[1]) * 1000:.6f}",
        aim_error_mm=f"{(target[1] - shifted) * 1000:.6f}",
    )


def run():
    m = mj.MjModel.from_xml_path(str(HERE / "bench.xml"))
    if not np.isclose(m.opt.timestep, 0.002):
        raise ValueError("The test requires 2 ms physics steps")
    positions = np.random.default_rng(9002).uniform(-0.05, 0.05, size=(16, 2))
    rows = []
    with mj.Renderer(m, height=N, width=N) as r:
        weights = fit(m, r)
        for onset, i, name in cases():
            item = trial(m, r, weights, positions[i], SCHEDULES[name], onset)
            rows.append(dict(push_ms=onset, position=i, schedule=name, **item))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New file for per-trial measurements")
    dest = parser.parse_args().output
    if dest.exists():
        parser.error("Please choose a new output file")
    records = run()
    summarize(records)
    with dest.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
