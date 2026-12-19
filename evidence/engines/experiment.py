"""Matched Cartesian push trials. Run on one or two CPU cores with Python 3.11."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SCENARIOS = [
    ("primary", 73, 240),
    ("half_step", 73, 480),
    ("seed74", 74, 240),
    ("seed75", 75, 240),
    ("reference", None, 240),
    ("no_motion", None, 240),
    ("slab", 73, 240),
    ("quarter_step", 73, 960),
]
# Keep dimensions in metres throughout.
B = 0.02
R = 0.016
TARGET_FRICTION = 0.45
G = 9.81
MASS = 0.08
DRIVER_MASS = 2.0


def layouts(seed=12019, count=256):
    rng = np.random.default_rng(seed)
    starts = []
    for i in range(count):
        yaw = rng.uniform(-math.pi / 4, math.pi / 4)
        theta = rng.uniform(-math.pi, math.pi)
        dst = rng.uniform(0.080, 0.225)
        behind = rng.uniform(0.06, 0.10)
        lateral = rng.uniform(-0.012, 0.012)
        c, s = math.cos(theta), math.sin(theta)
        starts.append(
            dict(
                layout=i,
                yaw=yaw,
                goal_x=dst * c,
                goal_y=dst * s,
                finger_x=-behind * c - lateral * s,
                finger_y=-behind * s + lateral * c,
            )
        )
    return starts


def teacher(x):
    """Goal-axis and side-axis commands given range, setback, and offset."""
    d, b, l = x.T
    adv = np.clip(7 * d, 0, 0.145) + 6 * (b - 0.041)
    adv = np.clip(adv, -0.10, 0.16) * np.clip(1 - abs(l) / 0.035, 0.3, 1)
    side = np.clip(-9 * l, -0.1, 0.1)
    return np.column_stack([adv, side])


def basis(x, w):
    z = (x - [0.10, 0.06, 0]) / [0.13, 0.05, 0.04]
    return np.hstack((z, np.ones((len(z), 1)), np.tanh(z @ w[:3] + w[3])))


def fit(seed):
    """Random-feature neural network. Fit both outputs by regularized least squares."""
    rng = np.random.default_rng(seed)
    x = rng.uniform([0, 0.008, -0.05], [0.25, 0.12, 0.05], (22000, 3))
    w = rng.standard_normal((4, 96)) * 1.4
    phi = basis(x, w)
    v = np.linalg.solve(phi.T @ phi + 0.01 * np.eye(phi.shape[1]), phi.T @ teacher(x))
    z = rng.uniform([0, 0.008, -0.05], [0.25, 0.12, 0.05], (2500, 3))
    return dict(
        w=w.tolist(),
        v=v.tolist(),
        seed=seed,
        heldout_mae=float(np.abs(basis(z, w) @ v - teacher(z)).mean()),
    )


def action(controller, policy, px, py, cx, cy, gx, gy, examples=None):
    dx, dy = gx - cx, gy - cy
    dist = math.hypot(dx, dy)
    if controller == "no_motion" or dist < 0.001:
        if examples is not None:
            examples.append([dist, 0.0, 0.0, 0.0, 0.0])
        return (0.0, 0.0)
    u, h = dx / dist, dy / dist
    b = u * (cx - px) + h * (cy - py)
    l = -h * (px - cx) + u * (py - cy)
    if controller == "reference":
        adv, side = teacher(np.array([[dist, b, l]]))[0]
    else:
        w, v = policy
        z = np.array([(dist - 0.10) / 0.13, (b - 0.06) / 0.05, l / 0.04, 1.0])
        adv, side = z @ v[:4] + np.tanh(z @ w) @ v[4:]
    speed = max(1.0, math.hypot(adv, side) / 0.17)
    if examples is not None:
        examples.append([dist, b, l, adv / speed, side / speed])
    return ((u * adv - h * side) / speed, (h * adv + u * side) / speed)


class MuJoCo:
    def __init__(self, hz, slab=False):
        import mujoco as m

        floor = (
            '<geom type="box" size="1 1 .1" pos="0 0 -.1"/>'
            if slab
            else '<geom type="plane" size="1 1 .1"/>'
        )
        self.m = m
        self.model = m.MjModel.from_xml_string(f"""
        <mujoco>
          <option timestep="{1 / hz}" gravity="0 0 {-G}" iterations="50" cone="elliptic" integrator="Euler"/>
          <default><geom friction="{TARGET_FRICTION} 0 0" condim="3"/></default>
          <worldbody>
            {floor}
            <body pos="0 0 {B}"><freejoint/><geom type="box" size="{B} {B} {B}" mass="{MASS}"/></body>
            <body pos="-.08 0 {B}"><freejoint/><geom type="sphere" size="{R}" mass="{DRIVER_MASS}"/></body>
          </worldbody>
        </mujoco>""")
        self.d = m.MjData(self.model)
        assert np.allclose(self.model.body_inertia[1], MASS * (2 * B) ** 2 / 6)

    def init(self, start):
        self.m.mj_resetData(self.model, self.d)
        yaw = start["yaw"] * 0.5
        self.d.qpos[3:7] = [math.cos(yaw), 0, 0, math.sin(yaw)]
        self.d.qpos[7:9] = [start["finger_x"], start["finger_y"]]

    def position(self):
        return tuple(self.d.qpos[:3])

    def step(self, x, y, vx, vy):
        self.d.qpos[7:] = [x, y, B, 1.0, 0.0, 0.0, 0.0]
        self.d.qvel[6:] = [vx, vy, 0.0, 0.0, 0.0, 0.0]
        self.m.mj_step(self.model, self.d)
        if self.d.warning.number.any():
            raise ArithmeticError("MuJoCo numerical warning")

    def close(self):
        pass


class Bullet:
    def __init__(self, hz, slab=False):
        import pybullet as p

        self.p = p
        self.hz = hz
        self.slab = slab
        self.cid = p.connect(p.DIRECT)
        assert self.cid == 0

    def init(self, start):
        p = self.p
        p.resetSimulation()
        p.setGravity(0.0, 0.0, -G)
        p.setTimeStep(1 / self.hz)
        p.setPhysicsEngineParameter(
            numSolverIterations=50,
            deterministicOverlappingPairs=1,
            enableConeFriction=1,
        )
        plane = (
            p.createCollisionShape(p.GEOM_BOX, halfExtents=[1.0, 1.0, 0.1])
            if self.slab
            else p.createCollisionShape(p.GEOM_PLANE, planeNormal=[0.0, 0.0, 1.0])
        )
        box = p.createCollisionShape(p.GEOM_BOX, halfExtents=[B, B, B])
        ball = p.createCollisionShape(p.GEOM_SPHERE, radius=R)
        floor = p.createMultiBody(
            0.0, plane, basePosition=[0.0, 0.0, -0.1 if self.slab else 0.0]
        )
        yaw = start["yaw"] * 0.5
        self.cube = p.createMultiBody(
            MASS,
            box,
            basePosition=[0.0, 0.0, B],
            baseOrientation=[0.0, 0.0, math.sin(yaw), math.cos(yaw)],
        )
        self.finger = p.createMultiBody(
            DRIVER_MASS, ball, basePosition=[start["finger_x"], start["finger_y"], B]
        )
        for body in (floor, self.cube, self.finger):
            p.changeDynamics(
                body,
                -1,
                lateralFriction=math.sqrt(TARGET_FRICTION),
                spinningFriction=0.0,
                rollingFriction=0.0,
                restitution=0.0,
                linearDamping=0.0,
                angularDamping=0.0,
                activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING,
            )
        assert np.allclose(p.getDynamicsInfo(self.cube, -1)[2], MASS * (2 * B) ** 2 / 6)

    def position(self):
        return self.p.getBasePositionAndOrientation(self.cube)[0]

    def step(self, x, y, vx, vy):
        self.p.resetBasePositionAndOrientation(
            self.finger, [x, y, B], [0.0, 0.0, 0.0, 1.0]
        )
        self.p.resetBaseVelocity(self.finger, [vx, vy, 0.0], [0.0, 0.0, 0.0])
        self.p.stepSimulation()

    def close(self):
        self.p.disconnect(self.cid)


def rollout(start, controller, policy, hz, sim, examples=None):
    px, py, gx, gy = map(start.get, ("finger_x", "finger_y", "goal_x", "goal_y"))
    sim.init(start)
    assert np.allclose(sim.position(), [0, 0, B], atol=1e-12)
    near = math.inf
    zmax = B
    for k in range(40):
        cx, cy, cz = sim.position()
        vx, vy = action(controller, policy, px, py, cx, cy, gx, gy, examples)
        if k == 0:
            first_x, first_y = vx, vy
        for _ in range(hz // 20):
            sim.step(px, py, vx, vy)
            px += vx / hz
            py += vy / hz
        cx, cy, cz = sim.position()
        zmax = max(zmax, cz)
        near = min(near, math.hypot(gx - cx, gy - cy))
    distance = math.hypot(gx - cx, gy - cy)
    assert np.all(np.isfinite([cx, cy, cz, distance])) and 0 < cz < 0.5
    return dict(
        first_vx=first_x,
        first_vy=first_y,
        final_x=cx,
        final_y=cy,
        final_z=cz,
        distance=distance,
        nearest=near,
        max_center_z=zmax,
        hit=int(distance <= 0.020),
    )


def run(job):
    engine, name, seed, hz, path = job
    out = Path(path)
    policy = None
    digest = "none"
    if seed:
        data = (out / f"fit-{seed}.json").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        model = json.loads(data)
        policy = np.array(model["w"]), np.array(model["v"])
    sim = {"MuJoCo": MuJoCo, "Bullet": Bullet}[engine](hz, slab=name == "slab")
    results = []
    try:
        for start in layouts():
            rec = rollout(start, name, policy, hz, sim)
            results.append(
                dict(scenario=name, engine=engine, hz=hz, fit_id=digest, **start, **rec)
            )
        if name == "primary":
            for start, row in zip(layouts()[:16], results):
                rec = rollout(start, name, policy, hz, sim)
                assert all(rec[key] == row[key] for key in rec)
    finally:
        sim.close()
    print(name, engine, sum(r["hit"] for r in results), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path)
    parser.add_argument("--jobs", type=int, choices=[1, 2], default=1)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Keep Python assertions enabled.")
    for package, pin in (
        ("numpy", "1.26.4"),
        ("pybullet", "3.2.7"),
        ("mujoco", "3.3.7"),
    ):
        assert version(package) == pin
    args.dir.mkdir(exist_ok=False, parents=True)
    for seed in (73, 74, 75):
        dest = args.dir / f"fit-{seed}.json"
        if args.refit:
            dest.write_text(json.dumps(fit(seed)) + "\n")
        else:
            dest.write_bytes((ROOT / "results" / dest.name).read_bytes())
    jobs = [
        (eng, *plan, str(args.dir))
        for plan in SCENARIOS
        for eng in ("MuJoCo", "Bullet")
    ]
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = [r for chunk in ex.map(run, jobs) for r in chunk]
    with (args.dir / "outcomes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
