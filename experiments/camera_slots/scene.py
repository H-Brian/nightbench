# ruff: noqa: E402  -- EGL selection and source verification must precede simulation imports.
"""Local SO-101 cube pickup pilot. Adapted to the scoring and camera setup in
https://github.com/zwaneiz/so101-vla-pickplace/blob/8df25f827c2141b22a762c4a8ecc33fbbe6a48ca/pickplace_v2/scripts/eval_pick.py
Only MuJoCo is driven. No physical interfaces.
"""

import os

for key, val in {
    "MUJOCO_GL": "egl",
    "PYOPENGL_PLATFORM": "egl",
    "LIBGL_ALWAYS_SOFTWARE": "1",
    "LP_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(key, val)
from fetch_scene import check

check()
import mujoco
import numpy as np
from so101_nexus_core.config import PickAndPlaceConfig
from so101_nexus_core.observations import (
    ObjectOffset,
    ObjectPose,
    OverheadCamera,
    TargetOffset,
    TargetPosition,
)

from src.controller import (
    OH_AZIMUTH,
    OH_DISTANCE,
    OH_ELEVATION,
    PLACE_LEFT_XY,
    PLACE_RIGHT_XY,
    make_wrist_cam,
)
from src.physics_v3 import harden_grip
from src.two_disc_env import TwoDiscPickPlaceEnv


class PickScene:
    """50 Hz joint-position control, angles in radians. Views are RGB uint8, HWC."""

    def __init__(self):
        config = PickAndPlaceConfig(
            obs_mode="visual",
            observations=[
                TargetPosition(),
                ObjectPose(),
                ObjectOffset(),
                TargetOffset(),
                make_wrist_cam(),
                OverheadCamera(width=224, height=224),
            ],
        )
        self.env = e = TwoDiscPickPlaceEnv(config=config, render_mode="rgb_array")
        self.physics = harden_grip(e, impratio=10.0, friction_mult=3.0)
        assert e.control_mode == "pd_joint_pos" and len(e._actuator_ids) == 6
        assert abs(e.model.opt.timestep * e._N_SUBSTEPS - 0.02) < 1.0e-10
        self.cq = e._cube_qpos_addr
        self.observe = e._get_obs
        # Images are only consumed at fresh planning instants. Physics, contact
        # checks and rewards still update at each control step.
        e._get_obs = lambda: None
        self.steps = None

    def _read(self):
        raw = self.observe()
        s = np.asarray(raw["state"], dtype=np.float32).copy()
        assert s.shape == (6,) and np.isfinite(s).all()
        a, b = raw["overhead_camera"], raw["wrist_camera"]
        assert all(x.shape == (224, 224, 3) and x.dtype == np.uint8 for x in (a, b))
        return s, a.copy(), b.copy()

    def reset(self, seed, xy=None):
        e = self.env
        if xy is None:
            xy = (0.25, 0.0)
        e.reset(seed=int(seed))
        e.data.qpos[self.cq : self.cq + 3] = [*xy, e.cube_half_size]
        for body, loc in (
            (e._target_body_id, PLACE_LEFT_XY),
            (e._target2_body_id, PLACE_RIGHT_XY),
        ):
            e.model.body_pos[body] = [*loc, 0.006]
        mujoco.mj_forward(e.model, e.data)
        cam = e._overhead_obs_cam
        cam.azimuth, cam.elevation, cam.distance = OH_AZIMUTH, OH_ELEVATION, OH_DISTANCE
        cam.lookat[:] = [0.25, 0.0, 0.05]
        self.steps = self.n_clipped = self.hold = self.longest = 0
        self.grasped = False
        self.max_height = self.grasp_height = 0.0
        self.min_tcp = float("inf")
        self.first_lift = None
        return self._read()

    def step(self, actions):
        """Execute all controls in the chunk and observe again at its end."""
        if self.steps is None:
            raise RuntimeError("Call reset first")
        arr = np.asarray(actions, dtype=np.float32)
        if (
            arr.ndim != 2
            or arr.shape[1] != 6
            or len(arr) == 0
            or not np.isfinite(arr).all()
        ):
            raise ValueError("Expected a finite N by 6 sequence")
        e = self.env
        for a in arr:
            clipped = np.clip(a, e.action_space.low, e.action_space.high)
            self.n_clipped += int(not np.allclose(a, clipped, atol=1.0e-5))
            _, _, _, _, info = e.step(clipped)
            self.steps += 1
            z = float(e.data.qpos[self.cq + 2] - e.cube_half_size)
            grasp = bool(info["is_grasped"] > 0.5)
            self.grasped |= grasp
            self.min_tcp = min(self.min_tcp, float(info["tcp_to_obj_dist"]))
            self.max_height = max(self.max_height, z)
            if grasp:
                self.grasp_height = max(self.grasp_height, z)
            self.hold = self.hold + 1 if grasp and z >= 0.03 else 0
            if self.hold and self.first_lift is None:
                self.first_lift = self.steps
            self.longest = max(self.longest, self.hold)
        return self._read()

    def metrics(self):
        # Original test allows grasp and peak height at separate times.
        # Also count simultaneous contact and sustained lift as stricter checks.
        return dict(
            success=self.grasped and self.max_height >= 0.03,
            steps=self.steps,
            grasped=self.grasped,
            max_height=self.max_height,
            min_tcp=self.min_tcp if self.steps else None,
            n_clipped=self.n_clipped,
            max_height_while_grasped=self.grasp_height,
            first_lift_step=self.first_lift,
            longest_hold_steps=self.longest,
            held_200ms=self.longest >= 10,
            final_grasped_above_3cm=self.hold > 0,
        )

    def close(self):
        self.env.close()
