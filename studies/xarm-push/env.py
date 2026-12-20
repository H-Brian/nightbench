"""FOWM xArm Push scoring and action interface, ported to MuJoCo 3.3.7.
Adapted from SimXarm by Nicklas Hansen & Yanjie Ze and FOWM by Yunhai Feng.
See LICENSE-SIMXARM and LICENSE-FOWM."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "1")
import mujoco as mj
import numpy as np


class Push:
    def __init__(self):
        self.m = m = mj.MjModel.from_xml_path(
            "fowm-main/benchmarks/simxarm/simxarm/task/assets/push.xml"
        )
        assert (
            m.nmocap == 1
            and m.eq_type[0] == mj.mjtEq.mjEQ_WELD
            and m.eq_obj2id[0] == m.body("link7").id
        )
        m.eq_data[0, :] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        self.d = d = mj.MjData(m)
        self.grip = d.site("grasp").xpos
        self.kn = d.joint("right_outer_knuckle_joint").qpos
        self.obj = d.site("object_site").xpos
        self.arm = d.body("link7")
        self.r = None

    def state(self):
        return np.concatenate((self.grip, self.kn))

    def reset(self, seed):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        rng = np.random.default_rng(seed)
        d.mocap_pos[0] = [1.280, 0.295, 0.735] + rng.uniform(-0.05, 0.05, 3)
        d.mocap_quat[0] = [0, 1, 0, 0]
        d.ctrl[:] = 1.0
        d.joint("object_joint0").qpos[:3] = [1.405, 0.30, 0.56625] + np.r_[
            rng.uniform(-0.08, 0.08, 2), 0.0
        ]
        self.goal = (
            np.array([1.600, 0.200, 0.545]) + np.r_[rng.uniform(-0.10, 0.10, 2), 0.0]
        )
        m.site("target0").pos[:] = self.goal
        mj.mj_step(m, d, 200)
        mj.mj_forward(m, d)

    def frame(self):
        if self.r is None:
            from quick import visual_model

            self.v = visual_model(self.m)
            self.r = mj.Renderer(self.v, 84, 84)
        self.r.update_scene(self.d, camera="camera0")
        return self.r.render()

    def close(self):
        if self.r is not None:
            self.r.close()

    def step(self, action):
        m, d = self.m, self.d
        action = np.clip(action, -1.0, 1.0)
        return_sum = 0
        for _ in range(2):
            a = action.copy()
            a[(self.grip > [1.70, 0.6, 1.20]) & (a > 0)] = 0.0
            a[(self.grip < [1.25, 0.0, 0.20]) & (a < 0)] = 0.0
            d.mocap_pos[0] = self.arm.xpos + a / 20
            d.mocap_quat[0] = self.arm.xquat + [0.0, 1.0, 0.0, 0.0]
            d.ctrl[:] = 1.0
            mj.mj_step(m, d, 40)
            mj.mj_forward(m, d)
            dist = np.linalg.norm(self.obj - self.goal)
            return_sum -= dist + 0.15 * (action @ action)
        return dist, return_sum
