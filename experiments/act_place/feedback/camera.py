import mujoco as mj
import numpy as np


class Camera:
    def __init__(self, e):
        self.e = e
        m = e.model
        m.vis.quality.offsamples = 0
        m.vis.quality.shadowsize = 128
        # Draw collision primitives instead of dense display meshes.
        for i in range(m.ngeom):
            g = m.geom(i)
            if (
                i == 0
                or g.type[0] == mj.mjtGeom.mjGEOM_MESH
                or not g.contype[0]
                and i not in e._obj_geom_ids
            ):
                g.group[0] = 5
            elif i not in e._obj_geom_ids:
                g.rgba[:] = [0.25, 0.25, 0.25, 1]
        self.r = mj.Renderer(m, 96, 96)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[5] = 0
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [0.33, 0.106, 0.055]
        self.cam.distance = 0.64
        self.cam.azimuth = 180
        self.cam.elevation = -24

    def image(self):
        self.r.update_scene(self.e.data, camera=self.cam, scene_option=self.opt)
        self.r.scene.flags[:] = 0
        return self.r.render()

    def read(self):
        im = self.image().astype("int16")
        y, x = np.where(im[:, :, 0] - im[:, :, 1] > 30)
        if len(x) < 3:
            return np.zeros(4)
        return np.array([(x.mean() - 48) / 40, (y.mean() - 48) / 15, len(x) / 35, 1.0])

    def close(self):
        self.r.close()
