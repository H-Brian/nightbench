from concurrent.futures import ProcessPoolExecutor

import numpy as np
from camera import Camera

import task


def render(block):
    z = np.load("demos.npz")
    e = task.make()
    task.reset(e, 5100)
    camera = Camera(e)
    records = []
    for i in range(10 + 20 * block, 30 + 20 * block):
        _, _, c = task.reset(e, 5100 + i)
        np.testing.assert_allclose(c, z["c"][i], atol=1e-9)
        for q, u in zip(z["q"][i], z["y"][i]):
            np.testing.assert_allclose(q, e.data.qpos[e._qpos_addrs], atol=1e-9)
            records.append(camera.read())
            task.step(e, u)
    camera.close()
    e.close()
    return np.array(records).reshape(20, 400, 4)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        data = np.concatenate(list(pool.map(render, range(4))))
    print(data.shape, data[:, :, 3].mean())
    np.save("feedback/visual.npy", data)
