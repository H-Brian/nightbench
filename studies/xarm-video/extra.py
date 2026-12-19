"""Optional sensitivity check. Last eight frames with simple spatial and temporal averaging.
This is a new control. It does not implement spatiotemporal attention."""

import torch
from audit import np, out

torch.set_num_threads(1)
assert (out / "complete").exists()
idx = np.load(out / "indices.npz")["last8"]
patches = np.load(out / "patches.npy", mmap_mode="r")
a = np.stack(
    [
        torch.from_numpy(patches[row].astype(np.float32))
        .reshape(-1, 384)
        .mean(0)
        .numpy()
        for row in idx
    ]
)
assert np.isfinite(a).all()
np.save(out / "latepool.npy", a)
