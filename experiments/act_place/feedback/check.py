"""Check causal indexing against an independent replay of the first training scene."""

from sprint import Camera, inputs, np, policy, task, torch, training

d = np.load("demos.npz")
e = task.make()
_, _, c = task.reset(e, 5110)
cam = Camera(e)
policy.PHASE[:] = np.nan
(x, ctx, y), _ = training("both.0")
assert torch.isfinite(ctx).all()
hist = []
for t, u in enumerate(d["y"][10]):
    if t % 10 == 0:
        q = e.data.qpos[e._qpos_addrs]
        hist.append(q)
        img = cam.read()
        a = inputs(
            q, hist[max(0, len(hist) - 3)], hist[max(0, len(hist) - 7)], img, "both"
        )
        np.testing.assert_allclose(a, ctx[0, t, 3:].numpy(), atol=1e-6)
        assert np.all(inputs(q, q, q, img, "history") == 0)
        assert np.all(inputs(q, q, q, img, "vision")[:9] == 0)
    task.step(e, u)
cam.close()
e.close()
print(
    "PASS: 40 online decisions match training features with elapsed-time values poisoned"
)
