"""Check signal alignment, clipping at boundaries and scoring controls."""

from policy import offset, shift, training, model, np
import task


def check():
    e = task.make()
    assert np.isclose(e.model.opt.timestep * e._N_SUBSTEPS, 0.02)
    for i in range(32):
        for first in [7000, 7100, 7200]:
            p, target, _ = task.reset(e, i + first)
            assert np.linalg.norm(target - p[:2]) > 0.065
    # Height alone, hovering, dropping short, and final contact must fail.
    rest = (0, 0.1, 0, 0.6)
    grip = (0.055, 0.08, 1, -0.12)
    carry = (0.035, 0.015, 1, -0.12)
    placed = (0.001, 0.015, 0, 0.6)
    assert task.result(e, [grip, carry] + 15 * [placed])[2]
    for trace in [
        [rest] * 400,
        [carry] + 15 * [placed],
        [grip] + 15 * [placed],
        [grip] + 399 * [carry],
        [grip, carry] + 15 * [rest],
        [grip, carry] + 15 * [(0, 0.015, 1, 0.6)],
        [grip, carry] + 14 * [placed] + [rest],
    ]:
        assert not task.result(e, trace)[2]
    e.close()
    z = np.load("demos.npz")
    q, a = z["q"][10:], z["y"][10:]
    ref = int(np.median(offset(z["q"][:10], z["y"][:10])))
    for k in [-12, -5, 0, 5, 12]:
        obs = shift(a, k)
        est = offset(q, obs) - ref
        assert np.all(est == k)
        repaired = shift(obs, -est)
        assert np.array_equal(a[:, 12:-12], repaired[:, 12:-12])
        if k == 0:
            assert np.array_equal(a, repaired)
    print(
        "PASS: placement controls, held-out distances, timing, no-op, interior recovery"
    )
    print(sum(p.numel() for p in model().parameters()), "parameters")


if __name__ == "__main__":
    check()
