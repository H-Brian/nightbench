"""Independent of the model, random draws and simulated outcomes."""

SCREEN = tuple(range(101, 113))
TRIAL = tuple(range(201, 221))
MODES = ("reference", "repeat", "removed", "black", "masked", "zero")
TOL = 1e-5


def xy(seed):
    if seed in SCREEN:
        i = seed - 101
        return (0.225 + 0.025 * (i // 4), (-0.066, -0.022, 0.022, 0.066)[i % 4])
    if seed in TRIAL:
        i = seed - 201
        return (
            (0.22, 0.24, 0.26, 0.28)[i % 4],
            (-0.07, -0.035, 0.0, 0.035, 0.07)[(i // 4 + i % 4) % 5],
        )
    raise ValueError(seed)
