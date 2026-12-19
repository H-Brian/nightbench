"""Scene frames before any demonstrations are recorded. No task outcomes."""

import numpy as np
from bench import make
from learn import polar
from pathlib import Path

BLOCKS = 24
N = 80
FIRST = 210000
PER = 600
TEST = 241000
REPLAY = 251000
LOW = 16.0
HIGH = 39.5


def scene(env, seed):
    env.reset(seed=seed)
    xy = env._get_target_pose()[:2]
    return [seed, *xy, 100 * polar(xy)[0]]


if __name__ == "__main__":
    env = make()
    try:
        bank = np.asarray([scene(env, s) for s in range(FIRST, FIRST + PER * BLOCKS)])
        np.save("bank.npy", bank, allow_pickle=False)
        print(bank.shape, bank[:, 3].min(), bank[:, 3].max(), flush=True)
    finally:
        env.close()
