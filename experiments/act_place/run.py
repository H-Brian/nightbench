"""Run on Linux with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1."""

import sys
from concurrent.futures import ProcessPoolExecutor
from policy import train
from evaluate import evaluate

MODES = ["0", "5", "fix_5", "-5", "fix_-5", "mix", "fix_mix"]
SEEDS = [101, 202, 303]


def run(job):
    mode, seed = job
    train(mode, seed, 1500)
    evaluate(mode, seed, 7000 + 100 * SEEDS.index(seed), 32)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        list(pool.map(run, [(mode, s) for s in SEEDS for mode in MODES]))
