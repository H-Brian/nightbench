"""Exploratory magnitude control for the mixed condition."""

import sys
from concurrent.futures import ProcessPoolExecutor
from run import SEEDS, run

MODES = ["12", "fix_12", "-12", "fix_-12"]
if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        list(pool.map(run, [(mode, s) for s in SEEDS for mode in MODES]))
