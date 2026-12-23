"""Exploratory timing runs for the simpler movement-history policy."""

import sys
from concurrent.futures import ProcessPoolExecutor

from sprint import CASES, SEEDS, run

if __name__ == "__main__":
    jobs = [
        ("history", m, s)
        for kind, m in CASES
        if kind == "both" and m != "0"
        for s in SEEDS
    ]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(run, jobs))
