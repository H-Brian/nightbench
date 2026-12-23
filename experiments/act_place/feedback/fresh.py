"""Post hoc replication on different scene seeds, with the trained models fixed."""

import sys
from concurrent.futures import ProcessPoolExecutor

from sprint import SEEDS, evaluate


def replay(item):
    kind, seed = item
    evaluate(kind, "0", seed, fresh=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(
            pool.map(
                replay,
                [
                    (k, s)
                    for k in ("clock", "joints", "both", "history", "vision")
                    for s in SEEDS
                ],
            )
        )
