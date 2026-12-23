"""Paired diagnostic on trained clean models, with a frozen visual or zero movement input."""

from concurrent.futures import ProcessPoolExecutor

from sprint import SEEDS, evaluate, policy


def probe(item):
    name, seed = item
    policy.PHASE.fill(0)
    evaluate("both", "0", seed, probe=name)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(
            pool.map(probe, [(name, s) for name in ("frozen", "static") for s in SEEDS])
        )
