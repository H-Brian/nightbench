"""Exploratory ablation after seeing the first primary batch. Linux fork."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
import os
import sys
from run import SEEDS, MODES, run
from policy import PHASE

if __name__ == "__main__":
    PHASE.fill(0)
    folder = Path("no_clock")
    folder.mkdir(exist_ok=True)
    for name in ("demos.npz", "modeling_act.py"):
        file = folder / name
        if not file.exists():
            file.symlink_to(Path("..") / name)
        assert file.samefile(name)
    os.chdir(folder)
    with ProcessPoolExecutor(
        max_workers=int(sys.argv[1]), mp_context=mp.get_context("fork")
    ) as pool:
        list(
            pool.map(
                run,
                [
                    (m, s)
                    for s in SEEDS
                    for m in MODES
                    if not Path(f"{m}_{s}.csv").exists()
                ],
            )
        )
