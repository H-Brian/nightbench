"""Small sensor check. Test one fit again with original meshes in the robot's camera."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from env import mj
from run_sim import CONDITIONS, STARTS, Push, read_model, trial


def compare(name):
    e = Push()
    e.r = mj.Renderer(e.m, 84, 84)
    w = read_model(name, 37)
    try:
        return [trial(e, w, STARTS[i])[:7] for i in range(0, 100, 9)]
    finally:
        e.close()


def write_results():
    chk = {}
    for name in CONDITIONS:
        with open(f"trials/{name}-37.csv") as stream:
            orig = {int(r["start"]): int(r["success"]) for r in csv.DictReader(stream)}
        vals = json.loads(Path(f"sensor/{name}.json").read_text())
        regular = [orig[int(r[0])] for r in vals]
        full = [r[4] for r in vals]
        chk[name] = {
            "n": len(vals),
            "simplified": sum(regular),
            "original_mesh": sum(full),
            "agree": int(np.sum(np.equal(regular, full))),
        }
    Path("sensor/results.json").write_text(json.dumps(chk, indent=2) + "\n")
    print(chk)


if __name__ == "__main__":
    Path("sensor").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as p:
        for n, res in zip(CONDITIONS, p.map(compare, CONDITIONS)):
            Path(f"sensor/{n}.json").write_text(json.dumps(res, indent=2) + "\n")
            print("Done", n, flush=True)
    if Path("trials/top_quarter-37.csv").exists():
        write_results()
