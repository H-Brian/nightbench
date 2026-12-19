"""Recreate a matched start with frozen weights and print both final positions."""

import argparse
import csv
import json
from pathlib import Path
from experiment import SCENARIOS, layouts, np, MuJoCo, Bullet, rollout

ROOT = Path(__file__).resolve().parent


def replay(scenario, ids):
    _, seed, hz = next(c for c in SCENARIOS if c[0] == scenario)
    policy = None
    if seed:
        model = json.loads((ROOT / "results" / f"fit-{seed}.json").read_text())
        policy = np.asarray(model["w"]), np.asarray(model["v"])
    with (ROOT / "results" / "outcomes.csv").open() as stream:
        reference = {
            (r["engine"], int(r["layout"])): r
            for r in csv.DictReader(stream)
            if r["scenario"] == scenario
        }
    for cls in [MuJoCo, Bullet]:
        sim = cls(hz, slab=scenario == "slab")
        try:
            for ix in ids:
                details = rollout(layouts()[ix], scenario, policy, hz, sim)
                orig = reference[cls.__name__, ix]
                err = max(
                    abs(details[k] - float(orig[k]))
                    for k in ("final_x", "final_y", "final_z")
                )
                print(
                    scenario,
                    ix,
                    cls.__name__,
                    f"position (mm) {1000 * details['final_x']:.2f}, {1000 * details['final_y']:.2f}, {1000 * details['final_z']:.2f}, distance {1000 * details['distance']:.2f} mm, hit {details['hit']}, max axis discrepancy {err * 1000:.6f} mm",
                )
                if details["hit"] != int(orig["hit"]) or err > 1e-6:
                    raise RuntimeError(
                        "Changed outcome or terminal position differs by more than a micrometre. Verify package versions and platform."
                    )
        finally:
            sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scenario", choices=[s[0] for s in SCENARIOS])
    p.add_argument("layouts", nargs="+", type=int)
    args = p.parse_args()
    if any(not 0 <= i < 256 for i in args.layouts):
        p.error("Layouts range from 0 to 255.")
    replay(args.scenario, args.layouts)
