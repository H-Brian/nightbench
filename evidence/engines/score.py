"""Rescore saved final positions at one or more tolerances, in millimeters."""
import argparse
import csv
import math
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("mm", nargs="*", type=float, default=[10, 20, 30])
parser.add_argument("--layout", type=int, default=8)
parser.add_argument("--scenario", default="primary")
parser.add_argument("--flips", action="store_true", help="Show which matched starts change verdict")
args = parser.parse_args()
table = {}
with (Path(__file__).resolve().parent / "results" / "outcomes.csv").open() as f:
    for row in csv.DictReader(f):
        if row["scenario"] != args.scenario:
            continue
        x = float(row["final_x"]) - float(row["goal_x"])
        y = float(row["final_y"]) - float(row["goal_y"])
        key = row["engine"], int(row["layout"])
        assert key not in table
        table[key] = 1000*math.hypot(x,y)
if len(table) != 512 or not 0 <= args.layout < 256:
    parser.error("Expected one of the saved scenarios and layout 0 through 255.")
print("Saved experiment",args.scenario,"| 256 starts | endpoint distance in mm")
for mm in args.mm:
    if not (mm > 0 and math.isfinite(mm)):
        parser.error("Use positive, finite distances in mm.")
    left,right = [{i for i in range(256) if table[name,i] <= mm} for name in ("MuJoCo","Bullet")]
    print(f"{mm:6g} mm | MuJoCo {len(left):3d} | Bullet {len(right):3d} | "
          f"gap {(len(right)-len(left))*100/256:+6.2f} pp | {len(left ^ right):3d} flips")
    if args.flips:
        print("MuJoCo only",sorted(left-right))
        print("Bullet only",sorted(right-left))
print("Layout",args.layout,"|"," | ".join(f"{k} {table[k, args.layout]:.3f} mm" for k in ("MuJoCo","Bullet")))
