"""Run after physics.py. Check counts against the published tables."""
import pandas as pd

p = pd.read_csv("predictions.csv")
assert len(p) == 2000 and not p.duplicated(["kind", "seed"]).any()
counts = p.groupby("kind")[["easy_yes", "hard_xy_yes", "hard_yes"]].sum()
assert counts.loc[["placed", "held", "miss", "failed"]].values.tolist() == [
    [500, 166, 433], [500, 166, 3], [499, 0, 42], [0, 0, 0]]
d = pd.read_csv("drops.csv")
assert len(d) == 1000 and d.score.between(0, 1).all()
for mask, total, accepted in [
    (d.overhang <= 0, 601, 504),
    ((d.overhang > 0) & (d.overhang <= 3), 172, 24),
    (d.overhang > 3, 227, 1),
]:
    assert mask.sum() == total and (d.score[mask] > .5).sum() == accepted
print("Both simulation tables reproduced.")
