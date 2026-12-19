"""Verify 4,800 paired simulation outcomes and recompute differences from the archived rows."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--collect", action="store_true", help="Replace tables from ./raw after experiment.py")
args = parser.parse_args()
seeds = list(range(71, 81))
starts = list(range(22100, 22180))
conditions = ["all", "score", "order", "random", "train_scale", "full_scale"]
folder = Path("results")
folder.mkdir(exist_ok=True)
table = folder / "trials.csv"
logs = folder / "fits.json"
if args.collect:
    fits = {}
    parts = []
    for seed in seeds:
        fits[str(seed)] = json.loads(Path(f"raw/fit-{seed}.json").read_text())
        for name in conditions:
            file = Path(f"raw/{name}-{seed}.csv").read_text().splitlines()
            assert len(file) == 81
            parts.extend(file[1:] if parts else file)
    table.write_text("\n".join(parts)+"\n")
    logs.write_text(json.dumps(fits)+"\n")

fits = json.loads(logs.read_text())
with table.open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 4800 and len(fits) == 10
index = {(int(r['seed']), r['condition'], int(r['start'])): r for r in rows}
assert len(index) == len(rows)
for v in fits.values():
    ids = {n: v[n]["episodes"] for n in conditions}
    assert ids['all'] == ids['train_scale'] == ids['full_scale']
    for n, vals in ids.items():
        assert len(set(vals)) == len(vals) == (160 if n in ('score','random','order') else 640)
        assert set(vals) <= set(ids['all']) <= set(range(800))
    assert [i//100 for i in ids['order']] == [i//100 for i in ids['score']]
    assert v['score']['score'] >= max(v[k]['score'] for k in ('random','order','all'))
    assert min(v['train_scale']['half'] + v['full_scale']['half']) > 0


def matrix(name, field):
    return np.array([[float(index[s, name, i][field]) for i in starts] for s in seeds])


initial = matrix("all", "initial_m")[0]
keep = initial > .05
out = {"layouts": 80, "fit_seeds": 10, "already_inside": np.asarray(starts)[~keep].tolist(),
       "scale_changes": [v["all"]["scale_shifts"] for v in fits.values()], "groups": {}, "comparisons": {}}
for name in conditions:
    a = matrix(name, "success")
    e = matrix(name, "finish")
    assert np.all(matrix(name, "initial_m") == initial[None, :])
    assert np.all(a == (matrix(name, "best_m") <= .05))
    assert np.all(e == (matrix(name, "end_m") <= .05)) and np.all(e <= a)
    out["groups"][name] = {
        "hits": int(a.sum()), "ends": int(e.sum()), "hits_outside": int(a[:, keep].sum()),
        "hits_per_seed": a.astype(int).sum(axis=1).tolist(),
        "heldout_mae": float(np.mean([v[name]["heldout_mae"] for v in fits.values()])),
        "later": float(np.mean([v[name]["later"] for v in fits.values()])),
        "mean_demo_reward": float(np.mean([v[name]["score"] for v in fits.values()])),
        "tracker_misses": [int(matrix(name,k).sum()) for k in ("miss_cube","miss_target")]
    }


def summary(diff):
    rng = np.random.default_rng(884)
    n, m = diff.shape
    left = rng.multinomial(n, np.full(n, 1/n), size=20000)
    right = rng.multinomial(m, np.full(m, 1/m), size=20000)
    draws = ((left @ diff)*right).sum(1) * (100/diff.size)
    return dict(n=int(diff.size), gain=int((diff > 0).sum()), loss=int((diff < 0).sum()),
                positive_seeds=int((diff.sum(1) > 0).sum()), zero_seeds=int((diff.sum(1) == 0).sum()),
                pp=round(float(diff.mean()*100), 5), interval_pp=np.round(np.quantile(draws,[.025,.975]),4).tolist())


for lhs, rhs in [('score','all'),('score','random'),('score','order'),('full_scale','train_scale')]:
    a = matrix(lhs, "success") - matrix(rhs, "success")
    e = matrix(lhs, "finish") - matrix(rhs, "finish")
    errors = np.array([v[lhs]["heldout_mae"]-v[rhs]["heldout_mae"] for v in fits.values()])
    out["comparisons"][lhs + "-" + rhs] = dict(ever=summary(a), outside=summary(a[:,keep]),
          finish=summary(e), mae_change=float(errors.mean()), lower_error_seeds=int((errors<0).sum()))
summary_file = folder / "summary.json"
if args.collect:
    summary_file.write_text(json.dumps(out, indent=2) + "\n")
assert json.loads(summary_file.read_text()) == out
print("All 4,800 scores and summaries verified.")
for key, stats in out["groups"].items():
    print(key, stats["hits"], stats["ends"], round(stats["heldout_mae"],6))
for name, vals in out["comparisons"].items():
    print(name, vals["ever"], "outside", vals["outside"]["pp"], "finish", vals["finish"]["pp"])
