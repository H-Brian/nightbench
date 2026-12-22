"""File-disjoint robustness check on separately marked human and policy commands."""

import sys, json
from pathlib import Path
from train import fit, make, rules, SEEDS, load_file, torch, avg, summarize


def main(cache, out):
    torch.set_num_threads(1)
    d = load_file(cache)
    result = {}
    for file in [3, 5]:
        test = d["file"] == file
        r = rules(d, ~test)

        def metrics(head):
            with torch.no_grad():
                err = (head(d["x"][test]) - d["y"][test]).abs().mean(2)
            out = {}
            ids = d["ep"][test]
            for name, bits in [("operator", d["human"]), ("software", ~d["human"])]:
                m = (d["valid"] & bits)[test]
                detail = {
                    int(ep): float(err[m & (ids == ep)[:, None]].mean())
                    for ep in ids[m.any(1)].unique()
                }
                out[name] = dict(
                    appearances=int(m.sum()), mae=avg(list(detail.values())), by_episode=detail
                )
            return out

        fold = {"base": metrics(make(d))}
        for name, sel in r.items():
            trials = [metrics(fit(d, sel, seed)) for seed in SEEDS]
            fold[name] = {
                "results": trials,
                **{key: summarize([x[key]["mae"] for x in trials]) for key in ["operator", "software"]},
            }
        result[file] = fold
        print(
            file,
            {
                k: {name: round(fold[k][name]["mean"], 6) for name in ["operator", "software"]}
                for k in r
            },
            flush=True,
        )
    Path(out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
