"""Check the numerical reconstruction on five pinned datasets, about 10 MB."""

import argparse
import json
from pathlib import Path

from fetch import HERE, fetch_groups
from precision import inspect


def rerun(cache, offline):
    datasets = json.loads((HERE / "precision_sources.json").read_bytes())
    fetch_groups(cache, datasets, offline)
    result = {}
    for key in datasets:
        obj = inspect(cache / key)
        for kind in ("observation.state", "action"):
            obj[kind].pop("details")
        result[key] = obj
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    out = rerun(args.cache, args.offline)
    if out != json.loads((HERE / "precision_summary.json").read_bytes()):
        print(json.dumps(out, indent=2))
        raise SystemExit(
            "A comparison differs from the recorded run. Check numeric libraries and dataset files."
        )
    print("Verified four matches and one non-match across five dataset releases.")
