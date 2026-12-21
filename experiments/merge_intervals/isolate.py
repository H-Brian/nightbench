"""Disentangle one-camera clock conflicts and single-episode edit failures."""

import json
import sys
from pathlib import Path

from build import change_clock, read, tools
from checks import compare
from intervals import scan
from merge import attempt, check, trim, validate
from probe import check as read_all


def run(w):
    check("release")
    validate(w / "raw")
    o = w / "isolated"
    o.mkdir()
    r = {"edits": {}, "joins": {}}
    for k in [16, 17, 18, 34, 35, 36, 40, 41, 42]:
        r["edits"][k] = trim(w / "raw", [k], o / str(k))
        print(k, r["edits"][k], flush=True)
    change_clock(w / "release/b", o / "one", 15360)
    r["input"] = scan(o / "one")
    for reverse in [True, False]:
        for separate in [False, True]:
            name = ("back" if reverse else "forward") + ("_split" if separate else "")
            sets = [read(w / "release/a"), read(o / "one")]
            if reverse:
                sets.reverse()
            p = o / name
            z = r["joins"][name] = attempt(
                lambda: tools.merge_datasets(
                    sets, "local/" + name, output_dir=p, concatenate_videos=not separate
                )
            )
            if not z.get("built"):
                continue
            z["scan"] = scan(p)
            z["tools"] = compare(p)
            a, b = list(range(24)), list(range(64, 464))
            for backend in ["torchcodec", "pyav"]:
                result = read_all(p, b + a if reverse else a + b, backend, 32768)
                for view in result["views"].values():
                    view["wrong_ids"] = {
                        int(i): int(n) % 32768 for i, n in view["wrong"].items()
                    }
                z[backend] = result
                print(name, backend, result["summary"], flush=True)
    validate(w / "raw")
    return r


if __name__ == "__main__":
    r = run(Path(sys.argv[1]).resolve())
    with (Path(sys.argv[2]) / "isolated.json").open("x") as f:
        json.dump(r, f)
