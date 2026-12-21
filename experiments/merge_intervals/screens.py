import json
import sys
from pathlib import Path

from checks import compare
from intervals import scan

labels = ["release", "base5461", "base5579", "main", "fix5461", "fix5579"]
if __name__ == "__main__":
    w, d = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    cases = [
        "raw",
        "gap",
        "repeat",
        "swap",
        "tail",
        "missing",
        "release/a",
        "release/b",
        "release/rb",
        "fix5461/ra",
        "release/exclude",
    ]
    for label in labels:
        for k, v in json.loads((d / (label + ".json")).read_text())["merges"].items():
            if v.get("built"):
                cases.append(label + "/" + k)
    with (d / "screens.json").open("x") as f:
        json.dump({k: scan(w / k) for k in cases}, f, indent=1)
    tools = {}
    for k in "raw gap tail repeat swap missing release/a release/synthetic release/synthetic_split release/clean release/recorded release/recorded_split release/same fix5461/recorded fix5579/recorded".split():
        print(k, flush=True)
        tools[k] = compare(w / k)
    with (d / "baselines.json").open("x") as f:
        json.dump(tools, f, indent=1)
