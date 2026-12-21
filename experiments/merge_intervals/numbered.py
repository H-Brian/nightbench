import json
import sys
from pathlib import Path

from probe import check

w, d, backend = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
for label in ["release", "fix5461", "fix5579", "base5461", "base5579", "main"]:
    out = {}
    for k, v in json.loads((d / (label + ".json")).read_text())["merges"].items():
        if not v.get("built") or not k.startswith(("clean", "synthetic", "new")):
            continue
        a, b = list(range(24)), list(range(64, 464))
        z = check(w / label / k, b + a if "reverse" in k else a + b, backend, 32768)
        print(label, k, z["summary"], flush=True)
        out[k] = z
    with (d / (label + "-" + backend + ".json")).open("x") as f:
        json.dump(out, f)
