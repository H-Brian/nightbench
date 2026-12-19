"""Check selected public repository heads on demand. No credentials, edits, scheduler or raw data."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import re
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--live", action="store_true", help="Compare current Hugging Face heads with the included snapshot")
args = ap.parse_args()
here = Path(__file__).resolve().parent
watch = json.loads((here/"watched.json").read_text())
findings = json.loads((here.parent / "registry" / "findings.json").read_text())
linked = {}
for row in watch:
    key, head = row["id"], row["head"]
    if key in linked or not re.fullmatch("[a-f0-9]{40}", head):
        raise ValueError(f"Check the pinned revision for {key}")
    matches = [c["id"] for c in findings if any(
        v["id"] == key and v["ref"] == head for v in c["inputs"])]
    if not matches:
        raise ValueError(f"No recorded finding uses {key} at {head}")
    linked[key] = ",".join(matches)
    if not args.live:
        print("PIN", row["repo"], head, linked[key])
if not args.live:
    raise SystemExit(0)


def check(row):
    name, kind = row["repo"], row["kind"]
    assert re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name)
    assert kind in {"datasets","models"}
    try:
        url = f"https://huggingface.co/api/{kind}/{name}/commits/main"
        with urllib.request.urlopen(url, timeout=30) as response:
            top = json.loads(response.read(2000000))[0]
        head = top["id"]
        if not re.fullmatch("[a-f0-9]{40}",head):
            raise ValueError("unknown revision")
    except Exception as ex:
        return "UNAVAILABLE", name, type(ex).__name__, linked[row["id"]]
    return ("SAME" if head == row["head"] else "REVIEW"), name, head, linked[row["id"]]


with ThreadPoolExecutor(4) as pool:
    observations = list(pool.map(check,watch))
for row in observations:
    print(*row)
states = {row[0] for row in observations}
raise SystemExit(2 if "UNAVAILABLE" in states else 1 if "REVIEW" in states else 0)
