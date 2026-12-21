"""Download one pinned public JSON file, check its digest, and run the audit."""
import argparse
from pathlib import Path
import hashlib
import urllib.request
import json
from audit import URL, SHA256, audit

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, default=Path("local-only")/"eb-man_dataset_multi_step.json")
parser.add_argument("--out", type=Path, default=Path("results.reproduced.json"))
args = parser.parse_args()
if not args.input.exists():
    args.input.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.input.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=60) as r:
        data = r.read(30_000_001)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("Unverified source download")
    tmp.write_bytes(data)
    tmp.replace(args.input)
raw = args.input.read_bytes()
if hashlib.sha256(raw).hexdigest() != SHA256:
    raise SystemExit("Unverified input")
result = audit(json.loads(raw))
result["pinned_input_verified"] = True
args.out.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
