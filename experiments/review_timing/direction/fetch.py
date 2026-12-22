"""Fetch the cited public task videos, labels and reference mapping."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "cache" / "direction"
SOURCES = json.loads((HERE / "sources.json").read_bytes())


def verify(rel, download=False):
    p = CACHE / rel
    spec = SOURCES[rel]
    if not p.exists() and not download:
        raise FileNotFoundError(rel)
    b = p.read_bytes() if p.exists() else urlopen(spec["url"], timeout=50).read()
    if len(b) != spec["size"]:
        raise ValueError("File size changed")
    if spec["lfs"]:
        valid = hashlib.sha256(b).hexdigest() == spec["lfs"]
    else:
        valid = hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == spec["git"]
    if not valid:
        raise ValueError("Unexpected digest")
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    return p


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        for p in pool.map(lambda k: verify(k, True), SOURCES):
            print(p.name, flush=True)
