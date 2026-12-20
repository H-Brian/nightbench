"""Fetch and verify the paired public files for this ACT replay, about 879 MB."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


def checked_copy(src, size, digest, dst=None):
    h = sha256()
    n = 0
    while block := src.read(1024 * 1024):
        n += len(block)
        if n > size:
            raise ValueError("Too many bytes")
        h.update(block)
        if dst is not None:
            dst.write(block)
    if n != size or h.hexdigest() != digest:
        raise ValueError("Unexpected file size or SHA-256")


def stage(cache, offline=True):
    sources = json.loads((HERE / "sources.json").read_bytes())
    fetch_groups(cache, sources, offline)
    cfg = json.loads((Path(cache) / "can-act/train_config.json").read_bytes())[
        "dataset"
    ]
    if (
        cfg["repo_id"] != sources["can-input"]["repo"]
        or cfg.get("episodes") is not None
    ):
        raise ValueError("Unexpected training collection or episode selection")


def fetch_groups(cache, sources, offline):
    for group in sources:
        if not group or Path(group).name != group or ".." in group:
            raise ValueError("Unexpected group")
        src = sources[group]
        prefix = "datasets/" if group != "can-act" else ""
        base = f"https://huggingface.co/{prefix}{src['repo']}/resolve/{src['revision']}"
        for name, (size, digest) in src["files"].items():
            if (
                ".." in Path(name).parts
                or Path(name).is_absolute()
                or not 0 < size <= 1_000_000_000
            ):
                raise ValueError("Bad manifest path or size")
            path = Path(cache) / group / name
            if path.exists() or offline:
                with path.open("rb") as f:
                    try:
                        checked_copy(f, size, digest)
                    except ValueError as e:
                        raise ValueError(
                            f"Mismatch in {path}. Use a clean cache."
                        ) from e
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                print(f"Fetching {group}/{name}", flush=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as dst:
                    tmp = Path(dst.name)
                    try:
                        with urlopen(f"{base}/{name}", timeout=120) as f:
                            checked_copy(f, size, digest, dst)
                        dst.close()
                        os.replace(tmp, path)
                    finally:
                        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    stage(args.cache, args.offline)
    print("All pinned model and dataset files verified.")
