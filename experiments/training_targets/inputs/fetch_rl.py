"""Get the 40 pinned public files or verify a local copy without network access."""

import argparse
import hashlib
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_or_get(root, manifest, check):
    data = json.loads(manifest.read_text())
    base = "https://huggingface.co/datasets/{repo}/resolve/{revision}/".format(**data)

    def fetch(item):
        rel, expected = item
        path = root / rel
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unexpected file path")
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"Unexpected contents for {rel}. Use a new cache")
            return
        if check:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            part = Path(d) / "incoming"
            for i in range(4):
                try:
                    with urlopen(base + quote(rel), timeout=90) as src, part.open("wb") as out:
                        while block := src.read(1024 * 512):
                            out.write(block)
                    if digest(part) != expected:
                        raise ValueError(f"Unexpected file content for {rel}")
                    part.replace(path)
                    return
                except OSError:
                    if i == 3:
                        raise
                    time.sleep(2 ** (i + 1))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, data["files"].items()))
    return len(data["files"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--check", action="store_true", help="offline only")
    args = parser.parse_args()
    count = verify_or_get(args.root, Path(__file__).with_name("rl_sources.json"), args.check)
    print(f"Verified {count} files")
