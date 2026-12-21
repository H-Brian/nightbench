"""Prepare local inputs from public, pinned URLs without auth or remote execution."""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from urllib.request import urlopen


def load(p, url, want, size=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=120) as src, p.open("xb") as dest:
        shutil.copyfileobj(src, dest)
    with p.open("rb") as f:
        if (size is not None and p.stat().st_size != size) or hashlib.file_digest(
            f, "sha256"
        ).hexdigest() != want:
            raise ValueError("content changed")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir()
    for name, sub in [("input", "raw"), ("recording", "eraser")]:
        x = json.loads(Path(name + ".json").read_text())
        for path, (size, h) in x["files"].items():
            assert (
                path.startswith(("videos/", "meta/", "data/", "README.md"))
                and ".." not in Path(path).parts
            )
            load(
                root / sub / path,
                f"https://huggingface.co/datasets/{x['repo']}/resolve/{x['revision']}/{path}",
                h,
                size,
            )
    for name, x in json.loads(Path("pins.json").read_text()).items():
        load(
            root / "refs" / (name + ".tar.gz"),
            f"https://codeload.github.com/{x['repo']}/tar.gz/{x['commit']}",
            x["sha256_tar_gz"],
        )
