"""Explicit download only. The encoder itself never requests remote assets."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

CACHE = Path(__file__).resolve().parent.parent / "cache" / "models"
FILES = json.loads(Path(__file__).with_name("sources.json").read_text())


def verify(name, folder=CACHE):
    """Verify a single encoder's required files before opening any weight file."""
    wanted = [(k, spec) for k, spec in FILES.items() if k.startswith(name + "/")]
    if not wanted:
        raise ValueError("Choose tinyclip, dinov2 or mobilenet.")
    for rel, spec in wanted:
        p = Path(folder) / rel
        with p.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != spec["sha256"] or p.stat().st_size != spec["size"]:
            raise ValueError(f"Unexpected local source file: {rel}")
    return Path(folder) / name


def fetch(item):
    rel, spec = item
    p = CACHE / rel
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(spec["url"], timeout=120) as r:
            data = r.read(spec["size"] + 1)
        if (
            len(data) != spec["size"]
            or hashlib.sha256(data).hexdigest() != spec["sha256"]
        ):
            raise ValueError(f"Unexpected source bytes for {rel}")
        with p.open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, FILES.items()))
    for model in ("tinyclip", "dinov2", "mobilenet"):
        verify(model)
        print("Verified", model)
