"""Download and verify the public UCE text package. Inspect it locally before running encode.py."""

import hashlib
import json
import shutil
import time
import urllib.request as url
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RELEASE = "250b1e7efac4fc1ff47532fa998bb753738daa73"
BASE = "https://huggingface.co/klpeng/uce-gemma/resolve/" + RELEASE + "/"


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected bytes in " + path.name)


def fetch(item):
    name, expected = item
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("invalid asset")
    dest = Path("model") / name
    if dest.is_file():
        check(dest, expected)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    for attempt in range(3):
        try:
            with url.urlopen(BASE + name, timeout=180) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f, 1024 * 1024)
            check(tmp, expected)
            tmp.replace(dest)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    manifest = json.loads(Path(__file__).with_name("model_hashes.json").read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, manifest.items()))
    print("Verified", len(manifest), "model assets", RELEASE)


if __name__ == "__main__":
    main()
