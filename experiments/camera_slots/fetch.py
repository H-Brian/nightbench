"""Verify three groups of public inputs or download from pinned Hugging Face revisions."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("sources.json")


def _check(stream, size, digest, out=None):
    h = sha256()
    n = 0
    while block := stream.read(1024 * 1024):
        n += len(block)
        if n > size:
            raise ValueError("File exceeds pinned size")
        h.update(block)
        if out is not None:
            out.write(block)
    if n != size or h.hexdigest() != digest:
        raise ValueError("File length or SHA-256 differs from pinned content")


def _fetch(path, url, size, digest, offline):
    if path.is_file() or offline:
        with path.open("rb") as source:
            _check(source, size, digest)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            with urlopen(url, timeout=180) as source:
                _check(source, size, digest, tmp)
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def stage(weights, base, download=False, *, manifest=MANIFEST):
    sources = json.loads(manifest.read_bytes())
    assert set(sources) == {"model", "dataset", "base"}
    for group, s in sources.items():
        repo = ("datasets/" if group == "dataset" else "") + s["repo"]
        url = f"https://huggingface.co/{repo}/resolve/{s['revision']}/"
        for filename, (size, digest) in s["files"].items():
            p = Path(filename)
            assert (
                not p.is_absolute() and ".." not in p.parts and 0 < size < 1_000_000_000
            )
            _fetch(
                (base if group == "base" else weights) / p,
                url + filename,
                size,
                digest,
                not download,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--recorded",
        action="store_true",
        help="Pin the second model and recorded evaluation files instead",
    )
    a = p.parse_args()
    stage(
        a.weights,
        a.base,
        a.download,
        manifest=MANIFEST.with_name("recorded_sources.json")
        if a.recorded
        else MANIFEST,
    )
    print("All pinned inputs verified")
