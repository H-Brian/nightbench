"""Fetch only the pinned video and metadata files, or verify a prefilled cache."""
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import urlopen

PINS = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))


def verify(stream, size, digest, output=None):
    h = hashlib.sha256()
    length = 0
    while block := stream.read(1 << 20):
        length += len(block)
        if length > size:
            raise ValueError("Input exceeds the pinned size")
        h.update(block)
        if output is not None:
            output.write(block)
    if length != size or h.hexdigest() != digest:
        raise ValueError("Input differs from the pinned source")


def stage(task, root, download):
    spec = PINS[task]
    prefix = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/"
    for name, (size, digest) in spec["files"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts or not 0 < size < 500_000_000:
            raise ValueError("Unexpected manifest entry")
        target = root / name
        if target.exists() or not download:
            with target.open("rb") as src:
                verify(src, size, digest)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            path = Path(tmp.name)
            try:
                with urlopen(prefix + name, timeout=120) as src:
                    verify(src, size, digest, tmp)
                tmp.close()
                path.replace(target)
            finally:
                path.unlink(missing_ok=True)
