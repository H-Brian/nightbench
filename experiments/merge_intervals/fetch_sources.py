"""Fetch and verify LeRobot snapshots without installing or running the source.

Keep sources.json next to this file. Run `python fetch_sources.py up`, or
`python fetch_sources.py up --verify-only` to check existing trees offline.
Use PYTHONPATH set to the absolute path to up/<label>/src for one process.
Source pins identify the code. lerobot.__version__ may identify another wheel.
"""

import argparse
import hashlib
import io
import json
import re
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tree_files(root):
    files = {}
    for p in sorted((root / "src").rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink: {p}")
        if p.is_file() and not (p.parent.name == "__pycache__" and p.suffix == ".pyc"):
            files[p.relative_to(root).as_posix()] = sha(p.read_bytes())
    return files


def tree_hash(files):
    return sha("".join(f"{files[name]}  {name}\n" for name in sorted(files)).encode())


def verify(root, pin):
    if root.is_symlink() or (root / "src").is_symlink():
        raise ValueError(f"Expected ordinary directory: {root}")
    files = tree_files(root)
    for path, expected in pin["file_sha256"].items():
        if files.get(path) != expected:
            raise ValueError(f"File missing or changed: {root / path}")
    if len(files) != pin["src_count"] or tree_hash(files) != pin["src_sha256"]:
        raise ValueError(f"Source tree mismatch: {root}")


def fetch(label, pin, dest, cache):
    commit = pin["commit"]
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected pinned commit")
    url = f"https://codeload.github.com/huggingface/lerobot/tar.gz/{commit}"
    if url != pin["archive_url"]:
        raise ValueError("Unexpected archive URL")
    if cache is None:
        with urlopen(url, timeout=90) as response:
            data = response.read(32 * 1024**2)
    else:
        data = (cache / f"{label}.tar.gz").read_bytes()
    if sha(data) != pin["archive_sha256"]:
        raise ValueError(f"Archive changed for {label}. Review before proceeding.")
    prefix = f"lerobot-{commit}/src/"
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            if archive.pax_headers.get("comment") != commit:
                raise ValueError("Unexpected commit marker")
            for member in archive:
                if not member.name.startswith(prefix) or not member.isfile():
                    continue
                parts = member.name[len(prefix) :].split("/")
                if any(p in ("", ".", "..") or "\\" in p or ":" in p for p in parts):
                    raise ValueError(f"Unsafe source path: {member.name}")
                output = (root / "src").joinpath(*parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("xb") as file:
                    file.write(archive.extractfile(member).read())
        verify(root, pin)
        (root / "src").rename(dest / "src")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=Path("up"))
    parser.add_argument("--cache", type=Path, help="Read <label>.tar.gz files locally")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    pins = json.loads(Path(__file__).with_name("sources.json").read_text())["snapshots"]
    for label, pin in pins.items():
        if not re.fullmatch("main|(?:base|fix)(?:5461|5579)", label):
            raise ValueError("Unexpected snapshot name")
        dest = args.out / label
        if not args.verify_only and not dest.exists():
            dest.mkdir(parents=True)
            try:
                fetch(label, pin, dest, args.cache)
            except Exception:
                if not any(dest.iterdir()):
                    dest.rmdir()
                raise
        verify(dest, pin)
        print(label, pin["commit"], "verified")


if __name__ == "__main__":
    main()
