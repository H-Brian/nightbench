"""Verify the pilot on pinned public files without downloading weights or video."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
N = (2, 8, 29, 58)


def stage(cache, offline):
    sources = json.loads((HERE / "sources.json").read_bytes())

    def fetch(entry):
        key, (size, digest) = entry
        kind, local = key.split("/", 1)
        path = cache / key
        if (
            kind not in ("data", "model")
            or ".." in key
            or Path(key).is_absolute()
            or not 0 < size <= 2_000_000
        ):
            raise ValueError("Unexpected manifest entry")
        if not path.exists() and not offline:
            base = "datasets/" if kind == "data" else ""
            url = f"https://huggingface.co/{base}{sources[kind]}/resolve/{sources[kind + '_sha']}/{local}"
            with urlopen(url, timeout=60) as stream:
                data = stream.read(size + 1)
        else:
            data = path.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Changed input {key}")
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, sources["files"].items()))
    return sources["data"]


def rerun(cache, offline=False):
    from scope_probe import inspect

    key = stage(cache, offline)
    reports = []
    for n in N:
        model_dir = cache / f"model/toaster-{n:02d}-demos-020000"
        data = json.loads((model_dir / "train_config.json").read_bytes())["dataset"]
        if data["repo_id"] != key or data["episodes"] != list(range(n)):
            raise ValueError("Unexpected dataset or episode selection")
        reports.append(inspect(cache / "data", model_dir))
    return reports


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    results = rerun(args.cache, args.offline)
    if results != json.loads((HERE / "summary.json").read_bytes()):
        raise SystemExit("Recomputed results differ from the saved summary.")
    print(
        "Verified the four episode lists, all saved statistics and all summary counts."
    )
