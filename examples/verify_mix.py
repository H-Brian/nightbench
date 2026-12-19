"""Check real mixtures against publisher IDs and a held-out split (~63 MB, no videos)."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


def download(root):
    pins = json.loads(Path(__file__).with_name("mix.json").read_text(encoding="utf-8"))
    for name, pin in pins.items():
        print(f"Fetching {pin['repo']} at {pin['revision'][:12]}", file=sys.stderr)
        base = (
            f"https://huggingface.co/datasets/{pin['repo']}/resolve/{pin['revision']}"
        )
        for path, digest in pin["files"].items():
            with urlopen(f"{base}/{path}", timeout=90) as stream:
                # The largest pinned file is 21.4 MB. Bound unexpected responses.
                limit = 24 * 1024 * 1024
                data = stream.read(limit + 1)
                if len(data) > limit:
                    raise ValueError(f"Unexpected file size for {name}/{path}")
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected file digest for {name}/{path}")
            target = root / name / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def run_mix(*args, expected_status=0):
    result = subprocess.run(
        [sys.executable, "-m", "nightbench", "mix", *args],
        check=False,
        stdout=subprocess.PIPE,
    )
    if result.returncode != expected_status:
        raise ValueError(f"Expected exit {expected_status}, got {result.returncode}")
    return json.loads(result.stdout)


def publisher_ids(root):
    data = json.loads((root / "episodes_manifest.json").read_text(encoding="utf-8"))
    return {row["episode_id"]: row["dataset_episode_index"] for row in data["episodes"]}


def verify(root):
    # The publisher's persistent IDs provide a reference independent of the motion data.
    first, second = root / "v1", root / "v2"
    a, b = publisher_ids(first), publisher_ids(second)
    shared = {(a[k], b[k]) for k in a.keys() & b.keys()}
    new = sorted(b[k] for k in b.keys() - a.keys())
    report = run_mix(first, second)
    actual = set()
    for match in report["matches"]:
        left, right = match["occurrences"]
        if (left["source"], right["source"]) != ("train_1", "train_2"):
            raise ValueError("Unexpected sources for a shared motion")
        actual.add((left["episode"], right["episode"]))
    train = report["training"]
    if (
        train["episodes"] != 800
        or train["distinct_motions"] != 551
        or train["repeat_entries"] != 249
        or not math.isclose(train["repeated_draw_share"], 498 / 800)
        or len(report["matches"]) != 249
        or actual != shared
        or len(new) != 151
        or sorted(report["sources"][1]["new_episode_ids"]) != new
    ):
        raise ValueError("Motion results disagree with the Towa25 release manifests")
    print(
        "Towa25 v1 + v2 contains 551 motions in 800 entries, with 249 shared and 151 new in v2."
    )

    # Compare the publisher's intended training set and a deliberate parent-set swap.
    for source, expected in [("588", 0), ("600", 12)]:
        report = run_mix(
            root / source,
            "--evaluation",
            root / "val12",
            "--fail-on-overlap",
            expected_status=int(expected > 0),
        )
        evaluation = report["evaluation"]
        if evaluation["episodes"] != 12 or evaluation["exposed_episodes"] != expected:
            raise ValueError(f"Unexpected exposure for sorting set {source}")
        print(f"Sorting {source} exposes {expected} of the 12 episodes in val12.")


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        download(root)
        verify(root)


if __name__ == "__main__":
    main()
