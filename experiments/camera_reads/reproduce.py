"""Verify local source bytes, both published lists and a fresh read of each wrist request."""

import argparse
import hashlib
import json
from pathlib import Path

from nightbench.inspector import verify_reads

HERE = Path(__file__).parent
CAMERA = "observation.images.left_wrist_0_rgb"


def verify(folder, controls):
    source = json.loads((HERE / "source.json").read_text())
    for name, digest in source["files"].items():
        if name.endswith("file-002.mp4") and not controls:
            continue
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Source mismatch at {name}")
    affected = set(range(270, 274))
    for label in ("with_sim", "without_sim"):
        ids = set(json.loads((folder / f"splits/{label}_train.json").read_text()))
        if not affected <= ids or ids.intersection(range(250, 270)):
            raise ValueError(f"Unexpected training selection for {label}")
    exclusions = json.loads((folder / "quality/exclusion_sets.json").read_text())
    if affected.intersection(exclusions["undecodable_base_cam"]):
        raise ValueError("Base exclusions changed")
    report = verify_reads(folder, list(range(270, 276 if controls else 274)), [CAMERA])
    details = report["checks"][0]["details"]
    expect = json.loads((HERE / "wrist.json").read_text())["checks"][0]["details"]
    if set(details["readers"]) != {"pyav", "torchcodec"}:
        raise RuntimeError("Need both readers to reproduce this case")
    for key in ("ranges", "failed_all_available", "disagreed"):
        if details[key] != expect[key]:
            raise ValueError(f"Readback changed for {key}. Inspect the new report.")
    if details["checked"] != details["requested"] or details["checked"] != (
        3409 if controls else 2498
    ):
        raise ValueError("Incomplete readback")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--controls", action="store_true", help="Also read 274 and 275")
    args = parser.parse_args()
    verify(args.folder, args.controls)
