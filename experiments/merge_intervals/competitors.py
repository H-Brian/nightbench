"""Read-only Python API comparison against local, pinned source archives."""

import json
import os
import sys
import tarfile
import tempfile
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "pins.json").read_text())
CASES = (
    "gap tail swap release/recorded release/recorded_split isolated/forward raw".split()
)


def install_sources(destination):
    for name, pin in PINS.items():
        archive = Path(sys.argv[2]).resolve() / (name + ".tar.gz")
        if sha256(archive.read_bytes()).hexdigest() != pin["sha256_tar_gz"]:
            raise ValueError(f"Unexpected archive digest for {name}")
        with tarfile.open(archive, "r:gz") as source:
            # The hash locks the entire archive. Extract just the library.
            package = "src/lerobot_doctor" if name == "DataDoctor" else "embodied_sync"
            prefix = f"{name}-{pin['commit']}/{package}/"
            source.extractall(
                destination,
                members=[
                    m
                    for m in source.getmembers()
                    if m.isfile()
                    and m.name.startswith(prefix)
                    and m.name.endswith(".py")
                ],
                filter="data",
            )
            library = (destination / prefix).parent
            if not (destination / prefix / "__init__.py").is_file():
                raise RuntimeError("Incomplete library")
            sys.path.insert(0, str(library))


def no_network(event, args):
    if event in {
        "socket.connect",
        "socket.getaddrinfo",
        "subprocess.Popen",
        "os.system",
    }:
        raise RuntimeError(f"Unexpected operation {event}")


def audit_local(root, tmp):
    from embodied_sync.cli.main import main as embsync
    from embodied_sync.inspect.lerobot_pts import audit_lerobot_dataset
    from lerobot_doctor.checks.videos import VideoAuditOptions, check_videos
    from lerobot_doctor.dataset_loader import load_local

    doctor = check_videos(load_local(root), VideoAuditOptions(mode="full"))
    if not doctor.details.get("videos"):
        raise RuntimeError("Expected a full DataDoctor audit")
    doctor_out = []
    for video in doctor.details["videos"]:
        if not video["decode_ok"]:
            raise RuntimeError("Decode failed")
        summary = {
            k: video[k]
            for k in (
                "camera",
                "episode_indices",
                "expected_frames",
                "decoded_frames",
                "fps",
                "pts_gap_count",
                "pts_nonmonotonic",
                "verdict",
                "reasons",
            )
        }
        summary["pts_intervals_inclusive"] = [
            [i["kind"], i["start_frame"], i["end_frame"]]
            for i in video["anomaly_intervals"]
            if i["kind"].startswith("pts_")
        ]
        doctor_out.append(summary)
    sync = audit_lerobot_dataset(root, tolerance_s=1e-4)
    # Exercise the real CLI entry too, with the default tolerance and no episode cap.
    report = tmp / (root.name + ".json")
    with redirect_stdout(StringIO()):
        code = embsync(["audit-lerobot-pts", str(root), "--json", str(report)])
    if code != int(not sync.passed) or json.loads(report.read_text()) != sync.to_dict():
        raise RuntimeError("embodied-sync CLI and Python API disagree")
    sync_out = []
    for v in sync.videos:
        first = v.first_violation
        sync_out.append(
            dict(
                camera=v.camera_key,
                episode_indices=v.episode_indices,
                queries=v.query_count,
                violations=v.violation_count,
                first_episode_frame=(
                    [first.episode_index, first.frame_index] if first else None
                ),
                boundary_faults=len(v.boundary_faults),
                likely_cause=v.likely_cause,
                average_fps=v.average_fps,
                timeline_verified=v.timeline_verified,
            )
        )
    if sorted(
        (v["camera"], list(v["episode_indices"]), v["queries"]) for v in sync_out
    ) != sorted(
        (v["camera"], list(v["episode_indices"]), v["expected_frames"])
        for v in doctor_out
    ):
        raise RuntimeError("Coverage disagrees")
    return {
        "DataDoctor": {"severity": doctor.severity.value, "videos": doctor_out},
        "embodied-sync": {
            "passed": sync.passed,
            "videos": sync_out,
            "cli_exit": code,
            "cli_matches_api": True,
        },
    }


def file_hashes(root):
    return {
        p: sha256(p.read_bytes()).hexdigest()
        for case in CASES
        for p in (root / case).rglob("*")
        if p.is_file()
    }


def main(root):
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError("Use python -I -B for isolated imports")
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.addaudithook(no_network)
    before = file_hashes(root)
    with tempfile.TemporaryDirectory() as tmp:
        install_sources(Path(tmp))
        rows = {case: audit_local(root / case, Path(tmp)) for case in CASES}
    if before != file_hashes(root):
        raise RuntimeError("Input modification detected")
    return dict(
        dependencies={k: version(k) for k in ("av", "pyarrow", "numpy", "PyYAML")},
        pins=PINS,
        input_files_checked_unchanged=len(before),
        cases=rows,
    )


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]).resolve()), indent=2, allow_nan=False))
