"""Record the stock local tools' verdicts without source paths."""

import json
import subprocess
import sys

from nightbench.inspector import inspect_dataset


def cli(module, *args):
    p = subprocess.run(
        [sys.executable, "-m", module, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode in [0, 1], (module, p.returncode)
    return json.loads(p.stdout)


def compare(p):
    n = inspect_dataset(p, decode=True)
    d = cli("lerobot_doctor.cli", "check", p, "--json")
    lint = cli("lerobot_lint.cli", p, "--json")
    assert d["total_frames"] == n["frames"]
    statuses = {c["id"]: c["status"] for c in n["checks"]}
    clips = next(c["details"] for c in n["checks"] if c["id"] == "repeated_frames")
    video = next(c for c in d["checks"] if c["name"] == "Video Integrity")
    warnings = [m["message"] for m in video["messages"] if m["severity"] != "PASS"]
    assert all(str(p.resolve()) not in msg for msg in warnings)
    return {
        "inspect": statuses,
        "clips_checked": clips["checked_clips"],
        "doctor": {
            c["name"]: c["severity"] for c in d["checks"] if c["severity"] != "PASS"
        },
        "video_warnings": warnings,
        "lint": [f["severity"] + " " + f["rule"] for f in lint["findings"]],
    }
