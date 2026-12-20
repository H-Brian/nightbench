"""Run the three local CLIs. Retain check statuses and counts, not file paths."""

import json
import subprocess
import sys
from pathlib import Path

from fixtures import CASES
from observe import observe


def cli(module, *args):
    p = subprocess.run(
        [sys.executable, "-m", module, *args],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
    )
    if p.returncode not in (0, 1):
        raise RuntimeError(f"{module} exited with {p.returncode}")
    return p.returncode, json.loads(p.stdout)


def compare(path):
    truth = observe(path)
    dx, d = cli("lerobot_doctor.cli", "check", path, "--json")
    lx, lint = cli("lerobot_lint.cli", path, "--json")
    nx, n = cli("nightbench", "preflight", path, "--video", "--format", "json")
    assert d["total_episodes"] == lint["episodes_checked"] == n["episodes"] == 2
    assert d["total_frames"] == n["frames"] == 80 and n["counts"]["error"] == 0
    assert dx == int(d["summary"]["FAIL"] > 0) and lx == int(
        lint["counts"]["ERROR"] > 0
    )
    assert nx == 0
    statuses = {v["id"]: v["status"] for v in n["checks"]}
    details = {v["id"]: v["details"] for v in n["checks"]}
    repeats = details["repeated_frames"]
    return {
        "observed": truth,
        "doctor": {
            "counts": d["summary"],
            "flags": {
                c["name"]: c["severity"] for c in d["checks"] if c["severity"] != "PASS"
            },
        },
        "lint": {
            "counts": lint["counts"],
            "rules": [f["severity"] + " " + f["rule"] for f in lint["findings"]],
        },
        "nightbench": {
            "status": statuses,
            "neighbor_risks": details["timing"]["episodes_by_reason"][
                "neighbor_at_risk"
            ],
            "compared_pairs": repeats["compared_pairs"],
            "repeats": repeats["repeated_pairs"],
            "flagged_channels": details["constant_stats"]["flagged_channels"],
        },
    }


def run(root):
    from importlib.metadata import version

    import lerobot_doctor
    import lerobot_lint

    assert lerobot_doctor.__version__ == "0.2.0" and lerobot_lint.__version__ == "0.3.0"
    assert version("lerobot") == "0.7.1"
    return {name: compare(root / name) for name in CASES}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    results = run(Path(sys.argv[1]).resolve())
    with Path(sys.argv[2]).open("x") as out:
        print(json.dumps(results, indent=2, allow_nan=False), file=out)
