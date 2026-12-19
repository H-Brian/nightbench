"""Check the evidence directory and recompute all saved headline results. No network calls."""
import json
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--standard-only", action="store_true", help="omit xArm bootstrap, which requires NumPy")
args = parser.parse_args()
if not __debug__:
    raise SystemExit("Please run without -O")
root=Path(__file__).resolve().parent
manifest=(root/"SHA256SUMS").read_text().splitlines()
for line in manifest:
    expected, path = line.split("  ",1)
    assert hashlib.sha256((root/path).read_bytes()).hexdigest() == expected, path
print("File digests verified", len(manifest))
a = json.loads((root/"sources/can_pairs.json").read_text())
assert a["episodes"] == a["train"] + a["valid"] == 200
assert a["all_candidate_pairs"] == a["episodes"]*(a["episodes"]-1)//2
assert a["pairs"] == a["pairs_with_opposite_outcomes"] == 100 and a["cross_split"] == 0
exact, tolerant = a["thresholds"]
assert 0 == exact["absolute_tolerance"] < a["largest_paired_distance"] <= tolerant["absolute_tolerance"] < a["smallest_other_distance"]
assert (exact["matched_pairs"], tolerant["matched_pairs"]) == (84, 100)
assert exact["other_links"] == tolerant["other_links"] == 0
print("Checked saved Can pair counts. For the full recount see sources/README.md.")
commands = [("registry","registry.py check"),("registry","test_registry.py"),
            ("sources","fastwam.py"),("sources","libero.py"),("sources","watch.py"),
            ("scaling","verify.py"),("leakage","check.py"),("engines","check.py"),
            ("engines","check_selection.py"),("engines","score.py")]
if not args.standard_only:
    commands.append(("xarm","analyze.py"))
for folder, cmd in commands:
    runner=subprocess.run([sys.executable, "-B", *cmd.split()], cwd=root/folder, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if runner.returncode:
        sys.exit(folder+"/"+cmd+" failed\n"+runner.stdout)
    print("Verified",folder+"/"+cmd)
if args.standard_only:
    print("Skipped NumPy-dependent xArm bootstrap.")
