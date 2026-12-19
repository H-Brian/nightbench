"""Recount a different lab's published physical trials. No robot or training required."""

from pathlib import Path
import csv, io, json, hashlib, sys, urllib.request

URL = "https://raw.githubusercontent.com/SIRLab-RobotArm/indy7-act-spatial-coverage/69c0fd61b3e1885bb485efb532152c027a501429/experiment/evaluation/main_recollection_20260817/results/rollouts.csv"
SHA = "ede3a438136b653ad0e31af8a127fe97940d425720d89f53f3e790046e4c2e93"


def recount(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Source mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    assert len(rows) == len({r["rollout_id"] for r in rows}) == 480
    assert all(
        r["mock"] == "False"
        and r["analysis_eligible"] == "True"
        and r["success"] in ["True", "False"]
        for r in rows
    )
    report = dict(
        source=URL,
        sha256=SHA,
        study="SIRLab Indy7 ACT spatial coverage",
        corrected_rows=sum(r["outcome_corrected"] == "True" for r in rows),
        outcomes={},
    )
    for code, attempts, places in [
        ("A", 60, 1),
        ("B", 60, 3),
        ("C", 60, 9),
        ("D", 180, 9),
    ]:
        trial = [r for r in rows if r["condition"] == code]
        new = [r for r in trial if r["evaluation_group"] == "q_unseen"]
        assert (
            len(trial) == 120
            and len(new) == 60
            and len({r["model_code"] for r in trial}) == 3
        )
        report["outcomes"][code] = dict(
            demonstrations=attempts,
            locations=places,
            tests=len(trial),
            successes=sum(r["success"] == "True" for r in trial),
            unseen_tests=len(new),
            unseen_successes=sum(r["success"] == "True" for r in new),
        )
    return json.dumps(report, indent=2) + "\n"


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Use assertions")
    if len(sys.argv) > 1:
        raw = Path(sys.argv[1]).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=45) as f:
            raw = f.read()
    body = recount(raw)
    p = Path("indy.json")
    if p.exists():
        if p.read_text() != body:
            raise ValueError("Counts changed")
    else:
        p.write_text(body)
    print(body)
