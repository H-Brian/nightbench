"""Validate saved results against the protocol using NumPy only. No physics rerun."""

import hashlib, json, csv
from pathlib import Path
from analyze import analyze
import argparse


def verify(blocks):
    scores = analyze(blocks)
    for b in blocks:
        c = b["coverage"]
        assert len(c) == len({(r["switch"], r["method"]) for r in c}) == 8
        for r in c:
            t, m = r["switch"], r["method"]
            assert t in (96, 136) and m in ("mask", "keep", "placebo", "sham")
            eligible = 0
            operator = 0
            visible_steps = set()
            for start in (0, 26, 76, 126):
                if start >= t:
                    continue
                eligible += 1
                for j in range(start, start + 100):
                    if j >= t:
                        operator += 1
                        visible_steps.add(j)
            assert len(visible_steps) == (90 if t == 136 else 80)
            assert r["examples"] == 12 * 4 + 6 * eligible
            assert r["targets"] == 100 * r["examples"] - (
                6 * operator if m in ("mask", "placebo") else 0
            )
            assert r["takeover_targets"] == (
                6 * operator if m in ("keep", "placebo") else 0
            )
        expected = [
            [t, 810000 + 100 * b["block"], m]
            for t in (136, 96)
            for m in ("keep", "mask", "placebo", "sham")
        ]
        assert b["public_checks"] == (expected if b["block"] < 2 else [])
        for r in b["train"] + b["test"] + b["probe"]:
            assert len(bytes.fromhex(r["command_digest"])) == 32
            assert r["final_mm"] <= r["max_mm"]
            if "1" in r["hits"]:
                assert r["max_mm"] >= 50
            if r["hits"][-1] == "1":
                assert r["final_mm"] >= 50
    return scores


def table(blocks, path):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "block",
                "switch",
                "scene",
                "x_m",
                "y_m",
                "keep",
                "mask",
                "placebo",
                "sham",
                "keep_minus_mask",
            ]
        )
        for b in blocks:
            rows = {(r["switch"], r["seed"], r["method"]): r for r in b["test"]}
            for t, s in sorted(set((t, s) for t, s, _ in rows)):
                results = [
                    int(rows[t, s, m]["hits"].endswith("1" * 10))
                    for m in ("keep", "mask", "placebo", "sham")
                ]
                w.writerow(
                    [
                        b["block"],
                        t,
                        s,
                        *rows[t, s, "keep"]["pose"][:2],
                        *results,
                        results[0] - results[1],
                    ]
                )


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Use ordinary Python without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("out"))
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    assert (
        hashlib.sha256(Path("PLAN.md").read_bytes()).hexdigest()
        == Path("DESIGN.sha256").read_text().split()[0]
    )
    blocks = [
        json.loads(p.read_text()) for p in sorted(args.folder.glob("block-*.json"))
    ]
    result = verify(blocks)
    assert result == json.loads(Path("summary.json").read_text())
    if args.csv:
        table(blocks, args.csv)
    print(
        "Verified switches, timing controls, 4096 paired test outcomes, 256 disturbance outcomes and all reported contrasts."
    )
