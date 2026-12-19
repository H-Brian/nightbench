"""Audit a local LeRobot dataset without loading videos or training a model."""

import argparse
import json
import sys
from pathlib import Path

import duckdb

from .checks import check, propose, scan
from .demo import demo


def main(argv=None):
    cli = argparse.ArgumentParser(prog="nightbench", description=__doc__)
    subs = cli.add_subparsers(dest="command", required=True)
    subs.add_parser("demo", help="Run both checks on three synthetic clips")
    run = subs.add_parser("check", help="Inspect one local dataset and print JSON")
    run.add_argument("root", type=Path)
    run.add_argument("--method", choices=["video", "motion", "both"], default="video")
    run.add_argument(
        "--minimum",
        type=int,
        default=9,
        help="Minimum consecutive motion frames (default 9)",
    )
    run.add_argument(
        "--split", type=Path, help="JSON with train and evaluation episode lists"
    )
    run.add_argument(
        "--fraction",
        type=float,
        help="Propose a fresh grouped split at this approximate evaluation fraction",
    )
    run.add_argument("--seed", type=int, default=101)
    run.add_argument(
        "--fail-on-overlap",
        action="store_true",
        help="Exit 1 on direct or connected exposure in --split",
    )
    args = cli.parse_args(argv)
    if args.command == "check" and args.fail_on_overlap and not args.split:
        cli.error("--fail-on-overlap requires --split")
    try:
        if args.command == "demo":
            result = demo()
        else:
            result = scan(args.root, args.method, args.minimum)
            if args.split:
                result["assessment"] = check(
                    result, json.loads(args.split.read_text(encoding="utf-8"))
                )
            if args.fraction is not None:
                result["proposal"] = propose(result, args.fraction, args.seed)
        print(json.dumps(result, indent=2))
        if (
            args.command == "check"
            and args.fail_on_overlap
            and result["assessment"]["evaluation_connected_to_training"]
        ):
            return 1
        return 0
    except (
        OSError,
        ValueError,
        duckdb.Error,
        TypeError,
        OverflowError,
        KeyError,
    ) as error:
        print(f"nightbench could not assess this input: {error}", file=sys.stderr)
        return 2
