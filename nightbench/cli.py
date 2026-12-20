"""Audit LeRobot splits and training mixtures on a CPU."""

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
        "--trailing-hold",
        type=int,
        default=0,
        metavar="N",
        help="Ignore N verified repeated final rows per episode for motion only",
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
    review = subs.add_parser(
        "continuity", help="Review possible joins in motion data (experimental)"
    )
    review.add_argument("root", type=Path)
    review.add_argument(
        "--split", type=Path, help="Flag candidates across a proposed split"
    )
    blend = subs.add_parser("mix", help="Compare whole motions across LeRobot sources")
    blend.add_argument("train", nargs="+", help="Training roots in order of addition")
    blend.add_argument(
        "--evaluation",
        action="append",
        default=[],
        metavar="ROOT",
        help="Held-out dataset root (repeat for more sources)",
    )
    blend.add_argument(
        "--sampling",
        choices=["episode", "frame"],
        default="episode",
        help="Draw uniformly from pooled episodes or frames",
    )
    blend.add_argument("--format", choices=["text", "json"], default="json")
    blend.add_argument(
        "--csv", type=Path, metavar="FILE", help="Create an episode review list"
    )
    blend.add_argument(
        "--fail-on-overlap",
        action="store_true",
        help="Exit 1 if any eligible evaluation motion occurs in training",
    )
    stress = subs.add_parser(
        "stress", help="Estimate changes to normalized state inputs (experimental)"
    )
    stress.add_argument(
        "source", type=Path, help="Dataset, stats.json or policy_preprocessor.json"
    )
    mode = stress.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--delta", type=float, help="Hypothetical shift in each channel's native units"
    )
    mode.add_argument(
        "--trace",
        type=Path,
        help="Recorded raw readings in CSV with state indices as headers",
    )
    stress.add_argument("--format", choices=["text", "json"], default="text")
    stress.add_argument(
        "--limit", type=float, help="Exit 1 above a user-selected normalized magnitude"
    )
    args = cli.parse_args(argv)
    if args.command == "mix" and args.fail_on_overlap and not args.evaluation:
        cli.error("--fail-on-overlap requires --evaluation for mix")
    if args.command == "check" and args.fail_on_overlap and not args.split:
        cli.error("--fail-on-overlap requires --split")
    try:
        if args.command == "stress":
            from .stress import assess, describe

            result = assess(
                args.source, delta=args.delta, trace=args.trace, limit=args.limit
            )
            print(
                describe(result)
                if args.format == "text"
                else json.dumps(result, indent=2, allow_nan=False)
            )
            return int(bool(result["above_limit"]))
        if args.command == "mix":
            from .mix import describe, mix

            result = mix(
                args.train, args.evaluation, sampling=args.sampling, csv_path=args.csv
            )
            print(
                describe(result)
                if args.format == "text"
                else json.dumps(result, indent=2)
            )
            return int(
                args.fail_on_overlap and result["evaluation"]["exposed_episodes"] > 0
            )
        if args.command == "continuity":
            from .continuity import review as review_boundaries

            split = (
                json.loads(args.split.read_text(encoding="utf-8"))
                if args.split
                else None
            )
            if args.split and split is None:
                raise ValueError("Expected a split object")
            result = review_boundaries(args.root, split)
        elif args.command == "demo":
            result = demo()
        else:
            result = scan(
                args.root, args.method, args.minimum, trailing_hold=args.trailing_hold
            )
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
