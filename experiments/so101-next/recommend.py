"""Plan the next distances for a tabletop pickup. Python 3, no dependencies."""

import argparse
import csv
import math
import sys


def plan(distances, low=16.0, high=39.5, count=4, method="gap"):
    """All distances in cm, from the shoulder's vertical axis to the object center."""
    numbers = [float(x) for x in distances]
    if any(not math.isfinite(x) or not 0 <= x <= 500 for x in numbers):
        raise ValueError("Use nonnegative distances in cm, up to 500.")
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low < high <= 500):
        raise ValueError("Check the minimum and maximum distances.")
    if (
        method not in ("gap", "fixed")
        or not isinstance(count, int)
        or not 1 <= count <= 20
    ):
        raise ValueError("Use gap or fixed and request 1 to 20 recordings.")
    a, b = math.ceil(low * 10 - 1e-9), math.floor(high * 10 + 1e-9)
    if b - a < max(1, count - 1):
        raise ValueError("Not enough distinct millimeter positions for this plan.")
    out = []
    for i in range(count):
        if method == "fixed" or not numbers:
            f = i / (count - 1) if method == "fixed" and count > 1 else 0.5
            target = math.floor(a + f * (b - a) + 0.5) / 10
        else:
            # First maximum, with rounded gaps to make ties deterministic.
            def key(x):
                return round(min(abs(x / 10 - v) for v in numbers), 8)

            target = max(range(a, b + 1), key=key) / 10
        gap = min((abs(target - v) for v in numbers), default=None)
        if method == "gap" and gap is not None and gap < 1e-8:
            break
        out.append(dict(order=i + 1, target_cm=target, nearest_cm=gap))
        numbers.append(target)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "distances", type=float, nargs="*", help="Existing pickup distances in cm"
    )
    p.add_argument("--csv", help="CSV with a distance_cm column, one row per recording")
    p.add_argument(
        "--low",
        type=float,
        required=True,
        help="Near end of your verified working interval in cm",
    )
    p.add_argument("--high", type=float, required=True, help="Far end in cm")
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--method", choices=["gap", "fixed"], default="gap")
    args = p.parse_args()
    try:
        if args.csv:
            with open(args.csv, newline="", encoding="utf-8-sig") as f:
                args.distances += [
                    float(row["distance_cm"]) for row in csv.DictReader(f)
                ]
        choices = plan(args.distances, args.low, args.high, args.count, args.method)
    except (KeyError, OSError, ValueError, TypeError) as err:
        p.error("Invalid input. Check distance_cm and units. " + str(err))
    writer = csv.DictWriter(sys.stdout, fieldnames=["order", "target_cm", "nearest_cm"])
    writer.writeheader()
    for row in choices:
        if row["nearest_cm"] is not None:
            row["nearest_cm"] = round(row["nearest_cm"], 4)
        writer.writerow(row)
