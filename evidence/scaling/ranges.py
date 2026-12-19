"""Optional source-level verification of the numeric scale differences without training."""

import argparse
import csv
import hashlib
from run import HERE, SOURCES, Path, np, load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write a new channel-level summary outside the supplied tables",
    )
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Enable assertions")
    results = []
    coverage = []
    seen = set()
    for name, info in SOURCES.items():
        ep, v = load_data(name, args.inputs, args.download)
        ids = np.unique(ep)
        keys = {
            hashlib.sha256(block.tobytes()).digest()
            for block in np.split(v, np.flatnonzero(np.diff(ep)) + 1)
        }
        assert len(keys) == len(ids)
        if keys & seen:
            print(
                "Warning",
                name,
                len(keys & seen),
                "exact trajectories also present in a previous collection",
            )
        seen.update(keys)
        global_min = v.min(axis=0)
        global_max = v.max(axis=0)
        for f, held in enumerate(np.array_split(ids, 5)):
            mask = np.isin(ep, held)
            train = v[~mask]
            low = train.min(axis=0)
            high = train.max(axis=0)
            width_ratio = (high - low) / (global_max - global_min)
            changed = ~(
                np.isclose(low, global_min, atol=1e-6, rtol=1e-6)
                & np.isclose(high, global_max, atol=1e-6, rtol=1e-6)
            )
            beyond = (v[mask] < low) | (v[mask] > high)
            coverage.append(
                dict(
                    dataset=name,
                    fold=f,
                    holdout_frames=int(mask.sum()),
                    beyond_state=int(beyond[:, :6].any(axis=1).sum()),
                    beyond_action=int(beyond[:, 6:].any(axis=1).sum()),
                    beyond_either=int(beyond.any(axis=1).sum()),
                )
            )
            if f == 4:
                print(
                    name,
                    "training/test rows",
                    len(train),
                    len(v) - len(train),
                    "extended state/action channels",
                    sum(changed[:6]),
                    sum(changed[6:]),
                    "narrowest training-to-full ratios",
                    round(min(width_ratio[:6]), 4),
                    round(min(width_ratio[6:]), 4),
                )
            for j in range(12):
                count = np.count_nonzero((v[mask, j] < low[j]) | (v[mask, j] > high[j]))
                results.append(
                    dict(
                        dataset=name,
                        fold=f,
                        feature="state" if j < 6 else "action",
                        channel=j % 6,
                        extended=int(changed[j]),
                        training_to_full_width=float(width_ratio[j]),
                        holdout_frames_beyond_training_limits=int(count),
                    )
                )
    print("Distinct exact state/action trajectories across collections:", len(seen))

    def compare_or_write(table, source, dest):
        if dest:
            with dest.open("x", newline="") as fp:
                writer = csv.DictWriter(
                    fp, fieldnames=table[0].keys(), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(table)
        else:
            with (HERE / source).open() as fp:
                reference = list(csv.DictReader(fp))
            assert len(reference) == len(table) and all(
                {k: str(v) for k, v in a.items()} == b for a, b in zip(table, reference)
            )

    compare_or_write(results, "ranges.csv", args.output)
    compare_or_write(
        coverage,
        "coverage.csv",
        args.output.with_name("coverage.csv") if args.output else None,
    )
    if not args.output:
        print("All channel and frame counts agree with the supplied sources.")


if __name__ == "__main__":
    main()
