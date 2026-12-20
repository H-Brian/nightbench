"""Run the paired ACT can replay. No connected hardware or online inference."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from fetch import stage


def probe_states(s, flex, small=0.001):
    if len(flex) != 2 or s[3] not in flex:
        raise ValueError("Need both observed wrist flex values")
    step = float(flex[1]) - float(flex[0])
    inputs = [s.copy(), s.copy()]
    labels = [("clean", -1, 0.0), ("repeat", -1, 0.0)]

    def change(tag, i, d):
        alt = s.copy()
        alt[i] += d
        inputs.append(alt)
        labels.append((tag, i, d))

    change("observed", 3, step if s[3] == flex[0] else -step)
    for index in (2, 4, 10):
        for tag, d in [("small", small), ("step", step)]:
            for sign in (-1, 1):
                change(tag, index, sign * d)
    return labels, np.stack(inputs)


def measurements(plan, targets):
    """Per-pair measures in normalized command units for the active arm only."""
    if plan.ndim != 3 or targets.shape != plan.shape[1:] or plan.shape[2] != 6:
        raise ValueError("Expected six active outputs and one target per instant")
    if not np.isfinite(plan).all() or not np.isfinite(targets).all():
        raise ValueError("Nonfinite")
    dist = np.abs(plan - plan[:1])
    err = np.abs(plan - targets[None])
    return dict(
        first_change=dist[:, 0, :].mean(axis=1),
        plan_change=dist.mean(axis=(1, 2)),
        first_error=err[:, 0, :].mean(axis=1),
        plan_error=err.mean(axis=(1, 2)),
        **{f"joint_{i + 6}_change": dist[:, 0, i] for i in range(6)},
    )


def evaluate(root, report, n=16, start_ep=0):
    from act import Replay
    from recordings import load_rows, scenes

    if not 0 <= start_ep < n <= 16:
        raise ValueError("Expected 0 <= start episode < exclusive limit <= 16")
    root = Path(root)
    stage(root, offline=True)
    model = Replay(root / "can-act")
    fields = load_rows(root / "can-input")[2]
    const = np.flatnonzero(np.ptp(fields, axis=0) == 0).tolist()
    if const != [2, 4]:
        raise ValueError("Unexpected constants")
    flex = np.unique(fields[:, 3])
    print("Loaded model and data", flush=True)
    start = time.time()
    with Path(report).open("w", newline="") as f:
        writer = None
        for ep, frame, s, y, images in scenes(
            root / "can-input", model.cameras, n, start_ep
        ):
            labels, inputs = probe_states(s, flex)
            norm, pred = model.predict(inputs, images)
            if np.any(model.sigma[6:] <= 0):
                raise ValueError("Zero output spread")
            if ep == 0 and writer is None:
                # Independent unbatched forward paths, including one perturbed wrist.
                for which in [0, 10]:
                    direct = model.predict(inputs[which : which + 1], images)[1][0]
                    print(
                        "Single vs batch maximum difference",
                        float(np.max(np.abs(pred[which] - direct))),
                        flush=True,
                    )
                    np.testing.assert_allclose(
                        pred[which], direct, atol=5e-5, rtol=2e-5
                    )
            targets = (y[:, 6:] - model.mean[6:]) / model.sigma[6:]
            measures = measurements(pred[:, :, 6:], targets)
            if measures["plan_change"][1] > 1e-5:
                raise ValueError("Repeat baseline changed")
            for j, (tag, idx, delta) in enumerate(labels):
                row = dict(
                    episode=ep,
                    frame=frame,
                    condition=tag,
                    index=idx,
                    offset=delta,
                    input_change=float(np.abs(norm[j] - norm[0]).max()),
                    **{k: float(v[j]) for k, v in measures.items()},
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(ep, frame, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, default=16, choices=range(1, 17))
    parser.add_argument("--start-episode", type=int, default=0)
    args = parser.parse_args()
    evaluate(args.cache, args.output, args.episodes, args.start_episode)
