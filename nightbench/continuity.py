"""Experimental review of possible recording boundaries. No automatic grouping."""

import numpy as np

from .checks import check, combine, read_motion


def _trim_holds(rows):
    """Discount only a common run of repeated state AND command rows."""
    repeats = []
    for clip in rows:
        changes = np.flatnonzero(np.any(clip != clip[-1], axis=1))
        repeats.append(
            len(clip) - 2 - int(changes[-1]) if len(changes) else len(clip) - 1
        )
    hold = int(np.quantile(repeats, 0.10, method="lower"))
    if hold < 5:
        return rows, 0
    return [x[: len(x) - min(k, hold)] for x, k in zip(rows, repeats)], hold


def _nearest(left, right):
    """Find best and runner-up distances without allocating an N by N matrix."""
    for i, point in enumerate(left):
        distance = np.linalg.norm(right - point, axis=1)
        distance[i] = np.inf
        j = int(distance.argmin())
        best = float(distance[j])
        distance[j] = np.inf
        yield j, best, float(distance.min())


def _difference_test(clips, order):
    """Measure a proposed step against the collection’s own within-clip motion."""
    changes = np.concatenate([np.diff(x, n=order, axis=0) for x in clips])
    scale = changes.std(axis=0).clip(1e-6)
    threshold = float(np.quantile(np.linalg.norm(changes / scale, axis=1), 0.99))

    def plausible(seam):
        changes = np.diff(seam, n=order, axis=0)
        return bool(np.max(np.linalg.norm(changes / scale, axis=1)) <= threshold)

    return plausible


def inspect(episodes, state_width, *, baseline=False):
    """Use measured state for distances, never the episode order or source labels."""
    if not episodes or type(state_width) is not int or state_width < 1:
        raise ValueError("Expected episodes and a positive state width")
    ids = sorted(episodes)
    rows = [episodes[i] for i in ids]
    clips, hold = _trim_holds(rows)
    clips = [x.astype(np.float64, copy=False) for x in clips]
    scale = np.std(np.vstack(rows)[:, :state_width], axis=0, dtype=np.float64).clip(
        1e-6
    )
    states = [x[:, :state_width] / scale for x in clips]
    steps = np.concatenate([np.linalg.norm(np.diff(x, axis=0), axis=1) for x in states])
    limit = 2 * float(np.quantile(steps, 0.99)) if len(steps) else 0.0
    starts = np.stack([x[0] for x in states])
    ends = np.stack([x[-1] for x in states])
    candidates = []
    if limit > 0 and len(ids) > 1 and sum(len(x) >= 5 for x in clips) >= 2:
        if not baseline:
            step_ok = _difference_test(clips, 1)
            turn_ok = _difference_test(clips, 2)
        reverse = list(_nearest(starts, ends))
        for i, (j, gap, next_start) in enumerate(_nearest(ends, starts)):
            back, _, next_end = reverse[j]
            alternative = min(next_start, next_end)
            if back != i or gap >= alternative or gap > limit:
                continue
            left, right = states[i][-5:], states[j][:5]
            if any(len(x) < 5 or not np.any(x != x[0]) for x in (left, right)):
                continue
            if not baseline:
                # At a scripted reset, state can drift while commands are fixed.
                tail = clips[i][-5:, state_width:]
                head = clips[j][:5, state_width:]
                if any(not np.any(x != x[0]) for x in (tail, head)):
                    continue
                seam = np.vstack([clips[i][-2:], clips[j][:2]])
                if not step_ok(seam[1:3]) or not turn_ok(seam):
                    continue
            candidates.append(
                {
                    "before": ids[i],
                    "after": ids[j],
                    "state_distance": gap,
                    "runner_up_distance": alternative
                    if np.isfinite(alternative)
                    else None,
                }
            )
    return {
        "method": "endpoints" if baseline else "continuity",
        "scope": "Review only. Similar endpoints do not establish a shared recording. Missing links do not establish independence.",
        "episodes": len(ids),
        "estimated_hold_frames": hold,
        "max_state_distance": limit,
        "candidate_count": len(candidates),
        "candidates": candidates,
    }


def review(root, split=None):
    episodes, width = read_motion(root)
    result = inspect(episodes, width)
    if split is not None:
        # Report direct candidates only. Inferred links must never silently
        # enter the evidence-based splitter or its exit code.
        report = check(combine(episodes, []), split)
        train, test = set(split["train"]), set(split["evaluation"])
        result["same_episode"] = report["same_episode"]
        result["unassigned_count"] = report["unassigned_count"]
        result["crossing_candidates"] = [
            [r["before"], r["after"]]
            for r in result["candidates"]
            if (r["before"] in train and r["after"] in test)
            or (r["before"] in test and r["after"] in train)
        ]
    return result
