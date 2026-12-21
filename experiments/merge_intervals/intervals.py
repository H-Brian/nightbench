"""Audit command times against packets. Works on local, trusted conventional v3 MP4 layouts only."""

import json
import sys
from bisect import bisect_left, bisect_right
from math import isfinite
from pathlib import Path

import av

from alignment import TOL, groups, ranges, rows


def match(times, queries, tol=TOL):
    if (
        not times
        or not isfinite(tol)
        or tol < 0
        or any(not isfinite(v) for v in times)
        or any(x > y for x, y in zip(times, times[1:]))
    ):
        raise ValueError("bad times")
    missing = []
    amb = []
    found = {}
    used = {}
    for i, t in queries:
        if not isfinite(t):
            raise ValueError("bad query")
        a, b = bisect_left(times, t - tol), bisect_right(times, t + tol)
        if b == a:
            missing.append(i)
        elif b != a + 1:
            amb.append(i)
        else:
            used.setdefault(a, []).append(i)
            found[i] = a
    for ids in used.values():
        if len(ids) > 1:
            for i in ids:
                amb.append(i)
                found.pop(i)
    return missing, amb, found


def scan(root):
    root = Path(root).resolve()
    episodes = list(rows(root, "meta/episodes", None))
    out = []
    for (cam, chunk, file), path, q, fps in groups(root):
        with av.open(
            str(path),
            format="mp4",
            options={"protocol_whitelist": "file", "enable_drefs": "0"},
        ) as v:
            if len(v.streams.video) != 1:
                raise ValueError("expected one video")
            s = v.streams.video[0]
            mean = float(s.average_rate)
            clock = s.time_base
            times = []
            for packet in v.demux(s):
                if not packet.size:
                    continue
                if packet.pts is None:
                    raise ValueError("missing PTS")
                times.append(float(packet.pts * clock))
            reordered = sum(a > b for a, b in zip(times, times[1:]))
            times.sort()
        missing, amb, found = match(times, q)
        bad = []
        outside = []
        spans = []
        origin = "videos/" + cam + "/"
        byrow = dict(q)
        for ep in episodes:
            if (ep[origin + "chunk_index"], ep[origin + "file_index"]) != (chunk, file):
                continue
            lo = ep[origin + "from_timestamp"]
            hi = ep[origin + "to_timestamp"]
            if not 0 <= lo < hi or not isfinite(hi):
                raise ValueError("bad interval")
            i, j = ep["dataset_from_index"], ep["dataset_to_index"]
            spans.append((lo, hi))
            outside.extend(k for k in range(i, j) if not lo - TOL <= byrow[k] < hi)
            ticks = round(hi * fps) - round(lo * fps)
            if ticks != j - i:
                bad.append(
                    dict(
                        episode=ep["episode_index"],
                        rows=[i, j - 1],
                        commands=j - i,
                        expected_ticks=ticks,
                    )
                )
        off = [i for ix, (i, _) in enumerate(q) if i in found and found[i] != ix]
        dense = (
            len(q) == len(times)
            and not bad
            and not outside
            and abs(spans[0][0]) <= TOL
            and all(abs(a[1] - b[0]) <= TOL for a, b in zip(spans, spans[1:]))
        )
        out.append(
            dict(
                camera=cam,
                chunk=chunk,
                file=file,
                requested=len(q),
                packets=len(times),
                clock=str(clock),
                mean_fps=mean,
                rate_warning=abs(mean - fps) > 0.1,
                reordered_pairs=reordered,
                no_time=ranges(missing),
                ambiguous=ranges(amb),
                outside=ranges(outside),
                edit_conflicts=bad,
                ordinal_disagreements=ranges(off),
                dense=dense,
                other_position={i: found[i] for i in off} if dense else None,
                unused_pts=ranges(set(range(len(times))) - set(found.values())),
            )
        )
    return out


if __name__ == "__main__":
    print(json.dumps(scan(sys.argv[1]), indent=2))
