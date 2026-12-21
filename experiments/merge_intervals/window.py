"""Read a bounded, already-selected interval. Keep rate notices distinct from coverage."""

import hashlib
import json
import sys
from pathlib import Path

import av
import numpy as np
from nightbench import inspect_video as stock

from alignment import TOL, rows
from intervals import scan


def clip(p, ep, key, fps, q):
    path, start, stop = stock._window(p, ep, key, fps)
    with av.open(
        str(path),
        format="mp4",
        options={"protocol_whitelist": "file", "enable_drefs": "0"},
    ) as video:
        if len(video.streams.video) != 1:
            raise ValueError("tracks")
        s = video.streams.video[0]
        if (
            not s.average_rate
            or s.frames < stop
            or not s.time_base
            or s.start_time not in (0, None)
            or not 0 < s.width * s.height <= 4096 * 2160
        ):
            raise ValueError("header")
        s.thread_count = 1
        if start:
            video.seek(int(start / (fps * float(s.time_base))), stream=s, backward=True)
        j = 0
        repeat = []
        prev = None
        for count, f in enumerate(video.decode(s)):
            if (
                count >= len(q) + 3600
                or f.pts is None
                or f.is_corrupt
                or (f.width, f.height) != (s.width, s.height)
            ):
                raise ValueError("decode")
            t = float(f.pts * s.time_base)
            if j == 0 and t < q[0] - TOL:
                continue
            if j == len(q):
                if t <= q[-1] + TOL:
                    raise ValueError("multiple matches")
                break
            if abs(t - q[j]) > TOL:
                raise ValueError("off time")
            rgb = f.to_ndarray(format="rgb24")
            if prev is not None and np.array_equal(rgb, prev):
                repeat.append(j)
            prev = rgb
            j += 1
        if j != len(q):
            raise ValueError("short")
        return dict(
            frames=j, repeat=repeat, rate_notice=abs(float(s.average_rate) - fps) > 1e-5
        )


def audit(root, special=False):
    p = root.resolve()
    info = json.loads((p / "meta/info.json").read_text())
    eps = list(rows(p, "meta/episodes", None))
    if special:
        eps = [e for e in eps if e["episode_index"] in [17, 35, 41]]
    base = stock.check_videos(p, info, eps, sample=3)[1]
    details = base["details"]
    clips = []
    issues = scan(p)
    stamps = {
        r["index"]: r["timestamp"] for r in rows(p, "data", ["index", "timestamp"])
    }
    for ep in eps:
        if ep["episode_index"] not in details["sampled_episodes"]:
            continue
        for key in details["cameras"]:
            origin = "videos/" + key + "/"
            i, j = ep["dataset_from_index"], ep["dataset_to_index"]
            r = {"episode": ep["episode_index"], "view": key}
            try:
                a = next(
                    x
                    for x in issues
                    if x["camera"] == key
                    and x["file"] == ep[origin + "file_index"]
                    and x["chunk"] == ep[origin + "chunk_index"]
                )
                if any(
                    hi >= i and lo < j
                    for problem in (
                        "no_time",
                        "ambiguous",
                        "outside",
                        "ordinal_disagreements",
                    )
                    for lo, hi in a[problem]
                    if problem != "ordinal_disagreements" or a["dense"]
                ):
                    raise ValueError("query conflict")
                q = [ep[origin + "from_timestamp"] + stamps[x] for x in range(i, j)]
                if any(
                    abs(t - ep[origin + "from_timestamp"] - l / info["fps"]) > TOL
                    for l, t in enumerate(q)
                ):
                    raise ValueError("command grid")
                r.update(clip(p, ep, key, info["fps"], q))
            except (ValueError, av.error.FFmpegError) as e:
                r["skipped"] = str(e) if type(e) == ValueError else "decode"
            clips.append(r)
    return dict(
        stock=details["checked_clips"],
        stock_skips=details["skipped_clips"],
        stock_repeats=details["repeated_pairs"],
        candidate=sum("frames" in r for r in clips),
        candidate_clips=clips,
        tracks=[
            {
                k: t[k]
                for k in ("camera", "clock", "mean_fps", "reordered_pairs", "requested")
            }
            for t in issues
        ],
    )


if __name__ == "__main__":
    assert (
        hashlib.sha256(Path(stock.__file__).read_bytes()).hexdigest()
        == "8f5d48dbd6103e360521d959f789162d5e24d3f5ffc25bd1e2b7f37b64be3bb9"
    )
    w, d = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out = {}
    if len(sys.argv) > 3:
        cases = [
            g + "/" + v
            for g in ["s8", "s16"]
            for v in ["fix5461", "fix5579", "join", "separate"]
        ]
        dest = "archived-windows"
    else:
        cases = "raw special gap tail repeat swap missing release/a release/clean release/synthetic release/synthetic_split release/recorded release/recorded_split fix5461/recorded fix5579/recorded".split()
        dest = "windows"
    for k in cases:
        v = out[k] = audit(w / ("raw" if k == "special" else k), k == "special")
        print(k, v["stock"], v["candidate"], flush=True)
    with (d / (dest + ".json")).open("x") as f:
        json.dump(out, f, indent=1)
