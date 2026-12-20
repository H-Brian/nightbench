"""Read bounded spans of local LeRobot v3 MP4s. No model or robot connection."""

import re
from pathlib import Path
from statistics import median

import numpy as np

_LAYOUT = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
_MAX_EPISODES, _MAX_CAMERAS, _MAX_FRAMES = 32, 8, 3600


def _pair(keys, views):
    if views is not None:
        result = []
        for name in views:
            matches = [
                k
                for k in keys
                if k == name or k.removeprefix("observation.images.") == name
            ]
            if len(matches) != 1:
                return None
            result.extend(matches)
        return tuple(result) if len(result) == len(set(result)) == 2 else None

    wrist, fixed = [], []
    for key in keys:
        words = set(re.split(r"[._-]", key.lower()))
        if words & {"wrist", "gripper", "hand"}:
            wrist.append(key)
        if (
            words & {"top", "overhead", "fixed", "external", "front", "side"}
            or "third_person" in key.lower()
        ):
            fixed.append(key)
    if len(wrist) == len(fixed) == 1 and wrist != fixed:
        return wrist[0], fixed[0]
    return None


def _window(root, row, key, fps):
    prefix = f"videos/{key}/"
    chunk, index = (row.get(prefix + k + "_index") for k in ("chunk", "file"))
    if any(type(v) is not int or not 0 <= v <= 2**63 - 1 for v in (chunk, index)):
        raise ValueError("Invalid video file index")
    path = (
        root / _LAYOUT.format(video_key=key, chunk_index=chunk, file_index=index)
    ).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Video missing or outside the dataset")
    times = [row.get(prefix + k + "_timestamp") for k in ("from", "to")]
    if any(type(v) not in (float, int) or not 0 <= v <= 10**9 for v in times):
        raise ValueError("Missing or invalid timestamp")
    start, stop = (round(t * fps) for t in times)
    if any(abs(t * fps - round(t * fps)) >= 0.01 for t in times):
        raise ValueError("Timestamp off the frame grid")
    length = row.get("length")
    if (
        type(length) is not int
        or stop - start != length
        or not 2 <= length <= _MAX_FRAMES
    ):
        raise ValueError(
            "Duration disagrees with row count or falls outside 2–3,600 frames"
        )
    return path, start, stop


def _decode(av, path, start, stop, fps):
    # Reuse the nested 3/5/9 schedules and RGB grid in experiments/camera_sampling.
    n = stop - start
    wanted = {n * i // 10 for i in range(1, 10)} if n >= 10 else set()
    grids, repeats, first = [], 0, None
    previous = None
    with (
        path.open("rb") as src,
        av.open(
            src,
            format="mp4",
            options={"protocol_whitelist": "file", "enable_drefs": "0"},
        ) as video,
    ):
        if len(video.streams.video) != 1:
            raise ValueError("Expected one video track")
        s = video.streams.video[0]
        if (
            not s.average_rate
            or abs(float(s.average_rate) - fps) > 1e-5
            or s.frames < stop
            or not s.time_base
            or s.start_time not in (0, None)
        ):
            raise ValueError("Unexpected rate, frame count or time origin")
        if not (0 < s.width * s.height <= 4096 * 2160):
            raise ValueError("Unsupported frame size")
        s.thread_count = 1
        if start:
            video.seek(int(start / (fps * float(s.time_base))), stream=s, backward=True)
        count = 0
        for decoded, frame in enumerate(video.decode(s)):
            if decoded >= n + _MAX_FRAMES or frame.pts is None or frame.is_corrupt:
                raise ValueError(
                    "Cannot verify frame timing or decode the requested interval"
                )
            t = float(frame.pts * s.time_base) * fps
            if t < start - 0.01 and not count:
                continue
            if abs(t - start - count) > 0.01 or (frame.width, frame.height) != (
                s.width,
                s.height,
            ):
                raise ValueError("Irregular timestamps or resolution")
            rgb = frame.to_ndarray(format="rgb24")
            if previous is not None and np.array_equal(previous, rgb):
                repeats += 1
                if first is None:
                    first = count
            previous = rgb
            if count in wanted and s.width >= 16 and s.height >= 12:
                y = (2 * np.arange(12) + 1) * s.height // 24
                x = (2 * np.arange(16) + 1) * s.width // 32
                grids.append(rgb[y[:, None], x, :].astype(np.int16))
            count += 1
            if count == n:
                break
        if count != n:
            raise ValueError("Incomplete video interval")
    scores = {}
    if len(grids) == 9:
        for size, stride in ((3, 4), (5, 2), (9, 1)):
            frames = grids[::stride]
            scores[str(size)] = median(
                float(np.abs(b - a).mean()) for a, b in zip(frames, frames[1:])
            )
    return scores, repeats, first


def check_videos(
    root: Path,
    info: dict,
    episodes: list[dict],
    *,
    views: tuple[str, str] | None = None,
    sample: int = 3,
) -> list[dict]:
    """Return separate camera-order and consecutive-repeat signals for sampled episodes."""
    order, repeat = "camera_order", "repeated_frames"
    coverage = {"total_episodes": len(episodes), "sampled_episodes": []}

    def row(check, status, message, **details):
        return dict(
            id=check, status=status, message=message, details={**coverage, **details}
        )

    def both(status, message):
        return [row(check, status, message) for check in (order, repeat)]

    if type(sample) is not int or not 1 <= sample <= _MAX_EPISODES:
        return both("error", "Choose 1 to 32 episodes for video sampling.")
    features = info.get("features")
    if not isinstance(features, dict):
        return both("error", "Camera metadata is missing.")
    keys = sorted(
        k
        for k, v in features.items()
        if isinstance(v, dict) and v.get("dtype") == "video"
    )
    if not keys or not episodes:
        return both("skipped", "No video tracks or episodes to sample.")
    if info.get("video_path", _LAYOUT) != _LAYOUT or any(
        not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,254}", k) for k in keys
    ):
        return both("error", "Expected the standard local LeRobot v3 MP4 layout.")
    fps = info.get("fps")
    if type(fps) not in (int, float) or not 0 < fps <= 1000:
        return both("error", "A valid frame rate is required.")
    ids = [e.get("episode_index") for e in episodes]
    if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        return both("error", "Expected distinct numbered episodes.")
    ordered = sorted(episodes, key=lambda e: e["episode_index"])
    indices = np.linspace(0, len(ids) - 1, min(sample, len(ids))).round().astype(int)
    rows = [ordered[i] for i in indices]
    coverage["sampled_episodes"] = [e["episode_index"] for e in rows]
    pair = _pair(keys, views)
    if views is not None and pair is None:
        return both(
            "error", "Choose two different video names, wrist first and fixed second."
        )
    selected = list(pair) if views is not None else keys
    if len(selected) > _MAX_CAMERAS:
        return both(
            "skipped", "More than eight cameras. Select two views for this check."
        )
    try:
        import av
    except (ImportError, OSError):
        return both("skipped", "Install PyAV to inspect local videos.")
    root = Path(root).resolve()
    clips, skipped, results = [], [], []
    comparisons = count = 0
    for episode in rows:
        episode_id = episode["episode_index"]
        scores = {}
        for key in selected:
            try:
                path, start, stop = _window(root, episode, key, fps)
                scores[key], hits, first = _decode(av, path, start, stop, fps)
            except (
                OSError,
                ValueError,
                RuntimeError,
                OverflowError,
                av.error.FFmpegError,
            ) as exc:
                reason = (
                    str(exc) if type(exc) is ValueError else "Could not read this video"
                )
                skipped.append(dict(episode=episode_id, camera=key, reason=reason))
                continue
            comparisons += stop - start - 1
            count += hits
            clips.append(
                dict(
                    episode=episode_id,
                    camera=key,
                    start_frame=start,
                    stop_exclusive=stop,
                    repeated_pairs=hits,
                    first_repeat_in_episode=first,
                )
            )
        if pair and all(scores.get(k) for k in pair):
            a, b = (scores[k] for k in pair)
            votes = {(a[k] > b[k]) - (a[k] < b[k]) for k in a}
            verdict = (
                "review" if votes == {-1} else "clear" if votes == {1} else "uncertain"
            )
            results.append(dict(episode=episode_id, verdict=verdict, wrist=a, fixed=b))
    coverage.update(cameras=selected, checked_clips=len(clips), skipped_clips=skipped)
    if not pair:
        status, message = (
            "skipped",
            "Name the wrist and fixed cameras to compare their motion.",
        )
    elif any(r["verdict"] == "review" for r in results):
        status, message = (
            "review",
            "Possible reversal. Check the wrist and fixed views visually.",
        )
    elif len(results) == len(rows) and all(r["verdict"] == "clear" for r in results):
        status, message = (
            "clear",
            "Sampled motion agrees with the named views. Verify them visually.",
        )
    else:
        status, message = (
            "uncertain",
            "Motion, timing or coverage was inconclusive. Inspect both views.",
        )
    camera = row(order, status, message, views=list(pair or ()), scores=results)
    if count:
        status = "review"
        message = (
            f"{count} of {comparisons} neighboring frame pairs were identical. "
            "A still scene can do this. Repeats do not prove misalignment."
        )
    elif skipped:
        status, message = (
            "uncertain",
            "Could not verify all sampled intervals. Inspect video files and timing.",
        )
    else:
        status, message = (
            "clear",
            "No consecutive RGB matches in the sample. Timing may still be wrong.",
        )
    return [
        camera,
        row(
            repeat,
            status,
            message,
            clips=clips,
            compared_pairs=comparisons,
            repeated_pairs=count,
        ),
    ]
