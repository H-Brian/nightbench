"""Read bounded spans of local LeRobot v3 MP4s. No model or robot connection."""

import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

_LAYOUT = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
_MAX_EPISODES, _MAX_CAMERAS, _MAX_FRAMES = 32, 8, 3600
_GRID_SECONDS = 1e-4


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
    if type(length) is not int or not 2 <= length <= _MAX_FRAMES:
        raise ValueError("Expected 2–3,600 command rows")
    # A candidate for *extra checks*, never a general one-frame allowance.
    inclusive = (
        times[0] == 0
        and stop == length - 1
        and abs(times[1] - stop / fps) <= _GRID_SECONDS
    )
    if not inclusive and stop - start != length:
        raise ValueError("Duration disagrees with row count")
    return path, start, stop + int(inclusive), inclusive


def _single_files(episodes, key):
    prefix = f"videos/{key}/"
    uses = Counter()
    for row in episodes:
        address = tuple(row.get(prefix + k) for k in ("chunk_index", "file_index"))
        if any(type(i) is not int or i < 0 for i in address):
            return set()
        uses[address] += 1
    return {address for address, count in uses.items() if count == 1}


def _check_commands(root, info, episode, fps):
    from .inspect_reader import _DATA, command_rows

    if info.get("data_path", _DATA) != _DATA:
        raise ValueError("Expected standard local LeRobot v3 command shards")
    count = 0
    for _, timestamp, _ in command_rows(root, episode):
        if not math.isclose(timestamp, count / fps, abs_tol=_GRID_SECONDS, rel_tol=0):
            raise ValueError("Command times do not match the expected frame times")
        count += 1
    if count != episode["length"]:
        raise ValueError("Command count disagrees with episode length")


def _standalone_frames(video, stream, n, fps):
    # Validate packet times and decoded pictures in a single pass. B-frames
    # can make packet order differ from presentation order.
    if stream.frames != n:
        raise ValueError("Expected one picture per command in this standalone file")
    times = []
    for packet in video.demux(stream):
        if packet.size:
            if packet.pts is None or packet.is_corrupt or len(times) >= n:
                raise ValueError("Cannot verify standalone video packets")
            times.append(float(packet.pts * stream.time_base))
        yield from packet.decode()
    if len(times) != n or any(
        abs(t - i / fps) > _GRID_SECONDS for i, t in enumerate(sorted(times))
    ):
        raise ValueError("Video packets do not match the command clock")


def _decode(av, path, start, stop, fps, inclusive=False):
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
        frames = _standalone_frames(video, s, n, fps) if inclusive else video.decode(s)
        for decoded, frame in enumerate(frames):
            if decoded >= n + _MAX_FRAMES or frame.pts is None or frame.is_corrupt:
                raise ValueError(
                    "Cannot verify frame timing or decode the requested interval"
                )
            t = float(frame.pts * s.time_base) * fps
            if inclusive and (count >= n or abs(t - count) > fps * _GRID_SECONDS):
                raise ValueError(
                    "Unexpected picture count or timing in standalone video"
                )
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
            if count == n and not inclusive:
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
    single_files = {}
    verified_rows = set()
    comparisons = count = 0
    for episode in rows:
        episode_id = episode["episode_index"]
        scores = {}
        for key in selected:
            try:
                path, start, stop, inclusive = _window(root, episode, key, fps)
                if inclusive:
                    if key not in single_files:
                        single_files[key] = _single_files(episodes, key)
                    prefix = f"videos/{key}/"
                    address = (
                        episode[prefix + "chunk_index"],
                        episode[prefix + "file_index"],
                    )
                    if (
                        len(episodes) != info.get("total_episodes")
                        or address not in single_files[key]
                    ):
                        raise ValueError(
                            "Cannot confirm a standalone last-frame endpoint"
                        )
                    if episode_id not in verified_rows:
                        _check_commands(root, info, episode, fps)
                        verified_rows.add(episode_id)
                scores[key], hits, first = _decode(
                    av, path, start, stop, fps, inclusive
                )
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
                    inclusive_end=inclusive,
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
    inclusive_count = sum(clip["inclusive_end"] for clip in clips)
    if inclusive_count:
        noun = "clip" if inclusive_count == 1 else "clips"
        message += (
            f" Checked {inclusive_count} standalone {noun} ending at the last picture. "
            "The duration warning still applies to the original metadata."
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
