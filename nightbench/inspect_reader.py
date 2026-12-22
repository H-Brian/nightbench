"""Read individual RGB requests through LeRobot, without loading a policy."""

import re
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import duckdb

from .inspect_video import _LAYOUT

_DATA = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
_LIMIT = 10_000


def _number(row, key):
    n = row.get(key)
    if type(n) is not int or not 0 <= n < 2**63:
        raise ValueError(f"Missing or invalid {key} in episode metadata.")
    return n


def _path(root, row, camera=None):
    prefix = f"videos/{camera}/" if camera else "data/"
    name = (_LAYOUT if camera else _DATA).format(
        video_key=camera,
        chunk_index=_number(row, prefix + "chunk_index"),
        file_index=_number(row, prefix + "file_index"),
    )
    path = (root / name).resolve()
    if not path.is_relative_to(root) or any(
        c in str(path) for c in ("*", "?", "[", "::")
    ):
        raise ValueError("Expected a local file under the dataset without wildcards.")
    return path


def command_rows(root, episode, cameras=()):
    """Check absolute row IDs, frame order and shard assignment before using the clock."""
    start = _number(episode, "dataset_from_index")
    n = _number(episode, "length")
    eid = _number(episode, "episode_index")
    if not 1 <= n <= _LIMIT:
        raise ValueError("Choose a shorter episode.")
    path = _path(root, episode)
    if not path.is_file():
        raise ValueError("Command shard missing. Download the selected episode's data.")
    try:
        with duckdb.connect() as db:
            table = db.read_parquet(str(path))
            fields = ['"index"', "episode_index", "frame_index", '"timestamp"']
            for camera in cameras:
                name = camera + "_mask"
                fields.append(
                    '"' + name.replace('"', '""') + '"'
                    if name in table.columns
                    else "NULL"
                )
            rows = db.execute(
                f"SELECT {', '.join(fields)} FROM read_parquet(?) "
                'WHERE episode_index = ? OR "index" BETWEEN ? AND ? LIMIT ?',
                [str(path), eid, start, start + n - 1, n + 1],
            ).fetchall()
    except duckdb.Error as exc:
        raise ValueError(
            "Need a readable command shard with index, episode_index, frame_index and timestamp."
        ) from exc
    if len(rows) != n:
        raise ValueError("Command count disagrees with the selected episode.")
    checked = []
    for j, (idx, i, frame, time, *masks) in enumerate(rows):
        if (
            any(type(v) is not int for v in (idx, i, frame))
            or (idx, i, frame) != (start + j, eid, j)
            or type(time) not in (float, int)
            or not 0 <= time <= 1e9
        ):
            raise ValueError(
                "Missing, out-of-order or invalid command IDs or timestamps."
            )
        checked.append((idx, float(time), masks))
    return checked


def _probe(decode, path, time):
    from av.error import FFmpegError
    from av.logging import Capture

    try:
        # Repeated decoder failures can otherwise bury the report in stderr.
        with Capture():
            image = decode(path, [time], 1e-4, return_uint8=True)
        return "read" if image.shape[0] == 1 else "UnexpectedCount"
    except (
        FFmpegError,
        OSError,
        RuntimeError,
        ValueError,
        IndexError,
        ArithmeticError,
        TypeError,
    ) as exc:
        return type(exc).__name__


@contextmanager
def _readers():
    # Keep the decoder cache local to this run. Do not reuse a stale file on a recheck.
    try:
        from lerobot.datasets import video_utils as video

        pyav = video.decode_video_frames_pyav
    except (ImportError, AttributeError, OSError, RuntimeError):
        yield {}
        return
    readers = {"pyav": partial(_probe, pyav)}
    try:
        from torchcodec.decoders import VideoDecoder  # noqa: F401

        cache = video.VideoDecoderCache()
        codec = partial(video.decode_video_frames_torchcodec, decoder_cache=cache)
    except (ImportError, AttributeError, OSError, RuntimeError):
        yield readers
        return
    readers["torchcodec"] = partial(_probe, codec)
    try:
        yield readers
    finally:
        cache.clear()


def _selection(info, episodes, episode_ids, cameras):
    if (
        info.get("video_path", _LAYOUT) != _LAYOUT
        or info.get("data_path", _DATA) != _DATA
    ):
        raise ValueError("Expected the standard local LeRobot v3 data and video paths.")
    by_id = {e["episode_index"]: e for e in episodes}
    if (
        not 1 <= len(episode_ids) <= 32
        or any(type(i) is not int or i not in by_id for i in episode_ids)
        or len(set(episode_ids)) != len(episode_ids)
    ):
        raise ValueError(
            "Choose 1 to 32 distinct episode IDs present in local metadata."
        )
    chosen = [by_id[i] for i in episode_ids]
    videos = sorted(k for k, v in info["features"].items() if v.get("dtype") == "video")
    keys = []
    for name in videos if cameras is None else cameras:
        matches = [
            k for k in videos if name in (k, k.removeprefix("observation.images."))
        ]
        if len(matches) != 1 or matches[0] in keys:
            raise ValueError(
                "Choose distinct, unambiguous video names from meta/info.json."
            )
        key = matches[0]
        spec = info["features"][key]
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,254}", key) or any(
            not isinstance(meta, dict)
            or meta.get("is_depth_map")
            or meta.get("video.is_depth_map")
            for meta in (spec.get("info") or {}, spec.get("video_info") or {})
        ):
            raise ValueError("Choose conventional RGB camera names only.")
        keys.append(key)
    if not 1 <= len(keys) <= 8:
        raise ValueError("Choose 1 to 8 RGB cameras.")
    if len(keys) * sum(e["length"] for e in chosen) > _LIMIT:
        raise ValueError(
            "Choose fewer episodes or views. Limit 10,000 camera requests per run."
        )
    return chosen, keys


def _local_mp4(path):
    # A text playlist disguised as an MP4 must not invoke network-capable decoders.
    if path.is_file():
        with path.open("rb") as f:
            return f.read(8)[4:] == b"ftyp"
    return False


def check_reads(root, info, episodes, *, episode_ids, cameras=None):
    """Request the selected command times one by one. Never infer missing images from metadata."""
    root = Path(root).resolve(strict=True)
    selected, keys = _selection(info, episodes, episode_ids, cameras)
    clips, ranges = [], []
    requested = len(keys) * sum(e["length"] for e in selected)
    checked = failed = disagreement = 0
    with _readers() as readers:
        for e in selected:
            commands = command_rows(root, e, keys)
            for j, key in enumerate(keys):
                start = e.get(f"videos/{key}/from_timestamp")
                if type(start) not in (int, float) or not 0 <= start <= 1e9:
                    raise ValueError("Invalid camera start time.")
                path = _path(root, e, key)
                clip = {
                    "episode": e["episode_index"],
                    "camera": key,
                    "file": path.relative_to(root).as_posix(),
                }
                clips.append(dict(**clip, first=commands[0][0], last=commands[-1][0]))
                if not _local_mp4(path) or not readers:
                    clips[-1]["skipped"] = (
                        "Missing or unsupported local MP4" if readers else "No reader"
                    )
                    continue
                previous = None
                for index, time, masks in commands:
                    query = start + time
                    result = {name: read(path, query) for name, read in readers.items()}
                    checked += 1
                    hits = list(result.values()).count("read")
                    if hits == len(readers):
                        previous = None
                        continue
                    failed += hits == 0
                    disagreement += hits == 1
                    mask = masks[j]
                    if isinstance(mask, list) and len(mask) == 1:
                        mask = mask[0]
                    mask = int(mask) if mask in (0, 1) else None
                    if previous == (mask, result):
                        ranges[-1]["last"] = index
                    else:
                        ranges.append(
                            dict(
                                **clip,
                                first=index,
                                last=index,
                                first_time_s=query,
                                mask=mask,
                                results=result,
                            )
                        )
                        previous = (mask, result)
    partial = len(readers) < 2 or checked != requested
    status = (
        "review"
        if failed and len(readers) == 2
        else "uncertain"
        if partial or disagreement
        else "clear"
    )
    using = " via " + " and ".join(readers) if readers else ""
    message = [f"Checked {checked:,} of {requested:,} selected camera requests{using}."]
    if len(readers) < 2:
        message.append(
            "For both readers, install LeRobot 0.7.1 with PyAV and compatible TorchCodec and FFmpeg."
        )
    if failed:
        message.append(
            f"{failed:,} failed on every available reader. Check the time offset and source video before omitting affected episodes from a copy of your training list."
        )
    if disagreement:
        message.append(
            f"Readers disagreed on {disagreement:,}. Try the working reader on a training batch before changing data."
        )
    if any(r["mask"] == 0 for r in ranges):
        message.append(
            "Some requests have mask 0. Check whether your loader actually skips those views."
        )
    return {
        "id": "camera_reads",
        "status": status,
        "message": " ".join(message),
        "details": {
            "readers": list(readers),
            "requested": requested,
            "checked": checked,
            "failed_all_available": failed,
            "disagreed": disagreement,
            "clips": clips,
            "ranges": ranges,
        },
    }


def describe_reads(details):
    lines = []
    for clip in details["ranges"] + [c for c in details["clips"] if "skipped" in c]:
        extra = clip.get("skipped")
        if not extra:
            extra = ", ".join(f"{k} {v}" for k, v in clip["results"].items())
            if clip["mask"] is not None:
                extra += f", mask {clip['mask']}"
        lines.append(
            f"          Episode {clip['episode']} · {clip['file']} · rows {clip['first']}–{clip['last']} inclusive · {extra}"
        )
    if len(lines) > 10:
        return lines[:10] + [
            f"          {len(lines) - 10} more ranges. Use --format json for all results."
        ]
    return lines
