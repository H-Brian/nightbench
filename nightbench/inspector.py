"""Read-only, local triage for one LeRobot v3 folder. No model execution."""

import json
import math
from collections import defaultdict
from pathlib import Path

import duckdb

from .checks import check, combine, video
from .mix_data import load_source
from .timing import analyze

TITLES = {
    "camera_reads": "Camera reads",
    "timing": "Video duration",
    "constant_stats": "Constant channels",
    "camera_order": "Wrist camera",
    "repeated_frames": "Repeated pictures",
    "duplicates": "Repeated movements",
    "overlap": "Shared video intervals",
    "split": "Train/test overlap",
    "model": "Model camera names",
}
LIMIT = "A clean duration or a sampled video cannot prove that every command has the right picture."


def result(name, status, message, **details):
    return dict(id=name, status=status, message=message, details=details)


def _json(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected an object in {path.name}")
    return obj


def _inputs(root, *, stored_times=False):
    info = _json(root / "meta/info.json")
    if not str(info.get("codebase_version", "")).lstrip("v").startswith("3."):
        raise ValueError("Expected a local LeRobot v3 dataset")
    if any(
        type(info.get(k)) is not int or info[k] < 1
        for k in ("total_frames", "total_episodes")
    ):
        raise ValueError("Invalid episode or frame count")
    features = info.get("features")
    if (
        not isinstance(features, dict)
        or not features
        or any(not isinstance(v, dict) for v in features.values())
    ):
        raise ValueError("Missing or invalid dataset features")
    cameras = sorted(k for k, v in features.items() if v.get("dtype") == "video")
    fps = info.get("fps")
    if type(fps) not in (float, int) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid fps in meta/info.json")
    # Targeted reads use actual row timestamps and camera offsets, never a nominal FPS.
    if not stored_times and any(
        not isinstance(features[k].get("info") or {}, dict)
        or (features[k].get("info") or {}).get("video.fps", fps) != fps
        for k in cameras
    ):
        raise ValueError("Mixed video frame rates require separate checks")
    paths = sorted((root / "meta/episodes").rglob("*.parquet"))
    # DuckDB expands glob characters in paths. Reject those inputs rather than
    # reading a different set of shards from the files the user supplied.
    for p in [*paths, *(root / "data").rglob("*.parquet")]:
        if any(c in str(p) for c in "*?["):
            raise ValueError("Choose a local path without wildcard characters")
    if not paths:
        return info, cameras, [], paths
    episodes = []
    with duckdb.connect() as db:
        for path in paths:
            table = db.read_parquet(str(path))
            cols = ["episode_index", "length"] + [
                f"videos/{cam}/{key}"
                for cam in cameras
                for key in (
                    "chunk_index",
                    "file_index",
                    "from_timestamp",
                    "to_timestamp",
                )
            ]
            if not set(cols) <= set(table.columns):
                raise ValueError(
                    "Episode metadata lacks required length or camera fields"
                )
            cols.extend(
                k
                for k in (
                    "dataset_from_index",
                    "dataset_to_index",
                    "data/chunk_index",
                    "data/file_index",
                )
                if k in table.columns
            )
            projection = ['"' + k.replace('"', '""') + '"' for k in cols]
            for values in table.select(*projection).fetchall():
                row = dict(zip(cols, values, strict=True))
                if (
                    type(row["episode_index"]) is not int
                    or row["episode_index"] < 0
                    or type(row["length"]) is not int
                    or row["length"] <= 0
                ):
                    raise ValueError("Invalid episode identifier or length")
                episodes.append(row)
    if (
        len({e["episode_index"] for e in episodes}) != len(episodes)
        or len(episodes) != info["total_episodes"]
        or sum(e["length"] for e in episodes) != info["total_frames"]
    ):
        raise ValueError("Missing, duplicate or inconsistent episode metadata")
    episodes.sort(key=lambda e: e["episode_index"])
    bounds = {"dataset_from_index", "dataset_to_index"}
    if any(bounds.intersection(row) for row in episodes):
        start, conventions = 0, set()
        for row in episodes:
            lo, hi = row.get("dataset_from_index"), row.get("dataset_to_index")
            end = start + row["length"]
            if (
                type(lo) is not int
                or type(hi) is not int
                or lo != start
                or hi not in (end, end - 1)
            ):
                raise ValueError(
                    "Dataset row ranges must cover each episode once in order"
                )
            conventions.add(end - hi)
            start = end
        if len(conventions) > 1:
            raise ValueError("Inconsistent row range end conventions")
    return info, cameras, episodes, paths


def _model(model, info):
    cfg = _json(model / "config.json")
    spec = cfg.get("input_features")
    if not isinstance(spec, dict) or not all(
        isinstance(v, dict) for v in spec.values()
    ):
        raise ValueError("Expected input_features in config.json")
    declared = {
        k
        for k, v in spec.items()
        if v.get("type") == "VISUAL" or k.startswith("observation.images.")
    }
    keys = {
        k for k, v in info["features"].items() if v.get("dtype") in ("video", "image")
    }
    if not declared:
        return result(
            "model",
            "uncertain",
            "No named image inputs found. Inspect this model's input recipe.",
        )
    path = model / "policy_preprocessor.json"
    rename = {}
    if path.is_file():
        steps = _json(path).get("steps")
        if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
            raise ValueError("Expected a list of processor steps")
        maps = [
            s["config"]["rename_map"]
            for s in steps
            if isinstance(s.get("config"), dict) and "rename_map" in s["config"]
        ]
        if len(maps) > 1:
            return result(
                "model",
                "uncertain",
                "Multiple renaming steps. Check the final mapping manually.",
            )
        rename = maps[0] if maps else {}
        if not isinstance(rename, dict) or not all(
            isinstance(x, str) for x in rename.values()
        ):
            raise ValueError("Invalid rename map")
    supplied = {rename.get(k, k) for k in keys}
    missing = sorted(declared - supplied)
    extra = sorted(supplied - declared)
    collision = len(supplied) != len(keys)
    details = dict(
        unmatched_inputs=missing,
        extra_views=extra,
        name_collision=collision,
        preprocessor_present=path.is_file(),
    )
    if missing or extra or collision:
        return result(
            "model",
            "review",
            "Camera names differ or collide. Check the publisher's actual input recipe before filling a slot.",
            **details,
        )
    return result(
        "model",
        "clear",
        "Camera names agree after saved renames. Content, order and training inputs remain unverified.",
        **details,
    )


def inspect_dataset(
    root, *, split=None, model=None, decode=False, views=None, sample=3
):
    from .inspect_stats import check_stats

    if type(sample) is not int or not 1 <= sample <= 32:
        raise ValueError("Sample must be between 1 and 32")
    if views and (not decode or len(views) != 2 or views[0] == views[1]):
        raise ValueError("Provide two different names with --video --views WRIST FIXED")
    root = Path(root).resolve(strict=True)
    info, cameras, episodes, paths = _inputs(root)
    ids = {r["episode_index"]: r["length"] for r in episodes}
    rows = []
    links = []
    short_spans = False
    if cameras and episodes:
        timing = analyze(episodes, cameras, info["fps"])
        n = timing["reviews"]
        short_spans = bool(n)
        rows.append(
            result(
                "timing",
                "review" if n else "clear",
                f"Short video spans in {n} of {len(episodes)} episodes. A command could get the wrong picture. Inspect the whole recording."
                if n
                else "No short spans found in episode metadata. Picture alignment is unverified.",
                **timing,
            )
        )
        found, links = video(paths, info["fps"])
        if found != set(ids):
            raise ValueError("Unmatched video episode IDs")
        rows.append(
            result(
                "overlap",
                "review" if links else "clear",
                f"{len(links)} shared camera intervals. Keep related recordings together when testing."
                if links
                else "No shared intervals in the same camera file.",
                intervals=len(links),
                examples=[dict(episodes=[i, j], **d) for i, j, d in links[:5]],
            )
        )
    else:
        rows.extend(
            result(
                k,
                "skipped",
                "No local episode metadata."
                if not episodes
                else "No video features declared.",
            )
            for k in ("timing", "overlap")
        )
    rows.append(check_stats(root, info))
    complete = all(
        k in info["features"] for k in ("observation.state", "action")
    ) and any((root / "data").rglob("*.parquet"))
    if complete:
        _, source = load_source(root)
        if ids and {k: v["frames"] for k, v in source.items()} != ids:
            raise ValueError("Episode lengths or IDs disagree with command rows")
        ids = {k: v["frames"] for k, v in source.items()}
        groups = defaultdict(list)
        for eid, rec in source.items():
            groups[rec["motion"]].append(eid)
        copies = [group for group in groups.values() if len(group) > 1]
        for group in copies:
            for eid in group[1:]:
                links.append((group[0], eid, {"kind": "whole_motion"}))
        n = len(ids) - len(groups)
        rows.append(
            result(
                "duplicates",
                "review" if copies else "clear",
                f"{n} of {len(ids)} episodes repeat an entire movement. Check labels and sampling weights before removing anything."
                if n
                else "No identical whole state/action sequences found.",
                distinct_motions=len(groups),
                extra_copies=n,
                group_count=len(copies),
                examples=[g[:10] for g in copies[:5]],
            )
        )
    else:
        rows.append(
            result(
                "duplicates",
                "skipped",
                "Need local data files with state and action columns.",
            )
        )
    if not ids:
        raise ValueError(
            "Need episode metadata or complete local state and action data"
        )
    if split is not None:
        assessment = check(combine(set(ids), links), _json(Path(split)))
        full = complete and (not cameras or bool(episodes)) and not short_spans
        exposed = assessment["evaluation_connected_to_training"]
        rows.append(
            result(
                "split",
                "review" if exposed else ("clear" if full else "uncertain"),
                f"Training overlaps with {len(exposed)} of {assessment['evaluation_count']} test episodes through shared IDs, movements or video. Review the split."
                if exposed
                else (
                    "No connections found by the available checks. Other overlap can still exist."
                    if full
                    else "Short video spans can hide overlap across recordings. Inspect the timing report."
                    if short_spans
                    else "Motion or metadata unavailable. Split coverage is incomplete."
                ),
                affected_count=len(exposed),
                examples=exposed[:10],
                unassigned=assessment["unassigned_count"],
                motion_checked=complete,
                intervals_checked=bool(cameras and episodes),
                short_spans=short_spans,
            )
        )
    else:
        rows.append(
            result(
                "split",
                "skipped",
                "Supply --split with train and evaluation episode IDs.",
            )
        )
    rows.append(
        _model(Path(model), info)
        if model is not None
        else result(
            "model", "skipped", "Supply a local checkpoint folder with --model."
        )
    )
    if decode and cameras and episodes:
        from .inspect_video import check_videos

        rows.extend(check_videos(root, info, episodes, views=views, sample=sample))
    else:
        reason = (
            (
                "Add --video to inspect sampled pictures."
                if episodes
                else "No local episode metadata for video sampling."
            )
            if cameras
            else "No video features declared."
        )
        rows.extend(
            result(k, "skipped", reason) for k in ("camera_order", "repeated_frames")
        )
    rows.sort(key=lambda r: list(TITLES).index(r["id"]))
    return _report(rows, len(ids), info["total_frames"])


def verify_reads(root, episode_ids, cameras=None):
    """Targeted reads only. Do not require unrelated data or video shards."""
    from .inspect_reader import check_reads

    root = Path(root).resolve(strict=True)
    info, _, episodes, _ = _inputs(root, stored_times=True)
    if not episodes:
        raise ValueError("Targeted reads require local episode metadata")
    row = check_reads(root, info, episodes, episode_ids=episode_ids, cameras=cameras)
    report = _report([row], len(episodes), info["total_frames"])
    report["limit"] = (
        "Targeted check only. The header gives dataset totals. Only selected images "
        "were requested. A readable picture can still show the wrong moment."
    )
    return report


def _report(rows, episodes, frames):
    counts = {
        s: sum(row["status"] == s for row in rows)
        for s in ("review", "uncertain", "clear", "skipped", "error")
    }
    return dict(
        schema_version=1,
        episodes=episodes,
        frames=frames,
        counts=counts,
        checks=rows,
        limit=LIMIT,
    )


def describe(report):
    head = f"Nightbench Inspect  |  {report['episodes']} episodes  ·  {report['frames']:,} rows"
    lines = [head + ("  ·  Synthetic demo" if report.get("synthetic") else "")]
    for row in report["checks"]:
        lines.append(
            f"{row['status'].upper():9} {TITLES[row['id']]}  ·  {row['message']}"
        )
        d = row["details"]
        if row["id"] == "camera_reads":
            from .inspect_reader import describe_reads

            lines.extend(describe_reads(d))
        if row["id"] == "timing" and d.get("reviews"):
            for reason, items in d["examples"].items():
                for item in items[:2]:
                    lines.append(
                        f"          Episode {item['episode']} · {item['view']} · {item['span_frames']:g} frames for {item['rows']} rows ({reason})"
                    )
        if (
            row["id"] == "camera_order"
            and d.get("sampled_episodes")
            and row["status"] != "skipped"
        ):
            lines.append(f"          Sampled episode IDs · {d['sampled_episodes']}")
            for score in d.get("scores", [])[:5]:
                if score["verdict"] != "clear":
                    lines.append(
                        f"          Episode {score['episode']} · {score['verdict']}"
                    )
        if row["id"] == "repeated_frames":
            for clip in [v for v in d.get("clips", []) if v.get("repeated_pairs")][:5]:
                lines.append(
                    f"          Episode {clip['episode']} · {clip['camera']} · first repeat at frame {clip['first_repeat_in_episode']} (zero-based)"
                )
            for clip in d.get("skipped_clips", [])[:3]:
                lines.append(
                    f"          Not sampled · episode {clip['episode']} · {clip['camera']} · {clip['reason']}"
                )
        if row["id"] == "model":
            for k, title in [
                ("unmatched_inputs", "Unmatched model inputs"),
                ("extra_views", "Extra dataset views"),
            ]:
                if d.get(k):
                    lines.append(f"          {title} · " + ", ".join(d[k][:5]))
        if row["id"] in ("duplicates", "split") and d.get("examples"):
            lines.append(f"          Example episode IDs · {d['examples'][:3]}")
        if row["id"] == "constant_stats" and d.get("findings"):
            for v in d["findings"][:4]:
                lines.append(
                    f"          {v['feature']}[{v['index']}] · saved spread {v['saved_std']:.6g}"
                )
    if any(r["status"] in {"uncertain", "skipped", "error"} for r in report["checks"]):
        lines.append(
            "\nCoverage is partial. Check skipped and uncertain items before relying on this report."
        )
    lines.append("\n" + report["limit"])
    return "\n".join(lines)
