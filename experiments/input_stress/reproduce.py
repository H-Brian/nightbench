"""Rerun the study from small, pinned public files. No model weights or videos."""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import duckdb
import numpy as np
from predict import study

try:
    from nightbench.stress import assess
except ModuleNotFoundError as exc:
    raise SystemExit(
        'Install Nightbench first with python -m pip install ".[processor]"'
    ) from exc


HERE = Path(__file__).resolve().parent
SHARD = "data/chunk-000/file-000.parquet"


def fetch(job):
    path, url, (size, digest), offline = job
    if not path.exists():
        if offline:
            raise ValueError(f"Missing cached input {path.name}")
        for attempt in range(3):
            try:
                with urlopen(url, timeout=40) as response:
                    data = response.read(size + 1)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    else:
        data = path.read_bytes()
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed file at {url}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def stage(root, offline):
    manifest = json.loads((HERE / "inputs.json").read_bytes())
    layouts = json.loads((HERE.parents[1] / "examples/survey.json").read_bytes())
    layouts = {r["tag"]: r for r in layouts if "inputs" in r}
    survey = manifest.pop("survey")
    if layouts.keys() != survey.keys():
        raise ValueError("Archived survey sample changed")
    for tag, pair in survey.items():
        manifest[tag] = {**layouts[tag], "inputs": {"meta/stats.json": pair}}
    jobs = []
    for key, rec in manifest.items():
        item = rec.get("model") or "datasets/" + rec["dataset"]
        for f, pair in rec["inputs"].items():
            if (
                not re.fullmatch(r"[a-zA-Z0-9_-]+", key)
                or not re.fullmatch(r"[a-zA-Z0-9._/-]+", f)
                or f.startswith("/")
                or ".." in f
                or not 0 < pair[0] < 8_000_000
                or not re.fullmatch(r"[a-f0-9]{40}", rec["revision"])
            ):
                raise ValueError("Invalid file manifest")
            url = f"https://huggingface.co/{item}/resolve/{rec['revision']}/{f}"
            jobs.append((root / key / f, url, pair, offline))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs))
    return survey


def survey_stats(root, tags):
    excluded, zeros, equal = [], [], []
    dimensions = 0
    for tag in tags:
        path = root / tag / "meta/stats.json"
        if "observation.state" not in json.loads(path.read_bytes()):
            excluded.append(tag)
            continue
        rows = assess(path, delta=0)["channels"]
        if any(r["equal_bounds"] is None for r in rows):
            raise ValueError("Missing bounds in archived survey")
        dimensions += len(rows)
        if any(r["std"] == 0 for r in rows):
            zeros.append(tag)
        if any(r["equal_bounds"] for r in rows):
            equal.append(tag)
    return {
        "layouts": len(tags),
        "missing_state": excluded,
        "dimensions": dimensions,
        "zero_std": zeros,
        "equal_bounds": equal,
    }


def collection(root, key):
    path = root / key
    info = json.loads((path / "meta/info.json").read_bytes())
    data = (
        duckdb.read_parquet(str(path / SHARD))
        .project('"observation.state" as s, action, episode_index, frame_index')
        .order("episode_index, frame_index")
        .fetchnumpy()
    )
    state = np.stack(data["s"])
    action = np.stack(data["action"])
    episodes = data["episode_index"]
    if (
        len(state) != info["total_frames"]
        or len(np.unique(episodes)) != info["total_episodes"]
        or state.shape != action.shape
        or state.shape[1] != 17
        or not np.isfinite(state).all()
        or not np.isfinite(action).all()
    ):
        raise ValueError(f"Unexpected rows in {key}")
    features = info["features"]
    names = features["observation.state"]["names"]
    if names != features["action"]["names"] or names[12:14] != [
        "head_motor_1.pos",
        "head_motor_2.pos",
    ]:
        raise ValueError("Unexpected channel names")
    rows = assess(path / "meta/stats.json", delta=0.001)["channels"]
    fixed = np.flatnonzero(np.ptp(state, axis=0) == 0).tolist()
    if fixed != [r["index"] for r in rows if r["equal_bounds"]]:
        raise ValueError("Reported bounds disagree with recorded constants")
    summary = {
        "frames": len(state),
        "episodes": info["total_episodes"],
        "fixed": fixed,
        "zero_std": [r["index"] for r in rows if r["std"] == 0],
    }
    if key == "merged":
        return summary, None
    active = 0 if key == "left" else 6
    if not all(name.startswith(key + "_arm_") for name in names[active : active + 6]):
        raise ValueError("Unexpected active arm")
    return summary, study(state, action, episodes, active, [r["std"] for r in rows])


def compare(got, saved):
    if isinstance(saved, dict) and isinstance(got, dict) and got.keys() == saved.keys():
        for key in saved:
            compare(got[key], saved[key])
    elif isinstance(saved, list) and isinstance(got, list) and len(got) == len(saved):
        for x, y in zip(got, saved):
            compare(x, y)
    elif type(saved) is float:
        np.testing.assert_allclose(got, saved, rtol=1e-5, atol=1e-7)
    elif got != saved:
        raise ValueError(f"Results differ: {got!r} vs {saved!r}")


def run(cache, offline):
    tags = stage(cache, offline)
    results = {
        "survey": survey_stats(cache, tags),
        "collections": {},
        "processors": {},
        "models": {},
    }
    for key in ("left", "right", "merged"):
        summary, trial = collection(cache, key)
        results["collections"][key] = summary
        if trial:
            results["models"][key] = trial
    for key in ("act", "smol", "control"):
        rows = assess(cache / key / "policy_preprocessor.json", delta=0.2)["channels"]
        results["processors"][key] = {
            "dimensions": len(rows),
            "equal_bounds": [r["index"] for r in rows if r["equal_bounds"]],
            "zero_std": [r["index"] for r in rows if r["std"] == 0],
            "peak_index": max(rows, key=lambda r: r["magnitude"])["index"],
            "magnitudes": [round(r["magnitude"], 9) for r in rows],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Dedicated local directory for pinned inputs",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Never download missing files"
    )
    args = parser.parse_args()
    results = run(args.cache, args.offline)
    compare(results, json.loads((HERE / "results.json").read_bytes()))
    print("Reproduced the metadata scan, processor checks and paired prediction study.")
    print("Collection  Input shift    Clean MAE    Shifted MAE (median across seeds)")
    for key, trial in results["models"].items():
        for delta in (0.0001, 0.001, 0.01, 0.2):
            nn = [r for r in trial["runs"] if r["model"].startswith("relu")]
            clean = np.median([r["error"] for r in nn if r["delta"] == 0])
            shifted = np.median(
                [r["error"] for r in nn if r["delta"] == delta and r["index"] == 12]
            )
            print(f"{key:10}  {delta:11.4g}  {clean:11.6f}    {shifted:.6f}")


if __name__ == "__main__":
    main()
