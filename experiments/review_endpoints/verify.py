"""Recompute the gripper flags from the frozen public releases. No cameras or models."""

import argparse
import ast
import copy
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from endpoint_audit import endpoints
from recount import TASKS, load

REV = "bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8"
UPSTREAM = f"https://raw.githubusercontent.com/ankile/mulligan/{REV}/mulligan/real/"
CODE = {
    "stage_labeling/events.py": (
        "94dffb61d076bced57855f86b235079c5f270fa5b871e644409067cf5490ce1d",
        {"first_crossing", "release_after_hold", "derive_gripper_events"},
    ),
    "eval/outcome_results.py": (
        "d68b2f4a0abb278b06d241ca7035d9fb6194f26e7b342f527104011f79e25a83",
        {
            "apply_outcome_edit_record", "recompute_summary_from_rollouts",
            "_unique_ids", "_validate_summary_policy_ids", "_rollouts_by_episode",
            "_deduplicate_rows", "validate_summary_matches_rollouts",
            "canonicalize_results_payload",
        },
    ),
}
MANIFEST = "meta/real_eval_policy_split_manifest.jsonl"
EDITS = ".outcome_edit_progress.json"
GRIPPER = "observation.state.gripper_position"
# Marker uses the original helper defaults. Nut overrides both thresholds.
PARAMS = {"marker": (0.5, 0.3), "nut": (0.6, 0.05)}
PINS = json.loads(Path(__file__).with_name("sources.json").read_text())


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Source hash mismatch")
    return data


def read_sources(cache, fetch):
    sources = dict(PINS)
    for rel, (digest, _) in CODE.items():
        sources[rel] = (UPSTREAM + rel, digest)

    def read(name):
        url, digest = sources[name]
        path = cache / name
        if not path.is_file() and fetch:
            with urlopen(url, timeout=90) as response:
                raw = checked(response.read(), digest)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return name, checked(path.read_bytes(), digest)

    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(read, sources))


def helpers(files):
    """Run only the named upstream functions after checking the pinned file bytes."""
    import pandas as pd

    env = dict(
        Any=Any, pd=pd, copy=copy, DEFAULT_OUTCOME_OVERRIDES=EDITS,
        OUTCOME_SET=frozenset(("success", "timeout", "failure")),
    )
    for rel, (digest, names) in CODE.items():
        tree = ast.parse(checked(files[rel], digest))
        functions = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        if {f.name for f in functions} != names:
            raise ValueError(f"Missing upstream function in {rel}")
        module = ast.Module(body=functions, type_ignores=[])
        exec(compile(module, rel, "exec"), env)
    return env["canonicalize_results_payload"], env["derive_gripper_events"]


def verify_task(task, files, saved, canonicalize, derive):
    import io
    import pandas as pd

    results, _ = canonicalize(
        json.loads(files[f"{task}/results.json"]),
        outcome_edit_record=json.loads(files[f"{task}/{EDITS}"]),
    )
    source = {int(r["episode_index"]): r for r in results["rollouts"]}
    links = [json.loads(line) for line in files[f"{task}/{MANIFEST}"].splitlines()]
    frames = pd.concat([
        pd.read_parquet(io.BytesIO(blob), columns=[
            "episode_index", "frame_index", GRIPPER, "is_valid", "done"
        ])
        for name, blob in files.items() if name.startswith(f"{task}/data/")
    ])
    columns = ["frame_index", GRIPPER, "is_valid", "done"]
    parents = pd.concat([
        pd.read_parquet(io.BytesIO(blob), columns=["episode_index", *columns])
        for name, blob in files.items() if name.startswith(f"{task}/parent/data/")
    ]).groupby("episode_index")
    groups = frames.groupby("episode_index")
    if (len(links) != 50 or set(groups.groups) != set(range(50))
            or {link["episode_index"] for link in links} != set(range(50))):
        raise ValueError(f"Incomplete split for {task}")
    for link in links:
        i = link["episode_index"]
        j = link["source_episode_index"]
        meta = source[j]
        rows = groups.get_group(i).sort_values("frame_index")
        original = parents.get_group(j).sort_values("frame_index")
        if not rows[columns].reset_index(drop=True).equals(original[columns].reset_index(drop=True)):
            raise ValueError(f"Source and export disagree at {task} {i}")
        if (rows.frame_index.tolist() != list(range(len(rows)))
                or meta["outcome"] != link["source_result_outcome"]
                or meta["policy_id"] != link["source_policy_id"]):
            raise ValueError(f"Misaligned {task} episode {i}")
        ends = endpoints(rows.done.tolist(), rows.is_valid.tolist(), meta["num_steps"])
        boundary = ends["first_done_inclusive_count"] or ends["valid_steps"]
        if boundary != meta["num_steps"]:
            raise ValueError(f"Source and recorded task stops disagree at {task} {i}")

        def reopened(length):
            grip = rows[GRIPPER].iloc[:length].reset_index(drop=True)
            return int(derive(grip, 0.2, 15, *PARAMS[task])["gripper_reopened_at_end"])

        observed = dict(
            source=j, outcome=meta["outcome"], policy_steps=meta["num_steps"],
            valid_steps=ends["valid_steps"], stored_steps=len(rows),
            policy_flag=reopened(meta["num_steps"]), valid_flag=reopened(ends["valid_steps"]),
        )
        for name, value in observed.items():
            if str(value) != saved[task, i][name]:
                raise ValueError(f"Mismatch at {task} {i} for {name}")
    print(f"{task} verified {len(links)} attempts across {len(frames)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Directory for a local copy of public data")
    parser.add_argument("--fetch", action="store_true", help="Download missing inputs")
    args = parser.parse_args()
    saved = {(r["task"], int(r["split"])): r for r in load()}
    files = read_sources(args.cache, args.fetch)
    canonicalize, derive = helpers(files)
    for task in TASKS:
        verify_task(task, files, saved, canonicalize, derive)


if __name__ == "__main__":
    main()
