"""Independent exposure oracle. One forward chunk per row, without train-time sampling."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path

PINS = {
    "rl": (
        "TakuyaHiraoka/so101_pick_diverse_objects_rl_round1",
        "1b8ae961e180e288d8e2e043b4026477f613bc85",
        "5b8882ffb9e6fda6011e6abfa656bbd53314e450b4109dc2398bf0d654e4578e",
    ),
    "hil": (
        "TakuyaHiraoka/so101_pick_diverse_objects_hil_round1",
        "9c6638fd71027d26b98524134436d7443030c48d",
        "5ef8749d5c3e4ff4f49a22f1dbf3c1564f51d420d674f0e32ce94d2b0734f599",
    ),
}


def fingerprint(root, files):
    """SHA-256 of relative path, space, file SHA-256, newline for info then sorted shards."""
    return sha256(
        "".join(
            f"{f.relative_to(root).as_posix()} {sha256(f.read_bytes()).hexdigest()}\n" for f in files
        ).encode()
    ).hexdigest()


def traces(root, key):
    import pyarrow.parquet as pq

    info = root / "meta/info.json"
    files = sorted((root / "data").rglob("*.parquet"))
    if fingerprint(root, [info, *files]) != PINS[key][2]:
        raise ValueError(f"Unexpected metadata or shards for {key}")
    meta = json.loads(info.read_text())
    cols = ["index", "episode_index", "frame_index", "is_intervention", "task_index"]
    if key == "rl":
        cols += ["next.reward", "next.done"]
    rows = pq.read_table(files, columns=cols).to_pydict()
    if len(rows["index"]) != meta["total_frames"] or meta["fps"] != 30:
        raise ValueError("Unexpected count or rate")
    sessions, task, outcome = defaultdict(list), {}, {}
    for j, (i, ep, f, flag, label, *result) in enumerate(zip(*(rows[k] for k in cols))):
        if i != j or f != len(sessions[ep]) or task.setdefault(ep, label) != label:
            raise ValueError("Unexpected row order or task")
        if flag not in (0, 1):
            raise ValueError("Unknown control")
        sessions[ep].append(int(flag))
        if key == "rl":
            reward, done = result
            if ep in outcome or reward not in (0, 1) or done not in (0, 1) or reward > done:
                raise ValueError("Unexpected terminal data")
            if done:
                outcome[ep] = int(reward)
    if sorted(sessions) != list(range(meta["total_episodes"])):
        raise ValueError("Unexpected episodes")
    metadata = dict(episodes=len(sessions), rows=len(rows["index"]), tasks=len(set(task.values())))
    if key == "rl":
        if set(outcome) != set(sessions):
            raise ValueError("Missing outcome")
        metadata["by_task"] = {
            str(label): dict(
                attempts=sum(t == label for t in task.values()),
                successes=sum(outcome[i] for i, t in task.items() if t == label),
            )
            for label in sorted(set(task.values()))
        }
        sessions = {i: v for i, v in sessions.items() if outcome[i]}
        metadata["assisted_success_ids"] = [i for i, v in sessions.items() if any(v)]
    metadata["included_episodes"] = len(sessions)
    return list(sessions.values()), metadata


def count(sessions, width):
    """All offsets [0,width), stopping at episode end. Count each six-vector once per use."""
    if type(width) is not int or width < 1:
        raise ValueError("Expected positive integer width")
    counts = Counter()
    for bits in sessions:
        if not bits or any(b not in (0, 1) for b in bits):
            raise ValueError("Incomplete control trace")
        n = len(bits)
        prefix = list(accumulate(bits, initial=0))
        covered, last_policy = 0, -width
        for j, b in enumerate(bits):
            end = min(j + width, n)
            length = end - j
            h = prefix[end] - prefix[j]
            counts["starts"] += 1
            counts["distinct_human_commands"] += b
            counts["padded_slots"] += width - length
            counts["padding_with_human_tail_if_clamped"] += (width - length) * bits[-1]
            counts["valid_slots"] += length
            counts["human_slots"] += h
            counts["mixed_starts"] += 0 < h < length
            if not b:
                counts["policy_starts"] += 1
                counts["policy_start_valid_slots"] += length
                counts["policy_start_human_slots"] += h
                counts["policy_starts_with_help"] += int(h > 0)
                counts["both_ends_policy_with_help"] += int(h > 0 and not bits[end - 1])
                counts["hidden_human_slots_between_unmarked_ends"] += h * (1 - bits[end - 1])
                last_policy = j
            counts["distinct_human_from_policy_starts"] += int(b and (j - last_policy < width))
            if not h:
                counts["unmarked_starts"] += 1
                counts["unmarked_valid_slots"] += length
                covered = end
            counts["distinct_commands_in_unmarked_windows"] += int(j < covered)
    for key in (
        "policy_starts",
        "policy_start_valid_slots",
        "policy_start_human_slots",
        "policy_starts_with_help",
        "both_ends_policy_with_help",
        "hidden_human_slots_between_unmarked_ends",
        "unmarked_starts",
        "unmarked_valid_slots",
    ):
        counts.setdefault(key, 0)
    return dict(counts)


def main(root, key):
    ss, info = traces(root, key)
    return dict(
        source=PINS[key][0],
        revision=PINS[key][1],
        **info,
        horizons={str(w): count(ss, w) for w in (30, 100)},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, help="contains rl/ and/or hil/ pinned data")
    cli.add_argument("sets", nargs="*", default=["rl", "hil"])
    args = cli.parse_args()
    print(json.dumps({k: main(args.cache / k, k) for k in args.sets}, indent=2))
