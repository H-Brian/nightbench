"""Cross-check the published ACT training configuration against pinned SO-101 rows.

Only authoritative episode IDs are compared. No models, weights or trainers are loaded.
The slot recount assumes one forward window at every start and padding at each episode end.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
POLICY = "TakuyaHiraoka/act_so101_pick_diverse_objects_reinforce"
REV = "c15297abaf2c152e7fd965322b55a6621aaf4858"
CONFIG = f"https://huggingface.co/{POLICY}/resolve/{REV}/train_config.json"
DIGEST = "0bd211c570c760119841393c957dcd30c3b293b626d1b492f33fe1f73f5d1231"


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read_config(raw):
    check(sha256(raw).hexdigest() == DIGEST, "Unexpected published configuration")
    config = json.loads(raw)
    ds, policy = config["dataset"], config["policy"]
    check(
        policy["type"] == "act" and policy["use_vae"] is True, "Expected the published ACT architecture"
    )
    check(policy["chunk_size"] == 100 and not config["use_rabc"], "Unexpected training options")
    return config, ds, policy


def exposure(bits, width):
    """Count *valid* target slots and controller composition, with terminal padding.

    A command in row t appears in min(t+1,width) forward windows. The last real
    command of an episode is counted once per valid query even if the loader
    repeats its values to fill unused slots at the end of a window.
    """
    check(bits and all(x in (0, 1) for x in bits), "Missing or nonbinary flags")
    check(type(width) is int and width >= 1, "Chunk width must be a positive integer")
    valid = sum(min(t + 1, width) for t in range(len(bits)))
    human = sum(min(t + 1, width) for t, flag in enumerate(bits) if flag)
    mixed = only = first_misses = slots_missed = 0
    for start, flag in enumerate(bits):
        active = bits[start : start + width]
        count = sum(active)
        only += count == len(active)
        mixed += 0 < count < len(active)
        if not flag and count:
            first_misses += 1
            slots_missed += count
    return dict(
        starts=len(bits),
        marked_rows=sum(bits),
        valid_slots=valid,
        marked_slots=human,
        padding=len(bits) * width - valid,
        only_human_starts=only,
        mixed_starts=mixed,
        unmarked_starts_including_help=first_misses,
        marked_slots_after_unmarked_start=slots_missed,
    )


def run(root, raw_config):
    import pyarrow.parquet as pq

    config, ds, policy = read_config(raw_config)
    pins = json.loads((HERE / "rl_digests.json").read_text())
    check(ds["repo_id"] == pins["dataset"], "Other dataset")
    paths = sorted(root.glob("data/*/*.parquet"))
    check(
        {str(p.relative_to(root)) for p in paths} == set(pins["sha256"]) - {"meta/info.json"},
        "Wrong files",
    )
    for name, digest in pins["sha256"].items():
        check(sha256((root / name).read_bytes()).hexdigest() == digest, "Mismatched file " + name)
    meta = json.loads((root / "meta/info.json").read_text())
    fields = ["episode_index", "frame_index", "is_intervention", "next.reward", "next.done"]
    rows = pq.read_table(paths, columns=fields).to_pydict()
    grouped = {i: ([], [], []) for i in range(meta["total_episodes"])}
    for ep, frame, mark, reward, done in zip(*(rows[k] for k in fields), strict=True):
        h, r, d = grouped[ep]
        check(frame == len(h), "Unexpected row order")
        check(mark in (0, 1) and reward in (0, 1) and done in (0, 1), "Missing or invalid signal")
        h.append(int(mark))
        r.append(int(reward))
        d.append(int(done))
    check(len(rows["frame_index"]) == meta["total_frames"], "Missing data")
    for h, r, d in grouped.values():
        check(
            h and d[-1] and not any(d[:-1]) and not any(r[:-1]),
            "Expected only terminal outcome markers",
        )
    selected = [ep for ep, (_, rewards, _) in grouped.items() if max(rewards) > 0.5]
    check(ds["episodes"] == selected, "The configured and success-selected episode IDs differ")
    counts = {ep: exposure(grouped[ep][0], policy["chunk_size"]) for ep in selected}
    result = dict(
        model=POLICY,
        model_revision=REV,
        dataset=pins["dataset"],
        dataset_inspected=pins["revision"],
        dataset_revision_in_config=ds.get("revision"),
        config_options={k: config[k] for k in ("batch_size", "steps", "seed", "use_rabc")},
        policy_options={k: policy[k] for k in ("chunk_size", "n_action_steps", "use_vae", "kl_weight")},
        configured_episodes=len(selected),
        all_ids_and_order_match_success_selection=True,
        marked_episodes={str(ep): d for ep, d in counts.items() if d["marked_rows"]},
        counts_if_each_start_used_once={
            k: sum(c[k] for c in counts.values()) for k in counts[selected[0]]
        },
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="RL data directory including data shards and meta/info.json"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--fetch", action="store_true", help="Read only the pinned train_config.json from the Hub"
    )
    group.add_argument("--config", type=Path, help="Existing local copy of train_config.json")
    args = parser.parse_args()
    raw = args.config.read_bytes() if args.config is not None else urlopen(CONFIG, timeout=45).read()
    print(json.dumps(run(args.root, raw), indent=2))
