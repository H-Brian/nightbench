"""Count whole motion sequences, retaining every occurrence for review."""

import csv
from collections import defaultdict
from pathlib import Path

from .mix_data import load_source
from .mix_hub import resolve


def _differences(group, schemas):
    """Separate changed values from unavailable evidence."""
    variants, unavailable = {}, []
    fields = ("fps", "state_names", "action_names", "cameras")
    keys = sorted({key for item in group for key in item["annotations"]})
    for key in (*fields, *keys):
        # Report which copies agree, without publishing label text or digests.
        ids = {}
        codes = []
        for item in group:
            values = schemas[item["source"]] if key in fields else item["annotations"]
            value = values.get(key)
            if isinstance(value, list):
                value = tuple(value)
            codes.append(None if value is None else ids.setdefault(value, len(ids) + 1))
        if None in codes:
            unavailable.append(key)
        if len(ids) > 1:
            variants[key] = codes
    return variants, unavailable


def mix(train, evaluation=(), *, sampling="episode", csv_path=None):
    """Compare sources in input order, using source-local episode IDs."""
    if not train or len(train) + len(evaluation) < 2:
        raise ValueError(
            "Provide two training sources or a training and evaluation source"
        )
    if sampling not in ("episode", "frame"):
        raise ValueError("Sampling must be episode or frame")

    sources, schemas, rows = [], {}, []
    groups = defaultdict(list)
    seen = set()
    for role, inputs in (("train", train), ("evaluation", evaluation)):
        for index, spec in enumerate(inputs, 1):
            name = f"{role}_{index}"
            root, revision = resolve(str(spec))
            schema, episodes = load_source(root)
            schemas[name] = schema
            source = {
                "source": name,
                "role": role,
                "episodes": len(episodes),
                "frames": sum(e["frames"] for e in episodes.values()),
                "fps": schema["fps"],
                "state_width": schema["state_width"],
                "action_width": schema["action_width"],
                "cameras": schema["cameras"],
                "annotation_fields": sorted(
                    {k for e in episodes.values() for k in e["annotations"]}
                ),
                "excluded_episode_ids": [],
            }
            if revision:
                source["hub"] = revision
            additions = []
            for episode, entry in sorted(episodes.items()):
                digest = entry["motion"]
                row = dict(entry, source=name, role=role, episode=episode)
                rows.append(row)
                if entry["constant"]:
                    source["excluded_episode_ids"].append(episode)
                    continue
                groups[digest].append(row)
                if role == "train" and digest not in seen:
                    seen.add(digest)
                    additions.append(episode)
            if role == "train":
                source.update(new_motions=len(additions), new_episode_ids=additions)
            else:
                source["exposed_episode_ids"] = [
                    i
                    for i, e in sorted(episodes.items())
                    if not e["constant"] and e["motion"] in seen
                ]
            sources.append(source)

    weights, repeats, exposed = {}, set(), set()
    matches = []
    for digest, group in groups.items():
        training = [r for r in group if r["role"] == "train"]
        testing = len(group) - len(training)
        if training:
            weights[digest] = len(training)
        if len(training) > 1:
            repeats.add(digest)
        if testing and training:
            exposed.add(digest)
        if len(group) > 1:
            changed, missing = _differences(group, schemas)
            matches.append(
                {
                    "motion": digest,
                    "frames": group[0]["frames"],
                    "training_count": len(training),
                    "evaluation_count": testing,
                    "crosses_split": bool(testing and training),
                    "differences": list(changed),
                    "variants": changed,
                    "unavailable_in_some": missing,
                    "occurrences": [
                        {"source": r["source"], "episode": r["episode"]} for r in group
                    ],
                }
            )

    # The first probability includes every training entry, even excluded clips.
    # The reference gives each eligible distinct motion a single occurrence.
    def units(row):
        return 1 if sampling == "episode" else row["frames"]

    train_rows = [r for r in rows if r["role"] == "train"]
    total = sum(map(units, train_rows))
    distinct = sum(units(groups[k][0]) for k in weights)
    repeat_units = sum(units(groups[k][0]) for k in repeats)
    report = {
        "sampling": sampling,
        "training": {
            "episodes": len(train_rows),
            "excluded_episodes": len(train_rows) - sum(weights.values()),
            "distinct_motions": len(weights),
            "repeat_entries": sum(weights.values()) - len(weights),
            "repeated_motions": len(repeats),
            "repeated_draw_share": sum(
                weights[k] * units(groups[k][0]) for k in repeats
            )
            / total,
            "repeated_share_if_unique": repeat_units / distinct if distinct else None,
        },
        "evaluation": {
            "episodes": len(rows) - len(train_rows),
            "excluded_episodes": sum(
                r["constant"] for r in rows if r["role"] == "evaluation"
            ),
            "exposed_episodes": sum(
                len(s.get("exposed_episode_ids", [])) for s in sources
            ),
            "exposed_motions": len(exposed),
        },
        "sources": sources,
        "matches": matches,
        "scope": (
            "Exact whole state/action arrays only. Single-frame clips and clips with "
            "constant state or action are excluded. Camera names describe available views. "
            "No pixels, partial overlaps or recording independence were checked."
        ),
    }
    if csv_path is not None:
        _export(csv_path, rows, groups, weights, exposed)
    return report


def _export(path, rows, groups, counts, exposed):
    """Write one row per source episode and never replace an existing file."""
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        output = csv.writer(stream)
        output.writerow(
            [
                "source",
                "episode",
                "frames",
                "motion",
                "training_count",
                "evaluation_count",
                "review",
            ]
        )
        for row in rows:
            digest = row["motion"]
            training = counts.get(digest, 0)
            group = groups.get(digest, [])
            if row["constant"]:
                tag = "excluded_constant"
            elif digest in exposed:
                tag = "split_overlap"
            elif row["role"] == "evaluation":
                tag = "evaluation_repeat" if len(group) > 1 else "evaluation"
            else:
                tag = "first" if group[0] is row else "repeat"
            output.writerow(
                [
                    row["source"],
                    row["episode"],
                    row["frames"],
                    digest,
                    training,
                    len(group) - training,
                    tag,
                ]
            )


def describe(report):
    """Compact terminal view of a full JSON report."""
    t, e = report["training"], report["evaluation"]
    lines = [
        (
            f"Training: {t['episodes']} entries, {t['distinct_motions']} distinct motions, "
            f"{t['repeat_entries']} extra copies, {t['excluded_episodes']} excluded."
        ),
    ]
    if t["repeated_share_if_unique"] is not None:
        lines.append(
            f"Repeated motions receive {t['repeated_draw_share']:.2%} of {report['sampling']} draws "
            f"({t['repeated_share_if_unique']:.2%} with one copy per eligible motion)."
        )
    for s in report["sources"]:
        if s["role"] == "train":
            lines.append(
                f"{s['source']}: {s['new_motions']} new motions in {s['episodes']} entries."
            )
        else:
            lines.append(
                f"{s['source']}: {len(s['exposed_episode_ids'])} of {s['episodes']} entries match training."
            )
    if e["excluded_episodes"]:
        lines.append(f"Excluded evaluation entries: {e['excluded_episodes']}.")
    changed = sorted({k for m in report["matches"] for k in m["differences"]})
    if changed:
        lines.append("Review differences in " + ", ".join(changed) + ".")
    return "\n".join([*lines, report["scope"]])
