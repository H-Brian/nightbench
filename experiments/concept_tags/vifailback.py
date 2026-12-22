"""Text-only audit of ViFailback's benchmark annotations. Python 3.10+, stdlib.

Source: https://huggingface.co/datasets/sii-rhos-ai/ViFailback-Dataset
Authors' paper: https://arxiv.org/abs/2512.02787. No media downloads.
Run python vifailback.py to create a local JSONL. Do not publish that text file.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

REVISION = "21df46c2585c52e5a62df5f4b946bae6cbc6fed7"
URL = (
    "https://huggingface.co/datasets/sii-rhos-ai/ViFailback-Dataset/resolve/"
    + REVISION
    + "/VQA/ViFailback_VQA_benchmark.json"
)
SHA256 = "211c7047577ee4327d232727bd92fddc6456383ed3751b4b940267b0a1058218"
CUES = re.compile(r"\b(?:6[\s-]?d(?:of)?|poses?|states?|planning)\b", re.IGNORECASE)


def norm(text):
    return " ".join(text.casefold().replace("’", "'").split())


def mask(text):
    # Apply one rule to all classes. Strip the stock diagnostic conclusion
    # and occurrences of directly naming the class. This still leaves synonyms.
    text = re.split(r"\bThis indicates\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    return " ".join(CUES.sub("", text).split())


def audit(rows, field):
    classes = defaultdict(set)
    count = Counter()
    for r in rows:
        key = norm(r[field])
        classes[key].add(r["label"])
        count[key] += 1
    conflict = [k for k, c in classes.items() if len(c) > 1]
    return dict(
        rows=len(rows),
        distinct=len(count),
        repeated_keys=sum(n > 1 for n in count.values()),
        mixed_keys=len(conflict),
        mixed_rows=sum(count[k] for k in conflict),
    )


def dedup(rows, field):
    labels = defaultdict(set)
    first = {}
    for r in rows:
        key = norm(r[field])
        labels[key].add(r["label"])
        first.setdefault(key, r)
    return [v for k, v in first.items() if len(labels[k]) == 1]


def prepare(raw):
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Pinned ViFailback file changed")
    data = json.loads(raw)
    pairs = defaultdict(dict)
    for row in data:
        tag = row["tag"]
        if tag not in ("failure_type", "high_level_reason"):
            continue
        key = tuple(row["images"])
        if not key or tag in pairs[key]:
            raise ValueError("ambiguous or missing image list")
        messages = row["messages"]
        assert len(messages) == 2 and messages[1]["role"] == "assistant"
        pairs[key][tag] = messages[1]["content"].strip()
    items = []
    for imgs, pair in pairs.items():
        if len(pair) != 2:
            continue
        folder = imgs[0].rsplit("/", 1)[0]
        assert all(x.rsplit("/", 1)[0] == folder for x in imgs)
        task = folder.split("/")[1]
        group = re.sub(r"_ep\d+$", "", task)
        text = pair["high_level_reason"]
        label = pair["failure_type"]
        assert text and label
        items.append(
            dict(
                id=hashlib.sha256(folder.encode()).hexdigest()[:16],
                task=task,
                group=group,
                label=label,
                text=text,
                masked=mask(text),
            )
        )
    assert len(set(r["id"] for r in items)) == len(items)
    info = dict(
        qa_rows=len(data),
        type_rows=sum("failure_type" in p for p in pairs.values()),
        reason_rows=sum("high_level_reason" in p for p in pairs.values()),
        paired_labels=dict(Counter(r["label"] for r in items)),
        before=audit(items, "text"),
        after=audit(items, "masked"),
    )
    rows = dedup(items, "text")
    info["unambiguous_unique"] = len(rows)
    rows = [r for r in rows if r["label"] != "human intervention"]
    info["masked_eligible"] = audit(rows, "masked")
    rows = dedup(rows, "masked")
    info.update(
        labels=dict(Counter(r["label"] for r in rows)),
        tasks=len({r["task"] for r in rows}),
        groups=len({r["group"] for r in rows}),
        final=len(rows),
    )
    return rows, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, default=Path("vifailback.jsonl"))
    a = p.parse_args()
    raw = a.source.read_bytes() if a.source else urlopen(URL, timeout=120).read()
    rows, info = prepare(raw)
    a.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
