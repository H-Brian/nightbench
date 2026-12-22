"""Build a small *template leakage* stress test from public Guardian RLBench-Fail.
Run: python guardian.py --out guardian.jsonl. Uses Python 3.10+, standard library.
No robot actions, images or checkpoint downloads. Keep data locally.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

REPO = "paulpacaud/rlbenchfail_test_dataset"
SHA = "2a07643ffdcd9b6ac694f866fe6fb59814fca51b"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{SHA}/metadata_execution.jsonl"
DIGEST = "3d2de49eb11d39abe3eab3238139e50e587cd80aaf1852a9613f262552438bc0"


def rows(blob):
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("unexpected Guardian version")
    seen = set()
    for idx, line in enumerate(blob.splitlines()):
        r = json.loads(line)
        if r["execution_reward"] != 0:
            continue
        label = r["failure_reason"]
        assert label == r["failure_mode"] and label
        if not r["start_caption"] or not r["end_caption"]:
            raise ValueError("missing caption")
        text = (
            "Before: "
            + r["start_caption"].strip()
            + " After: "
            + r["end_caption"].strip()
        )
        key = " ".join(text.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        # Explicit perturbation names are a shortcut. These substitutions do not
        # remove all simulator template cues. Collisions after masking are expected.
        masked = re.sub(
            r"\b(?:rotation|translation) error",
            "positioning error",
            text,
            flags=re.IGNORECASE,
        )
        masked = re.sub(r"\bhas slipped\b", "moved", masked, flags=re.IGNORECASE)
        yield dict(
            id=f"guardian-{idx}",
            task=r["taskvar"],
            group=r["taskvar"],
            label=label,
            text=text,
            masked=masked,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path)
    ap.add_argument("--out", default=Path("guardian.jsonl"), type=Path)
    args = ap.parse_args()
    blob = args.source.read_bytes() if args.source else urlopen(URL, timeout=120).read()
    items = list(rows(blob))
    args.out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items),
        encoding="utf-8",
    )
    print(len(items), Counter(r["label"] for r in items))


if __name__ == "__main__":
    main()
