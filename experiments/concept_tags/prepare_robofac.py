"""Download only pinned RoboFAC test annotations, emit one row per paired attempt.

Run python prepare_robofac.py --cache CACHE --out records.jsonl
Output includes third-party explanations and is for local analysis. No model or video required.
"""

import argparse
import hashlib
import json
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "d18353ab36db82ff888ebc9e8485c9fa77e1b25b"
BASE = f"https://huggingface.co/datasets/MINT-SJTU/RoboFAC-dataset/resolve/{REV}/"
LABELS = (
    "position deviation",
    "grasping error",
    "orientation deviation",
    "wrong target object",
    "step omission",
    "timing error",
)
MASK = re.compile(r"\b(?:" + "|".join(LABELS) + r")s?\b", flags=re.IGNORECASE)


def read(path, cache, digests):
    dest = cache / path
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(BASE + path, timeout=75) as r:
                    body = r.read()
                break
            except OSError:
                if attempt >= 2:
                    raise
                time.sleep(attempt + 1)
        if hashlib.sha256(body).hexdigest() != digests[path]:
            raise ValueError(f"Download changed: {path}")
        dest.write_bytes(body)
    raw = dest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digests[path]:
        raise ValueError(f"Unexpected bytes: {path}")
    return json.loads(raw)


def answer(qa):
    assert len(qa) == 2 and qa[1]["from"] == "assistant"
    return qa[1]["value"].strip()


def prepare(cache, out, domains=("realworld", "sim")):
    digests = json.loads(Path(__file__).with_name("robofac_sha256.json").read_text())
    paths = [
        (domain, f"test_qa_{domain}/annos_per_video_split{i}.json")
        for domain in domains
        for i in range({"realworld": 7, "sim": 40}[domain])
    ]
    rows = {}
    counts = Counter()
    seen_ids = set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (domain, path), data in zip(
            paths, pool.map(lambda dp: read(dp[1], cache, digests), paths)
        ):
            for uid, record in data.items():
                assert uid not in seen_ids
                seen_ids.add(uid)
                counts[domain, "seen"] += 1
                qa = record["annos"]
                if not all(
                    k in qa for k in ("Failure identification", "Failure explanation")
                ):
                    continue
                counts[domain, "paired"] += 1
                video = record["video"]
                group = domain + "/" + re.sub(r"observation\.images\.[^/]+/", "", video)
                label = answer(qa["Failure identification"]).lower().rstrip(".")
                text = answer(qa["Failure explanation"])
                assert label in LABELS, label
                assert text
                row = dict(
                    id=uid,
                    group=group,
                    domain=domain,
                    task=record["task"],
                    label=label,
                    text=text,
                    video=video,
                    text_masked=MASK.sub("[MASK]", text),
                    literal=bool(
                        re.search(
                            r"\b" + re.escape(label) + r"s?\b", text, re.IGNORECASE
                        )
                    ),
                )
                if group in rows:
                    assert domain == "realworld" and all(
                        rows[group][k] == row[k] for k in ["text", "label", "task"]
                    )
                    if video > rows[group]["video"]:
                        continue
                rows[group] = row
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(
        json.dumps(r, ensure_ascii=False) + "\n" for _, r in sorted(rows.items())
    )
    out.write_bytes(raw.encode())
    print(dict(counts), len(rows), "rows", hashlib.sha256(raw.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("robofac_source"))
    parser.add_argument("--out", type=Path, default=Path("records.jsonl"))
    parser.add_argument(
        "--domain", choices=["sim", "realworld", "both"], default="both"
    )
    args = parser.parse_args()
    prepare(
        args.cache,
        args.out,
        (args.domain,) if args.domain != "both" else ("realworld", "sim"),
    )
