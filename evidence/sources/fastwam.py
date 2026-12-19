"""Inspect processor packages without loading policy weights or executing downloaded code."""
import argparse
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--fetch", action="store_true", help="Read and verify the nine upstream files")
parser.add_argument("--cache", type=Path, default=Path("inputs"))
args = parser.parse_args()
manifest = json.loads(Path("downloads.json").read_text())
target = Path("settings.json")


def fetch(item):
    path = args.cache / item["local"]
    if not path.exists():
        with urllib.request.urlopen(item["url"], timeout=60) as response:
            buf = response.read(80000)
        assert len(buf) < 80000 and hashlib.sha256(buf).hexdigest() == item["sha256"]
        path.write_bytes(buf)
    buf = path.read_bytes()
    assert hashlib.sha256(buf).hexdigest() == item["sha256"]
    return buf


def inspect(items):
    by_name = {item["url"].split("/")[-1]: fetch(item) for item in items}
    config = json.loads(by_name["config.json"])
    steps = json.loads(by_name["policy_preprocessor.json"])["steps"]
    norm, = [s for s in steps if s["registry_name"] == "normalizer_processor"]
    nc = norm["config"]
    mode = nc["norm_map"]["VISUAL"]
    assert mode == config["normalization_mapping"]["VISUAL"]
    raw = by_name[norm["state_file"]]
    end = 8 + struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:end])
    stats = {}
    for name, data in head.items():
        if name.startswith("observation.images."):
            assert data["dtype"] == "F32"
            a, b = data["data_offsets"]
            stats[name] = list(struct.iter_unpack("<f", raw[end+a:end+b]))
            stats[name] = [t[0] for t in stats[name]]
    return dict(source=items[0]["url"].rsplit("/resolve/", 1)[0],
                revision=items[0]["url"].split("/")[-2], mode=mode,
                epsilon=nc["eps"], image_stats=stats, tokenizer=config["tokenizer_model_id"])


if args.fetch:
    args.cache.mkdir(exist_ok=True)
    rows = [inspect(manifest[i:i+3]) for i in range(0, 9, 3)]
    if not target.exists():
        target.write_text(json.dumps(rows, indent=2) + "\n")
    assert rows == json.loads(target.read_text())

rows = json.loads(target.read_text())
assert len(rows) == 3
for row in rows:
    stats = row["image_stats"]
    assert row["mode"] in ("MEAN_STD", "IDENTITY")
    if stats:
        assert len(stats) == 4 and all(set(s) == {0.5} for s in stats.values())
    values = []
    for pixel in [0, .5, 1]:
        y = pixel
        if row["mode"] == "MEAN_STD" and stats:
            y = (pixel - .5) / (.5 + row["epsilon"])
        values.append(round(2*y - 1, 5))
    print(row["revision"][:8], row["mode"], len(stats), values)
    assert values == ([-3, -1, 1] if row["revision"].startswith("a784645f") else [-1, 0, 1])
