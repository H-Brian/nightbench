"""Verify the two original outcome changes against the archived release and camera manifest."""

import concurrent.futures
import csv
import hashlib
import io
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
old = "34884db788e058cf3ef6430c948b071ac2b5d305"
corrected = "bad1c8ea363789f5f55f9098e775f7361a0f019f"
spec = json.loads((HERE / "bowls-source.json").read_text())
ds = spec["id"]
folder = HERE / "cache" / "historical"


def load(rev):
    link = f"https://huggingface.co/datasets/{ds}/resolve/{rev}/meta/rollout_labels.csv"
    tree = f"https://huggingface.co/api/datasets/{ds}/tree/{rev}/videos/observation.images.front_top_camera/chunk-000"
    folder.mkdir(exist_ok=True, parents=True)

    def read(url, ext):
        target = folder / (rev + ext)
        if not target.exists():
            with urllib.request.urlopen(url, timeout=60) as f:
                data = f.read()
            target.write_bytes(data)
        return target.read_bytes()

    content = read(link, ".csv")
    items = {
        x["path"]: x["lfs"]["oid"]
        for x in json.loads(read(tree, ".json"))
        if x["path"].endswith(".mp4")
    }
    assert len(items) == 7
    assert items == {
        r["path"]: r["sha256"] for r in spec["files"] if r["path"] in items
    }
    labels = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    assert len(labels) == 69
    return labels, dict(
        revision=rev,
        labels_url=link,
        sha256=hashlib.sha256(content).hexdigest(),
        media_manifest=tree,
        front_video_lfs_matches=len(items),
    )


def main():
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        (a, sa), (b, sb), (c, sc) = pool.map(load, [old, corrected, spec["revision"]])
    assert b == c
    last = (folder / (spec["revision"] + ".csv")).read_bytes()
    assert hashlib.sha1(f"blob {len(last)}\0".encode() + last).hexdigest() == next(
        x["git"] for x in spec["files"] if x["path"].endswith("rollout_labels.csv")
    )
    changes = []
    for i, (x, y) in enumerate(zip(a, c, strict=True)):
        assert int(x["episode_index"]) == int(y["episode_index"]) == i
        assert all(x[k] == y[k] for k in ("length", "session", "policy", "reset_start"))
        if x["outcome"] != y["outcome"]:
            changes.append([i, x["outcome"], y["outcome"]])
    assert changes == [[29, "success", "failure"], [30, "success", "failure"]]
    result = {"sources": [sa, sb, sc], "changes": changes}
    dest = HERE / "results" / "history.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == result
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(result, indent=1) + "\n")
    print(changes)


if __name__ == "__main__":
    main()
