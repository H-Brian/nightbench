"""Stock trim and merge with historical source-only overlays. Read only from the input."""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

from build import capture, module_digests, read, tools

HERE = Path(__file__).parent


def validate(d):
    for name, (n, h) in json.loads((HERE / "input.json").read_text())["files"].items():
        p = d / name
        with p.open("rb") as f:
            assert (
                p.stat().st_size == n
                and hashlib.file_digest(f, "sha256").hexdigest() == h
            )


def check(label):
    if label == "release":
        assert version("lerobot") == "0.7.1"
        return
    pin = json.loads((HERE / "sources.json").read_text())["snapshots"][label]
    for k, h in module_digests().items():
        assert pin["file_sha256"]["src/lerobot/datasets/" + k] == h


def attempt(fn):
    try:
        fn()
    except Exception as e:
        return dict(
            error=type(e).__name__,
            errno=getattr(e, "errno", None),
            duration_assert="length mismatch" in str(e),
            reason=str(e)[:110]
            if isinstance(e, AssertionError) and str(e).startswith("Episode ")
            else "",
        )
    return dict(built=True)


def trim(src, keep, dest):
    count = json.loads((src / "meta/info.json").read_text())["total_episodes"]
    return attempt(
        lambda: tools.delete_episodes(
            read(src),
            sorted(set(range(count)) - set(keep)),
            output_dir=dest,
            repo_id="local/" + dest.name,
        )
    )


def run(work, label):
    validate(work / "raw")
    check(label)
    out = work / label
    out.mkdir()
    meta = dict(files=module_digests(), edits={}, merges={})
    edits = meta["edits"]
    if label == "release":
        capture(out / "a", [0], lengths=[24])
        capture(out / "two", [32, 64], lengths=[24, 400])
        capture(out / "c", [64], lengths=[400])
        edits["b"] = trim(out / "two", [1], out / "b")
        for k, v in dict(
            rb=range(1, 12),
            rc=[0],
            unrelated=range(1, 50),
            special=[17],
            next=[18],
            exclude=[i for i in range(50) if i not in [17, 35, 41]],
        ).items():
            edits[k] = trim(work / "raw", v, out / k)
    if label == "fix5461":
        edits["ra"] = trim(work / "raw", [0], out / "ra")
    if label == "release" or label == "fix5461":
        print(edits, flush=True)
    if label != "release":
        edits["special"] = trim(work / "raw", [17], out / "special")
        edits["fresh"] = trim(work / "release/two", [1], out / "fresh")
    with (out / "edits.json").open("x") as f:
        json.dump(edits, f)
    validate(work / "raw")
    return meta


def joins(work, label):
    check(label)
    out = work / label
    meta = dict(
        files=module_digests(),
        edits=json.loads((out / "edits.json").read_text()),
        merges={},
    )
    release = work / "release"
    cases = {
        "synthetic": (release / "a", release / "b"),
        "recorded": (work / "fix5461/ra", release / "rb"),
    }
    if label == "release":
        cases.update(
            clean=(release / "a", release / "c"), same=(release / "rc", release / "rb")
        )
    else:
        cases["new"] = (release / "a", out / "fresh")
    for tag, (a, b) in cases.items():
        for reverse in [False, True]:
            for split in (
                [False, True]
                if label == "release" and tag in ["synthetic", "recorded"]
                else [False]
            ):
                name = (
                    tag + ("_reverse" if reverse else "") + ("_split" if split else "")
                )
                dirs = [b, a] if reverse else [a, b]
                assert all((d / "meta/info.json").is_file() for d in dirs)
                sets = [read(d) for d in dirs]
                r = attempt(
                    lambda: tools.merge_datasets(
                        sets,
                        "local/" + name,
                        output_dir=out / name,
                        concatenate_videos=not split,
                    )
                )
                r.update(
                    inputs=[str(d.relative_to(work)) for d in dirs],
                    lengths=list(map(len, sets)),
                )
                meta["merges"][name] = r
                print(label, name, r, flush=True)
    return meta


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    work = Path(sys.argv[1]).resolve()
    label = sys.argv[2]
    if sys.argv[3] == "create":
        run(work, label)
    else:
        m = joins(work, label)
        with open(sys.argv[3], "x") as f:
            json.dump(m, f, indent=2)
