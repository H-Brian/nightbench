"""Stage pinned public inputs, plain HTTPS, no credentials. Uses only the standard library."""

if not __debug__:
    raise SystemExit(
        "Run with Python assertions enabled. Remove -O and unset PYTHONOPTIMIZE."
    )
import sys, hashlib, json, zipfile, shutil, urllib.request
from pathlib import Path

M = json.load(open(Path(__file__).resolve().with_name("manifest.json")))


def fetch(url, path, digest):
    p = Path(path)
    p.parent.mkdir(exist_ok=True)
    if not p.is_file():
        print("Fetching", url, flush=True)
        partial = p.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=180) as r, partial.open("wb") as w:
            shutil.copyfileobj(r, w)
        with partial.open("rb") as r:
            observed = hashlib.file_digest(r, "sha256").hexdigest()
        if observed != digest:
            raise ValueError("Unexpected file digest for " + str(p))
        partial.replace(p)
    with p.open("rb") as r:
        assert hashlib.file_digest(r, "sha256").hexdigest() == digest, p


def sources():
    fetch(
        "https://codeload.github.com/noryve-03/final_project/zip/" + M["source"],
        "source.zip",
        M["archive_sha256"],
    )
    prefix = "final_project-" + M["source"] + "/"
    with zipfile.ZipFile("source.zip") as archive:
        for name in archive.namelist():
            if not name.startswith(prefix) or name.endswith("/"):
                continue
            relative = name[len(prefix) :]
            if not relative.startswith(
                ("src/", "results/xarm_combo/", "results/xarm_push/")
            ):
                continue
            if ".." in Path(relative).parts:
                raise ValueError(name)
            dest = Path("orig") / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            b = archive.read(name)
            if dest.is_file():
                assert dest.read_bytes() == b, dest
            else:
                dest.write_bytes(b)


def main():
    sources()
    if "--archive-only" in sys.argv:
        return
    for repo, revision in M["repos"].items():
        url = (
            f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/data/chunk-000"
        )
        with urllib.request.urlopen(url, timeout=120) as r:
            files = sorted(
                (t["path"], t["lfs"]["oid"])
                for t in json.load(r)
                if t["path"].endswith(".parquet")
            )
        assert [h for _, h in files] == M["sha256"], repo
        print("Reference digests verified", repo, revision)
        for i, (rel, h) in enumerate(files):
            # Both input directories have identical SHA-256 lists. Cache one copy.
            fetch(
                f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{rel}",
                f"raw/pre_file-{i:03}.parquet",
                h,
            )
    fetch(
        "https://huggingface.co/"
        + M["model"]
        + "/resolve/"
        + M["model_ref"]
        + "/model.safetensors",
        "weights/model.safetensors",
        M["model_sha256"],
    )


if __name__ == "__main__":
    main()
