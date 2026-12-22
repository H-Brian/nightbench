"""Cache a pinned ACT model, data processors and configuration, checking content hashes."""

import argparse, concurrent.futures, hashlib, json, pathlib, shutil, urllib.request

REPO = "TakuyaHiraoka/act_so101_pick_diverse_objects"
REV = "4cbf28905b71f874a9e10123b01099c0e758bfcf"
FILES = [
    "config.json",
    "policy_preprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "model.safetensors",
    "train_config.json",
    "README.md",
]
HERE = pathlib.Path(__file__).resolve().parent


def collect(dest, check=False):
    dest.mkdir(exist_ok=True, parents=True)

    def fetch(n):
        f = dest / n
        if not f.is_file() and not check:
            tmp = f.with_suffix(f.suffix + ".part")
            url = f"https://huggingface.co/{REPO}/resolve/{REV}/{n}"
            with urllib.request.urlopen(url, timeout=120) as x, tmp.open("wb") as y:
                shutil.copyfileobj(x, y)
            tmp.replace(f)
        with f.open("rb") as inp:
            dig = hashlib.file_digest(inp, "sha256").hexdigest()
        print(n, f.stat().st_size, dig, flush=True)
        return n, dig

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        result = dict(pool.map(fetch, FILES))
    target = HERE / "model_pin.json"
    if json.loads(target.read_text()) != result:
        raise ValueError("Model hash mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=pathlib.Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    collect(a.dest, a.check)
