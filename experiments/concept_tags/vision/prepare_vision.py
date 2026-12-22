"""Fetch the exact EmbeddingGemma 2 visual tensors paired with UCE-Gemma."""

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import struct
import time
import urllib.request as url
from pathlib import Path

REV = "914f7f89142e33e77833254d9c9b90c3cef7303b"
ROOT = "https://huggingface.co/google/embeddinggemma-2/resolve/" + REV + "/"
PART = 32 * 1024 * 1024


def get(p, br=None):
    for attempt in range(3):
        try:
            req = url.Request(
                ROOT + p,
                headers={"Range": f"bytes={br[0]}-{br[1] - 1}"} if br else {},
            )
            with url.urlopen(req, timeout=90) as r:
                if br and (
                    r.status != 206
                    or r.headers.get("Content-Range")
                    != f"bytes {br[0]}-{br[1] - 1}/1488915288"
                ):
                    raise ValueError("Bad range")
                b = r.read()
                if br and len(b) != br[1] - br[0]:
                    raise ValueError("Short range")
                return b
        except Exception as e:
            if attempt == 2:
                raise
            print("Retry", br, e, flush=True)
            time.sleep(1 + attempt)


def prep(model, out):
    out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((model / "config.json").read_text())
    if cfg["embedding"]["revision"] != REV:
        raise ValueError("UCE model uses another embedding revision")
    lang = model / "gemma_embedder"

    def header(b):
        n = struct.unpack("<Q", b[:8])[0]
        return json.loads(b[8 : 8 + n]), n + 8

    with (lang / "model.safetensors").open("rb") as f:
        text, t0 = header(f.read(200000))
    orig, start = header(get("model.safetensors", (0, 180001)))
    for k, v in text.items():
        if k == "__metadata__":
            continue
        ref = orig["language_model." + k]
        assert v["dtype"] == ref["dtype"] and v["shape"] == ref["shape"]
        assert [j + 612009472 for j in v["data_offsets"]] == ref["data_offsets"]
    # Byte offsets inside this exact revision separate embed_vision and vision_tower.
    # Only these are fetched. Reuse UCE’s same-revision language_model payload.
    areas = [
        (start + 611223040, start + 612009472),
        (start + 1154014768, start + 1488743984),
    ]
    parts = [(i, min(i + PART, z)) for a, z in areas for i in range(a, z, PART)]

    def block(ab):
        a, b = ab
        p = out / f"visual-{a}"
        if not p.exists() or p.stat().st_size != b - a:
            p.write_bytes(get("model.safetensors", ab))
            print("Fetched", a, flush=True)
        return p

    files = [
        "config.json",
        "processor_config.json",
        "preprocessor_config.json",
        "chat_template.jinja",
        "tokenizer_config.json",
    ]

    def helper(s):
        p = out / s
        if not p.exists():
            p.write_bytes(get(s))

    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        cache = list(ex.map(block, parts))
        list(ex.map(helper, files))
    for key in ["tokenizer.json", "tokenizer.model"]:
        shutil.copyfile(lang / key, out / key)
    config = json.loads((out / "config.json").read_text())
    config["audio_config"] = None
    (out / "config.json").write_text(json.dumps(config))
    adjusted = {}
    for k, v in orig.items():
        if k == "__metadata__":
            adjusted[k] = v
        elif k.startswith(("language_model.", "vision_tower.", "embed_vision.")):
            v["data_offsets"] = [j - 611223040 for j in v["data_offsets"]]
            adjusted[k] = v
    s = json.dumps(adjusted, separators=(",", ":")).encode()
    s += b" " * (-len(s) % 8)
    with (out / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(s)))
        f.write(s)
        for i, part in enumerate(cache):
            if i == 1:
                with (lang / "model.safetensors").open("rb") as t:
                    t.seek(t0)
                    shutil.copyfileobj(t, f)
            with part.open("rb") as b:
                shutil.copyfileobj(b, f)
    with (out / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "6c843bbde1f3eb588142c1f622ad31c84a33ae493a11c19ae29b13c6f7170742":
        raise ValueError("Unexpected reconstructed text and image tensor file")
    print("Text/vision SHA256", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("../model"))
    parser.add_argument("--out", type=Path, default=Path("google"))
    args = parser.parse_args()
    prep(args.model, args.out)
