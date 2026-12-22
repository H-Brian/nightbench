"""Run CPU inference and cache only local features. Run in the directory containing model/, raw/."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def load(name):
    return [
        json.loads(line)
        for line in Path("raw", name + ".jsonl").read_text().splitlines()
    ]


def inputs(name):
    docs = load(name)
    mask = "text_masked" if name == "records" else "masked"
    texts = list(dict.fromkeys(r[key] for key in (mask, "text") for r in docs))
    return sorted(texts, key=lambda x: (len(x), digest(x)))


def save(name, model):
    start = time.monotonic()
    texts = inputs(name)
    dense = []
    binary = []
    cont = []
    for i in range(0, len(texts), 24):
        batch = texts[i : i + 24]
        a = model.embed(batch)
        x = model.encoder.encode(a)
        y = model.encoder.encode(a, binary=False)
        assert x.shape == (len(batch), 62311)
        assert (x != (y > 0.92278)).nnz == 0
        dense.append(a)
        binary.append(x)
        cont.append(y)
        if i % 120 == 0:
            print(name, i, len(texts), round(time.monotonic() - start, 1), flush=True)
    out = Path("cache")
    out.mkdir(exist_ok=True)
    np.save(out / (name + ".npy"), np.vstack(dense))
    sparse.save_npz(out / (name + ".binary.npz"), sparse.vstack(binary))
    sparse.save_npz(out / (name + ".continuous.npz"), sparse.vstack(cont))
    (out / (name + ".ids")).write_text("\n".join(map(digest, texts)))
    print(name, "encoded", len(texts), "unique strings", flush=True)


def main():
    sys.path.insert(0, str(Path("model").resolve()))
    import torch

    torch.set_num_threads(4)
    from uce_gemma import UCEGemma

    model = UCEGemma.from_pretrained("model", device="cpu", local_files_only=True)
    examples = json.loads(Path("model/example_outputs.json").read_text())["examples"]
    check = model.encode([r["text"] for r in examples])
    checks = [
        len(set(r["active_concept_ids"]) ^ set(row.indices))
        for r, row in zip(examples, check)
    ]
    print("Differences from published test activations:", checks, flush=True)
    if max(checks) > 0:
        raise ValueError("Check installation before comparison")
    for name in sys.argv[1:] or ["records", "guardian", "vifailback"]:
        torch.set_num_threads(2 if name == "vifailback" else 4)
        save(name, model)


if __name__ == "__main__":
    main()
