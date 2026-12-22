from pathlib import Path
import hashlib, urllib.request
from learn import demos

SOURCE = "https://huggingface.co/datasets/johnsutor/MuJoCoPickLift-Black-Arm/resolve/cec436ea9b8d585769331aeb5d25ff062767164b/data/chunk-000/file-000.parquet"
SHA = "993ef6690d1bbc55a13281cd2b52cf1eaaf1960e243421d3341a87503596c6b6"


def source():
    p = Path("original.parquet")
    if not p.exists():
        with urllib.request.urlopen(SOURCE, timeout=90) as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Wrong data")
        p.write_bytes(data)
    if hashlib.sha256(p.read_bytes()).hexdigest() != SHA:
        raise ValueError("Source file mismatch")
    return list(demos())
