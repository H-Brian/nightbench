"""Get and verify only Nightbench's pinned extraction scripts and manifests."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

REV = "4225bf1358864654d0faaec01ade7996a29f1522"
BASE = (
    "https://raw.githubusercontent.com/H-Brian/nightbench/"
    + REV
    + "/experiments/review_timing/"
)
DIGESTS = {
    "bowls-source.json": "293a2eaf189dfc352cb6da611f53ec25f7371192fa5f780ea6ca573295092318",
    "bowls.py": "af74fc8566f06eeb95b5f0941fa1f20abfb8bd9b6a0114553b8483037d241ba8",
    "pens-source.json": "a8a5b45df54d1dada65ec9bf30d6b1f44870b1259accf33961e9116b2698bd4e",
    "pens.py": "421e261ba67befd5f613500e75ca276a1d8ba7841077068745c9de87e5dbefd0",
}


def prepare(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in DIGESTS.items():
        path = dest / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(BASE + name, timeout=60) as res:
                data = res.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected bytes for {name}")
        if not path.exists():
            path.write_bytes(data)
    print(
        "Verified four files. Review the downloader, then run python bowlsprep/pens.py."
    )


if __name__ == "__main__":
    prepare(Path("bowlsprep"))
