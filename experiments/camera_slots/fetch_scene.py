"""Fetch or check the reviewed environment source from its public GitHub repository."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REV = "8df25f827c2141b22a762c4a8ecc33fbbe6a48ca"
SOURCE = "https://raw.githubusercontent.com/zwaneiz/so101-vla-pickplace/" + REV + "/"
PINS = {
    "pickplace_v2/scripts/controller.py": "d693c88785b9230d8650920bc8428cd135e45d3a2da175fddb75963a2a14dfbe",
    "pickplace_v2/scripts/physics_v3.py": "38464695ad2af779244c57e23b3ff3411697eef17df21fa312e1cc69604131d7",
    "scripts/two_disc_env.py": "8de52ccf222c2175f7e5b03858af4862b21ce21f31427afcb00b5c17c69136ce",
}
# Used for comparison and trial design. The adapter never executes this evaluator.
EVAL_REFERENCE = (
    "pickplace_v2/scripts/eval_pick.py",
    "22c26a70a8e1cc3aa24eecc7596ae6708e49ab2fd518da1777150af724a726bc",
)


def check(fetch=False):
    target = Path(__file__).resolve().parent / "src"
    if fetch:
        target.mkdir(exist_ok=True)
    for name, digest in PINS.items():
        path = target / Path(name).name
        if not path.is_file() and fetch:
            with urlopen(SOURCE + name, timeout=60) as res:
                data = res.read(1_000_000)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(name)
            with path.open("xb") as h:
                h.write(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download", action="store_true")
    check(ap.parse_args().download)
    print(
        "Verified the three pinned simulator modules. Review before running the adapter."
    )
