"""Fetch the pinned public ACT source file and verify before loading."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from task import source

url = "https://raw.githubusercontent.com/huggingface/lerobot/e536ac5e4b6f692a05f69b40078ea16ce2faa8fd/src/lerobot/policies/act/modeling_act.py"
path = Path("modeling_act.py")
data = path.read_bytes() if path.exists() else urlopen(url, timeout=90).read()
if (
    sha256(data).hexdigest()
    != "c6c20780001336efed882d56ebb69c97297f4d2131cb5a76c2669a49bd118c8d"
):
    raise ValueError("ACT digest mismatch")
if not path.exists():
    path.write_bytes(data)
assert len(source.source()) == 50
print("Verified model source and 50 simulation demonstrations")
