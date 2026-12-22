"""Verify inputs on disk after running the three text downloaders."""

import json
from pathlib import Path

from download import check

if __name__ == "__main__":
    for file, h in json.loads(
        Path(__file__).with_name("input_hashes.json").read_text()
    ).items():
        check(Path("raw") / file, h)
        print(file, "OK")
