"""Rebuild the offline viewer with measured IDs, no camera data."""

import json
from pathlib import Path

root = Path(__file__).parent
data = json.loads((root / "audit.json").read_text())
view = {
    k: {b: r[b][int(k == "last_file")] for b in ("torchcodec", "pyav")}
    for k, r in data.items()
}
(root / "index.html").write_text(
    (root / "viewer.template")
    .read_text()
    .replace("/*READS*/", json.dumps(view, separators=(",", ":")))
)
