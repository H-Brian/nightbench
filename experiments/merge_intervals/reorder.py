"""Make a clean fixture which displays frames in a different order from packet delivery."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from build import track
from intervals import scan
from probe import check
from window import audit

if __name__ == "__main__":
    w = Path(sys.argv[1]).resolve()
    a = w / "release/a"
    p = w / "reorder"
    shutil.copytree(a, p)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(track(a, 1)),
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-crf",
            "12",
            "-x264-params",
            "bframes=3:b-adapt=0:scenecut=0:keyint=24",
            "-video_track_timescale",
            "15360",
            str(track(p, 1)),
        ],
        check=True,
    )
    z = {"scan": scan(p), "windows": audit(p)}
    assert sum(v["reordered_pairs"] for v in z["scan"]) > 0
    for backend in ["pyav", "torchcodec"]:
        z[backend] = check(p, list(range(24)), backend, 32768)
        print(backend, z[backend]["summary"], flush=True)
    with (Path(sys.argv[2]) / "reorder.json").open("x") as f:
        json.dump(z, f)
