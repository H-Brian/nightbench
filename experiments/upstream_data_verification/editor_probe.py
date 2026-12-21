"""Synthetic surplus footage and episode deletion on current upstream main."""
import argparse
import json
import shutil
from fractions import Fraction
from pathlib import Path

import av
import pyarrow.parquet as pq

from probe import CAMS, FPS, image, edit_interval, open_dataset, scan, video_info
from lerobot.datasets.dataset_tools import delete_episodes


def write_video(path, codes, times=None):
    """Create known, numbered pictures independently of the recorder."""
    path.unlink()
    with av.open(str(path), "w") as c:
        stream = c.add_stream("h264", rate=FPS, options={"crf":"0", "preset":"ultrafast", "g":"4", "threads":"1"})
        stream.width, stream.height, stream.pix_fmt = 128, 64, "yuv420p"
        stream.time_base = Fraction(1, 90000)
        for i, code in enumerate(codes):
            f = av.VideoFrame.from_ndarray(image(code), format="rgb24")
            f.pts = i*3000
            f.time_base = Fraction(1, 90000)
            for packet in stream.encode(f):
                c.mux(packet)
        for packet in stream.encode():
            c.mux(packet)
    # Encode first (the codec quantizes PTS to frame periods), then adjust the
    # actual packet clock without re-encoding a picture.
    if times is not None:
        shifted = path.with_suffix(".shifted.mp4")
        with av.open(str(path)) as src, av.open(str(shifted), "w") as dst:
            in_stream = src.streams.video[0]
            out_stream = dst.add_stream_from_template(in_stream)
            out_stream.time_base = in_stream.time_base
            for packet in src.demux(video=0):
                if packet.dts is None:
                    continue
                i = round(float(packet.pts*packet.time_base)*FPS)
                offset = Fraction(times[i]-i*3000, 90000)
                delta = round(offset/packet.time_base)
                packet.pts += delta
                packet.dts += delta
                packet.stream = out_stream
                dst.mux(packet)
        shifted.replace(path)


def create_surplus(clean, dest, mode):
    if dest.exists():
        return
    shutil.copytree(clean, dest)
    for j, cam in enumerate(CAMS):
        path = next((dest / "videos" / cam).rglob("*.mp4"))
        codes = list(range(40)) + [70,71,72,73,74] + list(range(100,140))
        if mode == "interior":
            # Same surplus, wrong identity; timing checks alone cannot distinguish.
            codes = list(range(20)) + [70,71,72,73,74] + list(range(20,40)) + list(range(100,140))
        codes = [n + j*112 for n in codes]
        times = list(range(0, 85*3000, 3000))
        if mode == "clock_hole":
            times[12] += 50  # changed presentation timestamp, no changed content
        write_video(path, codes, times if mode == "clock_hole" else None)
        edit_interval(dest, cam, 0, {"to_timestamp": 45/FPS})
        edit_interval(dest, cam, 1, {"from_timestamp": 45/FPS, "to_timestamp": 85/FPS})


def check_range(root, ep, cam):
    """Offline prototype: prove ordinal selection agrees with stored query times.
    Do not infer image/command identity from time alone.
    """
    meta = next((root / "meta/episodes").rglob("*.parquet"))
    row = pq.read_table(meta).to_pylist()[ep]
    timestamp_rows = [
        r for path in (root / "data").rglob("*.parquet")
        for r in pq.read_table(path, columns=["episode_index","index","timestamp"]).to_pylist()
        if r["episode_index"] == ep
    ]
    times = [r["timestamp"] for r in sorted(timestamp_rows, key=lambda r: r["index"])]
    start_time = row[f"videos/{cam}/from_timestamp"]
    start_index = round(start_time*FPS)
    last = start_index + row["length"]
    path = next((root / "videos" / cam).rglob("*.mp4"))
    with av.open(str(path)) as c:
        pts = [float(f.pts*f.time_base) for f in c.decode(video=0)]
    if len(times) != row["length"] or last > len(pts) or start_index < 0:
        return {"verified": False, "reason": "range/count"}
    for pos, ts in enumerate(times, start_index):
        target = start_time + ts
        within = [i for i, p in enumerate(pts) if abs(p-target) <= 1e-4]
        if within != [pos]:
            return {"verified": False, "reason": "timestamp/ordinal mismatch", "command": pos-start_index}
    return {"verified": True, "range": [start_index,last], "not_identity_proof": True}


def compare_read_samples(source, dest):
    """Compare the exact arrays returned from unmodified source and edited copy."""
    import torch
    a, b = open_dataset(source, [0], delta=False), open_dataset(dest, [0], delta=False)
    assert len(a) == len(b) == 40
    same = 0
    for i in range(len(a)):
        left, right = a[i], b[i]
        if all(torch.equal(left[k], right[k]) for k in ("action", *CAMS)):
            same += 1
    return same


def verified_export(path, fixtures, mode, proof):
    """Private, opt-in proof of feasibility, NOT an automatic repair.
    The scratch metadata describes only the *already queried* pictures.
    No change is made to source files. File identity and output readback
    must be verified before considering this as an upstream feature.
    """
    if not all(x["verified"] for x in proof.values()):
        return {"blocked": "timestamp-to-ordinal evidence failed"}
    copy = fixtures / (mode + "_workcopy")
    destination = fixtures / (mode + "_verified_export")
    shutil.copytree(path, copy)
    for cam in CAMS:
        edit_interval(copy, cam, 0, {"to_timestamp": proof[cam]["range"][1]/FPS})
    delete_episodes(open_dataset(copy,None,delta=False), [1], destination,
                    repo_id="synthetic/" + mode + "_verified")
    return {"identical_source_rows": compare_read_samples(path, destination),
            "output": scan(destination,[0]), "video": video_info(destination)}


def run(clean, fixtures):
    fixtures.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in ("clean", "tail", "interior", "clock_hole"):
        path = clean if mode == "clean" else fixtures / mode
        if mode != "clean":
            create_surplus(clean, path, mode)
        out = {"video": video_info(path), "source_A": scan(path,[0]), "source_B": scan(path,[1]),
               "range_proof_A": {cam: check_range(path,0,cam) for cam in CAMS}}
        for remove in [0,1]:
            destination = fixtures / f"{mode}_delete_{remove}"
            try:
                delete_episodes(open_dataset(path,None,delta=False), [remove], destination,
                                repo_id=f"synthetic/{mode}_delete_{remove}")
            except Exception as exc:
                out[f"delete_{remove}"] = {"error": type(exc).__name__, "message": str(exc)}
            else:
                out[f"delete_{remove}"] = {"read": scan(destination,[0]), "video": video_info(destination)}
        if mode != "clean":
            out["verified_export"] = verified_export(path, fixtures, mode, out["range_proof_A"])
        results[mode] = out
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clean", type=Path)
    p.add_argument("fixtures", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    args.result.write_text(json.dumps(run(args.clean,args.fixtures),indent=2)+"\n")
